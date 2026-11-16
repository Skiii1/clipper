"""CLI: ``clipper <comando>``. Ejecuta ``clipper --help`` para ver todos los comandos."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy import select

from clipper.config import get_settings
from clipper.logs import configure_logging, get_logger
from clipper.storage.db import Clip, Job, Video, init_db, session_scope

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Pipeline local de clipping de VODs.")
auth_app = typer.Typer(no_args_is_help=True, help="Autorización OAuth con plataformas.")
app.add_typer(auth_app, name="auth")
log = get_logger("clipper.cli")


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Logs DEBUG")] = False,
    plain_logs: Annotated[bool, typer.Option("--plain-logs", help="Logs en texto en vez de JSON")] = False,
) -> None:
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level, json_output=settings.log_json and not plain_logs)
    init_db()


def _echo_json(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _platforms(value: list[str] | None) -> list[str] | None:
    if not value:
        return None
    items = [p.strip().lower() for v in value for p in v.split(",") if p.strip()]
    bad = [p for p in items if p not in {"youtube", "tiktok", "instagram"}]
    if bad:
        raise typer.BadParameter(f"Plataformas no válidas: {bad}")
    return items


# --- Etapas individuales ---------------------------------------------------------------

@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="URL de VOD/directo o ruta a un archivo local")],
    live_minutes: Annotated[int | None, typer.Option(help="Grabar un directo durante N minutos")] = None,
) -> None:
    """Descarga (o referencia) un vídeo y extrae su audio. Imprime el VIDEO_ID."""
    from clipper.pipeline import create_video, run_ingest

    video_id = create_video(source, {"live_minutes": live_minutes} if live_minutes else {})
    path = run_ingest(video_id)
    _echo_json({"video_id": video_id, "path": str(path)})


@app.command()
def transcribe(video_id: str) -> None:
    """Transcribe con faster-whisper (timestamps por palabra)."""
    from clipper.pipeline import run_transcribe

    _echo_json({"video_id": video_id, "transcript": str(run_transcribe(video_id))})


@app.command()
def detect(
    video_id: str,
    clips: Annotated[int | None, typer.Option(help="Número de clips a detectar")] = None,
    llm: Annotated[bool, typer.Option("--llm/--no-llm", help="Usar el LLM configurado si existe")] = True,
) -> None:
    """Detecta los mejores momentos y crea los clips en la BD."""
    from clipper.pipeline import run_detect

    settings = get_settings()
    clip_ids = run_detect(video_id, target_clips=clips, use_llm=llm)
    _echo_json({
        "video_id": video_id,
        "moments_file": str(settings.moments_dir / f"{video_id}.json"),
        "clips": clip_ids,
    })


@app.command()
def render(
    target: Annotated[str, typer.Argument(help="VIDEO_ID (todos sus clips) o CLIP_ID")],
    template: Annotated[str | None, typer.Option(help="Nombre de plantilla en templates/")] = None,
    workers: Annotated[int | None, typer.Option(help="Renders en paralelo")] = None,
    subtitles: Annotated[
        bool | None,
        typer.Option("--subtitles/--no-subtitles", help="Con o sin subtítulos (se recuerda por clip)"),
    ] = None,
) -> None:
    """Renderiza clips verticales 1080x1920 (con subtítulos karaoke salvo --no-subtitles)."""
    from clipper.pipeline import run_render

    settings = get_settings()
    with session_scope() as s:
        if s.get(Clip, target):
            clip_ids = [target]
        elif s.get(Video, target):
            clip_ids = list(s.scalars(select(Clip.id).where(Clip.video_id == target).order_by(Clip.rank)))
        else:
            raise typer.BadParameter(f"No existe vídeo ni clip con id {target}")
        in_review = set(s.scalars(select(Clip.id).where(Clip.id.in_(clip_ids), Clip.status == "pending_approval")))
    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers or settings.effective_render_workers) as pool:
        futures = {
            pool.submit(run_render, cid, settings, template, subtitles=subtitles): cid for cid in clip_ids
        }
        for fut in as_completed(futures):
            cid = futures[fut]
            try:
                results[cid] = str(fut.result())
                if cid in in_review:  # re-render de un clip que estaba en revisión: vuelve a la revisión
                    with session_scope() as s:
                        s.get(Clip, cid).status = "pending_approval"
            except Exception as exc:  # noqa: BLE001
                results[cid] = f"ERROR: {exc}"
    _echo_json(results)


@app.command()
def upload(
    clip_id: str,
    platform: Annotated[list[str], typer.Option("--platform", "-p", help="youtube, tiktok, instagram")],
) -> None:
    """Publica un clip (simulado si CLIPPER_PUBLISH_DRY_RUN=true o faltan credenciales)."""
    from clipper.pipeline import approve_clip, run_publish

    settings = get_settings()
    platforms = _platforms(platform) or []
    with session_scope() as s:
        clip = s.get(Clip, clip_id)
        if clip is None:
            raise typer.BadParameter(f"Clip {clip_id} no existe")
        needs_approval = settings.require_approval and clip.status not in {"approved", "published", "publishing"}
    if needs_approval:
        typer.confirm(f"El clip {clip_id} no está aprobado. ¿Aprobarlo y publicarlo ahora?", abort=True)
        approve_clip(clip_id, platforms=[])
    out = {}
    for p in platforms:
        pub = run_publish(clip_id, p)
        out[p] = {"status": pub.status, "simulated": pub.simulated, "url": pub.url, "remote_id": pub.remote_id}
    _echo_json(out)


@app.command()
def approve(
    clip_id: str,
    platform: Annotated[list[str] | None, typer.Option("--platform", "-p")] = None,
    title: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Aprueba un clip pendiente y encola su publicación (la ejecuta el worker)."""
    from clipper.pipeline import approve_clip

    _echo_json({"clip_id": clip_id, "jobs": approve_clip(clip_id, platforms=_platforms(platform), title=title)})


@app.command()
def reject(clip_id: str) -> None:
    """Rechaza un clip (no se publicará)."""
    from clipper.pipeline import reject_clip

    reject_clip(clip_id)
    _echo_json({"clip_id": clip_id, "status": "rejected"})


# --- Pipeline y cola -------------------------------------------------------------------

def _choice(value: str, allowed: tuple[str, ...], flag: str) -> str:
    if value not in allowed:
        raise typer.BadParameter(f"{flag} debe ser uno de: {', '.join(allowed)}")
    return value


@app.command()
def pipeline(
    source: Annotated[str, typer.Argument(help="URL o ruta local")],
    template: Annotated[str | None, typer.Option()] = None,
    clips: Annotated[int | None, typer.Option(help="Número de clips")] = None,
    platform: Annotated[list[str] | None, typer.Option("--platform", "-p")] = None,
    live_minutes: Annotated[int | None, typer.Option()] = None,
    llm: Annotated[bool, typer.Option("--llm/--no-llm")] = True,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Procesar aquí hasta terminar")] = True,
    transcribe_mode: Annotated[
        str, typer.Option(help="auto | full | hotspots (solo zonas calientes: mucho más rápido en streams largos)")
    ] = "auto",
    ingest_mode: Annotated[
        str, typer.Option(help="auto | full | sections (solo audio + tramos de vídeo de cada clip)")
    ] = "auto",
    subtitles: Annotated[
        bool | None,
        typer.Option("--subtitles/--no-subtitles", help="Con o sin subtítulos (por defecto CLIPPER_SUBTITLES)"),
    ] = None,
) -> None:
    """Pipeline completo: ingest -> transcribe -> detect -> render -> (aprobación) -> publish."""
    from clipper.pipeline import make_worker, submit_pipeline

    video_id = submit_pipeline(
        source,
        template=template,
        target_clips=clips,
        platforms=_platforms(platform),
        live_minutes=live_minutes,
        use_llm=llm,
        transcribe_mode=_choice(transcribe_mode, ("auto", "full", "hotspots"), "--transcribe-mode"),
        ingest_mode=_choice(ingest_mode, ("auto", "full", "sections"), "--ingest-mode"),
        subtitles=subtitles,
    )
    if not wait:
        _echo_json({"video_id": video_id, "status": "queued", "hint": "ejecuta `clipper worker` para procesarlo"})
        return
    make_worker().run_until_idle(video_id)
    status(video_id)


@app.command()
def worker() -> None:
    """Worker de larga duración que procesa la cola."""
    from clipper.pipeline import make_worker

    stop = threading.Event()
    try:
        make_worker().run_forever(stop)
    except KeyboardInterrupt:
        stop.set()


@app.command()
def status(video_id: Annotated[str | None, typer.Argument()] = None) -> None:
    """Estado de un vídeo y sus clips (o de los últimos vídeos)."""
    with session_scope() as s:
        if video_id:
            video = s.get(Video, video_id)
            if video is None:
                raise typer.BadParameter(f"Vídeo {video_id} no existe")
            _echo_json({
                "video_id": video.id,
                "status": video.status,
                "error": video.error,
                "title": video.title,
                "clips": [
                    {
                        "clip_id": c.id,
                        "rank": c.rank,
                        "status": c.status,
                        "start": c.start,
                        "end": c.end,
                        "score": c.score,
                        "title": c.title,
                        "hashtags": c.hashtags,
                        "path": c.path,
                        "error": c.error,
                        "publications": [
                            {"platform": p.platform, "status": p.status, "url": p.url} for p in c.publications
                        ],
                    }
                    for c in sorted(video.clips, key=lambda c: c.rank)
                ],
            })
        else:
            videos = s.scalars(select(Video).order_by(Video.created_at.desc()).limit(20)).all()
            _echo_json([{"video_id": v.id, "status": v.status, "title": v.title, "clips": len(v.clips)} for v in videos])


@app.command()
def jobs(
    state: Annotated[str | None, typer.Option("--status", help="queued, running, succeeded, failed")] = None,
    limit: int = 30,
) -> None:
    """Lista jobs de la cola."""
    with session_scope() as s:
        query = select(Job).order_by(Job.id.desc()).limit(limit)
        if state:
            query = query.where(Job.status == state)
        _echo_json([
            {"id": j.id, "type": j.type, "status": j.status, "attempts": f"{j.attempts}/{j.max_attempts}",
             "video_id": j.video_id, "clip_id": j.clip_id, "error": j.last_error}
            for j in s.scalars(query)
        ])


@app.command()
def retry(job_id: int) -> None:
    """Reencola un job fallido."""
    from clipper.queue.jobs import retry_job

    with session_scope() as s:
        job = retry_job(s, job_id)
        _echo_json({"id": job_id, "status": job.status if job else "not_found"})


@app.command()
def stop(
    video_id: Annotated[str | None, typer.Argument(help="Vídeo a detener (un directo detiene también sus tramos)")] = None,
    all_: Annotated[bool, typer.Option("--all", help="Cancelar todas las tareas pendientes")] = False,
) -> None:
    """Detiene un vídeo o todo: cancela tareas pendientes y para descargas/grabaciones en curso."""
    from clipper.pipeline import stop_all, stop_video

    if all_ == (video_id is not None):
        raise typer.BadParameter("Pasa un VIDEO_ID o --all")
    _echo_json(stop_all() if all_ else {"video_id": video_id, **stop_video(video_id)})  # type: ignore[arg-type]


# --- Web ---------------------------------------------------------------------------------

@app.command()
def web(
    host: Annotated[str | None, typer.Option(help="Por defecto 127.0.0.1 (solo local)")] = None,
    port: Annotated[int | None, typer.Option()] = None,
    with_worker: Annotated[bool, typer.Option("--with-worker/--no-worker", help="Arrancar un worker en el mismo proceso")] = False,
) -> None:
    """Panel web local (revisión/aprobación de clips, estado de jobs)."""
    import uvicorn

    from clipper.web.app import create_app

    settings = get_settings()
    stop = threading.Event()
    if with_worker:
        from clipper.pipeline import make_worker

        threading.Thread(target=make_worker().run_forever, args=(stop,), daemon=True, name="worker").start()
    try:
        uvicorn.run(create_app(), host=host or settings.web_host, port=port or settings.web_port, log_level="warning")
    finally:
        stop.set()


# --- Utilidades ---------------------------------------------------------------------------

@app.command("make-sample")
def make_sample(
    out: Annotated[Path, typer.Argument()] = Path("data/samples/sample_vod.mp4"),
    seconds: int = 75,
) -> None:
    """Genera un VOD sintético con voz (TTS) para probar el pipeline sin descargar nada."""
    from clipper.samples import make_sample_vod

    path, has_speech = make_sample_vod(out, seconds=seconds)
    _echo_json({"path": str(path), "speech": has_speech})


@auth_app.command("youtube")
def auth_youtube(
    port: int = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
    bind: Annotated[str | None, typer.Option(help="p. ej. 0.0.0.0 dentro de Docker")] = None,
) -> None:
    """OAuth de YouTube (abre el navegador y guarda el token en data/secrets)."""
    from clipper.publish.youtube import authorize_interactive

    token = authorize_interactive(get_settings(), port=port, open_browser=not no_browser, bind_addr=bind)
    typer.echo(f"Token guardado en {token}")


@auth_app.command("tiktok")
def auth_tiktok(
    redirect_uri: Annotated[str, typer.Option(help="Debe coincidir EXACTAMENTE con la registrada en tu app")],
    pkce: Annotated[bool, typer.Option("--pkce/--no-pkce", help="PKCE (requerido en apps desktop)")] = True,
) -> None:
    """OAuth de TikTok: imprime la URL, tú autorizas y pegas el ``code`` devuelto."""
    from clipper.publish.tiktok import TikTokPublisher

    pub = TikTokPublisher(get_settings())
    state = secrets.token_urlsafe(16)
    verifier = challenge = None
    if pkce:
        verifier = secrets.token_urlsafe(64)[:96]
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    typer.echo("Abre esta URL, autoriza y copia el parámetro 'code' de la redirección:\n")
    typer.echo(pub.authorization_url(redirect_uri, state, challenge))
    code = typer.prompt("\ncode")
    pub.exchange_code(code.strip(), redirect_uri, verifier)
    typer.echo(f"Token guardado en {pub.token_path}")


if __name__ == "__main__":
    app()
