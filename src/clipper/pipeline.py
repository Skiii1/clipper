"""Orquestación: funciones por etapa + handlers de la cola + encadenado.

Cada etapa es una función idempotente que lee/escribe la BD y los ficheros de ``data/``.
La CLI puede llamarlas directamente (``clipper transcribe <id>``) o a través de la cola.
Con ``chain=True`` en el payload, cada handler encola la siguiente etapa al terminar:

    ingest -> transcribe -> detect -> render (1 job por clip, en paralelo)
           -> pending_approval (si require_approval) | publish (1 job por plataforma)

Directos: el job ``ingest`` del directo graba por tramos (``CLIPPER_INGEST_LIVE_CHUNK_MINUTES``) y por
cada tramo cerrado crea un vídeo hijo con su propio ``ingest`` encadenado, así que los clips de la
primera media hora salen mientras el directo sigue.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from clipper import stats
from clipper.config import Settings, get_settings
from clipper.errors import NonRetryableError
from clipper.ingest import detect_platform, ingest
from clipper.ingest.base import is_local_path
from clipper.logs import get_logger
from clipper.models import MomentList, Transcript
from clipper.publish import PublishRequest, get_publisher
from clipper.queue import jobs as q
from clipper.queue.worker import JobContext, Worker
from clipper.render import load_template, render_clip
from clipper.storage.db import Clip, Job, Publication, Video, session_scope
from clipper.transcribe import Transcriber, get_transcriber
from clipper.transcribe.whisper import ProgressFn
from clipper.utils.ffmpeg import extract_audio_wav
from clipper.utils.files import new_id

if TYPE_CHECKING:
    from clipper.ingest.live import LiveChunk

log = get_logger(__name__)

CANCELLED = "cancelled"

# Un tramo final más corto que esto (el directo acabó justo tras un corte) no da para clips.
MIN_LIVE_CHUNK_S = 60.0


# --- Utilidades ------------------------------------------------------------------------

def _get_video(session: Any, video_id: str) -> Video:
    video = session.get(Video, video_id)
    if video is None:
        raise NonRetryableError(f"Vídeo {video_id} no existe")
    return video


def _get_clip(session: Any, clip_id: str) -> Clip:
    clip = session.get(Clip, clip_id)
    if clip is None:
        raise NonRetryableError(f"Clip {clip_id} no existe")
    return clip


def _set_video_status(video_id: str, status: str, error: str | None = None, **fields: Any) -> None:
    with session_scope() as s:
        video = _get_video(s, video_id)
        if video.status != CANCELLED:  # una etapa que acaba tras "Detener" no lo reactiva
            video.status = status
            video.error = error
        for key, value in fields.items():
            setattr(video, key, value)


def _video_cancelled(video_id: str) -> bool:
    with session_scope() as s:
        video = s.get(Video, video_id)
        return video is not None and video.status == CANCELLED


def create_video(source: str, options: dict[str, Any] | None = None) -> str:
    video_id = new_id("v")
    with session_scope() as s:
        s.add(Video(id=video_id, source_url=source, platform=detect_platform(source), options=options or {}))
    return video_id


# --- Etapas ---------------------------------------------------------------------------

def spawn_live_chunk(
    parent_id: str, chunk: LiveChunk, settings: Settings, event: Callable[[str], None] | None = None
) -> str | None:
    """Crea un vídeo hijo con un tramo ya grabado del directo y encola su pipeline completo."""
    if chunk.duration < MIN_LIVE_CHUNK_S:
        log.info("live.chunk_skipped_short", parent=parent_id, seconds=round(chunk.duration))
        if not settings.keep_temp:
            chunk.path.unlink(missing_ok=True)
        return None
    now = time.time()
    with session_scope() as s:
        parent = _get_video(s, parent_id)
        if parent.status == CANCELLED:
            log.info("live.chunk_skipped_cancelled", parent=parent_id, path=str(chunk.path))
            return None
        opts = dict(parent.options or {})
        n = int(opts.get("live_chunks", 0)) + 1
        if not parent.title:
            parent.title = f"Directo {time.strftime('%Y-%m-%d %H:%M', time.localtime(now - chunk.end_s))}"
        parent.options = {**opts, "live_chunks": n}
        child_opts = {k: v for k, v in opts.items() if k not in {"live_minutes", "ingest_mode", "live_chunks"}}
        child_opts.update(parent_id=parent_id, live_chunk=n)
        start_hhmm = time.strftime("%H:%M", time.localtime(now - chunk.duration))
        end_hhmm = time.strftime("%H:%M", time.localtime(now))
        child = Video(
            id=new_id("v"),
            source_url=str(chunk.path.resolve()),
            platform=parent.platform,
            title=f"{parent.title} · tramo {n} ({start_hhmm}–{end_hhmm})",
            options=child_opts,
        )
        s.add(child)
        q.enqueue(s, "ingest", {"video_id": child.id, "chain": True}, video_id=child.id)
        child_id = child.id
    log.info("live.chunk_spawned", parent=parent_id, child=child_id, chunk=n, seconds=round(chunk.duration))
    if event is not None:
        event(f"tramo {n} grabado ({chunk.duration / 60:.0f} min) -> {child_id}")
    return child_id


_INGEST_KEYS = ("ingest_mode", "webpage_url")


def _find_reusable_download(video_id: str, source: str, options: dict[str, Any]) -> dict[str, Any] | None:
    """Otro vídeo con la MISMA URL cuya descarga sigue en disco (para no bajarla otra vez)."""
    if options.get("live_minutes") or is_local_path(source):
        return None
    wanted = options.get("ingest_mode")
    with session_scope() as s:
        candidates = s.scalars(
            select(Video)
            .where(Video.source_url == source, Video.id != video_id, Video.audio_path.is_not(None))
            .order_by(Video.created_at.desc())
        )
        for v in candidates:
            opts = v.options or {}
            if opts.get("live_chunks") or not v.duration:
                continue
            if not Path(v.audio_path).is_file():
                continue
            has_video = bool(v.path and Path(v.path).is_file())
            sections = opts.get("ingest_mode") == "sections" and not v.path
            if not (has_video or sections):
                continue
            if wanted == "full" and not has_video:  # pidió el vídeo entero y solo hay audio
                continue
            return {
                "id": v.id,
                "path": v.path if has_video else None,
                "audio_path": v.audio_path,
                "title": v.title,
                "uploader": v.uploader,
                "duration": v.duration,
                "options": {k: opts[k] for k in _INGEST_KEYS if k in opts},
            }
    return None


def _merge_ingest_options(video_id: str, ingest_opts: dict[str, Any]) -> dict[str, Any]:
    """Opciones actuales del vídeo + las que decide la ingesta. Se releen al final porque el usuario
    puede haber cambiado otras (p. ej. el modo de transcripción) mientras se descargaba."""
    with session_scope() as s:
        current = dict(_get_video(s, video_id).options or {})
    return {**current, **{k: ingest_opts[k] for k in _INGEST_KEYS if k in ingest_opts}}


def run_ingest(
    video_id: str,
    settings: Settings | None = None,
    *,
    chain_live_chunks: bool = False,
    heartbeat: Callable[[], None] | None = None,
    event: Callable[[str], None] | None = None,
) -> Path | None:
    """Ingesta. Devuelve la ruta del medio, o ``None`` si era un directo procesado por tramos
    (``chain_live_chunks``): entonces cada tramo ya sigue su propio pipeline como vídeo hijo."""
    settings = settings or get_settings()
    with session_scope() as s:
        video = _get_video(s, video_id)
        source, options, known_title = video.source_url, dict(video.options or {}), video.title
    _set_video_status(video_id, "ingesting")
    chunk_minutes = settings.ingest_live_chunk_minutes if chain_live_chunks else 0

    reuse = _find_reusable_download(video_id, source, options)
    if reuse is not None:
        _set_video_status(
            video_id,
            "ingested",
            path=reuse["path"],
            audio_path=reuse["audio_path"],
            title=known_title or reuse["title"],
            uploader=reuse["uploader"],
            duration=reuse["duration"],
            options=_merge_ingest_options(video_id, reuse["options"]),
        )
        if event is not None:
            event(f"reutilizada la descarga de {reuse['id']} (misma URL): no se baja otra vez")
        log.info("stage.ingest.reused", video_id=video_id, from_video=reuse["id"])
        return Path(reuse["path"] or reuse["audio_path"])

    def on_chunk(chunk: LiveChunk) -> None:
        spawn_live_chunk(video_id, chunk, settings, event)

    started = time.monotonic()
    result = ingest(
        source,
        settings.videos_dir,
        video_id,
        live_minutes=options.get("live_minutes"),
        mode=options.get("ingest_mode") or settings.ingest_mode,
        live_chunk_minutes=chunk_minutes,
        on_live_chunk=on_chunk if chunk_minutes else None,
        heartbeat=heartbeat,
        event=event,
    )
    elapsed = time.monotonic() - started
    if result.duration and not result.is_live_recording and not is_local_path(source) and elapsed > 1:
        stats.record("ingest:sections" if result.audio_only else "ingest:full", result.duration / elapsed, settings)
    if result.extra.get("chunks"):
        with session_scope() as s:
            video = _get_video(s, video_id)
            if video.status != CANCELLED:
                video.status = "done"
                video.error = None
            video.title = video.title or result.title
            video.duration = result.duration
        log.info("stage.ingest.live_done", video_id=video_id, chunks=result.extra["chunks"])
        return None
    wav = extract_audio_wav(result.path, settings.audio_dir / f"{video_id}.wav")
    if result.audio_only:
        # El WAV ya tiene todo lo que necesitamos del audio comprimido; el vídeo llegará por tramos.
        if not settings.keep_temp:
            result.path.unlink(missing_ok=True)
        options.update(ingest_mode="sections", webpage_url=result.extra.get("webpage_url") or source)
    else:
        options["ingest_mode"] = "full"
    _set_video_status(
        video_id,
        "ingested",
        path=None if result.audio_only else str(result.path),
        audio_path=str(wav),
        title=known_title or result.title,
        uploader=result.uploader,
        duration=result.duration,
        options=_merge_ingest_options(video_id, options),
    )
    log.info("stage.ingest.done", video_id=video_id, path=str(result.path), mode=options["ingest_mode"])
    return result.path


def _wav_seconds(path: Path) -> float:
    import wave

    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 16000)


def plan_transcription(
    audio: Path, settings: Settings, *, mode: str | None = None, target_clips: int | None = None
) -> list[tuple[float, float]] | None:
    """Decide qué transcribir. ``None`` = todo el audio; lista = solo esas zonas calientes."""
    import wave

    from clipper.detect.hotspots import find_hotspots, total_seconds
    from clipper.detect.signals import audio_energy_profile

    with wave.open(str(audio), "rb") as wf:
        duration = wf.getnframes() / float(wf.getframerate())
    mode = mode or settings.transcribe_mode
    if mode == "auto":
        mode = "hotspots" if duration >= settings.transcribe_hotspots_min_s else "full"
    if mode == "full":
        return None
    k = target_clips or settings.detect_target_clips
    # Al menos ~2 zonas por clip pedido, para que la detección tenga dónde elegir.
    budget = max(settings.hotspot_budget_s, 2 * k * settings.hotspot_region_s)
    regions = find_hotspots(audio_energy_profile(audio), region_s=settings.hotspot_region_s, budget_s=budget)
    log.info("transcribe.hotspots", regions=len(regions), transcribe_s=round(total_seconds(regions)),
             audio_s=round(duration))
    return regions


def run_transcribe(
    video_id: str,
    settings: Settings | None = None,
    transcriber: Transcriber | None = None,
    *,
    progress: ProgressFn | None = None,
) -> Path:
    settings = settings or get_settings()
    with session_scope() as s:
        video = _get_video(s, video_id)
        audio = Path(video.audio_path) if video.audio_path else None
        media = Path(video.path) if video.path else None
        options = dict(video.options or {})
    if audio is None or not audio.exists():
        if media is None:
            raise NonRetryableError("El vídeo no está ingerido todavía")
        audio = extract_audio_wav(media, settings.audio_dir / f"{video_id}.wav")
    _set_video_status(video_id, "transcribing", audio_path=str(audio))
    regions = plan_transcription(
        audio, settings, mode=options.get("transcribe_mode"), target_clips=options.get("target_clips")
    )
    cache_dir = settings.transcripts_dir / f"{video_id}.parts"
    resumed = cache_dir.is_dir() and any(cache_dir.iterdir())
    started = time.monotonic()
    transcript = (transcriber or get_transcriber(settings)).transcribe(
        audio, regions=regions, progress=progress, cache_dir=cache_dir
    )
    elapsed = time.monotonic() - started
    if transcriber is None and not resumed and elapsed > 5:  # solo medidas limpias del Whisper real
        audio_s = sum(b - a for a, b in regions) if regions else _wav_seconds(audio)
        stats.record(f"transcribe:{stats.whisper_key(settings)}", audio_s / elapsed, settings)
    out = settings.transcripts_dir / f"{video_id}.json"
    transcript.save(out)
    if not settings.keep_temp:
        shutil.rmtree(cache_dir, ignore_errors=True)
    _set_video_status(video_id, "transcribed", transcript_path=str(out), duration=transcript.duration or None)
    return out


def run_detect(
    video_id: str,
    settings: Settings | None = None,
    *,
    target_clips: int | None = None,
    use_llm: bool | None = None,
) -> list[str]:
    from clipper.detect import detect_moments

    settings = settings or get_settings()
    with session_scope() as s:
        video = _get_video(s, video_id)
        if not video.transcript_path:
            raise NonRetryableError("El vídeo no está transcrito todavía")
        transcript_path = Path(video.transcript_path)
        audio = Path(video.audio_path) if video.audio_path else None
        options = dict(video.options or {})
    _set_video_status(video_id, "detecting")
    transcript = Transcript.load(transcript_path)
    if use_llm is None:
        use_llm = options.get("use_llm", True)
    moments: MomentList = detect_moments(
        video_id,
        transcript,
        audio,
        settings=settings,
        target_clips=target_clips or options.get("target_clips"),
        ranker=True if use_llm else None,
    )
    moments_path = settings.moments_dir / f"{video_id}.json"
    moments.save(moments_path)

    clip_ids: list[str] = []
    with session_scope() as s:
        video = _get_video(s, video_id)
        # Re-detectar sustituye los clips aún no publicados.
        for old in list(video.clips):
            if old.status not in {"published", "publishing", "approved"}:
                s.delete(old)
        for rank, m in enumerate(moments.moments, 1):
            clip = Clip(
                id=new_id("c"),
                video_id=video_id,
                rank=rank,
                start=m.start,
                end=m.end,
                score=m.score,
                reason=m.reason,
                title=m.title,
                hashtags=m.hashtags,
                detector=moments.source,
                status="detected",
                template=options.get("template") or settings.render_template,
            )
            s.add(clip)
            clip_ids.append(clip.id)
        if video.status != CANCELLED:
            video.status = "detected"
        video.moments_path = str(moments_path)
    log.info("stage.detect.done", video_id=video_id, clips=len(clip_ids), source=moments.source)
    return clip_ids


def resolve_subtitles(explicit: bool | None, clip_pref: bool | None, video_options: dict[str, Any] | None,
                      default: bool) -> bool:
    """Prioridad: petición explícita > elección guardada del clip > opción del vídeo > CLIPPER_SUBTITLES."""
    for value in (explicit, clip_pref, (video_options or {}).get("subtitles")):
        if value is not None:
            return bool(value)
    return default


def run_render(
    clip_id: str,
    settings: Settings | None = None,
    template_name: str | None = None,
    *,
    subtitles: bool | None = None,
) -> Path:
    """Renderiza un clip. ``subtitles`` fuerza con/sin subtítulos y queda guardado en el clip."""
    settings = settings or get_settings()
    with session_scope() as s:
        clip = _get_clip(s, clip_id)
        video = clip.video
        sections_mode = (video.options or {}).get("ingest_mode") == "sections" and not video.path
        if not video.transcript_path or not (video.path or sections_mode):
            raise NonRetryableError("El vídeo de origen no está listo")
        src = Path(video.path) if video.path else None
        transcript_path = Path(video.transcript_path)
        source_url = (video.options or {}).get("webpage_url") or video.source_url
        wav = Path(video.audio_path) if video.audio_path else None
        start, end = clip.start, clip.end
        template_name = template_name or clip.template or settings.render_template
        with_subs = resolve_subtitles(subtitles, clip.subtitles, video.options, settings.subtitles)
        if subtitles is not None:
            clip.subtitles = subtitles
        clip.status = "rendering"
        clip.template = template_name
        video_id = video.id
    template = load_template(template_name, settings.templates_dir)
    words = Transcript.load(transcript_path).words_between(start, end) if with_subs else []
    out = settings.clips_dir / video_id / f"{clip_id}.mp4"
    started = time.monotonic()
    try:
        offset = 0.0
        if src is None:  # modo sections: bajar solo el tramo de este clip
            from clipper.ingest.sections import ensure_section

            section = ensure_section(video_id=video_id, clip_id=clip_id, url=source_url, start=start, end=end,
                                     wav_path=wav, settings=settings)
            src, offset = section.path, section.offset
            words = [w.model_copy(update={"start": w.start - offset, "end": w.end - offset}) for w in words]
        result = render_clip(src, out, start=max(0.0, start - offset), end=end - offset, words=words,
                             template=template, settings=settings)
    except Exception:
        with session_scope() as s:
            _get_clip(s, clip_id).status = "detected"
        raise
    with session_scope() as s:
        clip = _get_clip(s, clip_id)
        clip.path = str(result.path)
        clip.thumb_path = str(result.thumb_path) if result.thumb_path else None
        clip.status = "rendered"
        clip.error = None
    stats.record("render:s_per_clip", time.monotonic() - started, settings)
    return result.path


def approve_clip(
    clip_id: str,
    *,
    platforms: list[str] | None = None,
    title: str | None = None,
    hashtags: list[str] | None = None,
    settings: Settings | None = None,
) -> list[int]:
    """Aprueba un clip y encola su publicación. Devuelve los ids de los jobs creados."""
    from clipper.models import normalize_hashtag

    settings = settings or get_settings()
    targets = platforms if platforms is not None else settings.platform_list
    job_ids: list[int] = []
    with session_scope() as s:
        clip = _get_clip(s, clip_id)
        if not clip.path:
            raise NonRetryableError("El clip aún no está renderizado")
        if title:
            clip.title = title[:100]
        if hashtags is not None:
            clip.hashtags = [t for t in (normalize_hashtag(h) for h in hashtags) if t][:10]
        clip.status = "approved"
        for platform in targets:
            job = q.enqueue(s, "publish", {"clip_id": clip_id, "platform": platform},
                            video_id=clip.video_id, clip_id=clip_id)
            job_ids.append(job.id)
    return job_ids


def reject_clip(clip_id: str) -> None:
    with session_scope() as s:
        _get_clip(s, clip_id).status = "rejected"


def run_publish(clip_id: str, platform: str, settings: Settings | None = None) -> Publication:
    settings = settings or get_settings()
    with session_scope() as s:
        clip = _get_clip(s, clip_id)
        if not clip.path or not Path(clip.path).exists():
            raise NonRetryableError("El clip no tiene vídeo renderizado")
        if settings.require_approval and clip.status not in {"approved", "publishing", "published"}:
            raise NonRetryableError("El clip requiere aprobación humana antes de publicarse")
        pub = s.scalar(select(Publication).where(Publication.clip_id == clip_id, Publication.platform == platform))
        if pub is not None and pub.status in {"published", "processing"} and not pub.simulated:
            log.info("publish.skip_already_published", clip_id=clip_id, platform=platform)
            return pub
        if pub is None:
            pub = Publication(clip_id=clip_id, platform=platform)
            s.add(pub)
        pub.status = "uploading"
        clip.status = "publishing"
        request = PublishRequest(
            clip_id=clip_id,
            video_path=Path(clip.path),
            title=clip.title,
            hashtags=list(clip.hashtags or []),
        )
    publisher = get_publisher(platform, settings)
    try:
        result = publisher.publish(request)
    except Exception as exc:
        with session_scope() as s:
            pub = s.scalar(select(Publication).where(Publication.clip_id == clip_id, Publication.platform == platform))
            if pub:
                pub.status = "failed"
                pub.error = str(exc)[:4000]
        raise
    with session_scope() as s:
        pub = s.scalar(select(Publication).where(Publication.clip_id == clip_id, Publication.platform == platform))
        assert pub is not None
        pub.status = result.status
        pub.simulated = result.simulated
        pub.remote_id = result.remote_id
        pub.url = result.url
        pub.response = result.raw
        pub.error = None
        clip = _get_clip(s, clip_id)
        statuses = {p.status for p in clip.publications}
        if statuses <= {"published", "simulated", "processing"}:
            clip.status = "published"
    return pub


# --- Handlers de la cola --------------------------------------------------------------

def _enqueue(job_type: str, payload: dict[str, Any], **kw: Any) -> None:
    with session_scope() as s:
        q.enqueue(s, job_type, payload, **kw)


def handle_ingest(ctx: JobContext, payload: dict[str, Any]) -> None:
    video_id = payload["video_id"]
    path = run_ingest(video_id, ctx.settings, chain_live_chunks=bool(payload.get("chain")),
                      heartbeat=ctx.heartbeat, event=ctx.event)
    if path is None:
        ctx.event("directo terminado; cada tramo sigue su propio pipeline")
        return
    ctx.event(f"ingerido: {path.name}")
    if payload.get("chain") and not _video_cancelled(video_id):
        _enqueue("transcribe", {"video_id": video_id, "chain": True}, video_id=video_id)


def handle_transcribe(ctx: JobContext, payload: dict[str, Any]) -> None:
    from clipper.ingest.ytdlp_ingest import fmt_duration

    video_id = payload["video_id"]
    last = {"pct": -1}
    started = time.monotonic()

    def progress(done_s: float, total_s: float) -> None:
        ctx.heartbeat()  # un job de horas no debe parecer abandonado
        pct = int(100 * done_s / max(total_s, 1e-6))
        if pct // 10 > last["pct"] // 10 or pct == 100:
            last["pct"] = pct
            msg = f"transcribiendo: {pct}% ({done_s / 60:.0f}/{total_s / 60:.0f} min de audio)"
            elapsed = time.monotonic() - started
            if 0 < pct < 100 and elapsed > 10:
                msg += f" · quedan ~{fmt_duration(elapsed / done_s * (total_s - done_s))}"
            ctx.event(msg)

    out = run_transcribe(video_id, ctx.settings, progress=progress)
    with session_scope() as s:
        if q.is_cancelled(s, ctx.job_id):  # se relanzó con otro modo mientras acababa
            return
    ctx.event(f"transcripción guardada en {out.name}")
    if payload.get("chain") and not _video_cancelled(video_id):
        _enqueue("detect", {"video_id": video_id, "chain": True}, video_id=video_id)


def handle_detect(ctx: JobContext, payload: dict[str, Any]) -> None:
    video_id = payload["video_id"]
    clip_ids = run_detect(video_id, ctx.settings)
    ctx.event(f"{len(clip_ids)} momentos detectados")
    if payload.get("chain") and not _video_cancelled(video_id):
        with session_scope() as s:
            for cid in clip_ids:
                q.enqueue(s, "render", {"clip_id": cid, "chain": True}, video_id=video_id, clip_id=cid)


def handle_render(ctx: JobContext, payload: dict[str, Any]) -> None:
    clip_id = payload["clip_id"]
    out = run_render(clip_id, ctx.settings, subtitles=payload.get("subtitles"))
    ctx.event(f"renderizado {out.name}")
    if payload.get("back_to_review"):  # re-render pedido desde la revisión: vuelve a la revisión
        with session_scope() as s:
            _get_clip(s, clip_id).status = "pending_approval"
        return
    if not payload.get("chain"):
        return
    settings = ctx.settings
    with session_scope() as s:
        clip = _get_clip(s, clip_id)
        video_id = clip.video_id
        platforms = (clip.video.options or {}).get("platforms")
        stopped = clip.video.status == CANCELLED
    if stopped:  # el vídeo se detuvo mientras se renderizaba: el clip queda hecho pero no se publica
        ctx.event("vídeo detenido: no se publica")
        return
    if platforms is None:
        platforms = settings.platform_list
    if settings.require_approval:
        with session_scope() as s:
            _get_clip(s, clip_id).status = "pending_approval"
        ctx.event("pendiente de aprobación humana")
    elif platforms:
        approve_clip(clip_id, platforms=platforms, settings=settings)
    _maybe_finish_video(video_id)


def handle_publish(ctx: JobContext, payload: dict[str, Any]) -> None:
    pub = run_publish(payload["clip_id"], payload["platform"], ctx.settings)
    ctx.event(f"{pub.platform}: {pub.status} {pub.url or ''}".strip())


HANDLERS = {
    "ingest": handle_ingest,
    "transcribe": handle_transcribe,
    "detect": handle_detect,
    "render": handle_render,
    "publish": handle_publish,
}


def _maybe_finish_video(video_id: str) -> None:
    with session_scope() as s:
        video = s.get(Video, video_id)
        if video and video.status != CANCELLED and all(c.status not in {"detected", "rendering"} for c in video.clips):
            video.status = "done"


def on_final_failure(job_type: str, payload: dict[str, Any], error: str) -> None:
    """Refleja en vídeo/clip el fallo definitivo de un job (para la UI y la CLI)."""
    with session_scope() as s:
        if job_type in {"ingest", "transcribe", "detect"} and payload.get("video_id"):
            video = s.get(Video, payload["video_id"])
            if video:
                video.status = "failed"
                video.error = f"{job_type}: {error}"[:4000]
        elif payload.get("clip_id"):
            clip = s.get(Clip, payload["clip_id"])
            if clip:
                clip.status = "failed"
                clip.error = f"{job_type}: {error}"[:4000]


TRANSCRIBE_MODES = ("auto", "full", "hotspots")
_BEFORE_TRANSCRIBE = {"queued", "ingesting", "ingested"}


def change_transcribe_mode(video_id: str, mode: str) -> str:
    """Cambia el modo de transcripción de un vídeo que aún no ha terminado de transcribirse.

    - Antes de transcribir (en cola / descargando): solo se guarda; la descarga sigue intacta.
    - Transcribiendo: se cancela esa transcripción y se encola otra con el modo nuevo. Los bloques ya
      transcritos están en caché y se reutilizan si caen dentro de lo que toca transcribir ahora.
    Devuelve un mensaje para mostrar al usuario.
    """
    if mode not in TRANSCRIBE_MODES:
        raise NonRetryableError(f"Modo desconocido: {mode}")
    with session_scope() as s:
        video = _get_video(s, video_id)
        status = video.status or "queued"
        if status not in _BEFORE_TRANSCRIBE | {"transcribing"}:
            raise NonRetryableError(f"El vídeo ya pasó la transcripción (estado: {status}); no se puede cambiar")
        opts = dict(video.options or {})
        if (opts.get("transcribe_mode") or "auto") == mode:
            return "Ese ya era el modo de transcripción."
        if mode == "auto":
            opts.pop("transcribe_mode", None)
        else:
            opts["transcribe_mode"] = mode
        video.options = opts
        if status != "transcribing":
            return "Modo de transcripción cambiado; la descarga sigue igual."
        running = list(s.scalars(select(Job).where(
            Job.video_id == video_id, Job.type == "transcribe", Job.status.in_(q.ACTIVE_STATUSES))))
        chain = any((j.payload or {}).get("chain") for j in running) or not running
        for job in running:
            job.status = "cancelled"
            q.add_event(s, job.id, "info", f"relanzado con modo {mode}")
        q.enqueue(s, "transcribe", {"video_id": video_id, "chain": chain}, video_id=video_id)
    log.info("pipeline.transcribe_mode_changed", video_id=video_id, mode=mode)
    return "Transcripción relanzada con el modo nuevo (arranca en cuanto se libere la actual)."


def stop_video(video_id: str) -> dict[str, int]:
    """Detiene un vídeo (y, si es un directo, todos sus tramos): cancela sus jobs pendientes, para los
    que están en curso en cuanto pueden (la grabación del directo incluida) y no publica nada más.
    Los clips ya renderizados o publicados se quedan como están."""
    with session_scope() as s:
        root = _get_video(s, video_id)
        videos = [root] + [v for v in s.scalars(select(Video)) if (v.options or {}).get("parent_id") == video_id]
        ids = [v.id for v in videos]
        active = set(s.scalars(select(Job.video_id).where(Job.video_id.in_(ids),
                                                            Job.status.in_(q.ACTIVE_STATUSES))))
        stopped = 0
        for v in videos:
            if v.status not in {"done", "failed", CANCELLED} or v.id in active:
                v.status = CANCELLED
                v.error = None
                stopped += 1
        jobs = q.cancel_jobs(s, ids)
    log.info("pipeline.stopped", video_id=video_id, videos=stopped, jobs=jobs)
    return {"videos": stopped, "jobs": jobs}


def stop_all() -> dict[str, int]:
    """Cancela todas las tareas pendientes o en curso y detiene los vídeos a medias."""
    with session_scope() as s:
        active = set(s.scalars(select(Job.video_id).where(Job.status.in_(q.ACTIVE_STATUSES))))
        stopped = 0
        for v in s.scalars(select(Video)):
            if v.status not in {"done", "failed", CANCELLED} or v.id in active:
                v.status = CANCELLED
                v.error = None
                stopped += 1
        jobs = q.cancel_jobs(s)
    log.info("pipeline.stopped_all", videos=stopped, jobs=jobs)
    return {"videos": stopped, "jobs": jobs}


def make_worker(settings: Settings | None = None, **kwargs: Any) -> Worker:
    return Worker(HANDLERS, settings=settings, on_final_failure=on_final_failure, **kwargs)


def submit_pipeline(
    source: str,
    *,
    template: str | None = None,
    target_clips: int | None = None,
    platforms: list[str] | None = None,
    live_minutes: int | None = None,
    use_llm: bool = True,
    transcribe_mode: str | None = None,
    ingest_mode: str | None = None,
    subtitles: bool | None = None,
) -> str:
    options: dict[str, Any] = {"use_llm": use_llm}
    if subtitles is not None:
        options["subtitles"] = subtitles
    if transcribe_mode and transcribe_mode != "auto":
        options["transcribe_mode"] = transcribe_mode
    if ingest_mode and ingest_mode != "auto":
        options["ingest_mode"] = ingest_mode
    if template:
        options["template"] = template
    if target_clips:
        options["target_clips"] = target_clips
    if platforms is not None:
        options["platforms"] = platforms
    if live_minutes:
        options["live_minutes"] = live_minutes
    video_id = create_video(source, options)
    _enqueue("ingest", {"video_id": video_id, "chain": True}, video_id=video_id)
    log.info("pipeline.submitted", video_id=video_id, source=source)
    return video_id
