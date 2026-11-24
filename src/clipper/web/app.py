"""Panel web local (FastAPI + Jinja2, sin build de frontend).

Pensado para escuchar solo en 127.0.0.1. No tiene login: no lo expongas a internet.
Protección CSRF básica: los POST deben venir del mismo origen (una web externa no puede
aprobar ni publicar clips enviando formularios a tu localhost).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from starlette.middleware.base import BaseHTTPMiddleware

from clipper.config import ALL_PLATFORMS, get_settings
from clipper.queue import jobs as q
from clipper.render.templates import list_templates
from clipper.storage.db import Clip, Job, Video, init_db, session_scope

TEMPLATES_DIR = Path(__file__).parent / "templates"


class SameOriginMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Any) -> Any:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin") or request.headers.get("referer")
            if origin:
                host = urlparse(origin).netloc
                if host and host != request.headers.get("host"):
                    return JSONResponse({"detail": "Origen no permitido"}, status_code=403)
        return await call_next(request)


def _effective_subtitles(c: Clip) -> bool:
    from clipper.pipeline import resolve_subtitles

    return resolve_subtitles(None, c.subtitles, c.video.options if c.video else None, get_settings().subtitles)


def _clip_dict(c: Clip) -> dict[str, Any]:
    return {
        "id": c.id,
        "video_id": c.video_id,
        "rank": c.rank,
        "start": c.start,
        "end": c.end,
        "duration": round(c.end - c.start, 1),
        "score": c.score,
        "reason": c.reason,
        "title": c.title,
        "hashtags": c.hashtags or [],
        "status": c.status,
        "detector": c.detector,
        "template": c.template,
        "subtitles": _effective_subtitles(c),
        "has_video": bool(c.path and Path(c.path).exists()),
        "has_thumb": bool(c.thumb_path and Path(c.thumb_path).exists()),
        "error": c.error,
        "publications": [
            {"platform": p.platform, "status": p.status, "url": p.url, "simulated": p.simulated, "error": p.error}
            for p in c.publications
        ],
    }


def _video_dict(v: Video) -> dict[str, Any]:
    return {
        "id": v.id,
        "source_url": v.source_url,
        "platform": v.platform,
        "title": v.title or v.source_url,
        "status": v.status,
        "error": v.error,
        "duration": v.duration,
        "transcribe_mode": (v.options or {}).get("transcribe_mode") or "auto",
        "created_at": v.created_at,
        "clips": len(v.clips),
        "pending": sum(1 for c in v.clips if c.status == "pending_approval"),
    }


def _job_dict(j: Job) -> dict[str, Any]:
    return {
        "id": j.id,
        "type": j.type,
        "status": j.status,
        "attempts": j.attempts,
        "max_attempts": j.max_attempts,
        "video_id": j.video_id,
        "clip_id": j.clip_id,
        "last_error": j.last_error,
        "updated_at": j.updated_at,
        "run_after": j.run_after,
        "events": [{"ts": e.ts, "level": e.level, "message": e.message} for e in j.events[-5:]],
    }


def create_app() -> FastAPI:
    settings = get_settings()
    init_db()
    app = FastAPI(title="Clipper", docs_url="/api/docs", redoc_url=None)
    app.add_middleware(SameOriginMiddleware)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def render(request: Request, name: str, **ctx: Any) -> Any:
        ctx.setdefault("settings", settings)
        return templates.TemplateResponse(request, name, ctx)

    # --- Páginas ----------------------------------------------------------------------
    @app.get("/")
    def index(request: Request) -> Any:
        with session_scope() as s:
            videos = [_video_dict(v) for v in s.scalars(select(Video).order_by(Video.created_at.desc()).limit(50))]
            counts = dict(s.execute(select(Job.status, func.count()).group_by(Job.status)).all())
            pending = s.scalar(select(func.count()).select_from(Clip).where(Clip.status == "pending_approval"))
        return render(
            request, "index.html", videos=videos, counts=counts, pending=pending,
            templates_available=list_templates(settings.templates_dir), platforms=ALL_PLATFORMS,
        )

    @app.post("/pipeline")
    def submit(
        source: str = Form(...),
        template: str = Form(""),
        clips: int = Form(0),
        platforms: list[str] = Form(default_factory=list),
        use_llm: bool = Form(False),
        live_minutes: int = Form(0),
        transcribe_mode: str = Form("auto"),
        subtitles: str = Form("default"),
    ) -> Any:
        from clipper.pipeline import submit_pipeline

        if not source.strip():
            raise HTTPException(400, "Falta la URL o ruta")
        video_id = submit_pipeline(
            source.strip(),
            template=template or None,
            target_clips=clips or None,
            # Lista vacía = no publicar (antes caía a CLIPPER_PUBLISH_PLATFORMS y publicaba igual).
            platforms=[p for p in platforms if p in ALL_PLATFORMS],
            live_minutes=live_minutes or None,
            use_llm=use_llm,
            transcribe_mode=transcribe_mode if transcribe_mode in {"auto", "full", "hotspots"} else "auto",
            subtitles={"on": True, "off": False}.get(subtitles),
        )
        return RedirectResponse(f"/videos/{video_id}", status_code=303)

    @app.get("/videos/{video_id}")
    def video_page(request: Request, video_id: str) -> Any:
        with session_scope() as s:
            video = s.get(Video, video_id)
            if video is None:
                raise HTTPException(404, "Vídeo no encontrado")
            data = _video_dict(video)
            clips = [_clip_dict(c) for c in sorted(video.clips, key=lambda c: c.rank)]
            jobs = [_job_dict(j) for j in s.scalars(select(Job).where(Job.video_id == video_id).order_by(Job.id))]
        return render(request, "video.html", video=data, clips=clips, jobs=jobs, platforms=ALL_PLATFORMS,
                      templates_available=list_templates(settings.templates_dir))

    @app.get("/review")
    def review(request: Request) -> Any:
        with session_scope() as s:
            clips = [
                _clip_dict(c)
                for c in s.scalars(select(Clip).where(Clip.status == "pending_approval").order_by(Clip.created_at))
            ]
        return render(request, "review.html", clips=clips, platforms=ALL_PLATFORMS)

    @app.get("/jobs")
    def jobs_page(request: Request, status: str | None = None) -> Any:
        with session_scope() as s:
            query = select(Job).order_by(Job.id.desc()).limit(200)
            if status:
                query = query.where(Job.status == status)
            jobs = [_job_dict(j) for j in s.scalars(query)]
            active = q.pending_count(s)
        return render(request, "jobs.html", jobs=jobs, status=status, active=active)

    # --- Acciones ---------------------------------------------------------------------
    @app.post("/clips/{clip_id}/approve")
    def approve(
        request: Request,
        clip_id: str,
        title: str = Form(""),
        hashtags: str = Form(""),
        platforms: list[str] = Form(default_factory=list),
    ) -> Any:
        from clipper.pipeline import approve_clip

        approve_clip(
            clip_id,
            platforms=[p for p in platforms if p in ALL_PLATFORMS],
            title=title.strip() or None,
            hashtags=hashtags.replace(",", " ").split() if hashtags.strip() else None,
        )
        return RedirectResponse(request.headers.get("referer") or "/review", status_code=303)

    @app.post("/clips/{clip_id}/reject")
    def reject(request: Request, clip_id: str) -> Any:
        from clipper.pipeline import reject_clip

        reject_clip(clip_id)
        return RedirectResponse(request.headers.get("referer") or "/review", status_code=303)

    @app.post("/clips/{clip_id}/rerender")
    def rerender(request: Request, clip_id: str, template: str = Form(""), subtitles: str = Form("")) -> Any:
        with session_scope() as s:
            clip = s.get(Clip, clip_id)
            if clip is None:
                raise HTTPException(404)
            if template:
                clip.template = template
            payload: dict[str, Any] = {"clip_id": clip_id, "chain": True}
            if subtitles in {"on", "off"}:
                payload["subtitles"] = subtitles == "on"
            if clip.status == "pending_approval":  # desde la revisión: que vuelva a la revisión, nada más
                payload = {**payload, "chain": False, "back_to_review": True}
            clip.status = "detected"
            q.enqueue(s, "render", payload, video_id=clip.video_id, clip_id=clip_id)
        return RedirectResponse(request.headers.get("referer") or "/", status_code=303)

    @app.post("/videos/{video_id}/stop")
    def stop_video(request: Request, video_id: str) -> Any:
        from clipper.errors import NonRetryableError
        from clipper.pipeline import stop_video as _stop

        try:
            _stop(video_id)
        except NonRetryableError as exc:
            raise HTTPException(404, str(exc)) from exc
        return RedirectResponse(request.headers.get("referer") or f"/videos/{video_id}", status_code=303)

    @app.post("/videos/{video_id}/transcribe-mode")
    def change_mode(request: Request, video_id: str, mode: str = Form(...)) -> Any:
        from clipper.errors import NonRetryableError
        from clipper.pipeline import change_transcribe_mode

        try:
            change_transcribe_mode(video_id, mode)
        except NonRetryableError as exc:
            raise HTTPException(400, str(exc)) from exc
        return RedirectResponse(f"/videos/{video_id}", status_code=303)

    @app.post("/jobs/stop-all")
    def stop_all(request: Request) -> Any:
        from clipper.pipeline import stop_all as _stop_all

        _stop_all()
        return RedirectResponse(request.headers.get("referer") or "/jobs", status_code=303)

    @app.post("/jobs/{job_id}/retry")
    def retry(request: Request, job_id: int) -> Any:
        with session_scope() as s:
            q.retry_job(s, job_id)
        return RedirectResponse(request.headers.get("referer") or "/jobs", status_code=303)

    # --- Medios (solo rutas registradas en la BD, nunca rutas arbitrarias) -----------
    @app.get("/media/clip/{clip_id}.mp4")
    def clip_video(clip_id: str) -> Any:
        with session_scope() as s:
            clip = s.get(Clip, clip_id)
            path = Path(clip.path) if clip and clip.path else None
        if path is None or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/media/thumb/{clip_id}.jpg")
    def clip_thumb(clip_id: str) -> Any:
        with session_scope() as s:
            clip = s.get(Clip, clip_id)
            path = Path(clip.thumb_path) if clip and clip.thumb_path else None
        if path is None or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    # --- API JSON ---------------------------------------------------------------------
    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/videos")
    def api_videos() -> Any:
        with session_scope() as s:
            return [_video_dict(v) for v in s.scalars(select(Video).order_by(Video.created_at.desc()).limit(100))]

    @app.get("/api/videos/{video_id}")
    def api_video(video_id: str) -> Any:
        with session_scope() as s:
            video = s.get(Video, video_id)
            if video is None:
                raise HTTPException(404)
            return {**_video_dict(video), "clips_detail": [_clip_dict(c) for c in video.clips]}

    @app.get("/api/estimate")
    def api_estimate(source: str, clips: int = 0) -> Any:
        """Duración del vídeo (sin descargarlo) y tiempos estimados por modo de transcripción."""
        from clipper import stats
        from clipper.errors import ClipperError
        from clipper.ingest.base import is_local_path

        source = source.strip()
        if not source:
            raise HTTPException(400, "Falta la URL o ruta")
        title = None
        is_live = False
        if not is_local_path(source) and urlparse(source).scheme not in {"http", "https"}:
            return JSONResponse({"error": "No es una URL http(s) ni un archivo que exista"}, status_code=422)
        try:
            if is_local_path(source):
                from clipper.utils.ffmpeg import probe

                duration = probe(Path(source.removeprefix("file://"))).duration
                remote = False
            else:
                from clipper.ingest.ytdlp_ingest import probe_url

                meta = probe_url(source, settings.tmp_dir)
                duration, title, is_live = meta["duration"], meta["title"], meta["is_live"]
                remote = True
        except Exception as exc:  # noqa: BLE001 - es solo una estimación: nunca un 500
            msg = str(exc) if isinstance(exc, ClipperError | OSError | ValueError) else f"{type(exc).__name__}: {exc}"
            return JSONResponse({"error": msg[:300]}, status_code=422)
        if is_live or not duration:
            return {"title": title, "is_live": is_live, "duration": None}
        return {"title": title, "is_live": False,
                **stats.estimate(float(duration), settings, remote=remote, target_clips=clips or None)}

    @app.get("/api/jobs")
    def api_jobs(status: str | None = None) -> Any:
        with session_scope() as s:
            query = select(Job).order_by(Job.id.desc()).limit(200)
            if status:
                query = query.where(Job.status == status)
            return [_job_dict(j) for j in s.scalars(query)]

    return app
