"""Descarga de VODs con la API Python de yt-dlp.

Dos modos:
- ``full``: vídeo + audio completos (VODs cortos).
- ``sections``: primero SOLO el audio (≈5 % del tamaño de un 1080p); después, al renderizar, solo
  el tramo de vídeo de cada clip con ``download_ranges`` (yt-dlp corta con FFmpeg en ``-c copy``,
  así que el inicio real cae en un keyframe: ``ingest.sections`` lo corrige alineando el audio).

Política (ToS / legal):
- Nunca se activa ``allow_unplayable_formats``: el contenido con DRM no se descarga.
- No se pasan cookies ni credenciales: solo contenido públicamente accesible.
- Reintentos moderados y ``ratelimit`` opcional para no hacer descargas agresivas.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from clipper.config import get_settings
from clipper.errors import IngestError
from clipper.ingest.base import IngestResult, detect_platform
from clipper.logs import get_logger
from clipper.utils.ffmpeg import ffmpeg_bin

log = get_logger(__name__)

_NON_RETRYABLE_MARKERS = (
    "drm",
    "unsupported url",
    "private video",
    "video unavailable",
    "members-only",
    "subscriber-only",
    "requires authentication",
    "sign in to confirm your age",
    "this video is not available",
)

IngestMode = Literal["auto", "full", "sections"]


class LiveStreamDetected(Exception):
    pass


class _YtdlpLogger:
    def debug(self, msg: str) -> None:
        if not msg.startswith("[download]"):
            log.debug("ytdlp", msg=msg)

    def info(self, msg: str) -> None:
        log.debug("ytdlp", msg=msg)

    def warning(self, msg: str) -> None:
        log.warning("ytdlp.warning", msg=msg)

    def error(self, msg: str) -> None:
        log.error("ytdlp.error", msg=msg)


def fmt_duration(seconds: float | None) -> str:
    """'45 s', '12 min', '1 h 05 min'."""
    if seconds is None or seconds < 0:
        return "?"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _progress_hook_factory(heartbeat: Any = None, event: Callable[[str], None] | None = None) -> Any:
    last = {"pct": -10.0}

    def hook(d: dict[str, Any]) -> None:
        if heartbeat is not None:
            heartbeat()  # permite detener una descarga larga desde el panel
        if d.get("status") != "downloading":
            return
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if not total:
            return
        done = d.get("downloaded_bytes", 0)
        pct = 100.0 * done / total
        if pct - last["pct"] >= 10:
            last["pct"] = pct
            eta = d.get("eta")
            log.info("ingest.progress", percent=round(pct, 1), eta_s=eta, file=Path(d.get("filename", "")).name)
            if event is not None:
                event(
                    f"descargando: {pct:.0f}% ({done / 1e6:.0f}/{total / 1e6:.0f} MB)"
                    + (f" · quedan ~{fmt_duration(eta)}" if eta else "")
                )

    return hook


def _final_path(info: dict[str, Any], dest_dir: Path, stem: str) -> Path:
    for item in info.get("requested_downloads") or []:
        fp = item.get("filepath")
        if fp and Path(fp).exists():
            return Path(fp)
    candidates = sorted(dest_dir.glob(f"{stem}.*"))
    candidates = [c for c in candidates if c.suffix not in {".part", ".ytdl", ".json"}]
    if not candidates:
        raise IngestError("yt-dlp terminó pero no se encontró el archivo descargado")
    return candidates[0]


def video_format() -> str:
    h = get_settings().ingest_max_height
    return f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b"


# Audio solo; si la plataforma no lo ofrece, el formato combinado más ligero.
AUDIO_FORMAT = "ba/wa*/w"


def _base_opts(
    outtmpl: Path, fmt: str, heartbeat: Any = None, event: Callable[[str], None] | None = None
) -> dict[str, Any]:
    settings = get_settings()
    opts: dict[str, Any] = {
        "format": fmt,
        "outtmpl": str(outtmpl),
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 4,
        "ffmpeg_location": ffmpeg_bin(),
        "logger": _YtdlpLogger(),
        "progress_hooks": [_progress_hook_factory(heartbeat, event)],
    }
    if settings.ingest_rate_limit:
        opts["ratelimit"] = settings.ingest_rate_limit
    return opts


def _ydl(opts: dict[str, Any]) -> Any:
    """``YoutubeDL`` con FFmpeg visible también para las comprobaciones a nivel de clase.

    yt-dlp lee ``ffmpeg_location`` de los params en los postprocesadores, pero ``FFmpegFD.available()``
    (la que decide si se puede bajar un tramo con ``download_ranges``) solo mira esta ContextVar, que
    únicamente fija su CLI. Sin esto, con el FFmpeg de imageio-ffmpeg (fuera del PATH) falla con
    "requested downloading the video partially, but ffmpeg is not installed". La ContextVar es por
    hilo, así que se fija en cada llamada (los jobs corren en un pool de hilos).
    """
    from yt_dlp import YoutubeDL
    from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor

    FFmpegPostProcessor._ffmpeg_location.set(opts.get("ffmpeg_location"))
    return YoutubeDL(opts)


def _wrap_download_error(exc: Exception) -> IngestError:
    msg = str(exc)
    retryable = not any(m in msg.lower() for m in _NON_RETRYABLE_MARKERS)
    return IngestError(f"yt-dlp: {msg}", retryable=retryable)


def resolve_mode(mode: IngestMode, duration: float | None) -> Literal["full", "sections"]:
    if mode != "auto":
        return mode
    min_s = get_settings().ingest_sections_min_s
    return "sections" if duration and duration >= min_s else "full"


def probe_url(url: str, tmp_dir: Path) -> dict[str, Any]:
    """Solo metadatos (título, duración, si es directo), sin descargar nada."""
    from yt_dlp.utils import DownloadError

    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        with _ydl(_base_opts(tmp_dir / "probe.%(ext)s", "bv*+ba/b")) as ydl:
            info = ydl.extract_info(url, download=False)
    except DownloadError as exc:
        raise _wrap_download_error(exc) from exc
    if info is None:
        raise IngestError("yt-dlp no devolvió metadatos", retryable=False)
    if info.get("_type") in {"playlist", "multi_video"}:
        raise IngestError("La URL es una playlist; pasa la URL de un único VOD.", retryable=False)
    return {"title": info.get("title"), "duration": info.get("duration"), "is_live": bool(info.get("is_live"))}


def download_vod(
    url: str,
    dest_dir: Path,
    video_id: str,
    mode: IngestMode = "auto",
    heartbeat: Any = None,
    event: Callable[[str], None] | None = None,
) -> IngestResult:
    from yt_dlp.utils import DownloadError

    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 1) Metadatos (sin descargar) para decidir el modo según la duración.
        with _ydl(_base_opts(dest_dir / f"{video_id}.%(ext)s", "bv*+ba/b")) as ydl:
            info = ydl.extract_info(url, download=False)
        if info is None:
            raise IngestError("yt-dlp no devolvió metadatos", retryable=False)
        if info.get("_type") in {"playlist", "multi_video"}:
            raise IngestError("La URL es una playlist; pasa la URL de un único VOD.", retryable=False)
        if info.get("is_live"):
            raise LiveStreamDetected()

        chosen = resolve_mode(mode, info.get("duration"))
        audio_only = chosen == "sections"
        stem = f"{video_id}.audio" if audio_only else video_id
        opts = _base_opts(
            dest_dir / f"{stem}.%(ext)s", AUDIO_FORMAT if audio_only else video_format(), heartbeat, event
        )
        if not audio_only:
            opts["merge_output_format"] = "mp4"
        log.info(
            "ingest.start",
            url=url,
            mode=chosen,
            title=info.get("title"),
            duration=info.get("duration"),
            extractor=info.get("extractor_key"),
        )
        # 2) Descarga con las opciones del modo elegido. Se extrae de nuevo (una petición más) en vez de
        #    reprocesar ``info``: el dict ya procesado arrastra el formato elegido en el paso 1.
        with _ydl(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        if info is None:
            raise IngestError("yt-dlp no devolvió metadatos al descargar")
    except DownloadError as exc:
        raise _wrap_download_error(exc) from exc

    path = _final_path(info, dest_dir, stem)
    return IngestResult(
        path=path,
        platform=detect_platform(url),
        title=info.get("title"),
        uploader=info.get("uploader") or info.get("channel"),
        duration=info.get("duration"),
        audio_only=audio_only,
        extra={"webpage_url": info.get("webpage_url"), "extractor": info.get("extractor_key")},
    )


def download_section(url: str, start: float, end: float, dest_stem: Path) -> Path:
    """Descarga solo ``[start, end]`` (segundos) del VOD como MP4 en ``dest_stem.mp4``.

    Se vuelven a extraer los metadatos cada vez: las URLs firmadas de YouTube caducan en unas horas
    y la transcripción de un stream largo puede tardar más que eso.
    """
    from yt_dlp.utils import DownloadError, download_range_func

    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    opts = _base_opts(dest_stem.with_name(dest_stem.name + ".%(ext)s"), video_format())
    opts["merge_output_format"] = "mp4"
    opts["download_ranges"] = download_range_func(None, [(max(0.0, start), end)])
    try:
        with _ydl(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except DownloadError as exc:
        raise _wrap_download_error(exc) from exc
    if info is None:
        raise IngestError("yt-dlp no devolvió metadatos al bajar el tramo")
    return _final_path(info, dest_stem.parent, dest_stem.name)
