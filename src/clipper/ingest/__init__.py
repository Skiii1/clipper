"""Ingesta: VOD (yt-dlp), directo (streamlink) o archivo local."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from clipper.ingest.base import IngestResult, detect_platform, is_local_path
from clipper.logs import get_logger

if TYPE_CHECKING:
    from clipper.ingest.live import ChunkFn

log = get_logger(__name__)


def ingest(
    url: str,
    dest_dir: Path,
    video_id: str,
    *,
    live_minutes: int | None = None,
    mode: str = "auto",
    live_chunk_minutes: float = 0,
    on_live_chunk: ChunkFn | None = None,
    heartbeat: Callable[[], None] | None = None,
    event: Callable[[str], None] | None = None,
) -> IngestResult:
    """Descarga (o referencia) el medio y devuelve su ruta local.

    - Ruta local existente -> se referencia sin copiar.
    - ``live_minutes`` o directo detectado por yt-dlp -> grabación con streamlink.
    - Resto -> yt-dlp (VODs de YouTube, Twitch, Kick*...). ``mode``: auto | full | sections
      (sections = solo audio ahora; el vídeo de cada clip se baja por tramos al renderizar).
    - Directos con ``live_chunk_minutes`` y ``on_live_chunk``: cada tramo cerrado se entrega mientras graba.
    """
    live_kw = {"chunk_minutes": live_chunk_minutes, "on_chunk": on_live_chunk, "heartbeat": heartbeat}
    if is_local_path(url):
        from clipper.ingest.local import ingest_local

        return ingest_local(Path(url))

    if live_minutes:
        from clipper.ingest.live import record_live

        return record_live(url, dest_dir, video_id, max_minutes=live_minutes, **live_kw)

    from clipper.ingest.ytdlp_ingest import LiveStreamDetected, download_vod

    try:
        return download_vod(  # type: ignore[arg-type]
            url, dest_dir, video_id, mode=mode, heartbeat=heartbeat, event=event
        )
    except LiveStreamDetected:
        from clipper.config import get_settings
        from clipper.ingest.live import record_live

        minutes = get_settings().ingest_live_max_minutes
        log.info("ingest.live_detected", url=url, platform=detect_platform(url), max_minutes=minutes)
        return record_live(url, dest_dir, video_id, max_minutes=minutes, **live_kw)


__all__ = ["IngestResult", "detect_platform", "ingest"]
