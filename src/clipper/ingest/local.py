from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from clipper.errors import IngestError
from clipper.ingest.base import IngestResult
from clipper.utils.ffmpeg import probe


def ingest_local(path: Path | str) -> IngestResult:
    """Referencia un archivo local sin copiarlo (evita duplicar GB en disco)."""
    raw = str(path)
    if raw.startswith("file://"):
        path = Path(url2pathname(urlparse(raw).path))
    path = Path(path).resolve()
    if not path.is_file():
        raise IngestError(f"El archivo no existe: {path}", retryable=False)
    info = probe(path)
    if not info.has_audio:
        raise IngestError("El archivo no tiene pista de audio; no se puede transcribir.", retryable=False)
    return IngestResult(path=path, platform="local", title=path.stem, duration=info.duration)
