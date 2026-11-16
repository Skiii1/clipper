from __future__ import annotations

import re
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from clipper.config import get_settings


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def safe_filename(text: str, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", text, flags=re.UNICODE).strip("_")
    return (cleaned or "file")[:max_len]


@contextmanager
def temp_dir(prefix: str = "job_") -> Iterator[Path]:
    """Directorio temporal dentro de data/tmp (mismo volumen que la salida: los move son atómicos)."""
    settings = get_settings()
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=settings.tmp_dir))
    try:
        yield path
    finally:
        if not settings.keep_temp:
            shutil.rmtree(path, ignore_errors=True)
