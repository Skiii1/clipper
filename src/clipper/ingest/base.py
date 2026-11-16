from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_PLATFORM_HOSTS = {
    "twitch": ("twitch.tv",),
    "youtube": ("youtube.com", "youtu.be"),
    "kick": ("kick.com",),
}


@dataclass
class IngestResult:
    path: Path
    platform: str
    title: str | None = None
    uploader: str | None = None
    duration: float | None = None
    is_live_recording: bool = False
    audio_only: bool = False  # modo sections: el vídeo se baja por tramos al renderizar
    extra: dict[str, Any] = field(default_factory=dict)


def is_local_path(url: str) -> bool:
    if url.startswith("file://"):
        return True
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"}:
        return False
    return Path(url).exists()


def detect_platform(url: str) -> str:
    if is_local_path(url):
        return "local"
    host = (urlparse(url).hostname or "").lower()
    for platform, hosts in _PLATFORM_HOSTS.items():
        if any(host == h or host.endswith("." + h) for h in hosts):
            return platform
    return "other"
