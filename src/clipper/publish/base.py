"""Interfaz común de publicación."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class PublishRequest:
    clip_id: str
    video_path: Path
    title: str
    hashtags: list[str]
    description: str = ""
    privacy: str | None = None  # si None, se usa el valor por defecto de la plataforma

    @property
    def caption(self) -> str:
        tags = " ".join(self.hashtags)
        return f"{self.title}\n\n{self.description}\n\n{tags}".replace("\n\n\n\n", "\n\n").strip()


@dataclass
class PublishResult:
    platform: str
    status: Literal["published", "processing", "simulated"]
    remote_id: str | None = None
    url: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def simulated(self) -> bool:
        return self.status == "simulated"


class Publisher(ABC):
    name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """True si hay credenciales/tokens suficientes para publicar de verdad."""

    @abstractmethod
    def publish(self, request: PublishRequest) -> PublishResult: ...

    def missing_config_hint(self) -> str:
        return ""
