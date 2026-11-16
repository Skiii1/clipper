"""Plantillas de render configurables (YAML en ``templates/``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from clipper.errors import ConfigError

_HEX = re.compile(r"^#?[0-9a-fA-F]{6}$")


class Rect(BaseModel):
    """Rectángulo en coordenadas relativas (0..1) del vídeo de origen."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _inside(self) -> Rect:
        if self.x + self.w > 1.0001 or self.y + self.h > 1.0001:
            raise ValueError("El rectángulo se sale del fotograma (x+w y y+h deben ser <= 1)")
        return self


class SplitLayout(BaseModel):
    facecam: Rect
    content: Rect
    facecam_height: int = Field(default=640, ge=200, le=1400)
    facecam_on_top: bool = True


class Layout(BaseModel):
    kind: Literal["center_crop", "blur_background", "split"] = "blur_background"
    crop_x: float = Field(default=0.5, ge=0, le=1)  # 0 = izquierda, 0.5 = centro, 1 = derecha
    blur_strength: int = Field(default=20, ge=1, le=60)
    split: SplitLayout | None = None

    @model_validator(mode="after")
    def _split_needs_config(self) -> Layout:
        if self.kind == "split" and self.split is None:
            raise ValueError("layout.kind=split requiere la sección layout.split")
        return self


class SubtitleStyle(BaseModel):
    enabled: bool = True
    mode: Literal["karaoke", "word", "line"] = "karaoke"
    font: str = "DejaVu Sans"
    font_size: int = Field(default=80, ge=20, le=200)
    bold: bool = True
    uppercase: bool = True
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFD400"
    outline_color: str = "#000000"
    outline: float = Field(default=5, ge=0, le=20)
    shadow: float = Field(default=2, ge=0, le=20)
    margin_v: int = Field(default=420, ge=0, le=1800)
    margin_h: int = Field(default=70, ge=0, le=500)
    max_words_per_line: int = Field(default=4, ge=1, le=12)
    max_chars_per_line: int = Field(default=22, ge=5, le=80)
    pop: bool = True

    @field_validator("primary_color", "highlight_color", "outline_color")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not _HEX.match(v):
            raise ValueError(f"Color inválido {v!r}; usa #RRGGBB")
        return v if v.startswith("#") else f"#{v}"


class RenderTemplate(BaseModel):
    name: str = "default"
    width: int = 1080
    height: int = 1920
    fps: int = Field(default=30, ge=15, le=60)
    layout: Layout = Field(default_factory=Layout)
    subtitles: SubtitleStyle = Field(default_factory=SubtitleStyle)
    audio_bitrate: str = "192k"
    # False = audio original (solo se recodifica a AAC). True = normaliza a -14 LUFS (cambia el volumen
    # y, en modo dinámico, puede comprimir: subir el ambiente o la reverberación de la sala).
    loudnorm: bool = False


def load_template(name_or_path: str, templates_dir: Path) -> RenderTemplate:
    path = Path(name_or_path)
    if not path.suffix:
        path = templates_dir / f"{name_or_path}.yaml"
    if not path.is_file():
        if name_or_path == "default":
            return RenderTemplate()
        raise ConfigError(f"Plantilla no encontrada: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.setdefault("name", path.stem)
        return RenderTemplate.model_validate(data)
    except (yaml.YAMLError, ValueError) as exc:
        raise ConfigError(f"Plantilla {path} inválida: {exc}") from exc


def list_templates(templates_dir: Path) -> list[str]:
    names = sorted(p.stem for p in templates_dir.glob("*.yaml")) if templates_dir.is_dir() else []
    return names or ["default"]
