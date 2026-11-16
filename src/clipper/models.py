"""Modelos de dominio (Pydantic) compartidos entre etapas."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Word(BaseModel):
    start: float
    end: float
    text: str
    prob: float | None = None


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Transcript(BaseModel):
    language: str | None = None
    duration: float = 0.0
    segments: list[Segment] = Field(default_factory=list)
    # Zonas transcritas (modo hotspots). None = se transcribió todo el audio.
    regions: list[tuple[float, float]] | None = None

    def region_index(self, t: float) -> int:
        """Índice de la zona que contiene ``t`` (0 si se transcribió todo)."""
        if not self.regions:
            return 0
        for i, (a, b) in enumerate(self.regions):
            if a - 0.5 <= t <= b + 0.5:
                return i
        return -1

    def iter_words(self) -> Iterator[Word]:
        for seg in self.segments:
            yield from seg.words

    def words_between(self, start: float, end: float) -> list[Word]:
        return [w for w in self.iter_words() if w.end > start and w.start < end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.end > start and s.start < end).strip()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Transcript:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


_HASHTAG_RE = re.compile(r"[^\w]+", re.UNICODE)


def normalize_hashtag(tag: str) -> str | None:
    body = _HASHTAG_RE.sub("", tag.strip().lstrip("#"))
    return f"#{body.lower()}" if body else None


class Moment(BaseModel):
    """Momento detectado. Es el contrato JSON validado de la etapa ``detect``."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    score: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=500)
    title: str = Field(min_length=1, max_length=100)
    hashtags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("hashtags", mode="before")
    @classmethod
    def _normalize_tags(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.split()
        if isinstance(v, list):
            seen: list[str] = []
            for raw in v:
                tag = normalize_hashtag(str(raw))
                if tag and tag not in seen:
                    seen.append(tag)
            return seen[:10]
        return v

    @field_validator("title", mode="before")
    @classmethod
    def _trim_title(cls, v: object) -> object:
        if isinstance(v, str):
            v = " ".join(v.split())
            return v[:100]
        return v

    @model_validator(mode="after")
    def _check_range(self) -> Moment:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) debe ser mayor que start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class MomentList(BaseModel):
    video_id: str
    source: Literal["heuristic", "llm"]
    moments: list[Moment]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
