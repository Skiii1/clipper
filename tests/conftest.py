from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from clipper.config import Settings, get_settings
from clipper.models import Segment, Transcript, Word
from clipper.storage.db import init_db, reset_engines

REPO = Path(__file__).resolve().parents[1]


def reload_settings() -> Settings:
    get_settings.cache_clear()
    reset_engines()
    settings = get_settings()
    init_db()
    return settings


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    monkeypatch.setenv("CLIPPER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPPER_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("CLIPPER_TEMPLATES_DIR", str(REPO / "templates"))
    monkeypatch.setenv("CLIPPER_LLM_PROVIDER", "none")
    monkeypatch.setenv("CLIPPER_PUBLISH_DRY_RUN", "true")
    monkeypatch.setenv("CLIPPER_REQUIRE_APPROVAL", "true")
    monkeypatch.setenv("CLIPPER_PUBLISH_PLATFORMS", "")
    monkeypatch.setenv("CLIPPER_LOG_JSON", "false")
    monkeypatch.setenv("CLIPPER_JOB_MAX_ATTEMPTS", "2")
    yield reload_settings()
    get_settings.cache_clear()
    reset_engines()


def make_transcript(text: str, *, start: float = 1.0, word_s: float = 0.4, gap_s: float = 0.6) -> Transcript:
    """Transcripción sintética: una palabra cada ``word_s`` y un segmento por frase."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    t = start
    segments: list[Segment] = []
    for sentence in sentences:
        words = []
        for token in sentence.split():
            words.append(Word(start=round(t, 2), end=round(t + word_s * 0.85, 2), text=token, prob=0.9))
            t += word_s
        segments.append(Segment(start=words[0].start, end=words[-1].end, text=sentence, words=words))
        t += gap_s
    return Transcript(language="es", duration=round(t + 1.0, 2), segments=segments)


class FakeTranscriber:
    def __init__(self, transcript: Transcript) -> None:
        self.transcript = transcript

    def transcribe(self, audio_path: Path, *, regions=None, progress=None, cache_dir=None) -> Transcript:
        assert audio_path.exists()
        self.regions = regions
        if progress is not None:
            progress(1.0, 1.0)
        return self.transcript
