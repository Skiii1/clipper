"""Opción con/sin subtítulos: prioridades, render, panel y migración de la BD."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clipper.pipeline import resolve_subtitles
from clipper.render.renderer import RenderResult
from clipper.storage.db import Clip, Job, Video, init_db, reset_engines, session_scope
from tests.conftest import make_transcript, reload_settings


def test_resolve_subtitles_priority() -> None:
    assert resolve_subtitles(None, None, None, True) is True
    assert resolve_subtitles(None, None, {"subtitles": False}, True) is False
    assert resolve_subtitles(None, True, {"subtitles": False}, False) is True
    assert resolve_subtitles(False, True, {"subtitles": True}, True) is False


def _setup_clip(settings, tmp_path: Path, *, status: str = "pending_approval", options: dict | None = None) -> None:
    src = tmp_path / "src.mp4"
    src.write_bytes(b"x")
    tpath = settings.transcripts_dir / "v1.json"
    make_transcript("vamos que no puede ser. otra frase aquí.", start=1.0).save(tpath)
    with session_scope() as s:
        s.add(Video(id="v1", source_url=str(src), platform="local", status="done", path=str(src),
                    transcript_path=str(tpath), options=options or {}))
        s.add(Clip(id="c1", video_id="v1", rank=1, start=0.5, end=6.0, score=0.5, reason="r", title="t",
                   status=status, template="default", path=str(src)))


@pytest.fixture
def captured(monkeypatch, tmp_path: Path) -> list[int]:
    """Sustituye el render real: guarda cuántas palabras (subtítulos) recibe."""
    calls: list[int] = []

    def fake_render(src, out, *, start, end, words, template, settings=None):
        calls.append(len(words))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return RenderResult(path=out, thumb_path=None, duration=end - start, width=1080, height=1920,
                            subtitled=bool(words))

    monkeypatch.setattr("clipper.pipeline.render_clip", fake_render)
    return calls


def test_render_without_subtitles_is_remembered_per_clip(settings, tmp_path: Path, captured) -> None:
    from clipper.pipeline import run_render

    _setup_clip(settings, tmp_path)
    run_render("c1", settings)
    run_render("c1", settings, subtitles=False)
    run_render("c1", settings)  # sin indicar nada: recuerda la elección del clip
    assert captured[0] > 0 and captured[1:] == [0, 0]
    with session_scope() as s:
        assert s.get(Clip, "c1").subtitles is False


def test_video_option_and_global_setting(settings, tmp_path: Path, captured, monkeypatch) -> None:
    from clipper.pipeline import run_render

    _setup_clip(settings, tmp_path, options={"subtitles": False})
    run_render("c1", settings)
    assert captured == [0]

    monkeypatch.setenv("CLIPPER_SUBTITLES", "false")
    assert reload_settings().subtitles is False


def test_panel_toggle_rerenders_and_returns_to_review(settings, tmp_path: Path, captured) -> None:
    from clipper.pipeline import make_worker
    from clipper.web.app import create_app

    _setup_clip(settings, tmp_path)
    client = TestClient(create_app())
    page = client.get("/review")
    assert "Quitar subtítulos" in page.text and "con subtítulos" in page.text

    resp = client.post("/clips/c1/rerender", data={"subtitles": "off"}, follow_redirects=False)
    assert resp.status_code == 303
    with session_scope() as s:
        job = s.query(Job).filter(Job.type == "render").one()
        assert job.payload == {"clip_id": "c1", "chain": False, "subtitles": False, "back_to_review": True}
    make_worker().run_until_idle("v1")

    assert captured == [0]
    with session_scope() as s:
        assert s.get(Clip, "c1").status == "pending_approval"
        assert s.query(Job).filter(Job.type == "render").one().status == "succeeded"
    assert "Poner subtítulos" in client.get("/review").text


def test_old_database_gets_new_column(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:  # tabla clips de la versión anterior, sin la columna subtitles
        conn.execute("CREATE TABLE clips (id VARCHAR(32) PRIMARY KEY, template VARCHAR(64))")
    monkeypatch.setenv("CLIPPER_DATABASE_URL", f"sqlite:///{db.as_posix()}")
    reset_engines()
    try:
        init_db(f"sqlite:///{db.as_posix()}")
        with sqlite3.connect(db) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(clips)")}
        assert "subtitles" in cols
        init_db(f"sqlite:///{db.as_posix()}")  # idempotente
    finally:
        reset_engines()
