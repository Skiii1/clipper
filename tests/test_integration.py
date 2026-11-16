"""Pruebas de integración: FFmpeg real sobre un VOD sintético.

- ``test_pipeline_end_to_end``: transcriptor falso (determinista) + todo lo demás real.
- ``test_pipeline_with_real_whisper`` (slow): voz TTS + faster-whisper ``tiny`` real.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from clipper.errors import FFmpegNotFoundError
from clipper.pipeline import approve_clip, make_worker, submit_pipeline
from clipper.samples import SCRIPT_ES, make_sample_vod
from clipper.storage.db import Clip, Job, Publication, Video, session_scope
from clipper.utils.ffmpeg import ffmpeg_bin, has_filter, probe
from tests.conftest import FakeTranscriber, make_transcript, reload_settings


def _require_ffmpeg() -> None:
    try:
        ffmpeg_bin()
    except FFmpegNotFoundError:
        pytest.skip("FFmpeg no disponible")


@pytest.fixture
def fast_settings(settings, monkeypatch):
    monkeypatch.setenv("CLIPPER_DETECT_MIN_CLIP_S", "10")
    monkeypatch.setenv("CLIPPER_DETECT_MAX_CLIP_S", "25")
    monkeypatch.setenv("CLIPPER_RENDER_PRESET", "ultrafast")
    monkeypatch.setenv("CLIPPER_RENDER_CRF", "30")
    monkeypatch.setenv("CLIPPER_RENDER_TEMPLATE", "default")
    return reload_settings()


def _assert_vertical_clip(clip: Clip, settings) -> None:
    assert clip.path and Path(clip.path).is_file()
    info = probe(Path(clip.path))
    assert (info.width, info.height) == (1080, 1920)
    assert settings.detect_min_clip_s - 1 <= info.duration <= settings.detect_max_clip_s + 2
    assert info.has_audio


@pytest.mark.integration
def test_pipeline_end_to_end(fast_settings, monkeypatch, tmp_path: Path) -> None:
    _require_ffmpeg()
    settings = fast_settings
    sample, _ = make_sample_vod(tmp_path / "vod.mp4", seconds=60, tts=False)
    transcript = make_transcript(SCRIPT_ES, start=2.0, word_s=0.45)
    monkeypatch.setattr("clipper.pipeline.get_transcriber", lambda s=None: FakeTranscriber(transcript))

    video_id = submit_pipeline(str(sample), target_clips=2, platforms=["youtube", "tiktok"], use_llm=False)
    make_worker(settings).run_until_idle(video_id, poll_s=0.1)

    with session_scope() as s:
        video = s.get(Video, video_id)
        failed = s.scalars(select(Job).where(Job.status == "failed")).all()
        assert not failed, [j.last_error for j in failed]
        assert video.status == "done", video.error
        clips = sorted(video.clips, key=lambda c: c.rank)
        assert clips, "no se generó ningún clip"
        for clip in clips:
            assert clip.status == "pending_approval"  # aprobación humana activa
            assert clip.title and clip.reason and 0 <= clip.score <= 1
            _assert_vertical_clip(clip, settings)
            assert clip.thumb_path and Path(clip.thumb_path).is_file()
        first_id = clips[0].id

    assert (settings.moments_dir / f"{video_id}.json").is_file()
    if has_filter("ass"):
        # El render usó subtítulos (libass disponible) -> el ASS se generó a partir de palabras.
        assert transcript.words_between(clips[0].start, clips[0].end)

    # Aprobación -> publicación simulada (no hay credenciales en tests)
    approve_clip(first_id, platforms=["youtube", "tiktok"])
    make_worker(settings).run_until_idle(video_id, poll_s=0.1)
    with session_scope() as s:
        pubs = s.scalars(select(Publication).where(Publication.clip_id == first_id)).all()
        assert {p.platform for p in pubs} == {"youtube", "tiktok"}
        assert all(p.status == "simulated" and p.simulated for p in pubs)
        assert s.get(Clip, first_id).status == "published"
    assert (settings.published_dir / "youtube" / f"{first_id}.json").is_file()

    # El panel web muestra el vídeo y sirve el clip
    from clipper.web.app import create_app

    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    page = client.get(f"/videos/{video_id}")
    assert page.status_code == 200 and first_id in page.text
    media = client.get(f"/media/clip/{first_id}.mp4")
    assert media.status_code == 200 and media.headers["content-type"] == "video/mp4"


@pytest.mark.integration
def test_web_rejects_cross_origin_post(fast_settings) -> None:
    from clipper.web.app import create_app

    client = TestClient(create_app())
    resp = client.post("/pipeline", data={"source": "x"}, headers={"origin": "https://evil.example"})
    assert resp.status_code == 403


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_with_real_whisper(fast_settings, monkeypatch, tmp_path: Path) -> None:
    _require_ffmpeg()
    monkeypatch.setenv("CLIPPER_WHISPER_MODEL", "tiny")
    settings = reload_settings()
    sample, has_speech = make_sample_vod(tmp_path / "vod.mp4", seconds=60)
    if not has_speech:
        pytest.skip("No hay motor TTS (espeak-ng / SAPI) para generar voz")
    video_id = submit_pipeline(str(sample), target_clips=1, use_llm=False)
    make_worker(settings).run_until_idle(video_id, poll_s=0.2)
    with session_scope() as s:
        video = s.get(Video, video_id)
        assert video.status == "done", video.error
        assert video.clips
        _assert_vertical_clip(video.clips[0], settings)
