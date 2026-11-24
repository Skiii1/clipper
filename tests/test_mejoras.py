"""Reutilizar descargas, cambiar el modo de transcripción en curso, estimaciones, fuentes y encoder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from clipper import pipeline, stats
from clipper.errors import NonRetryableError
from clipper.ingest.base import IngestResult
from clipper.ingest.ytdlp_ingest import fmt_duration
from clipper.queue import jobs as q
from clipper.storage.db import Job, Video, session_scope

URL = "https://kick.com/alguien/videos/abc"


def _fake_download(tmp_path: Path, calls: list[str]):
    def fake_ingest(url, dest_dir, video_id, **kw):
        calls.append(video_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        audio = dest_dir / f"{video_id}.audio.mp4"
        audio.write_bytes(b"x")
        return IngestResult(path=audio, platform="kick", title="Directo largo", duration=4000.0, audio_only=True,
                            extra={"webpage_url": url})

    def fake_wav(src, dst, sample_rate=16000):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF")
        return dst

    return fake_ingest, fake_wav


def test_same_url_reuses_previous_download(settings, monkeypatch, tmp_path) -> None:
    calls: list[str] = []
    fake_ingest, fake_wav = _fake_download(tmp_path, calls)
    monkeypatch.setattr(pipeline, "ingest", fake_ingest)
    monkeypatch.setattr(pipeline, "extract_audio_wav", fake_wav)

    first = pipeline.create_video(URL, {"transcribe_mode": "full"})
    pipeline.run_ingest(first, settings)
    second = pipeline.create_video(URL, {"target_clips": 3})
    events: list[str] = []
    pipeline.run_ingest(second, settings, event=events.append)

    assert calls == [first]  # la segunda no descargó nada
    assert any("reutilizada" in e for e in events)
    with session_scope() as s:
        a, b = s.get(Video, first), s.get(Video, second)
        assert b.status == "ingested"
        assert b.audio_path == a.audio_path
        assert b.duration == 4000.0 and b.title == "Directo largo"
        assert b.options["ingest_mode"] == "sections" and b.options["webpage_url"] == URL
        assert b.options["target_clips"] == 3 and "transcribe_mode" not in b.options


def test_option_changed_during_download_survives_ingest(settings, monkeypatch, tmp_path) -> None:
    calls: list[str] = []
    fake_ingest, fake_wav = _fake_download(tmp_path, calls)
    video_id = pipeline.create_video(URL, {"transcribe_mode": "full"})

    def ingest_and_change_mode(*a, **kw):
        result = fake_ingest(*a, **kw)
        assert pipeline.change_transcribe_mode(video_id, "auto")  # el usuario lo cambia a media descarga
        return result

    monkeypatch.setattr(pipeline, "ingest", ingest_and_change_mode)
    monkeypatch.setattr(pipeline, "extract_audio_wav", fake_wav)
    pipeline.run_ingest(video_id, settings)
    with session_scope() as s:
        opts = s.get(Video, video_id).options
    assert "transcribe_mode" not in opts  # antes la ingesta lo pisaba con las opciones viejas
    assert opts["ingest_mode"] == "sections"


def test_change_mode_while_transcribing_requeues(settings) -> None:
    video_id = pipeline.create_video(URL, {"transcribe_mode": "full"})
    with session_scope() as s:
        s.get(Video, video_id).status = "transcribing"
        job = q.enqueue(s, "transcribe", {"video_id": video_id, "chain": True}, video_id=video_id)
        s.flush()
        job.status = "running"
        old_id = job.id

    msg = pipeline.change_transcribe_mode(video_id, "hotspots")
    assert "relanzada" in msg
    with session_scope() as s:
        jobs = list(s.scalars(select(Job).where(Job.video_id == video_id).order_by(Job.id)))
        assert jobs[0].id == old_id and jobs[0].status == "cancelled"
        assert jobs[1].status == "queued" and jobs[1].payload == {"video_id": video_id, "chain": True}
        assert s.get(Video, video_id).options["transcribe_mode"] == "hotspots"


def test_change_mode_refused_after_transcription(settings) -> None:
    video_id = pipeline.create_video(URL)
    with session_scope() as s:
        s.get(Video, video_id).status = "detected"
    with pytest.raises(NonRetryableError):
        pipeline.change_transcribe_mode(video_id, "full")


def test_estimate_uses_measured_speed(settings) -> None:
    nine_hours = 9.5 * 3600
    est = stats.estimate(nine_hours, settings, target_clips=8)
    assert not est["transcribe_measured"] and est["download_s"] is None
    # Zonas calientes: 40 min, o 2 zonas de 3 min por clip si piden muchos (8 clips -> 48 min)
    assert est["modes"]["auto"]["audio_s"] == max(settings.hotspot_budget_s, 2 * 8 * settings.hotspot_region_s)
    assert est["modes"]["full"]["audio_s"] == round(nine_hours)

    stats.record(f"transcribe:{stats.whisper_key(settings)}", 10.0, settings)
    stats.record("ingest:sections", 26.0, settings)
    est = stats.estimate(nine_hours, settings, target_clips=8)
    assert est["transcribe_measured"] and est["transcribe_speed_x"] == 10.0
    assert est["modes"]["full"]["seconds"] == round(nine_hours / 10 + stats.MODEL_LOAD_S)
    assert est["download_s"] == round(nine_hours / 26) and est["download_measured"]

    short = stats.estimate(20 * 60, settings)  # < 45 min: auto = completa
    assert short["modes"]["auto"] == short["modes"]["full"]


def test_stats_moving_average(settings) -> None:
    stats.record("x", 10.0, settings)
    stats.record("x", 20.0, settings)
    assert stats.load_stats(settings)["x"] == 15.0


def test_estimate_endpoint_local_file(settings) -> None:
    from clipper.samples import make_sample_vod
    from clipper.web.app import create_app

    try:
        sample, _ = make_sample_vod(settings.data_dir / "samples" / "s.mp4", seconds=20, tts=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sin FFmpeg: {exc}")
    client = TestClient(create_app())
    r = client.get("/api/estimate", params={"source": str(sample)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 19 <= body["duration"] <= 21 and body["download_s"] == 0
    assert set(body["modes"]) == {"auto", "hotspots", "full"}
    missing = client.get("/api/estimate", params={"source": "C:/no/existe.mp4"})
    assert missing.status_code == 422 and "error" in missing.json()


def test_web_change_mode_form(settings) -> None:
    from clipper.web.app import create_app

    video_id = pipeline.create_video(URL, {"transcribe_mode": "full"})
    client = TestClient(create_app())
    page = client.get(f"/videos/{video_id}")
    assert 'action="/videos/' in page.text and "transcribe-mode" in page.text
    r = client.post(f"/videos/{video_id}/transcribe-mode", data={"mode": "auto"}, follow_redirects=False)
    assert r.status_code == 303
    with session_scope() as s:
        assert "transcribe_mode" not in s.get(Video, video_id).options


def test_fmt_duration() -> None:
    assert fmt_duration(45) == "45 s"
    assert fmt_duration(12 * 60) == "12 min"
    assert fmt_duration(65 * 60) == "1 h 05 min"
    assert fmt_duration(None) == "?"


@pytest.mark.skipif(sys.platform != "win32", reason="solo Windows")
def test_font_fallback_on_windows() -> None:
    from clipper.render.fonts import font_installed, resolve_font

    assert font_installed("Arial")
    assert resolve_font("Arial") == "Arial"
    if not font_installed("DejaVu Sans"):
        assert resolve_font("DejaVu Sans") in {"Arial", "Segoe UI", "Verdana"}


def test_encoder_auto_falls_back(monkeypatch, settings) -> None:
    from clipper.render import renderer
    from clipper.utils import ffmpeg

    monkeypatch.setattr(ffmpeg, "encoder_works", lambda name: False)
    assert renderer.resolve_encoder("auto") == "libx264"
    monkeypatch.setattr(ffmpeg, "encoder_works", lambda name: name == "h264_qsv")
    assert renderer.resolve_encoder("auto") == "h264_qsv"
    assert renderer.resolve_encoder("libx264") == "libx264"
    monkeypatch.setattr(settings, "video_encoder", "h264_qsv")
    args = renderer.encoder_args(settings)
    assert "-global_quality" in args and "nv12" in args
