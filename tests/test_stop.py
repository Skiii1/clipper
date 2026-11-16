"""Detener vídeos / cancelar tareas: cola, worker, directo a mitad de grabación y panel."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from clipper.errors import JobCancelled
from clipper.ingest import live
from clipper.pipeline import create_video, make_worker, stop_all, stop_video, submit_pipeline
from clipper.queue import jobs as q
from clipper.queue import worker as worker_mod
from clipper.queue.worker import Worker
from clipper.samples import make_sample_vod
from clipper.storage.db import Job, Publication, Video, session_scope
from tests.conftest import FakeTranscriber, make_transcript, reload_settings
from tests.test_live import FakeStream, _require_ffmpeg, _to_ts


def _wait(cond, timeout: float = 60.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.1)
    raise AssertionError("timeout esperando la condición")


def _job_status(job_id: int) -> str:
    with session_scope() as s:
        return s.get(Job, job_id).status


def test_cancelled_jobs_are_not_claimed_nor_revived(settings) -> None:
    with session_scope() as s:
        a = q.enqueue(s, "ingest", {}, video_id="v1").id
        b = q.enqueue(s, "ingest", {}, video_id="v2").id
    with session_scope() as s:
        assert q.cancel_jobs(s, ["v1"]) == 1
    with session_scope() as s:
        job = q.claim_next(s, "w", ["ingest"])
        assert job is not None and job.id == b
    with session_scope() as s:
        assert q.cancel_jobs(s) == 1  # el que estaba corriendo
    with session_scope() as s:
        q.mark_succeeded(s, b)
        q.mark_failed(s, a, "boom", retryable=True)
    assert _job_status(a) == _job_status(b) == "cancelled"
    with session_scope() as s:
        assert q.pending_count(s) == 0
        assert q.retry_job(s, a).status == "queued"


def test_running_job_stops_on_next_heartbeat(settings, monkeypatch) -> None:
    monkeypatch.setattr(worker_mod, "CANCEL_CHECK_S", 0.0)
    started = threading.Event()
    failures: list[str] = []

    def endless(ctx, payload) -> None:
        started.set()
        while True:
            ctx.heartbeat()
            time.sleep(0.01)

    with session_scope() as s:
        job_id = q.enqueue(s, "ingest", {}, video_id="v1").id
    w = Worker({"ingest": endless}, settings=settings, on_final_failure=lambda *a: failures.append(a[2]))
    stop = threading.Event()
    t = threading.Thread(target=w.run_forever, args=(stop,), daemon=True)
    t.start()
    assert started.wait(10)
    with session_scope() as s:
        q.cancel_jobs(s)
    _wait(lambda: not w._futures, 10)
    stop.set()
    t.join(10)
    assert _job_status(job_id) == "cancelled"
    assert failures == []  # no cuenta como fallo


def test_heartbeat_raises_when_cancelled(settings, monkeypatch) -> None:
    monkeypatch.setattr(worker_mod, "CANCEL_CHECK_S", 0.0)
    with session_scope() as s:
        job_id = q.enqueue(s, "ingest", {}).id
        q.cancel_jobs(s)
    ctx = worker_mod.JobContext(job_id=job_id, job_type="ingest", attempt=1, settings=settings)
    with pytest.raises(JobCancelled):
        ctx.heartbeat()


@pytest.mark.integration
def test_stop_live_mid_recording(settings, monkeypatch, tmp_path: Path) -> None:
    """Detener un directo: para la grabación, cancela sus tramos y no publica nada más."""
    _require_ffmpeg()
    monkeypatch.setenv("CLIPPER_REQUIRE_APPROVAL", "false")
    monkeypatch.setenv("CLIPPER_PUBLISH_PLATFORMS", "youtube")
    monkeypatch.setenv("CLIPPER_INGEST_LIVE_CHUNK_MINUTES", "0.25")  # tramos de 15 s
    monkeypatch.setenv("CLIPPER_WORKER_POLL_INTERVAL_S", "0.1")
    settings = reload_settings()
    monkeypatch.setattr(live, "LIST_POLL_S", 0.0)
    monkeypatch.setattr(worker_mod, "CANCEL_CHECK_S", 0.0)
    monkeypatch.setattr("clipper.pipeline.MIN_LIVE_CHUNK_S", 5.0)

    sample, _ = make_sample_vod(tmp_path / "vod.mp4", seconds=60, tts=False)
    stream = FakeStream(_to_ts(sample, tmp_path / "vod.ts"), parts=400, delay_s=0.05)  # ~20 s de "directo"
    monkeypatch.setattr(live, "_open_stream", lambda url: stream)
    # El transcriptor se queda "pensando": así el tramo sigue a medias cuando se pulsa Detener.
    slow = FakeTranscriber(make_transcript("hola qué tal. no puede ser. qué locura."))
    orig = slow.transcribe

    def transcribe(audio_path, *, regions=None, progress=None, cache_dir=None):
        for _ in range(200):
            if progress is not None:
                progress(0.5, 1.0)
            time.sleep(0.05)
        return orig(audio_path, regions=regions, progress=progress, cache_dir=cache_dir)

    slow.transcribe = transcribe
    monkeypatch.setattr("clipper.pipeline.get_transcriber", lambda s=None: slow)

    parent_id = submit_pipeline("https://kick.com/canal", live_minutes=5, target_clips=1, use_llm=False)
    w = make_worker(settings)
    stop = threading.Event()
    t = threading.Thread(target=w.run_forever, args=(stop,), daemon=True)
    t.start()
    try:
        def first_chunk_transcribing() -> bool:
            with session_scope() as s:
                return s.scalar(select(Job.id).where(Job.type == "transcribe", Job.status == "running")) is not None

        _wait(first_chunk_transcribing)
        result = stop_video(parent_id)
        assert result["jobs"] >= 2  # la grabación + la transcripción del tramo 1

        def idle() -> bool:
            with session_scope() as s:
                return q.pending_count(s) == 0 and not w._futures

        _wait(idle, 30)
    finally:
        stop.set()
        t.join(30)

    assert not stream.exhausted, "la grabación tenía que pararse antes de acabar el directo"
    with session_scope() as s:
        jobs = s.scalars(select(Job)).all()
        assert not [j for j in jobs if j.status == "failed"], [j.last_error for j in jobs if j.status == "failed"]
        rec = next(j for j in jobs if j.video_id == parent_id)
        assert rec.status == "cancelled"
        videos = s.scalars(select(Video)).all()
        assert all(v.status == "cancelled" for v in videos), [(v.id, v.status) for v in videos]
        assert not any(j.type in {"detect", "render", "publish"} for j in jobs)
        assert s.scalars(select(Publication)).all() == []


def test_web_stop_buttons(settings) -> None:
    from clipper.web.app import create_app

    a = create_video("https://kick.com/a")
    b = create_video("https://kick.com/b")
    with session_scope() as s:
        q.enqueue(s, "ingest", {"video_id": a}, video_id=a)
        q.enqueue(s, "ingest", {"video_id": b}, video_id=b)
    client = TestClient(create_app())
    headers = {"origin": "http://testserver"}
    assert "Detener" in client.get(f"/videos/{a}").text
    assert "Cancelar todas las pendientes (2)" in client.get("/jobs").text

    assert client.post(f"/videos/{a}/stop", headers=headers, follow_redirects=False).status_code == 303
    with session_scope() as s:
        assert s.get(Video, a).status == "cancelled" and s.get(Video, b).status == "queued"
        assert q.pending_count(s) == 1
    assert client.post("/videos/nope/stop", headers=headers, follow_redirects=False).status_code == 404

    assert client.post("/jobs/stop-all", headers=headers, follow_redirects=False).status_code == 303
    with session_scope() as s:
        assert q.pending_count(s) == 0 and s.get(Video, b).status == "cancelled"
    assert stop_all() == {"videos": 0, "jobs": 0}
    assert "Cancelar todas las pendientes" not in client.get("/jobs").text
