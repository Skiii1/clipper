"""Directos por tramos: grabación segmentada (FFmpeg real) y pipeline de tramos con publicación automática."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import pytest
from sqlalchemy import select

from clipper.errors import FFmpegNotFoundError
from clipper.ingest import live
from clipper.ingest.live import LiveChunk, SegmentedRecorder
from clipper.pipeline import make_worker, submit_pipeline
from clipper.samples import SCRIPT_ES, make_sample_vod
from clipper.storage.db import Job, Publication, Video, session_scope
from clipper.utils.ffmpeg import ffmpeg_bin, probe
from tests.conftest import FakeTranscriber, make_transcript, reload_settings


def _require_ffmpeg() -> str:
    try:
        return ffmpeg_bin()
    except FFmpegNotFoundError:
        pytest.skip("FFmpeg no disponible")


def _make_ts(path: Path, seconds: int) -> Path:
    """MPEG-TS sintético con un fotograma clave por segundo, como llega de un HLS."""
    subprocess.run(
        [_require_ffmpeg(), "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30",
         "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000",
         "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
         "-c:a", "aac", "-f", "mpegts", str(path)],
        check=True,
    )
    return path


def _to_ts(src: Path, dst: Path) -> Path:
    subprocess.run([_require_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-c", "copy",
                    "-f", "mpegts", str(dst)], check=True)
    return dst


class FakeStream:
    """Entrega un archivo TS poco a poco, como haría streamlink con un directo."""

    def __init__(self, path: Path, *, parts: int = 40, delay_s: float = 0.02) -> None:
        self.data = path.read_bytes()
        self.step = max(1, len(self.data) // parts)
        self.pos = 0
        self.delay_s = delay_s
        self.closed = False

    @property
    def exhausted(self) -> bool:
        return self.pos >= len(self.data)

    def read(self, size: int) -> bytes:
        time.sleep(self.delay_s)
        piece = self.data[self.pos:self.pos + min(size, self.step)]
        self.pos += len(piece)
        return piece

    def close(self) -> None:
        self.closed = True


@pytest.mark.integration
def test_recorder_delivers_chunks_while_still_recording(settings, monkeypatch, tmp_path: Path) -> None:
    src = _make_ts(tmp_path / "live.ts", seconds=9)
    monkeypatch.setattr(live, "LIST_POLL_S", 0.0)
    stream = FakeStream(src)
    delivered: list[tuple[LiveChunk, bool]] = []
    recorder = SegmentedRecorder(tmp_path / "out", "v1.live", segment_s=3,
                                 on_chunk=lambda c: delivered.append((c, stream.exhausted)))

    chunks = recorder.record(stream, deadline=time.monotonic() + 60)

    assert stream.closed
    assert len(chunks) >= 3
    assert [c.index for c, _ in delivered] == list(range(len(chunks)))
    assert delivered[0][1] is False, "el primer tramo debe entregarse antes de que acabe el directo"
    total = 0.0
    for chunk in chunks:
        info = probe(chunk.path)
        assert info.has_audio and info.width == 320  # copia exacta: misma resolución que el original
        total += info.duration
    assert total == pytest.approx(9, abs=0.6)


@pytest.mark.integration
def test_record_live_without_chunks_returns_single_file(settings, monkeypatch, tmp_path: Path) -> None:
    src = _make_ts(tmp_path / "live.ts", seconds=4)
    monkeypatch.setattr(live, "_open_stream", lambda url: FakeStream(src))
    result = live.record_live("https://kick.com/canal", tmp_path / "out", "v2", max_minutes=5)
    assert result.path == tmp_path / "out" / "v2.mp4" and result.path.is_file()
    assert result.is_live_recording and result.platform == "kick"
    assert probe(result.path).duration == pytest.approx(4, abs=0.5)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["v2.mp4"]


@pytest.mark.integration
def test_live_chunks_run_full_pipeline_and_publish_without_approval(settings, monkeypatch, tmp_path: Path) -> None:
    _require_ffmpeg()
    monkeypatch.setenv("CLIPPER_REQUIRE_APPROVAL", "false")
    monkeypatch.setenv("CLIPPER_PUBLISH_PLATFORMS", "youtube")
    monkeypatch.setenv("CLIPPER_INGEST_LIVE_CHUNK_MINUTES", "0.5")  # tramos de 30 s
    monkeypatch.setenv("CLIPPER_DETECT_MIN_CLIP_S", "10")
    monkeypatch.setenv("CLIPPER_DETECT_MAX_CLIP_S", "15")
    monkeypatch.setenv("CLIPPER_RENDER_PRESET", "ultrafast")
    monkeypatch.setenv("CLIPPER_RENDER_CRF", "30")
    settings = reload_settings()
    monkeypatch.setattr(live, "LIST_POLL_S", 0.0)
    monkeypatch.setattr("clipper.pipeline.MIN_LIVE_CHUNK_S", 5.0)

    sample, _ = make_sample_vod(tmp_path / "vod.mp4", seconds=60, tts=False)
    ts = _to_ts(sample, tmp_path / "vod.ts")
    monkeypatch.setattr(live, "_open_stream", lambda url: FakeStream(ts, parts=60))
    # La parte "emocionante" del guion, dentro de los primeros 30 s de cada tramo.
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", SCRIPT_ES.strip()) if x]
    transcript = make_transcript(" ".join(sentences[4:10]), start=2.0, word_s=0.45)
    monkeypatch.setattr("clipper.pipeline.get_transcriber", lambda s=None: FakeTranscriber(transcript))

    parent_id = submit_pipeline("https://kick.com/canal", live_minutes=5, target_clips=1, use_llm=False,
                                template="default")
    make_worker(settings).run_until_idle(poll_s=0.1)

    with session_scope() as s:
        failed = s.scalars(select(Job).where(Job.status == "failed")).all()
        assert not failed, [j.last_error for j in failed]
        parent = s.get(Video, parent_id)
        assert parent.status == "done" and not parent.clips
        assert parent.options["live_chunks"] == 2
        children = [v for v in s.scalars(select(Video)) if (v.options or {}).get("parent_id") == parent_id]
        assert len(children) == 2
        for child in sorted(children, key=lambda v: v.options["live_chunk"]):
            assert child.status == "done", child.error
            assert child.platform == "kick"
            assert child.title.startswith("Directo ") and f"tramo {child.options['live_chunk']}" in child.title
            assert child.options["template"] == "default" and child.options["target_clips"] == 1
            assert child.clips, "cada tramo debe dar al menos un clip"
            for clip in child.clips:
                assert clip.status == "published"  # sin pasar por pending_approval
                pubs = s.scalars(select(Publication).where(Publication.clip_id == clip.id)).all()
                assert [(p.platform, p.status, p.simulated) for p in pubs] == [("youtube", "simulated", True)]


def test_web_form_without_platforms_does_not_publish(settings, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from clipper.web.app import create_app

    monkeypatch.setenv("CLIPPER_PUBLISH_PLATFORMS", "youtube,tiktok")
    reload_settings()
    client = TestClient(create_app())
    resp = client.post("/pipeline", data={"source": "https://kick.com/canal"}, follow_redirects=False,
                       headers={"origin": "http://testserver"})
    assert resp.status_code == 303
    with session_scope() as s:
        video = s.scalars(select(Video)).one()
        assert video.options["platforms"] == []
