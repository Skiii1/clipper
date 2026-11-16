"""Optimizaciones para streams largos: zonas calientes, transcripción por zonas con reanudación,
alineación de tramos por audio y render en modo ``sections``."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipper.detect.heuristics import build_candidates
from clipper.detect.hotspots import find_hotspots, total_seconds
from clipper.ingest.sections import best_lag
from clipper.models import Segment, Transcript, Word
from clipper.transcribe.whisper import SAMPLE_RATE, FasterWhisperTranscriber, resolve_model_size

HOP = 0.5


def _energy(seconds: float, *, base: float = -40.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (base + rng.normal(0, 1.5, int(seconds / HOP))).astype(np.float32)


def _set(energy: np.ndarray, start: float, end: float, value: float) -> None:
    energy[int(start / HOP) : int(end / HOP)] = value


# --- Zonas calientes ------------------------------------------------------------------

def test_hotspots_find_loud_bursts_within_budget() -> None:
    energy = _energy(2 * 3600)
    _set(energy, 1800, 1830, -15)
    _set(energy, 5000, 5020, -12)
    regions = find_hotspots(energy, region_s=180, budget_s=360)
    assert len(regions) == 2
    assert regions == sorted(regions)
    assert all(b - a <= 180 + 7 for a, b in regions)  # tamaño de zona + ajuste a silencios
    assert total_seconds(regions) <= 360 + 14
    for burst_start, burst_end in ((1800, 1830), (5000, 5020)):
        assert any(a <= burst_start and burst_end <= b for a, b in regions), regions


def test_hotspots_use_local_baseline() -> None:
    """20 min de música alta y constante no deben ganar a un grito corto en una zona tranquila."""
    energy = _energy(3600)
    _set(energy, 600, 1800, -20)  # bloque largo y alto (música / partida)
    _set(energy, 2500, 2510, -18)  # pico corto
    (region,) = find_hotspots(energy, region_s=120, budget_s=120)
    assert region[0] <= 2500 and region[1] >= 2510


def test_hotspots_short_audio_is_transcribed_whole() -> None:
    energy = _energy(600)
    assert find_hotspots(energy, region_s=180, budget_s=1200) == [(0.0, 600.0)]
    assert find_hotspots(np.zeros(0), region_s=180, budget_s=1200) == []


# --- Transcripción por zonas ----------------------------------------------------------

def _write_wav(path: Path, seconds: float) -> None:
    rng = np.random.default_rng(1)
    samples = (rng.standard_normal(int(seconds * SAMPLE_RATE)) * 3000).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


class _FakeModel:
    """Imita ``WhisperModel.transcribe``: un segmento a 0,5 s del inicio de cada bloque."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(audio.size / SAMPLE_RATE)
        word = SimpleNamespace(start=0.5, end=0.9, word=" hola", probability=0.9)
        seg = SimpleNamespace(start=0.5, end=1.5, text=" hola mundo", words=[word])
        return iter([seg]), SimpleNamespace(language="es")


def test_transcribe_only_regions_with_absolute_times_and_resume(tmp_path: Path, monkeypatch) -> None:
    wav = tmp_path / "a.wav"
    _write_wav(wav, 60)
    model = _FakeModel()
    tr = FasterWhisperTranscriber("tiny", device="cpu", language="es", beam_size=1)
    monkeypatch.setattr(tr, "_model", lambda: model)
    progress: list[tuple[float, float]] = []
    cache = tmp_path / "parts"

    t = tr.transcribe(wav, regions=[(10, 20), (40, 50)], progress=lambda d, n: progress.append((d, n)),
                      cache_dir=cache)
    assert [s.start for s in t.segments] == [10.5, 40.5]
    assert t.segments[1].words[0].start == 40.5
    assert t.regions == [(10.0, 20.0), (40.0, 50.0)]
    assert t.duration == 60.0
    assert model.calls == [10.0, 10.0]  # solo 20 s de los 60 s
    assert progress[-1] == (20.0, 20.0)

    # Reintento: todo sale de la caché, el modelo ni se carga.
    def boom():
        raise AssertionError("no debería cargar el modelo")

    monkeypatch.setattr(tr, "_model", boom)
    again = tr.transcribe(wav, regions=[(10, 20), (40, 50)], cache_dir=cache)
    assert again.segments == t.segments


def test_auto_model_size_depends_on_hardware() -> None:
    assert resolve_model_size("auto", "cuda") == "medium"
    assert resolve_model_size("auto", "cpu", cpu_count=2) == "base"
    assert resolve_model_size("auto", "cpu", cpu_count=16) == "small"
    assert resolve_model_size("large-v3", "cpu") == "large-v3"


def test_candidates_never_cross_untranscribed_gaps() -> None:
    def seg(a: float, b: float) -> Segment:
        return Segment(start=a, end=b, text="vamos que no puede ser", words=[Word(start=a, end=b, text="x")])

    # Dos zonas separadas por 1 h sin transcribir; segmentos pegados a cada borde.
    segments = [seg(t, t + 4) for t in np.arange(100, 160, 5)] + [seg(t, t + 4) for t in np.arange(3700, 3760, 5)]
    transcript = Transcript(duration=4000, segments=segments, regions=[(95, 165), (3695, 3765)])
    cands = build_candidates(transcript, None, min_s=10, max_s=60, keywords=["vamos"])
    assert cands
    assert all(c.end <= 165 or c.start >= 3695 for c in cands)


# --- Alineación de tramos -------------------------------------------------------------

def test_best_lag_finds_exact_offset() -> None:
    rng = np.random.default_rng(3)
    ref = rng.standard_normal(30 * SAMPLE_RATE).astype(np.float32)
    true = 123_457
    probe_audio = ref[true : true + 5 * SAMPLE_RATE] * 0.5 + rng.normal(0, 0.05, 5 * SAMPLE_RATE)
    lag, confidence = best_lag(ref, probe_audio.astype(np.float32))
    assert lag == true
    assert confidence > 0.9


@pytest.mark.integration
def test_render_in_sections_mode_aligns_keyframe_cut(settings, monkeypatch, tmp_path: Path) -> None:
    """Simula yt-dlp con un corte ``-c copy`` real (cae en keyframe) y renderiza desde el tramo."""
    from clipper.errors import FFmpegNotFoundError
    from clipper.ingest import sections
    from clipper.pipeline import run_render
    from clipper.samples import SCRIPT_ES, make_sample_vod
    from clipper.storage.db import Clip, Video, session_scope
    from clipper.utils.ffmpeg import extract_audio_wav, ffmpeg_bin, probe, run_ffmpeg
    from tests.conftest import make_transcript

    try:
        ffmpeg_bin()
    except FFmpegNotFoundError:
        pytest.skip("FFmpeg no disponible")
    monkeypatch.setenv("CLIPPER_RENDER_PRESET", "ultrafast")
    monkeypatch.setenv("CLIPPER_INGEST_SECTION_PAD_S", "3")
    from tests.conftest import reload_settings

    settings = reload_settings()
    # GOP de 4 s para que el corte en copy caiga claramente antes del instante pedido.
    sample, _ = make_sample_vod(tmp_path / "vod.mp4", seconds=60, tts=False)
    gop = tmp_path / "gop.mp4"
    run_ffmpeg(["-i", str(sample), "-c:v", "libx264", "-preset", "ultrafast", "-g", "120", "-keyint_min", "120",
                "-sc_threshold", "0", "-c:a", "aac", str(gop)])
    wav = extract_audio_wav(gop, settings.audio_dir / "vsec.wav")

    requested: list[tuple[float, float]] = []

    def fake_download(url: str, start: float, end: float, dest_stem: Path) -> Path:
        requested.append((start, end))
        out = dest_stem.with_name(dest_stem.name + ".mp4")
        run_ffmpeg(["-ss", f"{start:.3f}", "-i", url, "-t", f"{end - start:.3f}", "-c", "copy", str(out)])
        return out

    monkeypatch.setattr("clipper.ingest.ytdlp_ingest.download_section", fake_download)
    transcript = make_transcript(SCRIPT_ES, start=2.0, word_s=0.45)
    tpath = settings.transcripts_dir / "vsec.json"
    transcript.save(tpath)
    with session_scope() as s:
        s.add(Video(id="vsec", source_url=str(gop), platform="other", status="detected", audio_path=str(wav),
                    transcript_path=str(tpath), options={"ingest_mode": "sections", "webpage_url": str(gop)}))
        s.add(Clip(id="csec", video_id="vsec", rank=1, start=21.3, end=33.3, score=0.5, reason="r", title="t",
                   status="detected", template="default"))

    out = run_render("csec", settings)

    assert requested == [(18.3, 36.3)]
    section = sections.load_section(settings.videos_dir / "vsec" / "sections", "csec")
    assert section is not None and section.confidence > 0.8
    assert section.covers(21.3, 33.3)
    info = probe(out)
    assert (info.width, info.height) == (1080, 1920)
    assert abs(info.duration - 12.0) < 0.3
    # Segundo render: reutiliza el tramo, no vuelve a descargar.
    run_render("csec", settings)
    assert len(requested) == 1


def test_ytdlp_sees_bundled_ffmpeg_for_partial_downloads() -> None:
    """``FFmpegFD.available()`` decide si yt-dlp puede bajar tramos; con FFmpeg fuera del PATH
    (imageio-ffmpeg) solo funciona si fijamos su ContextVar (``_ydl``)."""
    from clipper.errors import FFmpegNotFoundError
    from clipper.ingest.ytdlp_ingest import _ydl
    from clipper.utils.ffmpeg import ffmpeg_bin

    try:
        location = ffmpeg_bin()
    except FFmpegNotFoundError:
        pytest.skip("FFmpeg no disponible")
    from yt_dlp.downloader.external import FFmpegFD

    with _ydl({"ffmpeg_location": location, "quiet": True}):
        assert FFmpegFD.available()
