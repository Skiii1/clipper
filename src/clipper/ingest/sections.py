"""Tramos de vídeo para el modo ``sections`` (streams largos).

yt-dlp baja cada tramo con FFmpeg en ``-c copy``: el corte cae en el keyframe anterior y el
desfase real puede ser de varios segundos. En vez de recodificar (lento en CPU), medimos el
desfase exacto correlando el audio del tramo con el WAV completo que ya tenemos de la ingesta.
Precisión típica: < 10 ms, suficiente para que los subtítulos karaoke vayan sincronizados.
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipper.config import Settings, get_settings
from clipper.logs import get_logger
from clipper.utils.ffmpeg import decode_pcm, probe

log = get_logger(__name__)

SAMPLE_RATE = 16000
PROBE_SKIP_S = 1.0  # se ignora el primer segundo del tramo (posibles artefactos del corte)
PROBE_LEN_S = 20.0
MIN_CONFIDENCE = 0.3


@dataclass(frozen=True)
class Section:
    path: Path
    offset: float  # instante del VOD original que corresponde al t=0 del archivo del tramo
    duration: float
    confidence: float

    def covers(self, start: float, end: float, tol: float = 0.05) -> bool:
        return self.offset <= start + tol and self.offset + self.duration >= end - tol


def read_wav_span(path: Path, start_s: float, end_s: float) -> tuple[float, np.ndarray]:
    """Lee ``[start_s, end_s]`` de un WAV PCM16 mono. Devuelve (inicio real, audio float32)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        a = max(0, int(start_s * sr))
        b = min(wf.getnframes(), int(end_s * sr))
        wf.setpos(a)
        data = np.frombuffer(wf.readframes(max(0, b - a)), dtype="<i2").astype(np.float32) / 32768.0
    return a / sr, data


def best_lag(ref: np.ndarray, probe_audio: np.ndarray) -> tuple[int, float]:
    """Posición de ``probe_audio`` dentro de ``ref`` por correlación cruzada normalizada (FFT)."""
    if probe_audio.size == 0 or ref.size < probe_audio.size:
        return 0, 0.0
    ref64, probe64 = ref.astype(np.float64), probe_audio.astype(np.float64)
    nfft = 1 << (ref64.size + probe64.size - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(ref64, nfft) * np.conj(np.fft.rfft(probe64, nfft)), nfft)
    corr = corr[: ref64.size - probe64.size + 1]
    energy = np.concatenate([[0.0], np.cumsum(ref64**2)])
    window_energy = energy[probe64.size :] - energy[: -probe64.size]
    ncc = corr / (np.sqrt(np.maximum(window_energy, 0.0) * float(np.sum(probe64**2))) + 1e-9)
    i = int(np.argmax(ncc))
    return i, float(ncc[i])


def align_offset(section_audio: np.ndarray, wav_path: Path, nominal_start: float, search_s: float
                 ) -> tuple[float, float]:
    """Devuelve (offset real del tramo en el VOD, confianza 0..1)."""
    skip = int(PROBE_SKIP_S * SAMPLE_RATE)
    probe_audio = section_audio[skip : skip + int(PROBE_LEN_S * SAMPLE_RATE)]
    if probe_audio.size < SAMPLE_RATE:  # menos de 1 s útil
        return nominal_start, 0.0
    ref_start, ref = read_wav_span(
        wav_path,
        nominal_start + PROBE_SKIP_S - search_s,
        nominal_start + PROBE_SKIP_S + search_s + probe_audio.size / SAMPLE_RATE,
    )
    lag, confidence = best_lag(ref, probe_audio)
    return ref_start + lag / SAMPLE_RATE - PROBE_SKIP_S, confidence


def _meta_path(sections_dir: Path, clip_id: str) -> Path:
    return sections_dir / f"{clip_id}.json"


def load_section(sections_dir: Path, clip_id: str) -> Section | None:
    meta = _meta_path(sections_dir, clip_id)
    if not meta.exists():
        return None
    data = json.loads(meta.read_text(encoding="utf-8"))
    path = Path(data["path"])
    if not path.exists():
        return None
    return Section(path=path, offset=data["offset"], duration=data["duration"], confidence=data["confidence"])


def ensure_section(
    *,
    video_id: str,
    clip_id: str,
    url: str,
    start: float,
    end: float,
    wav_path: Path | None,
    settings: Settings | None = None,
) -> Section:
    """Garantiza un archivo local que cubre ``[start, end]`` del VOD y devuelve su desfase."""
    from clipper.ingest.ytdlp_ingest import download_section

    settings = settings or get_settings()
    sections_dir = settings.videos_dir / video_id / "sections"
    cached = load_section(sections_dir, clip_id)
    if cached is not None and cached.covers(start, end):
        return cached

    sections_dir.mkdir(parents=True, exist_ok=True)
    for old in sections_dir.glob(f"{clip_id}.*"):  # yt-dlp no re-descarga si el archivo ya existe
        old.unlink(missing_ok=True)

    pad = settings.ingest_section_pad_s
    req_start, req_end = max(0.0, start - pad), end + pad
    log.info("section.download", clip_id=clip_id, start=round(req_start, 2), end=round(req_end, 2))
    path = download_section(url, req_start, req_end, sections_dir / clip_id)
    duration = probe(path).duration

    offset, confidence = req_start, 0.0
    if wav_path is not None and wav_path.exists():
        audio = decode_pcm(path, duration=PROBE_SKIP_S + PROBE_LEN_S + 1)
        offset, confidence = align_offset(audio, wav_path, req_start, search_s=pad + 10)
        if confidence < MIN_CONFIDENCE:
            log.warning("section.align_low_confidence", clip_id=clip_id, confidence=round(confidence, 3))
            offset = req_start
    section = Section(path=path, offset=round(offset, 3), duration=duration, confidence=round(confidence, 3))
    log.info("section.ready", clip_id=clip_id, offset=section.offset, drift=round(offset - req_start, 3),
             confidence=section.confidence, duration=round(duration, 2))
    if not section.covers(start, end):
        log.warning("section.partial", clip_id=clip_id, offset=section.offset, duration=round(duration, 2),
                    start=start, end=end)
    _meta_path(sections_dir, clip_id).write_text(
        json.dumps({"path": str(path), "offset": section.offset, "duration": duration,
                    "confidence": section.confidence, "requested": [req_start, req_end]}),
        encoding="utf-8",
    )
    return section
