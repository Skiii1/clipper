import wave
from pathlib import Path

import numpy as np
import pytest

from clipper.errors import TranscriptionError
from clipper.transcribe.whisper import SAMPLE_RATE, iter_wav_chunks


def _write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.astype("<i2").tobytes())


def test_chunks_cover_whole_file_and_cut_in_silence(tmp_path: Path) -> None:
    seconds = 50
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(seconds * SAMPLE_RATE) * 8000).clip(-32000, 32000)
    silence_at = 17  # silencio de 0.5 s en t=17 s, dentro de la ventana de búsqueda del primer corte
    samples[silence_at * SAMPLE_RATE : int((silence_at + 0.5) * SAMPLE_RATE)] = 0
    wav = tmp_path / "a.wav"
    _write_wav(wav, samples)

    chunks = list(iter_wav_chunks(wav, chunk_s=20, search_s=5))
    assert sum(c.size for _, c in chunks) == samples.size
    offsets = [o for o, _ in chunks]
    assert offsets[0] == 0
    assert silence_at <= offsets[1] <= silence_at + 0.5  # el corte cae en el silencio, no en t=20
    assert all(c.dtype == np.float32 and np.abs(c).max() <= 1.0 for _, c in chunks)


def test_rejects_non_16k_mono(tmp_path: Path) -> None:
    wav = tmp_path / "b.wav"
    _write_wav(wav, np.zeros(44100), rate=44100)
    with pytest.raises(TranscriptionError):
        list(iter_wav_chunks(wav))
