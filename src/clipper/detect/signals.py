"""Señales de audio: perfil de energía (RMS en dB) leído por bloques del WAV."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from clipper.errors import DetectionError

HOP_S = 0.5


def audio_energy_profile(wav_path: Path, hop_s: float = HOP_S) -> np.ndarray:
    """Devuelve un array con la energía en dBFS cada ``hop_s`` segundos.

    Lee el fichero en bloques (~2 min de audio por lectura) para no cargar horas de audio en RAM.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        if width != 2:
            raise DetectionError(f"Se esperaba PCM 16-bit, encontrado {width * 8}-bit", retryable=False)
        hop = max(1, int(sr * hop_s))
        out: list[np.ndarray] = []
        while True:
            frames = wf.readframes(hop * 256)
            if not frames:
                break
            data = np.frombuffer(frames, dtype="<i2").astype(np.float32)
            if channels > 1:
                data = data.reshape(-1, channels).mean(axis=1)
            n_full = len(data) // hop
            blocks = [data[: n_full * hop].reshape(n_full, hop)] if n_full else []
            rms_parts = [np.sqrt(np.mean(b**2, axis=1)) for b in blocks]
            tail = data[n_full * hop :]
            if len(tail):
                rms_parts.append(np.array([np.sqrt(np.mean(tail**2))], dtype=np.float32))
            if rms_parts:
                rms = np.concatenate(rms_parts)
                out.append(20 * np.log10(rms / 32768.0 + 1e-9))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def robust_zscore(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return (values - median) / (1.4826 * mad + 1e-6)
