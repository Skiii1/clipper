"""Zonas calientes: qué partes de un stream largo merece la pena transcribir.

Transcribir 6 h de audio en CPU cuesta horas; medir su energía cuesta segundos. Así que:

1. Energía RMS cada 0,5 s (``signals.audio_energy_profile``).
2. Línea base LOCAL (mediana móvil de ~10 min): lo que importa es "más alto de lo normal en este
   tramo del stream", no "alto en absoluto". Así una partida con música constante no gana a un grito.
3. Puntuación por ventana de ``region_s``: media de la energía positiva + peso de los picos (p95).
4. Selección voraz sin solapes hasta cubrir ``budget_s`` segundos, con los bordes ajustados al punto
   más silencioso cercano para no cortar frases a la mitad.
"""

from __future__ import annotations

import numpy as np

from clipper.detect.signals import HOP_S

BASELINE_S = 600.0  # ventana de la línea base local
BLOCK_S = 30.0  # resolución de la línea base (mediana por bloques -> barato en streams largos)
STEP_S = 5.0  # paso entre ventanas candidatas
SNAP_S = 3.0  # los bordes se mueven como mucho esto para caer en un silencio


def local_zscore(energy_db: np.ndarray, hop_s: float = HOP_S) -> np.ndarray:
    """z-score robusto respecto a una mediana móvil de ``BASELINE_S``."""
    n = energy_db.size
    if n == 0:
        return energy_db.astype(np.float32)
    block = max(1, int(BLOCK_S / hop_s))
    n_blocks = int(np.ceil(n / block))
    padded = np.full(n_blocks * block, np.nan, dtype=np.float64)
    padded[:n] = energy_db
    block_med = np.nanmedian(padded.reshape(n_blocks, block), axis=1)

    half = max(1, int(BASELINE_S / BLOCK_S / 2))
    baseline_blocks = np.array(
        [np.median(block_med[max(0, i - half) : i + half + 1]) for i in range(n_blocks)], dtype=np.float64
    )
    centers = (np.arange(n_blocks) + 0.5) * block
    baseline = np.interp(np.arange(n), centers, baseline_blocks)

    dev = energy_db - baseline
    mad = float(np.median(np.abs(dev - np.median(dev))))
    return (dev / (1.4826 * mad + 1e-6)).astype(np.float32)


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or x.size < width:
        return x
    kernel = np.ones(width, dtype=np.float32) / width
    return np.convolve(x, kernel, mode="same")


def _snap(t: float, energy_db: np.ndarray, hop_s: float, lo: float, hi: float) -> float:
    """Mueve ``t`` al hop más silencioso en ±SNAP_S, sin salir de [lo, hi]."""
    a = max(int((t - SNAP_S) / hop_s), int(lo / hop_s), 0)
    b = min(int((t + SNAP_S) / hop_s) + 1, int(hi / hop_s), energy_db.size)
    if b <= a:
        return t
    return (a + int(np.argmin(energy_db[a:b]))) * hop_s


def find_hotspots(
    energy_db: np.ndarray,
    *,
    region_s: float,
    budget_s: float,
    hop_s: float = HOP_S,
) -> list[tuple[float, float]]:
    """Devuelve zonas ``(inicio, fin)`` en segundos, ordenadas y sin solapes.

    Si el audio cabe en el presupuesto se devuelve entero como una sola zona.
    """
    n = energy_db.size
    duration = n * hop_s
    if n == 0:
        return []
    if duration <= budget_s or duration <= region_s:
        return [(0.0, round(duration, 3))]

    z = _moving_average(local_zscore(energy_db, hop_s), max(1, int(2.0 / hop_s)))
    pos = np.clip(z, 0.0, 6.0)

    win = int(region_s / hop_s)
    step = max(1, int(STEP_S / hop_s))
    starts = np.arange(0, n - win + 1, step)
    csum = np.concatenate([[0.0], np.cumsum(pos, dtype=np.float64)])
    mean_pos = (csum[starts + win] - csum[starts]) / win
    windows = np.lib.stride_tricks.sliding_window_view(pos, win)[starts]
    peaks = np.percentile(windows, 95, axis=1)
    score = 0.6 * mean_pos + 0.4 * peaks / 3.0

    wanted = max(1, int(np.ceil(budget_s / region_s)))
    taken = np.zeros(n, dtype=bool)
    chosen: list[int] = []
    for idx in np.argsort(-score, kind="stable"):
        s = int(starts[idx])
        if taken[s : s + win].any():
            continue
        taken[s : s + win] = True
        chosen.append(s)
        if len(chosen) >= wanted:
            break

    regions: list[tuple[float, float]] = []
    for s in sorted(chosen):
        start, end = s * hop_s, (s + win) * hop_s
        regions.append((start, end))
    return _snap_and_merge(regions, energy_db, hop_s, duration)


def _snap_and_merge(
    regions: list[tuple[float, float]], energy_db: np.ndarray, hop_s: float, duration: float
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for start, end in regions:
        prev_end = out[-1][1] if out else 0.0
        start = _snap(start, energy_db, hop_s, prev_end, end)
        end = _snap(end, energy_db, hop_s, start, duration)
        if out and start <= out[-1][1] + 1.0:  # contiguas: una sola zona
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return [(round(a, 3), round(min(b, duration), 3)) for a, b in out if b > a]


def total_seconds(regions: list[tuple[float, float]]) -> float:
    return float(sum(b - a for a, b in regions))
