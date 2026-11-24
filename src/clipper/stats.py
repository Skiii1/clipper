"""Velocidades medidas en esta máquina y estimación de cuánto tardará un vídeo.

Cada transcripción y cada descarga remota guardan su velocidad en ``data/stats.json`` (media móvil),
así las estimaciones del panel se basan en lo que de verdad rinde este equipo y esta conexión.
Mientras no haya medidas se usan valores aproximados por modelo de Whisper.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from clipper.config import Settings, get_settings
from clipper.logs import get_logger

log = get_logger(__name__)

_lock = threading.Lock()
_ALPHA = 0.5  # peso de la medida nueva en la media móvil

# Veces más rápido que el tiempo real (int8 en CPU, beam 1; float16 en CUDA). Orientativo:
# con audio real de stream (habla continua) ``small`` mide ~4-5x en un i5/i7 de 12 hilos (9-13x con
# voz sintética con pausas); en un Celeron de 2 núcleos, por debajo de 1x.
DEFAULT_TRANSCRIBE_SPEED_X: dict[str, float] = {
    "cpu:tiny": 18.0,
    "cpu:base": 10.0,
    "cpu:small": 5.0,
    "cpu:medium": 1.7,
    "cpu:large-v3": 0.7,
    "cuda:tiny": 80.0,
    "cuda:base": 60.0,
    "cuda:small": 40.0,
    "cuda:medium": 25.0,
    "cuda:large-v3": 12.0,
}
DEFAULT_RENDER_S_PER_CLIP = 15.0
MODEL_LOAD_S = 5.0


def _path(settings: Settings) -> Path:
    return settings.data_dir / "stats.json"


def load_stats(settings: Settings | None = None) -> dict[str, float]:
    settings = settings or get_settings()
    try:
        data = json.loads(_path(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: float(v) for k, v in data.items() if isinstance(v, int | float)}


def record(key: str, value: float, settings: Settings | None = None) -> None:
    """Guarda una medida (media móvil). Nunca rompe el pipeline si falla."""
    if not value or value <= 0:
        return
    settings = settings or get_settings()
    try:
        with _lock:
            stats = load_stats(settings)
            old = stats.get(key)
            stats[key] = round(value if old is None else (1 - _ALPHA) * old + _ALPHA * value, 3)
            path = _path(settings)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
    except OSError as exc:
        log.warning("stats.write_failed", key=key, error=str(exc))


def whisper_key(settings: Settings) -> str:
    from clipper.transcribe.whisper import _resolve_device, resolve_model_size

    device = _resolve_device(settings.whisper_device)
    return f"{device}:{resolve_model_size(settings.whisper_model, device)}"


def transcribe_speed(settings: Settings) -> tuple[float, bool]:
    """(veces más rápido que el tiempo real, si es una medida real de esta máquina)."""
    key = whisper_key(settings)
    measured = load_stats(settings).get(f"transcribe:{key}")
    if measured:
        return measured, True
    return DEFAULT_TRANSCRIBE_SPEED_X.get(key, 5.0), False


def transcribe_seconds_for(duration: float, mode: str, settings: Settings, target_clips: int | None = None) -> float:
    """Segundos de audio que se transcribirán con ese modo (misma regla que ``plan_transcription``)."""
    if mode == "auto":
        mode = "hotspots" if duration >= settings.transcribe_hotspots_min_s else "full"
    if mode == "full":
        return duration
    k = target_clips or settings.detect_target_clips
    budget = max(settings.hotspot_budget_s, 2 * k * settings.hotspot_region_s)
    return min(duration, budget)


def estimate(
    duration: float,
    settings: Settings | None = None,
    *,
    remote: bool = True,
    target_clips: int | None = None,
) -> dict[str, Any]:
    """Tiempos estimados (segundos) para un vídeo de ``duration`` segundos."""
    settings = settings or get_settings()
    stats = load_stats(settings)
    speed, measured = transcribe_speed(settings)
    clips = target_clips or settings.detect_target_clips

    modes = {}
    for mode in ("auto", "hotspots", "full"):
        audio_s = transcribe_seconds_for(duration, mode, settings, clips)
        modes[mode] = {"audio_s": round(audio_s), "seconds": round(audio_s / speed + MODEL_LOAD_S)}

    download_s = None
    download_measured = False
    if remote:
        sections = settings.ingest_mode == "sections" or (
            settings.ingest_mode == "auto" and duration >= settings.ingest_sections_min_s
        )
        ingest_speed = stats.get("ingest:sections" if sections else "ingest:full")
        if ingest_speed:
            download_s = round(duration / ingest_speed)
            download_measured = True
    else:
        download_s = 0

    per_clip = stats.get("render:s_per_clip", DEFAULT_RENDER_S_PER_CLIP)
    workers = settings.effective_render_workers
    render_s = round(per_clip * -(-clips // workers))  # ceil(clips / workers) tandas
    return {
        "duration": round(duration),
        "transcribe_speed_x": round(speed, 1),
        "transcribe_measured": measured,
        "modes": modes,
        "download_s": download_s,
        "download_measured": download_measured,
        "render_s": render_s,
        "clips": clips,
        "hotspots_min_s": settings.transcribe_hotspots_min_s,
    }
