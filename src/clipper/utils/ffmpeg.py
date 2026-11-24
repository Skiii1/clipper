"""Envoltorio fino sobre FFmpeg (subprocess) y PyAV para sondeo de medios.

Decisiones:
- FFmpeg se invoca como proceso: es lo más rápido y evita cargar vídeo en memoria.
- El sondeo usa PyAV (dependencia ya presente vía faster-whisper), así no hace falta ffprobe.
- Si FFmpeg no está en el PATH se intenta ``imageio-ffmpeg`` (solo para desarrollo local).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from clipper.config import get_settings
from clipper.errors import FFmpegError, FFmpegNotFoundError
from clipper.logs import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=4)
def _resolve_ffmpeg(configured: str | None) -> str:
    if configured:
        if Path(configured).exists() or shutil.which(configured):
            return configured
        raise FFmpegNotFoundError(f"CLIPPER_FFMPEG_BIN apunta a un binario inexistente: {configured}")
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # fallback de desarrollo
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise FFmpegNotFoundError(
            "FFmpeg no encontrado. Instálalo y añádelo al PATH, define CLIPPER_FFMPEG_BIN "
            "o instala el extra de desarrollo (pip install -e .[dev])."
        ) from exc


def ffmpeg_bin() -> str:
    return _resolve_ffmpeg(get_settings().ffmpeg_bin)


def run_ffmpeg(args: list[str], *, cwd: Path | None = None, timeout: float | None = None) -> None:
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", *args]
    log.debug("ffmpeg.run", cmd=" ".join(cmd), cwd=str(cwd) if cwd else None)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"FFmpeg superó el timeout de {timeout}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip()[-2000:]
        raise FFmpegError(f"FFmpeg falló (código {proc.returncode}): {tail}")


@lru_cache(maxsize=32)
def has_filter(name: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-filters"], capture_output=True, text=True, check=False
        )
    except (OSError, FFmpegNotFoundError):
        return False
    return any(line.split()[1:2] == [name] for line in proc.stdout.splitlines() if line.strip())


@lru_cache(maxsize=32)
def has_encoder(name: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
        )
    except (OSError, FFmpegNotFoundError):
        return False
    return any(line.split()[1:2] == [name] for line in proc.stdout.splitlines() if line.strip())


@lru_cache(maxsize=8)
def encoder_works(name: str) -> bool:
    """Que el FFmpeg lo tenga compilado no basta (p. ej. h264_nvenc sin GPU NVIDIA): se prueba a
    codificar medio segundo de vídeo sintético."""
    if not has_encoder(name):
        return False
    extra = ["-pix_fmt", "nv12"] if name.endswith("_qsv") else ["-pix_fmt", "yuv420p"]
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "testsrc2=size=640x360:rate=30:duration=0.5", "-c:v", name, *extra, "-f", "null", "-"],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired, FFmpegNotFoundError):
        return False
    return proc.returncode == 0


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    has_audio: bool
    has_video: bool


def probe(path: Path) -> MediaInfo:
    import av

    try:
        with av.open(str(path)) as container:
            duration = float(container.duration / av.time_base) if container.duration else 0.0
            vstream = next(iter(container.streams.video), None)
            astream = next(iter(container.streams.audio), None)
            width = vstream.codec_context.width if vstream else None
            height = vstream.codec_context.height if vstream else None
            fps = float(vstream.average_rate) if vstream and vstream.average_rate else None
            if not duration:
                stream = vstream or astream
                if stream is not None and stream.duration and stream.time_base:
                    duration = float(stream.duration * stream.time_base)
    except av.error.FFmpegError as exc:  # type: ignore[attr-defined]
        raise FFmpegError(f"No se pudo leer el medio {path}: {exc}", retryable=False) from exc
    return MediaInfo(
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_audio=astream is not None,
        has_video=vstream is not None,
    )


def extract_audio_wav(src: Path, dst: Path, sample_rate: int = 16000) -> Path:
    """Extrae audio mono PCM 16-bit. Lo usan Whisper y el análisis de energía."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.wav")
    run_ffmpeg(["-i", str(src), "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(tmp)])
    tmp.replace(dst)
    return dst


def decode_pcm(src: Path, *, start: float = 0.0, duration: float | None = None,
               sample_rate: int = 16000, timeout: float = 600.0):  # -> np.ndarray
    """Decodifica (un tramo de) el audio a float32 mono en memoria. Para tramos cortos."""
    import numpy as np

    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"FFmpeg superó el timeout de {timeout}s") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-2000:]
        raise FFmpegError(f"FFmpeg falló (código {proc.returncode}): {tail}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def make_thumbnail(video: Path, dst: Path, at_s: float) -> Path:
    run_ffmpeg(["-ss", f"{max(at_s, 0):.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "4", str(dst)])
    return dst
