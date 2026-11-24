"""Render de un clip: corte + reencuadre + subtítulos + audio normalizado en UNA pasada de FFmpeg.

- ``-ss`` antes de ``-i``: búsqueda rápida y precisa (al recodificar, FFmpeg descarta hasta el frame exacto).
- FFmpeg se ejecuta con ``cwd`` = directorio temporal y el .ass con nombre relativo: así no hay
  que escapar rutas de Windows (``C:``) dentro del filtergraph.
- La salida se escribe primero en temporal y luego se mueve (no quedan MP4 a medias).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from clipper.config import Settings, get_settings
from clipper.errors import RenderError
from clipper.logs import get_logger
from clipper.models import Word
from clipper.render.reframe import build_video_filter
from clipper.render.subtitles import build_ass
from clipper.render.templates import RenderTemplate
from clipper.utils.ffmpeg import has_filter, make_thumbnail, probe, run_ffmpeg
from clipper.utils.files import temp_dir

log = get_logger(__name__)


@dataclass
class RenderResult:
    path: Path
    thumb_path: Path | None
    duration: float
    width: int
    height: int
    subtitled: bool


def resolve_encoder(name: str) -> str:
    """``auto``: GPU si hay una que funcione de verdad (NVIDIA, luego Intel Quick Sync), si no libx264."""
    if name != "auto":
        return name
    from clipper.utils.ffmpeg import encoder_works

    for candidate in ("h264_nvenc", "h264_qsv"):
        if encoder_works(candidate):
            return candidate
    return "libx264"


def encoder_args(settings: Settings) -> list[str]:
    enc = resolve_encoder(settings.video_encoder)
    if enc == "libx264":
        return ["-c:v", "libx264", "-preset", settings.render_preset, "-crf", str(settings.render_crf),
                "-profile:v", "high", "-pix_fmt", "yuv420p"]
    if enc.endswith("_nvenc"):
        return ["-c:v", enc, "-preset", "p5", "-rc", "vbr", "-cq", str(settings.render_crf), "-b:v", "0",
                "-pix_fmt", "yuv420p"]
    if enc.endswith("_qsv"):
        # global_quality ~ CRF (ICQ). nv12 es el formato nativo de Quick Sync (equivale a yuv420p).
        return ["-c:v", enc, "-preset", "veryfast", "-global_quality", str(settings.render_crf),
                "-look_ahead", "0", "-pix_fmt", "nv12"]
    return ["-c:v", enc, "-pix_fmt", "yuv420p"]


def build_ffmpeg_args(
    src: Path,
    out: Path,
    *,
    start: float,
    duration: float,
    template: RenderTemplate,
    has_audio: bool,
    subtitles_file: str | None,
    settings: Settings,
) -> list[str]:
    graph = build_video_filter(template.layout, template.width, template.height, template.fps)
    if subtitles_file:
        graph += f";[vbase]ass={subtitles_file}[vout]"
        vlabel = "[vout]"
    else:
        vlabel = "[vbase]"
    args = ["-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}"]
    maps = ["-map", vlabel]
    audio: list[str] = ["-an"]
    if has_audio:
        if template.loudnorm:
            graph += ";[0:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]"
            maps += ["-map", "[aout]"]
        else:
            maps += ["-map", "0:a:0"]
        audio = ["-c:a", "aac", "-b:a", template.audio_bitrate, "-ar", "48000", "-ac", "2"]
    return [
        *args,
        "-filter_complex", graph,
        *maps,
        *encoder_args(settings),
        *audio,
        "-movflags", "+faststart",
        str(out),
    ]


def render_clip(
    src: Path,
    out: Path,
    *,
    start: float,
    end: float,
    words: list[Word],
    template: RenderTemplate,
    settings: Settings | None = None,
) -> RenderResult:
    settings = settings or get_settings()
    if end <= start:
        raise RenderError(f"Rango inválido {start}-{end}", retryable=False)
    info = probe(src)
    if not info.has_video:
        raise RenderError(f"{src} no tiene pista de vídeo", retryable=False)
    end = min(end, info.duration) if info.duration else end
    duration = end - start

    want_subs = template.subtitles.enabled and bool(words)
    if want_subs and not has_filter("ass"):
        log.warning("render.no_libass", hint="Tu FFmpeg no tiene libass: el clip saldrá sin subtítulos")
        want_subs = False

    out.parent.mkdir(parents=True, exist_ok=True)
    with temp_dir("render_") as td:
        subs_name = None
        if want_subs:
            subs_name = "subs.ass"
            (td / subs_name).write_text(
                build_ass(words, start, end, template.subtitles, template.width, template.height),
                encoding="utf-8",
            )
        tmp_out = td / "out.mp4"
        args = build_ffmpeg_args(
            src.resolve(),
            Path(tmp_out.name),  # relativo al cwd (td)
            start=start,
            duration=duration,
            template=template,
            has_audio=info.has_audio,
            subtitles_file=subs_name,
            settings=settings,
        )
        log.info("render.start", out=str(out), start=round(start, 2), duration=round(duration, 2),
                 layout=template.layout.kind, subtitles=want_subs)
        run_ffmpeg(args, cwd=td, timeout=max(600.0, duration * 20))
        shutil.move(str(tmp_out), str(out))

    thumb = out.with_suffix(".jpg")
    try:
        make_thumbnail(out, thumb, min(1.0, duration / 2))
    except Exception as exc:  # noqa: BLE001 - la miniatura no es crítica
        log.warning("render.thumb_failed", error=str(exc))
        thumb = None  # type: ignore[assignment]

    result_info = probe(out)
    log.info("render.done", out=str(out), width=result_info.width, height=result_info.height,
             duration=round(result_info.duration, 2))
    return RenderResult(
        path=out,
        thumb_path=thumb,
        duration=result_info.duration,
        width=result_info.width or template.width,
        height=result_info.height or template.height,
        subtitled=want_subs,
    )
