"""Construcción del filtergraph de FFmpeg para reencuadrar a vertical.

Layouts:
- ``center_crop``: escala para cubrir 1080x1920 y recorta (``crop_x`` desplaza el recorte).
- ``blur_background``: el vídeo completo centrado sobre una copia ampliada y desenfocada.
- ``split``: dos recortes del original apilados (p. ej. facecam arriba, juego abajo).

Salida siempre etiquetada ``[vbase]``; los subtítulos se añaden después.
"""

from __future__ import annotations

from clipper.render.templates import Layout, Rect


def _even(n: float) -> int:
    v = int(round(n))
    return v - (v % 2)


def _cover(width: int, height: int) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height}"
    )


def _crop_rect(rect: Rect) -> str:
    return f"crop=trunc(iw*{rect.w:.4f}/2)*2:trunc(ih*{rect.h:.4f}/2)*2:trunc(iw*{rect.x:.4f}):trunc(ih*{rect.y:.4f})"


def build_video_filter(layout: Layout, width: int, height: int, fps: int) -> str:
    tail = f"setsar=1,fps={fps},format=yuv420p"
    if layout.kind == "center_crop":
        return (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height}:(iw-{width})*{layout.crop_x:.3f}:(ih-{height})/2,{tail}[vbase]"
        )
    if layout.kind == "blur_background":
        small_w, small_h = _even(width / 4), _even(height / 4)
        sigma = max(1, layout.blur_strength // 4)
        return (
            "[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]{_cover(small_w, small_h)},boxblur={sigma}:2,scale={width}:{height}[bg];"
            f"[fgsrc]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,{tail}[vbase]"
        )
    if layout.kind == "split":
        assert layout.split is not None
        top_h = _even(layout.split.facecam_height)
        bottom_h = height - top_h
        face = f"[face]{_crop_rect(layout.split.facecam)},{_cover(width, top_h)}[facev]"
        content = f"[content]{_crop_rect(layout.split.content)},{_cover(width, bottom_h)}[contentv]"
        order = "[facev][contentv]" if layout.split.facecam_on_top else "[contentv][facev]"
        return (
            "[0:v]split=2[face][content];"
            f"{face};{content};"
            f"{order}vstack=inputs=2,{tail}[vbase]"
        )
    raise ValueError(f"Layout desconocido: {layout.kind}")
