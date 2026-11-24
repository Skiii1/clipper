"""Generación de subtítulos ASS (libass) con modos karaoke, palabra a palabra y línea.

El modo karaoke emite un evento por palabra: la línea completa se muestra y la palabra que
suena se resalta con otro color (y un ligero "pop" de escala). Es el estilo habitual de
Shorts/TikTok y, a diferencia de ``\\k``, permite resaltar una sola palabra.
"""

from __future__ import annotations

from clipper.models import Word
from clipper.render.fonts import resolve_font
from clipper.render.templates import SubtitleStyle

SENTENCE_END = (".", "!", "?", "…")
MAX_GAP_IN_LINE_S = 0.8
HOLD_AFTER_LINE_S = 0.35


def hex_to_ass(color: str, alpha: int = 0) -> str:
    """#RRGGBB -> &HAABBGGRR (formato de color de ASS)."""
    c = color.lstrip("#")
    r, g, b = c[0:2], c[2:4], c[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def escape_ass_text(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def relative_words(words: list[Word], clip_start: float, clip_end: float) -> list[Word]:
    out: list[Word] = []
    duration = clip_end - clip_start
    for w in words:
        if w.end <= clip_start or w.start >= clip_end:
            continue
        start = max(0.0, w.start - clip_start)
        end = min(duration, w.end - clip_start)
        if end - start < 0.05:
            end = min(duration, start + 0.05)
        text = w.text.strip()
        if text:
            out.append(Word(start=start, end=end, text=text, prob=w.prob))
    return out


def group_words(words: list[Word], max_words: int, max_chars: int) -> list[list[Word]]:
    groups: list[list[Word]] = []
    current: list[Word] = []
    chars = 0
    for w in words:
        new_chars = chars + len(w.text) + (1 if current else 0)
        gap = w.start - current[-1].end if current else 0.0
        if current and (
            len(current) >= max_words
            or new_chars > max_chars
            or gap > MAX_GAP_IN_LINE_S
            or current[-1].text.endswith(SENTENCE_END)
        ):
            groups.append(current)
            current, new_chars = [], len(w.text)
        current.append(w)
        chars = new_chars
    if current:
        groups.append(current)
    return groups


def _header(style: SubtitleStyle, width: int, height: int) -> str:
    bold = -1 if style.bold else 0
    primary = hex_to_ass(style.primary_color)
    secondary = hex_to_ass(style.highlight_color)
    outline = hex_to_ass(style.outline_color)
    back = hex_to_ass("#000000", alpha=0x80)
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{resolve_font(style.font)},{style.font_size},{primary},{secondary},{outline},{back},"
        f"{bold},0,0,0,100,100,0,0,1,{style.outline:g},{style.shadow:g},2,"
        f"{style.margin_h},{style.margin_h},{style.margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def _dialogue(start: float, end: float, text: str) -> str:
    return f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{text}\n"


def build_ass(
    words: list[Word],
    clip_start: float,
    clip_end: float,
    style: SubtitleStyle,
    width: int = 1080,
    height: int = 1920,
) -> str:
    rel = relative_words(words, clip_start, clip_end)
    duration = clip_end - clip_start
    groups = group_words(rel, style.max_words_per_line, style.max_chars_per_line)

    def fmt(w: Word) -> str:
        t = escape_ass_text(w.text)
        return t.upper() if style.uppercase else t

    hl = hex_to_ass(style.highlight_color)
    pop = "\\fscx112\\fscy112" if style.pop else ""
    events: list[str] = []
    for gi, group in enumerate(groups):
        next_start = groups[gi + 1][0].start if gi + 1 < len(groups) else duration
        line_end = min(next_start, group[-1].end + HOLD_AFTER_LINE_S, duration)
        if style.mode == "line":
            events.append(_dialogue(group[0].start, line_end, " ".join(fmt(w) for w in group)))
            continue
        for wi, word in enumerate(group):
            start = word.start
            end = group[wi + 1].start if wi + 1 < len(group) else line_end
            end = max(end, start + 0.05)
            if style.mode == "word":
                text = f"{{{pop}}}{fmt(word)}" if pop else fmt(word)
            else:  # karaoke
                parts = []
                for wj, other in enumerate(group):
                    if wj == wi:
                        parts.append(f"{{\\c{hl}{pop}}}{fmt(other)}{{\\r}}")
                    else:
                        parts.append(fmt(other))
                text = " ".join(parts)
            events.append(_dialogue(start, end, text))
    return _header(style, width, height) + "".join(events)
