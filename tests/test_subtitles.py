from clipper.models import Word
from clipper.render.subtitles import (
    ass_time,
    build_ass,
    escape_ass_text,
    group_words,
    hex_to_ass,
    relative_words,
)
from clipper.render.templates import SubtitleStyle


def words(*specs: tuple[float, float, str]) -> list[Word]:
    return [Word(start=s, end=e, text=t) for s, e, t in specs]


def test_hex_to_ass_is_bgr() -> None:
    assert hex_to_ass("#FFD400") == "&H0000D4FF"
    assert hex_to_ass("#000000", alpha=0x80) == "&H80000000"


def test_ass_time_format() -> None:
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(61.234) == "0:01:01.23"
    assert ass_time(3725.5) == "1:02:05.50"
    assert ass_time(-3) == "0:00:00.00"


def test_escape_removes_override_chars() -> None:
    assert escape_ass_text(r"hola {\b1} \N mundo") == "hola (b1) N mundo"


def test_relative_words_clips_to_range() -> None:
    w = words((9.0, 10.5, "antes"), (10.6, 11.0, "dentro"), (19.9, 21.0, "borde"), (25, 26, "fuera"))
    rel = relative_words(w, 10.0, 20.0)
    assert [x.text for x in rel] == ["antes", "dentro", "borde"]
    assert rel[0].start == 0.0 and rel[-1].end == 10.0


def test_group_words_respects_limits_and_sentences() -> None:
    w = words((0, 0.3, "uno"), (0.4, 0.7, "dos."), (0.8, 1.0, "tres"), (1.1, 1.3, "cuatro"),
              (1.4, 1.6, "cinco"), (1.7, 1.9, "seis"), (4.0, 4.2, "siete"))
    groups = group_words(w, max_words=3, max_chars=40)
    assert [[x.text for x in g] for g in groups] == [["uno", "dos."], ["tres", "cuatro", "cinco"], ["seis"], ["siete"]]


def test_build_ass_karaoke_highlights_each_word() -> None:
    style = SubtitleStyle(mode="karaoke", max_words_per_line=3, uppercase=True)
    w = words((10.0, 10.3, "hola"), (10.4, 10.7, "a"), (10.8, 11.2, "todos"))
    ass = build_ass(w, 10.0, 15.0, style)
    dialogues = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 3
    hl = hex_to_ass(style.highlight_color)
    assert f"{{\\c{hl}" in dialogues[0] and "HOLA" in dialogues[0].split("{\\r}")[0]
    assert dialogues[1].count("\\c") == 1 and "TODOS" in dialogues[1]
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass


def test_build_ass_line_and_word_modes() -> None:
    w = words((0.0, 0.3, "hola"), (0.4, 0.7, "mundo"))
    line = build_ass(w, 0, 5, SubtitleStyle(mode="line", uppercase=False))
    assert sum(1 for x in line.splitlines() if x.startswith("Dialogue:")) == 1
    assert "hola mundo" in line
    single = build_ass(w, 0, 5, SubtitleStyle(mode="word", pop=False, uppercase=False))
    events = [x for x in single.splitlines() if x.startswith("Dialogue:")]
    assert len(events) == 2 and events[0].endswith(",hola")


def test_build_ass_no_words_only_header() -> None:
    ass = build_ass([], 0, 10, SubtitleStyle())
    assert "[Events]" in ass and "Dialogue:" not in ass
