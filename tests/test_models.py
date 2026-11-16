import pytest
from pydantic import ValidationError

from clipper.models import Moment, MomentList, normalize_hashtag


def test_moment_valid_and_normalizes_hashtags() -> None:
    m = Moment(start=10, end=40, score=0.8, reason="pico", title="  Un   título  ",
               hashtags=["Shorts", "#Gaming", "#gaming", "no válido!", ""])
    assert m.title == "Un título"
    assert m.hashtags == ["#shorts", "#gaming", "#noválido"]
    assert m.duration == 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": 10, "end": 5},
        {"start": 0, "end": 10, "score": 1.5},
        {"start": -1, "end": 10},
        {"start": 0, "end": 10, "reason": ""},
    ],
)
def test_moment_rejects_invalid(kwargs: dict) -> None:
    base = {"start": 0, "end": 10, "score": 0.5, "reason": "r", "title": "t"}
    with pytest.raises(ValidationError):
        Moment(**{**base, **kwargs})


def test_title_truncated_to_100() -> None:
    m = Moment(start=0, end=10, score=0.5, reason="r", title="x" * 300)
    assert len(m.title) == 100


def test_moment_list_roundtrip(tmp_path) -> None:
    ml = MomentList(video_id="v1", source="heuristic",
                    moments=[Moment(start=0, end=10, score=0.5, reason="r", title="t", hashtags=["#a"])])
    path = tmp_path / "m.json"
    ml.save(path)
    assert MomentList.model_validate_json(path.read_text(encoding="utf-8")) == ml


def test_normalize_hashtag() -> None:
    assert normalize_hashtag("#Hola Mundo") == "#holamundo"
    assert normalize_hashtag("###") is None
