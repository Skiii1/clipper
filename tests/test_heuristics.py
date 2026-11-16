import numpy as np

from clipper.detect.heuristics import (
    Candidate,
    build_candidates,
    candidate_to_moment,
    compile_keywords,
    select_top,
    strip_accents,
)
from clipper.detect.llm import LLMMoment, LLMResponse, postprocess
from tests.conftest import make_transcript

CALM = "Hoy vamos a hablar un poco de la configuración del directo y del plan de la tarde. " * 6
HYPE = "¡No puede ser! ¡Qué locura! ¡Madre mía, increíble! Jajaja no me lo creo, ha sido brutal. ¡Vamos! "
KEYWORDS = ["no puede ser", "qué", "increíble", "madre mía", "jaja", "brutal", "vamos", "locura"]


def _transcript():
    return make_transcript(CALM + HYPE * 2 + CALM)


def test_strip_accents_and_keyword_regex() -> None:
    assert strip_accents("¡Increíble MADRE mía!") == "¡increible madre mia!"
    rx = compile_keywords(["madre mía", "qué"])
    assert rx is not None and rx.findall(strip_accents("¡Qué fuerte, madre mía!")) == ["que", "madre mia"]


def test_candidates_respect_duration_bounds() -> None:
    cands = build_candidates(_transcript(), None, min_s=15, max_s=40, keywords=KEYWORDS)
    assert cands
    assert all(15 <= c.duration <= 40 for c in cands)
    assert all(0 <= c.score <= 1 for c in cands)


def test_top_candidate_covers_hype_section() -> None:
    t = _transcript()
    hype_words = [w for w in t.iter_words() if "locura" in w.text.lower()]
    hype_start, hype_end = hype_words[0].start, hype_words[-1].end
    top = select_top(build_candidates(t, None, min_s=15, max_s=40, keywords=KEYWORDS), 1)[0]
    assert top.start <= hype_end and top.end >= hype_start
    assert top.keywords_found


def test_energy_peak_raises_score() -> None:
    t = _transcript()
    flat = np.full(int(t.duration / 0.5) + 2, -30.0)
    peaky = flat.copy()
    peaky[:20] = -5.0  # pico de volumen al principio (zona tranquila del texto)
    no_peak = select_top(build_candidates(t, flat, min_s=15, max_s=40, keywords=[]), 1)[0]
    with_peak = select_top(build_candidates(t, peaky, min_s=15, max_s=40, keywords=[]), 1)[0]
    assert with_peak.start < no_peak.start or with_peak.features["energy"] > no_peak.features["energy"]


def test_select_top_avoids_overlap() -> None:
    cands = build_candidates(_transcript(), None, min_s=15, max_s=40, keywords=KEYWORDS)
    top = select_top(cands, 3, max_overlap=0.25)
    for i, a in enumerate(top):
        for b in top[i + 1:]:
            inter = max(0, min(a.end, b.end) - max(a.start, b.start))
            assert inter <= 0.25 * min(a.duration, b.duration) + 1e-6


def test_energy_only_fallback_when_no_speech() -> None:
    from clipper.models import Transcript

    cands = build_candidates(Transcript(duration=120), np.zeros(240), min_s=20, max_s=60, keywords=[])
    assert cands and all(20 <= c.duration <= 60 for c in cands)


def test_candidate_to_moment_is_valid() -> None:
    cand = Candidate(id=0, start=10, end=40, text="¡No puede ser! Qué locura de jugada", score=0.7,
                     features={"energy": 0.8, "hook": 1.0}, keywords_found=["no puede ser"])
    m = candidate_to_moment(cand, ["#shorts"], duration=100)
    assert m.title.startswith("¡No puede ser!")
    assert "#shorts" in m.hashtags and "#nopuedeser" in m.hashtags
    assert m.start < 10 and m.end > 40


def test_llm_postprocess_clamps_and_filters() -> None:
    cands = [Candidate(id=1, start=100, end=130, text="a"), Candidate(id=2, start=200, end=230, text="b")]
    raw = LLMResponse(moments=[
        LLMMoment(candidate_id=99, start=0, end=30, score=0.9, reason="x", title="inexistente", hashtags=[]),
        LLMMoment(candidate_id=1, start=50, end=300, score=1.7, reason="gancho", title="Top", hashtags=["a"]),
        LLMMoment(candidate_id=2, start=201, end=205, score=0.6, reason="corto", title="Corto", hashtags=[]),
    ])
    out = postprocess(raw, cands, max_moments=5, min_s=15, max_s=60, duration=1000)
    assert [m.title for m in out] == ["Top", "Corto"]
    top, short = out
    assert top.start == 95 and top.end == 135 and top.score == 1.0  # recortado a candidato ± 5 s
    assert short.end - short.start >= 15
