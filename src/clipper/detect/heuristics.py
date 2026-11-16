"""Detección heurística de momentos.

1. Ventanas candidatas alineadas a segmentos de Whisper (no se cortan frases) con duración
   entre ``min_s`` y ``max_s``.
2. Rasgos por ventana, calculados en O(1) con sumas prefijas por segmento:
   energía de audio (z-score robusto, p90), ritmo de habla, palabras clave, exclamaciones /
   preguntas, risas, "gancho" en los primeros segundos y penalización por silencios.
3. Puntuación ponderada -> [0, 1] y supresión de no-máximos para evitar solapes.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from clipper.detect.signals import HOP_S, robust_zscore
from clipper.models import Moment, Transcript

LAUGH_RE = re.compile(r"\b(?:(?:ja){2,}\w*|(?:je){2,}\w*|(?:ha){2,}\w*|xd+|lol|lmao|jsjs\w*|risas?)\b")

WEIGHTS = {
    "energy": 0.30,
    "rate": 0.12,
    "keywords": 0.20,
    "exclaim": 0.10,
    "laugh": 0.10,
    "hook": 0.10,
    "length": 0.08,
    "silence": -0.35,
}
IDEAL_LEN_S = 35.0


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def compile_keywords(keywords: list[str]) -> re.Pattern[str] | None:
    words = sorted({strip_accents(k) for k in keywords if k.strip()}, key=len, reverse=True)
    if not words:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")


@dataclass
class Candidate:
    id: int
    start: float
    end: float
    text: str
    score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    keywords_found: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class _SegStats:
    start: float
    end: float
    text: str
    norm: str
    words: int
    speech: float
    kw: int
    kw_found: list[str]
    exclaim: float
    laugh: int
    hook: bool


def _segment_stats(transcript: Transcript, kw_re: re.Pattern[str] | None) -> list[_SegStats]:
    stats: list[_SegStats] = []
    for seg in transcript.segments:
        text = seg.text.strip()
        if not text:
            continue
        norm = strip_accents(text)
        found = kw_re.findall(norm) if kw_re else []
        n_words = len(seg.words) or len(text.split())
        speech = sum(max(0.0, w.end - w.start) for w in seg.words) if seg.words else seg.end - seg.start
        exclaim = text.count("!") + 0.5 * text.count("?") + 0.5 * text.count("¡")
        laugh = len(LAUGH_RE.findall(norm))
        stats.append(
            _SegStats(
                start=seg.start,
                end=seg.end,
                text=text,
                norm=norm,
                words=n_words,
                speech=min(speech, seg.end - seg.start),
                kw=len(found),
                kw_found=found,
                exclaim=exclaim,
                laugh=laugh,
                hook=bool(found) or exclaim > 0 or laugh > 0,
            )
        )
    return stats


def _energy_feature(z: np.ndarray, start: float, end: float) -> float:
    if z.size == 0:
        return 0.0
    a, b = int(start / HOP_S), max(int(start / HOP_S) + 1, int(np.ceil(end / HOP_S)))
    window = z[a:b]
    if window.size == 0:
        return 0.0
    return float(np.clip(np.percentile(window, 90) / 3.0, 0.0, 1.0))


def score_features(f: dict[str, float]) -> float:
    raw = sum(WEIGHTS[k] * f.get(k, 0.0) for k in WEIGHTS)
    return float(np.clip(raw / 0.85, 0.0, 1.0))  # 0.85 ~ suma práctica de pesos positivos alcanzables


def build_candidates(
    transcript: Transcript,
    energy_db: np.ndarray | None,
    *,
    min_s: float,
    max_s: float,
    keywords: list[str],
) -> list[Candidate]:
    kw_re = compile_keywords(keywords)
    segs = _segment_stats(transcript, kw_re)
    z = robust_zscore(energy_db) if energy_db is not None and energy_db.size else np.zeros(0)
    if not segs:
        return energy_only_candidates(z, transcript.duration, min_s=min_s, max_s=max_s)

    n = len(segs)
    # Sumas prefijas -> rasgos de cualquier rango de segmentos en O(1)
    pw = np.concatenate([[0], np.cumsum([s.words for s in segs])])
    psp = np.concatenate([[0], np.cumsum([s.speech for s in segs])])
    pkw = np.concatenate([[0], np.cumsum([s.kw for s in segs])])
    pex = np.concatenate([[0], np.cumsum([s.exclaim for s in segs])])
    pla = np.concatenate([[0], np.cumsum([s.laugh for s in segs])])

    total_speech = float(psp[-1]) or 1.0
    global_rate = float(pw[-1]) / total_speech  # palabras por segundo hablado

    # Modo hotspots: una ventana nunca cruza el hueco sin transcribir entre dos zonas.
    region = [transcript.region_index(s.start) for s in segs]

    candidates: list[Candidate] = []
    cid = 0
    for i in range(n):
        for j in range(i, n):
            if region[j] != region[i]:
                break
            start, end = segs[i].start, segs[j].end
            dur = end - start
            if dur > max_s:
                break
            if dur < min_s:
                continue
            words = float(pw[j + 1] - pw[i])
            speech = float(psp[j + 1] - psp[i])
            rate = words / speech if speech > 0 else 0.0
            minutes_norm = max(1.0, dur / 20.0)
            hook = any(s.hook for s in segs[i : j + 1] if s.start - start <= 4.0)
            features = {
                "energy": _energy_feature(z, start, end),
                "rate": float(np.clip((rate / global_rate - 0.9) / 0.6, 0, 1)) if global_rate else 0.0,
                "keywords": float(np.clip((pkw[j + 1] - pkw[i]) / minutes_norm, 0, 1)),
                "exclaim": float(np.clip((pex[j + 1] - pex[i]) / max(1.0, dur / 15.0), 0, 1)),
                "laugh": float(np.clip((pla[j + 1] - pla[i]) / 2.0, 0, 1)),
                "hook": 1.0 if hook else 0.0,
                "length": float(np.clip(1 - abs(dur - IDEAL_LEN_S) / IDEAL_LEN_S, 0, 1)),
                "silence": float(np.clip(1 - speech / dur, 0, 1)) if dur > 0 else 1.0,
            }
            found: list[str] = []
            for s in segs[i : j + 1]:
                found.extend(k for k in s.kw_found if k not in found)
            candidates.append(
                Candidate(
                    id=cid,
                    start=start,
                    end=end,
                    text=" ".join(s.text for s in segs[i : j + 1]),
                    score=score_features(features),
                    features=features,
                    keywords_found=found,
                )
            )
            cid += 1
    if not candidates:  # p. ej. segmentos muy largos: recurrimos a ventanas fijas
        return energy_only_candidates(z, transcript.duration, min_s=min_s, max_s=max_s, transcript=transcript)
    return candidates


def _in_regions(start: float, end: float, regions: list[tuple[float, float]] | None) -> bool:
    return not regions or any(a <= start and end <= b for a, b in regions)


def energy_only_candidates(
    z: np.ndarray,
    duration: float,
    *,
    min_s: float,
    max_s: float,
    transcript: Transcript | None = None,
    step_s: float = 5.0,
) -> list[Candidate]:
    length = min(max(min_s, IDEAL_LEN_S), max_s)
    if duration <= 0:
        duration = z.size * HOP_S
    if duration < min_s:
        length = duration
    out: list[Candidate] = []
    t, cid = 0.0, 0
    regions = transcript.regions if transcript else None
    while t + length <= duration + 1e-6 and length > 0:
        if not _in_regions(t, t + length, regions):
            t += step_s
            continue
        feats ={"energy": _energy_feature(z, t, t + length), "length": 1.0}
        text = transcript.text_between(t, t + length) if transcript else ""
        out.append(Candidate(id=cid, start=t, end=t + length, text=text, score=score_features(feats), features=feats))
        t += step_s
        cid += 1
    return out


def overlap_ratio(a: Candidate | Moment, b: Candidate | Moment) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    shortest = min(a.end - a.start, b.end - b.start)
    return inter / shortest if shortest > 0 else 0.0


def select_top(candidates: list[Candidate], k: int, max_overlap: float = 0.25) -> list[Candidate]:
    chosen: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: (c.score, -abs(c.duration - IDEAL_LEN_S)), reverse=True):
        if all(overlap_ratio(cand, c) <= max_overlap for c in chosen):
            chosen.append(cand)
        if len(chosen) >= k:
            break
    return chosen


def _format_ts(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


def heuristic_title(cand: Candidate) -> str:
    text = " ".join(cand.text.split())
    if not text:
        return f"Momento destacado {_format_ts(cand.start)}"
    first = re.split(r"(?<=[.!?¡¿])\s+", text)[0]
    if len(first) < 15:
        first = " ".join(text.split()[:12])
    if len(first) > 80:
        first = first[:77].rsplit(" ", 1)[0] + "..."
    return first[0].upper() + first[1:]


def heuristic_reason(cand: Candidate) -> str:
    f = cand.features
    parts: list[str] = []
    if f.get("energy", 0) > 0.5:
        parts.append("pico de volumen/emoción en el audio")
    if cand.keywords_found:
        parts.append("palabras clave: " + ", ".join(cand.keywords_found[:4]))
    if f.get("laugh", 0) > 0:
        parts.append("risas")
    if f.get("exclaim", 0) > 0.3:
        parts.append("muchas exclamaciones/preguntas")
    if f.get("rate", 0) > 0.5:
        parts.append("ritmo de habla acelerado")
    if f.get("hook", 0) > 0:
        parts.append("gancho en los primeros segundos")
    return "; ".join(parts) or "mejor puntuación heurística disponible"


def candidate_to_moment(cand: Candidate, default_hashtags: list[str], duration: float) -> Moment:
    # Solo palabras clave con entidad (>= 4 letras) se convierten en hashtag: "qué" o "gg" no aportan.
    tags = list(default_hashtags) + [
        f"#{k.replace(' ', '')}" for k in cand.keywords_found if len(k.replace(" ", "")) >= 4
    ][:2]
    return Moment(
        start=round(max(0.0, cand.start - 0.3), 2),
        end=round(min(duration or cand.end + 0.6, cand.end + 0.6), 2),
        score=round(cand.score, 3),
        reason=heuristic_reason(cand),
        title=heuristic_title(cand),
        hashtags=tags,
    )
