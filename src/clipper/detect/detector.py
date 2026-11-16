from __future__ import annotations

from pathlib import Path

from clipper.config import Settings, get_settings
from clipper.detect.heuristics import build_candidates, candidate_to_moment, select_top
from clipper.detect.llm import LLMRanker, get_ranker
from clipper.detect.signals import audio_energy_profile
from clipper.errors import DetectionError
from clipper.logs import get_logger
from clipper.models import MomentList, Transcript

log = get_logger(__name__)


def detect_moments(
    video_id: str,
    transcript: Transcript,
    wav_path: Path | None,
    *,
    settings: Settings | None = None,
    target_clips: int | None = None,
    ranker: LLMRanker | None | bool = True,
) -> MomentList:
    """Devuelve los mejores momentos como ``MomentList`` validada.

    ``ranker=True`` usa el proveedor configurado; ``None``/``False`` fuerza heurísticas.
    """
    settings = settings or get_settings()
    k = target_clips or settings.detect_target_clips
    energy = audio_energy_profile(wav_path) if wav_path and wav_path.exists() else None
    duration = transcript.duration or (len(energy) * 0.5 if energy is not None else 0.0)

    candidates = build_candidates(
        transcript,
        energy,
        min_s=settings.detect_min_clip_s,
        max_s=settings.detect_max_clip_s,
        keywords=settings.keyword_list,
    )
    if not candidates:
        raise DetectionError(
            f"No hay candidatos: el vídeo dura {duration:.0f}s y el mínimo por clip es "
            f"{settings.detect_min_clip_s:.0f}s",
            retryable=False,
        )
    log.info("detect.candidates", video_id=video_id, count=len(candidates))

    active_ranker = get_ranker(settings) if ranker is True else (ranker or None)
    if active_ranker is not None:
        shortlist = select_top(candidates, max(settings.llm_max_candidates, k), max_overlap=0.5)
        try:
            moments = active_ranker.rank(
                shortlist,
                max_moments=k,
                min_s=settings.detect_min_clip_s,
                max_s=settings.detect_max_clip_s,
                duration=duration,
            )
            if moments:
                return MomentList(video_id=video_id, source="llm", moments=moments)
            log.warning("detect.llm_empty", video_id=video_id)
        except DetectionError as exc:
            log.warning("detect.llm_failed_fallback_heuristics", video_id=video_id, error=str(exc))

    top = select_top(candidates, k)
    moments = [candidate_to_moment(c, settings.hashtag_list, duration) for c in top]
    return MomentList(video_id=video_id, source="heuristic", moments=moments)
