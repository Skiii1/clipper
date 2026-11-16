"""Re-ranking opcional con un LLM (Claude vía SDK oficial ``anthropic``).

El LLM NO ve el vídeo completo: recibe los mejores candidatos heurísticos con su texto y
timestamps, y devuelve JSON con un esquema estricto (structured outputs). La salida se
valida otra vez con Pydantic y se recorta a los límites del candidato y de duración.
Si algo falla, el detector vuelve a las heurísticas: el LLM nunca bloquea el pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from clipper.config import Settings
from clipper.detect.heuristics import Candidate, overlap_ratio
from clipper.errors import DetectionError
from clipper.logs import get_logger
from clipper.models import Moment

log = get_logger(__name__)

# Modelos que aceptan el parámetro server-side ``fallbacks="default"``.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "score": {"type": "number"},
                    "reason": {"type": "string"},
                    "title": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["candidate_id", "start", "end", "score", "reason", "title", "hashtags"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["moments"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Eres editor de vídeo especializado en clips verticales (Shorts, TikTok, Reels) a partir de directos.
Recibirás fragmentos candidatos de la transcripción de un directo con timestamps absolutos en segundos y una puntuación heurística previa.
Tu tarea: elegir los fragmentos con más potencial viral (gancho fuerte en los 3 primeros segundos, emoción, humor, sorpresa, frase citable, historia que se entiende sin contexto) y descartar los aburridos o que necesitan demasiado contexto.
Reglas:
- Usa solo candidate_id existentes. Puedes ajustar start/end como máximo 5 s fuera de los límites del candidato para empezar en el gancho y terminar tras el remate.
- Respeta la duración mínima y máxima indicadas.
- score entre 0 y 1 (tu confianza en que el clip funcione).
- title: corto (máx. 80 caracteres), atractivo, en el idioma de la transcripción, sin comillas ni clickbait engañoso.
- reason: una frase explicando por qué funciona.
- hashtags: 3 a 6, relevantes, con #.
Devuelve los momentos ordenados de mejor a peor."""


class LLMMoment(BaseModel):
    candidate_id: int
    start: float
    end: float
    score: float
    reason: str
    title: str
    hashtags: list[str]


class LLMResponse(BaseModel):
    moments: list[LLMMoment]


class LLMRanker(Protocol):
    def rank(
        self,
        candidates: list[Candidate],
        *,
        max_moments: int,
        min_s: float,
        max_s: float,
        duration: float,
    ) -> list[Moment]: ...


def _fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}"


def build_user_prompt(candidates: list[Candidate], *, max_moments: int, min_s: float, max_s: float) -> str:
    blocks = []
    for c in candidates:
        text = " ".join(c.text.split())
        if len(text) > 1500:
            text = text[:1500] + " [...]"
        blocks.append(
            f"<candidate id=\"{c.id}\" start=\"{c.start:.2f}\" end=\"{c.end:.2f}\" "
            f"dur=\"{c.duration:.1f}s\" ({_fmt(c.start)}-{_fmt(c.end)}) heuristic_score=\"{c.score:.2f}\">\n"
            f"{text}\n</candidate>"
        )
    return (
        f"Elige como máximo {max_moments} momentos. Duración de cada clip: entre {min_s:.0f} y {max_s:.0f} segundos.\n\n"
        + "\n\n".join(blocks)
    )


def postprocess(
    raw: LLMResponse,
    candidates: list[Candidate],
    *,
    max_moments: int,
    min_s: float,
    max_s: float,
    duration: float,
    slack_s: float = 5.0,
) -> list[Moment]:
    by_id = {c.id: c for c in candidates}
    out: list[Moment] = []
    for item in raw.moments:
        cand = by_id.get(item.candidate_id)
        if cand is None:
            log.warning("llm.unknown_candidate", candidate_id=item.candidate_id)
            continue
        start = min(max(item.start, cand.start - slack_s, 0.0), cand.end)
        end = max(min(item.end, cand.end + slack_s), start)
        if duration > 0:
            end = min(end, duration)
        if end - start < min_s:
            end = min(start + min_s, duration if duration > 0 else start + min_s)
            start = max(0.0, min(start, end - min_s))
        if end - start > max_s:
            end = start + max_s
        try:
            moment = Moment(
                start=round(start, 2),
                end=round(end, 2),
                score=float(min(max(item.score, 0.0), 1.0)),
                reason=item.reason.strip() or "seleccionado por el LLM",
                title=item.title.strip() or cand.text[:80] or "Clip",
                hashtags=item.hashtags,
            )
        except ValidationError as exc:
            log.warning("llm.invalid_moment", candidate_id=item.candidate_id, error=str(exc))
            continue
        if all(overlap_ratio(moment, m) <= 0.25 for m in out):
            out.append(moment)
        if len(out) >= max_moments:
            break
    return out


class AnthropicRanker:
    def __init__(self, settings: Settings) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise DetectionError("El paquete 'anthropic' no está instalado", retryable=False) from exc
        self._anthropic = anthropic
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        # Sin clave explícita el SDK resuelve credenciales del entorno (ANTHROPIC_API_KEY, perfiles...).
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.model = settings.llm_model
        self.effort = settings.llm_effort
        self.use_fallbacks = settings.llm_fallbacks and self.model in _FALLBACK_MODELS

    def _call(self, user_prompt: str) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
            },
        }
        if self.use_fallbacks:
            return self.client.beta.messages.create(**kwargs, betas=[_FALLBACK_BETA], fallbacks="default")
        return self.client.messages.create(**kwargs)

    def rank(
        self,
        candidates: list[Candidate],
        *,
        max_moments: int,
        min_s: float,
        max_s: float,
        duration: float,
    ) -> list[Moment]:
        a = self._anthropic
        prompt = build_user_prompt(candidates, max_moments=max_moments, min_s=min_s, max_s=max_s)
        try:
            response = self._call(prompt)
        except a.RateLimitError as exc:
            raise DetectionError(f"LLM rate limit: {exc}") from exc
        except a.BadRequestError as exc:
            raise DetectionError(f"Petición inválida al LLM: {exc}", retryable=False) from exc
        except a.AuthenticationError as exc:
            raise DetectionError("Credenciales de Anthropic inválidas o ausentes", retryable=False) from exc
        except a.APIStatusError as exc:
            raise DetectionError(f"Error de la API de Anthropic ({exc.status_code}): {exc}") from exc
        except a.APIConnectionError as exc:
            raise DetectionError(f"Sin conexión con la API de Anthropic: {exc}") from exc

        if response.stop_reason == "refusal":
            raise DetectionError("El modelo rechazó la petición", retryable=False)
        if response.stop_reason == "max_tokens":
            raise DetectionError("Respuesta del LLM truncada (max_tokens)")
        text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
        if not text:
            raise DetectionError("El LLM no devolvió texto")
        try:
            parsed = LLMResponse.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DetectionError(f"JSON del LLM inválido: {exc}", retryable=False) from exc
        usage = getattr(response, "usage", None)
        log.info(
            "llm.ranked",
            model=getattr(response, "model", self.model),
            returned=len(parsed.moments),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )
        return postprocess(
            parsed, candidates, max_moments=max_moments, min_s=min_s, max_s=max_s, duration=duration
        )


def get_ranker(settings: Settings) -> LLMRanker | None:
    if settings.llm_provider == "anthropic":
        return AnthropicRanker(settings)
    return None
