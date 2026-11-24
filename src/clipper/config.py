"""Configuración centralizada.

Todo se lee de variables de entorno con prefijo ``CLIPPER_`` y/o de un fichero ``.env``.
Nunca se guardan credenciales en el código: los secretos son ``SecretStr`` y solo se
leen del entorno o de ficheros de token en ``data/secrets``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Platform = Literal["youtube", "tiktok", "instagram"]
ALL_PLATFORMS: tuple[str, ...] = ("youtube", "tiktok", "instagram")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLIPPER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- General -----------------------------------------------------------------
    data_dir: Path = Path("data")
    database_url: str | None = None  # por defecto sqlite en data_dir
    log_level: str = "INFO"
    log_json: bool = True
    ffmpeg_bin: str | None = None
    keep_temp: bool = False

    # --- Ingesta ------------------------------------------------------------------
    ingest_max_height: int = 1080
    ingest_live_max_minutes: int = 240
    # Directos en el pipeline: cada N minutos el tramo grabado se transcribe/detecta/renderiza/publica
    # mientras sigue la grabación (misma calidad, -c copy). 0 = grabar todo y procesar al final.
    ingest_live_chunk_minutes: float = 30
    ingest_rate_limit: int | None = None  # bytes/s para yt-dlp (None = sin límite)
    # full: descarga el vídeo entero. sections: solo audio + tramos de vídeo de cada clip.
    # auto: "sections" para VODs remotos más largos que ingest_sections_min_s.
    ingest_mode: Literal["auto", "full", "sections"] = "auto"
    ingest_sections_min_s: float = 30 * 60
    ingest_section_pad_s: float = 8.0  # margen extra al bajar cada tramo (se alinea por audio)

    # --- Transcripción ------------------------------------------------------------
    whisper_model: str = "auto"  # auto: medium con GPU; en CPU base (<8 núcleos) o small
    whisper_device: Literal["auto", "cpu", "cuda"] = "auto"
    whisper_compute_type: str = "auto"  # auto -> int8 en CPU, float16 en CUDA
    whisper_language: str | None = "es"
    whisper_beam_size: int = 0  # 0 = auto: 5 con GPU, 1 (greedy, ~2x más rápido) en CPU
    whisper_vad: bool = True
    whisper_cpu_threads: int = 0  # 0 = todos los núcleos lógicos

    # full: transcribe todo el audio. hotspots: solo las zonas con más energía (mucho más rápido).
    # auto: "hotspots" si el audio dura más que transcribe_hotspots_min_s.
    transcribe_mode: Literal["auto", "full", "hotspots"] = "auto"
    transcribe_hotspots_min_s: float = 45 * 60
    hotspot_budget_s: float = 40 * 60  # audio total a transcribir en modo hotspots
    hotspot_region_s: float = 180.0  # duración de cada zona caliente

    # --- Detección ----------------------------------------------------------------
    detect_min_clip_s: float = 20.0
    detect_max_clip_s: float = 60.0
    detect_target_clips: int = 5
    detect_keywords: str = (
        "no puede ser,qué,increíble,madre mía,dios,jaja,jajaja,wtf,omg,brutal,"
        "flipante,locura,no me lo creo,ostia,hostia,vamos,gg,clip"
    )
    default_hashtags: str = "#shorts,#clips,#stream"

    llm_provider: Literal["none", "anthropic"] = "none"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_candidates: int = 15
    llm_fallbacks: bool = True  # fallback server-side ante rechazos del modelo
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "CLIPPER_ANTHROPIC_API_KEY")
    )

    # --- Render -------------------------------------------------------------------
    templates_dir: Path = Path("templates")
    render_template: str = "default"
    # Subtítulos karaoke por defecto. Se puede cambiar por vídeo (pipeline/panel) y por clip (re-render).
    subtitles: bool = True
    render_workers: int = 0  # 0 = automático según núcleos (x264 ya usa varios hilos por render)
    video_encoder: str = "libx264"  # h264_nvenc (NVIDIA), h264_qsv (Intel) o auto (la GPU que funcione)
    render_crf: int = 20
    render_preset: str = "veryfast"

    # --- Cola ---------------------------------------------------------------------
    job_max_attempts: int = 3
    worker_poll_interval_s: float = 2.0
    worker_stale_after_s: int = 3 * 3600

    # --- Publicación --------------------------------------------------------------
    publish_platforms: str = ""  # "youtube,tiktok,instagram"
    require_approval: bool = True
    publish_dry_run: bool = True  # fuerza simulación aunque haya credenciales

    youtube_client_secrets: Path | None = None
    youtube_token_file: Path | None = None
    youtube_privacy: Literal["private", "unlisted", "public"] = "private"
    youtube_category_id: str = "20"  # 20 = Gaming
    youtube_add_shorts_tag: bool = True

    tiktok_client_key: SecretStr | None = None
    tiktok_client_secret: SecretStr | None = None
    tiktok_token_file: Path | None = None
    tiktok_privacy_level: str = "SELF_ONLY"

    instagram_access_token: SecretStr | None = None
    instagram_user_id: str | None = None
    instagram_graph_version: str = "v24.0"
    instagram_poll_timeout_s: int = 600

    # --- Web ----------------------------------------------------------------------
    web_host: str = "127.0.0.1"
    web_port: int = 8000

    @field_validator("whisper_language", mode="before")
    @classmethod
    def _empty_language_is_auto(cls, v: object) -> object:
        if isinstance(v, str) and v.strip().lower() in {"", "auto", "none"}:
            return None
        return v

    # --- Rutas derivadas ----------------------------------------------------------
    @property
    def db_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'clipper.db').resolve().as_posix()}"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def moments_dir(self) -> Path:
        return self.data_dir / "moments"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def secrets_dir(self) -> Path:
        return self.data_dir / "secrets"

    @property
    def published_dir(self) -> Path:
        return self.data_dir / "published"

    @property
    def youtube_client_secrets_path(self) -> Path:
        return self.youtube_client_secrets or self.secrets_dir / "youtube_client_secret.json"

    @property
    def youtube_token_path(self) -> Path:
        return self.youtube_token_file or self.secrets_dir / "youtube_token.json"

    @property
    def tiktok_token_path(self) -> Path:
        return self.tiktok_token_file or self.secrets_dir / "tiktok_token.json"

    @property
    def keyword_list(self) -> list[str]:
        return [k.strip().lower() for k in self.detect_keywords.split(",") if k.strip()]

    @property
    def hashtag_list(self) -> list[str]:
        return [h.strip() for h in self.default_hashtags.split(",") if h.strip()]

    @property
    def platform_list(self) -> list[str]:
        items = [p.strip().lower() for p in self.publish_platforms.split(",") if p.strip()]
        unknown = [p for p in items if p not in ALL_PLATFORMS]
        if unknown:
            raise ValueError(f"Plataformas desconocidas en CLIPPER_PUBLISH_PLATFORMS: {unknown}")
        return items

    @property
    def effective_render_workers(self) -> int:
        if self.render_workers > 0:
            return self.render_workers
        return max(1, min(4, (os.cpu_count() or 2) // 4))

    @property
    def effective_cpu_threads(self) -> int:
        return self.whisper_cpu_threads if self.whisper_cpu_threads > 0 else (os.cpu_count() or 4)

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.videos_dir,
            self.audio_dir,
            self.transcripts_dir,
            self.moments_dir,
            self.clips_dir,
            self.tmp_dir,
            self.secrets_dir,
            self.published_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
