from __future__ import annotations

from clipper.config import Settings
from clipper.errors import ConfigError
from clipper.logs import get_logger
from clipper.publish.base import Publisher
from clipper.publish.dryrun import DryRunPublisher

log = get_logger(__name__)


def _real_publisher(platform: str, settings: Settings) -> Publisher:
    if platform == "youtube":
        from clipper.publish.youtube import YouTubePublisher

        return YouTubePublisher(settings)
    if platform == "tiktok":
        from clipper.publish.tiktok import TikTokPublisher

        return TikTokPublisher(settings)
    if platform == "instagram":
        from clipper.publish.instagram import InstagramPublisher

        return InstagramPublisher(settings)
    raise ConfigError(f"Plataforma no soportada: {platform}")


def get_publisher(platform: str, settings: Settings) -> Publisher:
    """Devuelve el publicador real o uno simulado si estamos en dry-run o faltan credenciales."""
    real = _real_publisher(platform, settings)
    if settings.publish_dry_run:
        return DryRunPublisher(platform, settings.published_dir, "CLIPPER_PUBLISH_DRY_RUN=true")
    if not real.is_configured():
        reason = f"sin credenciales: {real.missing_config_hint()}"
        log.warning("publish.fallback_dryrun", platform=platform, reason=reason)
        return DryRunPublisher(platform, settings.published_dir, reason)
    return real
