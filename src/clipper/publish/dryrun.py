"""Publicador simulado: no llama a ninguna API, deja un manifiesto JSON auditable."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from clipper.logs import get_logger
from clipper.publish.base import Publisher, PublishRequest, PublishResult

log = get_logger(__name__)


class DryRunPublisher(Publisher):
    def __init__(self, platform: str, out_dir: Path, reason: str) -> None:
        self.name = platform
        self.out_dir = out_dir
        self.reason = reason

    def is_configured(self) -> bool:
        return True

    def publish(self, request: PublishRequest) -> PublishResult:
        target = self.out_dir / self.name
        target.mkdir(parents=True, exist_ok=True)
        manifest = target / f"{request.clip_id}.json"
        payload = {
            "simulated": True,
            "reason": self.reason,
            "platform": self.name,
            "clip_id": request.clip_id,
            "video_path": str(request.video_path),
            "title": request.title,
            "caption": request.caption,
            "hashtags": request.hashtags,
            "privacy": request.privacy,
            "at": datetime.now(UTC).isoformat(),
        }
        manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("publish.simulated", platform=self.name, clip_id=request.clip_id, reason=self.reason)
        return PublishResult(
            platform=self.name,
            status="simulated",
            remote_id=f"dryrun-{request.clip_id}",
            url=manifest.resolve().as_uri(),
            raw=payload,
        )
