"""Instagram Reels vía Instagram Graph API (variante con Facebook Login, host graph.facebook.com).

Flujo (documentación de Meta "Content Publishing", revisada 2026-11):
1. POST /{ig-user-id}/media  media_type=REELS, upload_type=resumable, caption  -> container id
2. POST https://rupload.facebook.com/ig-api-upload/{version}/{container-id}
      headers: Authorization: OAuth <token>, offset: 0, file_size: <bytes>; cuerpo = binario
3. GET  /{container-id}?fields=status_code  hasta FINISHED (ERROR / EXPIRED = fallo)
4. POST /{ig-user-id}/media_publish  creation_id=<container-id>

Requisitos y límites:
- Cuenta profesional (Business/Creator); permisos instagram_basic + instagram_content_publish
  (y pages_read_engagement con Facebook Login). La subida resumable exige Facebook Login for Business.
- Límite de publicaciones por API en 24 h: la documentación muestra 100 y 50 en secciones distintas;
  consulta GET /{ig-user-id}/content_publishing_limit antes de depender de un número.
- ``CLIPPER_INSTAGRAM_GRAPH_VERSION`` debe ser una versión vigente de la Graph API.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from clipper.config import Settings
from clipper.errors import PublishError
from clipper.logs import get_logger
from clipper.publish.base import Publisher, PublishRequest, PublishResult

log = get_logger(__name__)

GRAPH = "https://graph.facebook.com"
RUPLOAD = "https://rupload.facebook.com/ig-api-upload"


class InstagramPublisher(Publisher):
    name = "instagram"

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0))

    def is_configured(self) -> bool:
        return bool(self.settings.instagram_access_token and self.settings.instagram_user_id)

    def missing_config_hint(self) -> str:
        return "define CLIPPER_INSTAGRAM_ACCESS_TOKEN y CLIPPER_INSTAGRAM_USER_ID"

    @property
    def _token(self) -> str:
        assert self.settings.instagram_access_token is not None
        return self.settings.instagram_access_token.get_secret_value()

    def _url(self, path: str) -> str:
        return f"{GRAPH}/{self.settings.instagram_graph_version}/{path.lstrip('/')}"

    def _check(self, resp: httpx.Response, what: str) -> dict[str, Any]:
        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text[:500]}
        if resp.status_code >= 400 or (isinstance(data, dict) and "error" in data):
            err = data.get("error", {}) if isinstance(data, dict) else {}
            retryable = resp.status_code >= 500 or bool(err.get("is_transient"))
            raise PublishError(f"Instagram {what} HTTP {resp.status_code}: {err or data}", retryable=retryable)
        return data

    def publish(self, request: PublishRequest) -> PublishResult:
        ig_user = self.settings.instagram_user_id
        version = self.settings.instagram_graph_version
        container = self._check(
            self.http.post(
                self._url(f"{ig_user}/media"),
                data={
                    "media_type": "REELS",
                    "upload_type": "resumable",
                    "caption": request.caption[:2200],
                    "share_to_feed": "true",
                    "access_token": self._token,
                },
            ),
            "crear contenedor",
        )
        container_id = container.get("id")
        if not container_id:
            raise PublishError(f"Respuesta inesperada al crear contenedor: {container}")

        size = request.video_path.stat().st_size
        with request.video_path.open("rb") as fh:
            upload = self.http.post(
                f"{RUPLOAD}/{version}/{container_id}",
                headers={"Authorization": f"OAuth {self._token}", "offset": "0", "file_size": str(size)},
                content=fh.read(),  # los clips son pequeños (decenas de MB)
                timeout=httpx.Timeout(600.0, connect=15.0),
            )
        up = self._check(upload, "subida")
        if not up.get("success", True):
            raise PublishError(f"Subida rechazada: {up}")

        deadline = time.time() + self.settings.instagram_poll_timeout_s
        status = "IN_PROGRESS"
        while time.time() < deadline:
            time.sleep(20)
            info = self._check(
                self.http.get(
                    self._url(container_id), params={"fields": "status_code,status", "access_token": self._token}
                ),
                "estado del contenedor",
            )
            status = info.get("status_code", "")
            log.info("instagram.container.status", container=container_id, status=status)
            if status in {"FINISHED", "ERROR", "EXPIRED"}:
                break
        if status != "FINISHED":
            raise PublishError(
                f"El contenedor {container_id} no quedó listo (estado {status})", retryable=status == "IN_PROGRESS"
            )

        published = self._check(
            self.http.post(
                self._url(f"{ig_user}/media_publish"),
                data={"creation_id": container_id, "access_token": self._token},
            ),
            "media_publish",
        )
        media_id = published.get("id")
        permalink = None
        try:
            permalink = self._check(
                self.http.get(self._url(str(media_id)), params={"fields": "permalink", "access_token": self._token}),
                "permalink",
            ).get("permalink")
        except PublishError as exc:
            log.warning("instagram.permalink_failed", error=str(exc))
        return PublishResult(
            platform=self.name,
            status="published",
            remote_id=str(media_id),
            url=permalink,
            raw={"container_id": container_id},
        )
