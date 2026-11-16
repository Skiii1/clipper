"""YouTube Data API v3 (``videos.insert``) con OAuth 2.0 de aplicación instalada.

Limitaciones conocidas (verifícalas en la consola de Google Cloud):
- Proyectos de API no verificados creados después del 28/07/2020: los vídeos subidos quedan
  restringidos a privado hasta pasar la auditoría de YouTube.
- ``videos.insert`` consume cuota diaria del proyecto; consulta el coste actual en la tabla
  de cuotas de la Data API (las fuentes discrepan, no lo damos por fijo).
- Un vídeo vertical corto se clasifica como Short automáticamente; ``#Shorts`` es opcional.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from clipper.config import Settings
from clipper.errors import ConfigError, PublishError
from clipper.logs import get_logger
from clipper.publish.base import Publisher, PublishRequest, PublishResult

log = get_logger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
RETRIABLE_STATUS = {500, 502, 503, 504}
MAX_CHUNK_RETRIES = 6


def _load_credentials(token_path: Path) -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not token_path.is_file():
        return None
    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def authorize_interactive(settings: Settings, *, port: int = 8765, open_browser: bool = True,
                          bind_addr: str | None = None) -> Path:
    """Flujo OAuth en el navegador; guarda el token (con refresh_token) en data/secrets."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    secrets = settings.youtube_client_secrets_path
    if not secrets.is_file():
        raise ConfigError(
            f"Falta {secrets}. Descarga el JSON de cliente OAuth (tipo 'Aplicación de escritorio') "
            "desde Google Cloud Console y guárdalo ahí o define CLIPPER_YOUTUBE_CLIENT_SECRETS."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(secrets), SCOPES)
    kwargs: dict[str, Any] = {"port": port, "open_browser": open_browser}
    if bind_addr:
        kwargs["bind_addr"] = bind_addr
    creds = flow.run_local_server(**kwargs)
    token = settings.youtube_token_path
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text(creds.to_json(), encoding="utf-8")
    return token


class YouTubePublisher(Publisher):
    name = "youtube"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_configured(self) -> bool:
        return self.settings.youtube_token_path.is_file()

    def missing_config_hint(self) -> str:
        return "ejecuta `clipper auth youtube` para crear data/secrets/youtube_token.json"

    def _client(self) -> Any:
        from googleapiclient.discovery import build

        creds = _load_credentials(self.settings.youtube_token_path)
        if creds is None or not creds.valid:
            raise PublishError("Token de YouTube ausente o inválido; ejecuta `clipper auth youtube`", retryable=False)
        return build("youtube", "v3", credentials=creds, cache_discovery=False)

    def publish(self, request: PublishRequest) -> PublishResult:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        title = request.title[:100]
        if self.settings.youtube_add_shorts_tag and "#shorts" not in title.lower() and len(title) <= 92:
            title = f"{title} #Shorts"
        body = {
            "snippet": {
                "title": title,
                "description": request.caption[:5000],
                "tags": [h.lstrip("#") for h in request.hashtags][:15],
                "categoryId": self.settings.youtube_category_id,
            },
            "status": {
                "privacyStatus": request.privacy or self.settings.youtube_privacy,
                "selfDeclaredMadeForKids": False,
            },
        }
        media = MediaFileUpload(str(request.video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024,
                                resumable=True)
        insert = self._client().videos().insert(part="snippet,status", body=body, media_body=media)

        response = None
        retries = 0
        while response is None:
            try:
                status, response = insert.next_chunk()
                if status:
                    log.info("youtube.upload.progress", percent=int(status.progress() * 100))
            except HttpError as exc:
                code = exc.resp.status if exc.resp is not None else 0
                if code in RETRIABLE_STATUS and retries < MAX_CHUNK_RETRIES:
                    retries += 1
                    sleep = min(60, 2**retries) + random.random()
                    log.warning("youtube.upload.retry", status=code, sleep=round(sleep, 1))
                    time.sleep(sleep)
                    continue
                reason = str(exc)
                retryable = code in RETRIABLE_STATUS or code == 429
                if "quotaExceeded" in reason or "uploadLimitExceeded" in reason:
                    retryable = False
                raise PublishError(f"YouTube HTTP {code}: {reason}", retryable=retryable) from exc

        video_id = response.get("id")
        if not video_id:
            raise PublishError(f"Respuesta inesperada de YouTube: {response}")
        return PublishResult(
            platform=self.name,
            status="published",
            remote_id=video_id,
            url=f"https://www.youtube.com/shorts/{video_id}",
            raw={"status": response.get("status", {})},
        )
