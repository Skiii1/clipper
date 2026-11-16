"""TikTok Content Posting API (Direct Post, ``FILE_UPLOAD``).

Endpoints usados (developers.tiktok.com, revisados 2026-11):
- POST /v2/post/publish/creator_info/query/   -> opciones de privacidad permitidas, duración máx.
- POST /v2/post/publish/video/init/            -> publish_id + upload_url (válida 1 h)
- PUT  upload_url (Content-Range por trozos)   -> 206 parcial / 201 completo
- POST /v2/post/publish/status/fetch/          -> PROCESSING_UPLOAD | PUBLISH_COMPLETE | FAILED
- POST /v2/oauth/token/                        -> refresh del access token (los refresh tokens rotan)

Limitaciones:
- Apps NO auditadas solo pueden publicar en privado (SELF_ONLY); hace falta pasar la auditoría.
- Rate limit de init: 6 peticiones/min por token. Scope requerido: ``video.publish``.
- Trozos: 5-64 MB (el último hasta 128 MB); < 5 MB o <= 64 MB se puede subir en uno.
- Las directrices de UX de TikTok exigen que el usuario vea/confirme los ajustes antes de publicar:
  el modo de aprobación humana del panel cubre parte de esto, revisa los requisitos para la auditoría.
- Los parámetros exactos del refresh (client_key / client_secret) difieren entre páginas de la
  documentación: verifícalo con tu app antes de producción.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from clipper.config import Settings
from clipper.errors import PublishError
from clipper.logs import get_logger
from clipper.publish.base import Publisher, PublishRequest, PublishResult

log = get_logger(__name__)

API = "https://open.tiktokapis.com"
AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
MB = 1024 * 1024
MIN_CHUNK, MAX_CHUNK = 5 * MB, 64 * MB
DEFAULT_CHUNK = 10 * MB


def plan_chunks(size: int, chunk_size: int = DEFAULT_CHUNK) -> tuple[int, int]:
    """Devuelve (chunk_size, total_chunk_count) según la guía de transferencia de TikTok."""
    if size <= 0:
        raise ValueError("Tamaño de archivo inválido")
    if size <= MAX_CHUNK:  # incluye < 5 MB: un único trozo con chunk_size = tamaño total
        return size, 1
    chunk_size = min(max(chunk_size, MIN_CHUNK), MAX_CHUNK)
    count = size // chunk_size  # redondeo hacia abajo; el resto va en el último trozo
    return chunk_size, count


def chunk_ranges(size: int, chunk_size: int, count: int) -> list[tuple[int, int]]:
    ranges = []
    for i in range(count):
        first = i * chunk_size
        last = size - 1 if i == count - 1 else first + chunk_size - 1
        ranges.append((first, last))
    return ranges


class TikTokPublisher(Publisher):
    name = "tiktok"

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0))

    # --- Tokens -------------------------------------------------------------------------
    @property
    def token_path(self) -> Path:
        return self.settings.tiktok_token_path

    def is_configured(self) -> bool:
        return self.token_path.is_file() and self.settings.tiktok_client_key is not None

    def missing_config_hint(self) -> str:
        return "define CLIPPER_TIKTOK_CLIENT_KEY/SECRET y ejecuta `clipper auth tiktok`"

    def _load_token(self) -> dict[str, Any]:
        try:
            return json.loads(self.token_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PublishError(f"No se pudo leer {self.token_path}: {exc}", retryable=False) from exc

    def _save_token(self, data: dict[str, Any]) -> None:
        now = time.time()
        data["expires_at"] = now + float(data.get("expires_in", 0))
        data["refresh_expires_at"] = now + float(data.get("refresh_expires_in", 0))
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(json.dumps(data), encoding="utf-8")

    def _token_request(self, form: dict[str, str]) -> dict[str, Any]:
        resp = self.http.post(
            f"{API}/v2/oauth/token/",
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        data = resp.json() if resp.content else {}
        if resp.status_code != 200 or "access_token" not in data:
            raise PublishError(f"TikTok OAuth falló ({resp.status_code}): {data}", retryable=False)
        return data

    def _access_token(self) -> str:
        token = self._load_token()
        if time.time() < float(token.get("expires_at", 0)) - 120:
            return token["access_token"]
        key, secret = self.settings.tiktok_client_key, self.settings.tiktok_client_secret
        if not (key and secret and token.get("refresh_token")):
            raise PublishError("Token de TikTok caducado y sin datos para refrescarlo", retryable=False)
        log.info("tiktok.token.refresh")
        fresh = self._token_request(
            {
                "client_key": key.get_secret_value(),
                "client_secret": secret.get_secret_value(),
                "grant_type": "refresh_token",
                "refresh_token": token["refresh_token"],
            }
        )
        self._save_token(fresh)  # el refresh token rota: hay que guardar el nuevo
        return fresh["access_token"]

    def authorization_url(self, redirect_uri: str, state: str, code_challenge: str | None = None) -> str:
        key = self.settings.tiktok_client_key
        if key is None:
            raise PublishError("Falta CLIPPER_TIKTOK_CLIENT_KEY", retryable=False)
        params = {
            "client_key": key.get_secret_value(),
            "scope": "user.info.basic,video.publish",
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "state": state,
        }
        if code_challenge:
            params.update({"code_challenge": code_challenge, "code_challenge_method": "S256"})
        return str(httpx.URL(AUTH_URL, params=params))

    def exchange_code(self, code: str, redirect_uri: str, code_verifier: str | None = None) -> None:
        key, secret = self.settings.tiktok_client_key, self.settings.tiktok_client_secret
        if not (key and secret):
            raise PublishError("Faltan CLIPPER_TIKTOK_CLIENT_KEY / CLIPPER_TIKTOK_CLIENT_SECRET", retryable=False)
        form = {
            "client_key": key.get_secret_value(),
            "client_secret": secret.get_secret_value(),
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        }
        if code_verifier:
            form["code_verifier"] = code_verifier
        self._save_token(self._token_request(form))

    # --- API ----------------------------------------------------------------------------
    def _post(self, path: str, token: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = self.http.post(
            f"{API}{path}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"},
            json=body,
        )
        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text[:500]}
        code = (data.get("error") or {}).get("code", "ok") if isinstance(data, dict) else "unknown"
        if resp.status_code >= 500 or resp.status_code == 429:
            raise PublishError(f"TikTok {path} HTTP {resp.status_code}: {data}", retryable=True)
        if resp.status_code != 200 or code != "ok":
            raise PublishError(f"TikTok {path} error {resp.status_code}/{code}: {data}", retryable=False)
        return data.get("data", {})

    def publish(self, request: PublishRequest) -> PublishResult:
        token = self._access_token()
        creator = self._post("/v2/post/publish/creator_info/query/", token, {})
        privacy = request.privacy or self.settings.tiktok_privacy_level
        options = creator.get("privacy_level_options") or []
        if options and privacy not in options:
            raise PublishError(
                f"privacy_level {privacy!r} no permitido para esta cuenta; opciones: {options}", retryable=False
            )

        size = request.video_path.stat().st_size
        chunk_size, count = plan_chunks(size)
        init = self._post(
            "/v2/post/publish/video/init/",
            token,
            {
                "post_info": {
                    "title": request.caption[:2200],
                    "privacy_level": privacy,
                    "disable_duet": bool(creator.get("duet_disabled", False)),
                    "disable_stitch": bool(creator.get("stitch_disabled", False)),
                    "disable_comment": bool(creator.get("comment_disabled", False)),
                    "video_cover_timestamp_ms": 1000,
                    "brand_content_toggle": False,
                    "brand_organic_toggle": False,
                },
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": size,
                    "chunk_size": chunk_size,
                    "total_chunk_count": count,
                },
            },
        )
        publish_id, upload_url = init.get("publish_id"), init.get("upload_url")
        if not publish_id or not upload_url:
            raise PublishError(f"Respuesta de init inesperada: {init}")

        with request.video_path.open("rb") as fh:
            for first, last in chunk_ranges(size, chunk_size, count):
                fh.seek(first)
                body = fh.read(last - first + 1)
                for attempt in range(4):
                    resp = self.http.put(
                        upload_url,
                        content=body,
                        headers={
                            "Content-Type": "video/mp4",
                            "Content-Length": str(len(body)),
                            "Content-Range": f"bytes {first}-{last}/{size}",
                        },
                        timeout=httpx.Timeout(300.0, connect=15.0),
                    )
                    if resp.status_code in (200, 201, 206):
                        break
                    if resp.status_code >= 500 and attempt < 3:
                        time.sleep(2 ** (attempt + 1))
                        continue
                    raise PublishError(f"Subida de trozo falló HTTP {resp.status_code}: {resp.text[:300]}")
                log.info("tiktok.upload.chunk", first=first, last=last, total=size)

        status = "PROCESSING_UPLOAD"
        deadline = time.time() + 600
        data: dict[str, Any] = {}
        while time.time() < deadline:
            time.sleep(5)  # status/fetch: 30 req/min por token
            data = self._post("/v2/post/publish/status/fetch/", token, {"publish_id": publish_id})
            status = data.get("status", "")
            if status in {"PUBLISH_COMPLETE", "FAILED", "SEND_TO_USER_INBOX"}:
                break
        if status == "FAILED":
            raise PublishError(f"TikTok rechazó la publicación: {data}", retryable=False)
        done = status in {"PUBLISH_COMPLETE", "SEND_TO_USER_INBOX"}
        post_ids = data.get("publicaly_available_post_id") or data.get("publicly_available_post_id") or []
        return PublishResult(
            platform=self.name,
            status="published" if done else "processing",
            remote_id=str(post_ids[0]) if post_ids else publish_id,
            url=None,
            raw={"publish_id": publish_id, "status": status, "privacy_level": privacy},
        )
