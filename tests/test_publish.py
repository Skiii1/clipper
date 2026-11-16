import json
from pathlib import Path

import httpx
import pytest

from clipper.publish.base import PublishRequest
from clipper.publish.dryrun import DryRunPublisher
from clipper.publish.registry import get_publisher
from clipper.publish.tiktok import MB, TikTokPublisher, chunk_ranges, plan_chunks
from tests.conftest import reload_settings


def test_registry_dry_run_by_default(settings) -> None:
    for platform in ("youtube", "tiktok", "instagram"):
        assert isinstance(get_publisher(platform, settings), DryRunPublisher)


def test_registry_falls_back_without_credentials(settings, monkeypatch) -> None:
    monkeypatch.setenv("CLIPPER_PUBLISH_DRY_RUN", "false")
    s = reload_settings()
    pub = get_publisher("youtube", s)
    assert isinstance(pub, DryRunPublisher) and "sin credenciales" in pub.reason


def test_dryrun_writes_manifest(settings, tmp_path: Path) -> None:
    video = tmp_path / "c.mp4"
    video.write_bytes(b"x")
    res = DryRunPublisher("tiktok", settings.published_dir, "test").publish(
        PublishRequest(clip_id="c1", video_path=video, title="Hola", hashtags=["#a"])
    )
    assert res.simulated and res.status == "simulated"
    manifest = json.loads((settings.published_dir / "tiktok" / "c1.json").read_text(encoding="utf-8"))
    assert manifest["caption"].startswith("Hola") and manifest["simulated"] is True


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (3 * MB, (3 * MB, 1)),               # < 5 MB: un trozo
        (64 * MB, (64 * MB, 1)),             # <= 64 MB: un trozo
        (50_000_123 + 64 * MB, (10 * MB, (50_000_123 + 64 * MB) // (10 * MB))),
    ],
)
def test_tiktok_chunk_plan(size: int, expected: tuple[int, int]) -> None:
    assert plan_chunks(size) == expected


def test_tiktok_chunk_ranges_cover_file() -> None:
    size = 150 * MB + 123
    cs, n = plan_chunks(size)
    ranges = chunk_ranges(size, cs, n)
    assert ranges[0][0] == 0 and ranges[-1][1] == size - 1
    assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:], strict=False))
    assert ranges[-1][1] - ranges[-1][0] + 1 <= 128 * MB


def test_tiktok_publish_flow_with_mock_transport(settings, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CLIPPER_TIKTOK_CLIENT_KEY", "k")
    monkeypatch.setenv("CLIPPER_TIKTOK_CLIENT_SECRET", "s")
    monkeypatch.setattr("clipper.publish.tiktok.time.sleep", lambda *_: None)
    s = reload_settings()
    s.tiktok_token_path.write_text(json.dumps({"access_token": "tok", "expires_at": 9e12}), encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        assert request.headers.get("authorization", "Bearer tok") == "Bearer tok"
        if request.url.path.endswith("creator_info/query/"):
            return httpx.Response(200, json={"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}})
        if request.url.path.endswith("video/init/"):
            body = json.loads(request.content)
            assert body["source_info"]["total_chunk_count"] == 1
            return httpx.Response(200, json={"data": {"publish_id": "p1", "upload_url": "https://upload.example/u"},
                                             "error": {"code": "ok"}})
        if request.method == "PUT":
            assert request.headers["content-range"] == "bytes 0-9/10"
            return httpx.Response(201)
        if request.url.path.endswith("status/fetch/"):
            return httpx.Response(200, json={"data": {"status": "PUBLISH_COMPLETE"}, "error": {"code": "ok"}})
        return httpx.Response(404)

    video = tmp_path / "c.mp4"
    video.write_bytes(b"0123456789")
    pub = TikTokPublisher(s, client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = pub.publish(PublishRequest(clip_id="c", video_path=video, title="t", hashtags=["#x"]))
    assert result.status == "published" and result.raw["publish_id"] == "p1"
    assert calls[0].endswith("creator_info/query/") and calls[2].startswith("PUT")


def test_tiktok_rejects_privacy_not_allowed(settings, monkeypatch, tmp_path: Path) -> None:
    from clipper.errors import PublishError

    monkeypatch.setenv("CLIPPER_TIKTOK_CLIENT_KEY", "k")
    monkeypatch.setenv("CLIPPER_TIKTOK_PRIVACY_LEVEL", "PUBLIC_TO_EVERYONE")
    s = reload_settings()
    s.tiktok_token_path.write_text(json.dumps({"access_token": "tok", "expires_at": 9e12}), encoding="utf-8")
    transport = httpx.MockTransport(lambda r: httpx.Response(
        200, json={"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}}))
    video = tmp_path / "c.mp4"
    video.write_bytes(b"x")
    with pytest.raises(PublishError) as exc:
        TikTokPublisher(s, client=httpx.Client(transport=transport)).publish(
            PublishRequest(clip_id="c", video_path=video, title="t", hashtags=[]))
    assert exc.value.retryable is False
