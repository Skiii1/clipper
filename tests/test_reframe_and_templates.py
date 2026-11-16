from pathlib import Path

import pytest

from clipper.errors import ConfigError
from clipper.render.reframe import build_video_filter
from clipper.render.renderer import build_ffmpeg_args, encoder_args
from clipper.render.templates import Layout, RenderTemplate, load_template
from tests.conftest import REPO


@pytest.mark.parametrize("name", ["default", "center_crop", "split_facecam"])
def test_repo_templates_load(name: str) -> None:
    t = load_template(name, REPO / "templates")
    assert t.width == 1080 and t.height == 1920


def test_missing_template_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_template("no_existe", tmp_path)
    assert load_template("default", tmp_path).name == "default"  # default embebido


def test_split_requires_config() -> None:
    with pytest.raises(ValueError):
        Layout(kind="split")


def test_filters_end_in_vbase() -> None:
    for kind in ("center_crop", "blur_background"):
        graph = build_video_filter(Layout(kind=kind), 1080, 1920, 30)
        assert graph.endswith("[vbase]") and "fps=30" in graph and "format=yuv420p" in graph
    split = load_template("split_facecam", REPO / "templates").layout
    graph = build_video_filter(split, 1080, 1920, 30)
    assert "vstack=inputs=2" in graph and graph.endswith("[vbase]")


def test_ffmpeg_args_with_subs_and_audio(settings) -> None:
    args = build_ffmpeg_args(Path("in.mp4"), Path("out.mp4"), start=12.5, duration=30, template=RenderTemplate(),
                             has_audio=True, subtitles_file="subs.ass", settings=settings)
    graph = args[args.index("-filter_complex") + 1]
    assert args[:2] == ["-ss", "12.500"] and "-t" in args
    assert "ass=subs.ass[vout]" in graph and "loudnorm" not in graph  # audio original por defecto
    assert args.count("-map") == 2 and "[vout]" in args and "0:a:0" in args
    assert args[-1] == "out.mp4" and "+faststart" in args

    normalized = build_ffmpeg_args(Path("in.mp4"), Path("out.mp4"), start=0, duration=5,
                                   template=RenderTemplate(loudnorm=True), has_audio=True, subtitles_file=None,
                                   settings=settings)
    assert "loudnorm" in normalized[normalized.index("-filter_complex") + 1] and "[aout]" in normalized


def test_ffmpeg_args_without_audio(settings) -> None:
    args = build_ffmpeg_args(Path("in.mp4"), Path("o.mp4"), start=0, duration=5, template=RenderTemplate(),
                             has_audio=False, subtitles_file=None, settings=settings)
    assert "-an" in args and "[vbase]" in args


def test_encoder_args(settings) -> None:
    assert encoder_args(settings)[:2] == ["-c:v", "libx264"]
    nv = settings.model_copy(update={"video_encoder": "h264_nvenc"})
    assert encoder_args(nv)[:2] == ["-c:v", "h264_nvenc"]
