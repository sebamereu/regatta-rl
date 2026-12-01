"""Tests for turning a screen recording into frames."""

import csv
import shutil
import subprocess
from pathlib import Path

import pytest

from regatta_rl.perception.capture import CaptureConfig
from regatta_rl.perception.video import (
    Crop,
    creation_time,
    extract_frames,
    ffmpeg_command,
    main,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg is not installed",
)


def _video(tmp_path: Path, seconds: float = 3.0, *, stamped: bool = True) -> Path:
    """A synthetic 640x320 test video, 30 frames a second."""
    path = tmp_path / "race.mov"
    metadata = ["-metadata", "creation_time=2026-11-28T17:20:46Z"] if stamped else []
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", f"testsrc=size=640x320:rate=30:duration={seconds}",
            *metadata, "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def _rows(directory: Path) -> list[dict[str, str]]:
    with (directory / "frames.csv").open() as f:
        return list(csv.DictReader(f))


# --- the crop -------------------------------------------------------------------------


def test_a_crop_is_read_from_four_numbers() -> None:
    assert Crop.parse("0,40,1600,900") == Crop(0, 40, 1600, 900)


@pytest.mark.parametrize("text", ["0,40,1600", "a,b,c,d", "0,0,0,10", "-1,0,10,10"])
def test_a_bad_crop_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="crop"):
        Crop.parse(text)


# --- the command ----------------------------------------------------------------------


def test_the_command_picks_frames_crops_then_resizes(tmp_path: Path) -> None:
    cmd = ffmpeg_command(
        Path("in.mov"), tmp_path, CaptureConfig(), crop=Crop(10, 20, 300, 200)
    )
    assert cmd[cmd.index("-vf") + 1] == "fps=1/0.5,crop=300:200:10:20,scale=1280:-2"
    assert cmd[-1] == str(tmp_path / "frame_%06d.jpg")
    assert cmd[cmd.index("-start_number") + 1] == "0"


@pytest.mark.parametrize(("quality", "q"), [(100, "2"), (95, "3"), (1, "31")])
def test_jpeg_quality_maps_onto_ffmpegs_scale(quality: int, q: str) -> None:
    cmd = ffmpeg_command(Path("in.mov"), Path(), CaptureConfig(jpeg_quality=quality))
    assert cmd[cmd.index("-q:v") + 1] == q


def test_png_frames_need_no_quality(tmp_path: Path) -> None:
    cmd = ffmpeg_command(Path("in.mov"), tmp_path, CaptureConfig(image_format="png"))
    assert "-q:v" not in cmd
    assert cmd[-1].endswith(".png")


# --- a real video ---------------------------------------------------------------------


@needs_ffmpeg
def test_a_video_becomes_frames_every_interval_with_their_times(tmp_path: Path) -> None:
    out = tmp_path / "frames"
    summary = extract_frames(_video(tmp_path, 3.0), CaptureConfig(), directory=out)
    assert summary.frames == 6  # 0, 0.5, ... 2.5 s of a 3 s video
    rows = _rows(out)
    assert [r["t_s"] for r in rows] == [
        "0.000",
        "0.500",
        "1.000",
        "1.500",
        "2.000",
        "2.500",
    ]
    assert rows[1]["wall_time"].startswith("2026-11-28T")  # from the file
    assert creation_time(tmp_path / "race.mov") is not None


@needs_ffmpeg
def test_frames_are_cropped_and_resized_keeping_their_shape(tmp_path: Path) -> None:
    imageio = pytest.importorskip("imageio.v3")
    out = tmp_path / "frames"
    extract_frames(
        _video(tmp_path, 1.0),
        CaptureConfig(),
        crop=Crop(0, 0, 400, 200),  # 2:1
        width=320,
        directory=out,
    )
    frame = imageio.imread(out / "frame_000000.jpg")
    assert frame.shape[:2] == (160, 320)


@needs_ffmpeg
def test_without_a_creation_time_the_wall_time_is_left_empty(tmp_path: Path) -> None:
    out = tmp_path / "frames"
    extract_frames(_video(tmp_path, 1.0, stamped=False), CaptureConfig(), directory=out)
    assert all(r["wall_time"] == "" for r in _rows(out))


def test_a_missing_video_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no video at"):
        extract_frames(tmp_path / "nothing.mov", CaptureConfig())


@needs_ffmpeg
def test_a_broken_video_reports_ffmpegs_complaint(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mov"
    broken.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        extract_frames(broken, CaptureConfig(), directory=tmp_path / "out")


@needs_ffmpeg
def test_the_command_line_writes_next_to_the_other_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _video(tmp_path, 1.0)
    summary = main([str(video), "--set", f"output_dir={tmp_path / 'recordings'}"])
    assert summary.directory == tmp_path / "recordings" / "race"
    assert summary.frames == 2
    assert "Saved 2 frames" in capsys.readouterr().out
