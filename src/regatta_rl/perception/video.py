"""Frames from a screen recording: how Phase 3 gets its pictures of the game.

Why not record the page directly
--------------------------------
The plan was :mod:`regatta_rl.perception.capture`: Playwright opens the
game and screenshots it. The game's site sits behind a bot check
(Cloudflare: "Verify you are human") that a program-controlled browser
does not pass, by design. Getting past it would mean disguising the
automation, which this project does not do (``docs/ETHICS.md``, "No
evasion"). So the player records their own screen, as any player can,
with the Mac's recorder (Cmd+Shift+5, the game window only), and this
module turns the video into frames.

The output is the same as a live capture: ``frame_000000.jpg``, ... and
``frames.csv`` (``frame, t_s, wall_time``), so everything downstream works
on either.

How
---
``ffmpeg`` (the command-line tool) does the decoding: an ``fps`` filter
picks one frame every ``interval_s``, then an optional crop removes
anything that is not the game, then a resize to a fixed width (keeping
the shape), so recordings of different window sizes line up. Frame ``i``
is the video at ``i * interval_s`` seconds. ``wall_time`` comes from the
recording's creation time when the file has one (QuickTime files from the
Mac do), and is left empty otherwise.

Run it::

    uv run python -m regatta_rl.perception.video "Screen Recording.mov"
    uv run python -m regatta_rl.perception.video race.mov --crop 0,40,1600,900

Needs ``ffmpeg`` on the PATH (``brew install ffmpeg`` on a Mac).
"""

import argparse
import csv
import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from regatta_rl.config import PROJECT_ROOT
from regatta_rl.perception.capture import CaptureConfig, load_capture_config

#: Width frames are resized to, keeping their shape: the viewport width
#: in ``configs/controls.yaml``, so videos and live captures line up.
DEFAULT_WIDTH = 1280


@dataclass(frozen=True)
class Crop:
    """A rectangle of the video, in its own pixels.

    Attributes:
        x: Left edge.
        y: Top edge.
        width: Width.
        height: Height.
    """

    x: int
    y: int
    width: int
    height: int

    @classmethod
    def parse(cls, text: str) -> "Crop":
        """Read ``"x,y,width,height"``.

        Args:
            text: Four whole numbers separated by commas.

        Returns:
            The crop.

        Raises:
            ValueError: If it is not four numbers, or the size is not positive.
        """
        parts = text.split(",")
        if len(parts) != 4 or not all(p.strip().isdigit() for p in parts):
            raise ValueError(f"crop must be x,y,width,height, got {text!r}")
        x, y, width, height = (int(p) for p in parts)
        if width < 1 or height < 1:
            raise ValueError(f"crop width and height must be > 0, got {text!r}")
        return cls(x, y, width, height)


@dataclass(frozen=True)
class ExtractionSummary:
    """What an extraction produced.

    Attributes:
        directory: Where the frames are.
        frames: How many.
        interval_s: Seconds of video between frames.
    """

    directory: Path
    frames: int
    interval_s: float


def ffmpeg_command(
    video: Path,
    directory: Path,
    cfg: CaptureConfig,
    *,
    crop: Crop | None = None,
    width: int = DEFAULT_WIDTH,
) -> list[str]:
    """The ``ffmpeg`` command that writes the frames.

    Args:
        video: The recording.
        directory: Where the frames go.
        cfg: Interval and image format (``configs/capture.yaml``).
        crop: The game's rectangle, or ``None`` for the whole picture.
        width: Width to resize to; the height keeps the shape (rounded to an
            even number, which video tools need).

    Returns:
        The command, one argument per item.
    """
    filters = [f"fps=1/{cfg.interval_s}"]
    if crop is not None:
        filters.append(f"crop={crop.width}:{crop.height}:{crop.x}:{crop.y}")
    filters.append(f"scale={width}:-2")
    # JPEG quality: ffmpeg's -q:v runs 2 (best) to 31; map 1-100 onto it.
    quality = ["-q:v", str(round(2 + (100 - cfg.jpeg_quality) * 29 / 99))]
    return [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        ",".join(filters),
        "-start_number",
        "0",
        *(quality if cfg.image_format == "jpeg" else []),
        str(directory / f"frame_%06d{cfg.suffix}"),
    ]


def creation_time(video: Path) -> datetime | None:
    """When the recording started, if the file says (local time).

    Args:
        video: The recording.

    Returns:
        The creation time, or ``None`` if the file has none.
    """
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags=creation_time",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        text = json.loads(result.stdout)["format"]["tags"]["creation_time"]
    except (json.JSONDecodeError, KeyError):
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone()


def extract_frames(
    video: Path,
    cfg: CaptureConfig,
    *,
    crop: Crop | None = None,
    width: int = DEFAULT_WIDTH,
    directory: Path | None = None,
) -> ExtractionSummary:
    """Turn a screen recording into frames and a ``frames.csv``.

    Args:
        video: The recording.
        cfg: Interval and image format (``configs/capture.yaml``).
        crop: The game's rectangle, or ``None`` for the whole picture.
        width: Width to resize to, keeping the shape.
        directory: Where to write; by default
            ``<output_dir>/<video name>`` from the capture settings.

    Returns:
        What was extracted.

    Raises:
        FileNotFoundError: If the video or ``ffmpeg`` is missing.
        RuntimeError: If ``ffmpeg`` fails (the message is ffmpeg's).
    """
    if not video.is_file():
        raise FileNotFoundError(f"no video at {video}")
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is not installed (brew install ffmpeg)")
    if directory is None:
        directory = PROJECT_ROOT / cfg.output_dir / video.stem.replace(" ", "_")
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ffmpeg_command(video, directory, cfg, crop=crop, width=width),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")

    frames = sorted(directory.glob(f"frame_*{cfg.suffix}"))
    started = creation_time(video)
    with (directory / "frames.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["frame", "t_s", "wall_time"])
        for i in range(len(frames)):
            t = i * cfg.interval_s
            wall = (
                "" if started is None else (started + timedelta(seconds=t)).isoformat()
            )
            writer.writerow([i, f"{t:.3f}", wall])
    return ExtractionSummary(directory, len(frames), cfg.interval_s)


def main(argv: Sequence[str] | None = None) -> ExtractionSummary:
    """Parse the command line and extract.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        What was extracted.
    """
    parser = argparse.ArgumentParser(
        description="Turn a screen recording of the game into frames."
    )
    parser.add_argument("video", type=Path, help="the recording, e.g. a .mov")
    parser.add_argument(
        "--crop",
        type=Crop.parse,
        default=None,
        metavar="X,Y,W,H",
        help="keep only this rectangle (video pixels): the game area",
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_WIDTH, help="resize to this width"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a capture.yaml setting, e.g. --set interval_s=1.0",
    )
    args = parser.parse_args(argv)
    cfg = load_capture_config(overrides=tuple(args.overrides))
    summary = extract_frames(args.video, cfg, crop=args.crop, width=args.width)
    print(
        f"Saved {summary.frames} frames, one every {summary.interval_s} s, "
        f"to {summary.directory}"
    )
    return summary


if __name__ == "__main__":
    main()
