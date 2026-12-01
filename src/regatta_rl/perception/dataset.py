"""Course-map crops for the detector's dataset.

The map (the circle top left) is where the boats and the next mark are
found, by a small detector trained on hand-checked crops of it. This
module cuts those crops out of recordings:

* one crop every ``every_s`` seconds of a recording (one a second by
  default: frames half a second apart are near duplicates, and a dataset
  of near duplicates teaches less than it seems);
* only frames of a race (:func:`is_race_frame`): the white wind row is
  there, and the boat-speed panel shows white digits. The row alone is
  not enough: a menu ("Sfide") has a white patch where the row would be;
* saved as PNG, lossless, named ``<recording>_<frame>.png`` so every crop
  can be traced back to its frame.

The crops stay in ``data/datasets/`` (git-ignored). The map shows boats
and marks but no names, so these crops are what may leave the machine if
a labelling service is ever used (``docs/ETHICS.md``); whole frames never.

Run it::

    uv run python -m regatta_rl.perception.dataset data/recordings/<recording>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from regatta_rl.config import PROJECT_ROOT
from regatta_rl.perception.layout import ScreenLayout, load_layout

#: Where map crops go by default.
DEFAULT_OUT = "data/datasets/minimap/images"

#: In a race the boat-speed panel's digits make up about a tenth of it; in
#: menus and loading screens there are none.
MIN_SPEED_DIGITS = 0.03


def is_race_frame(frame: np.ndarray, layout: ScreenLayout) -> bool:
    """Whether ``frame`` shows a race, with its instruments.

    Args:
        frame: A screenshot.
        layout: Where the instruments are.

    Returns:
        ``True`` if the white wind row is found and the boat-speed panel
        shows white digits.
    """
    if layout.find_row(frame, "wind_row") is None:
        return False
    panel = layout.crop(frame, "boat_speed")
    if panel is None or panel.size == 0:
        return False
    white = panel[..., :3].min(axis=2) > 200
    return bool(white.mean() > MIN_SPEED_DIGITS)


@dataclass(frozen=True)
class ExportSummary:
    """What an export produced.

    Attributes:
        written: Crops saved.
        skipped: Frames looked at but not race frames (menus, loading).
        directory: Where the crops are.
    """

    written: int
    skipped: int
    directory: Path


def frame_times(recording: Path) -> list[tuple[int, float]]:
    """``(frame, t_s)`` of every frame of a recording, from its ``frames.csv``.

    Args:
        recording: A folder written by the capture or video tool.

    Returns:
        The frames, in order.
    """
    with (recording / "frames.csv").open() as f:
        return [(int(row["frame"]), float(row["t_s"])) for row in csv.DictReader(f)]


def pick_frames(times: Sequence[tuple[int, float]], every_s: float) -> list[int]:
    """One frame every ``every_s`` seconds: the first at or after each mark.

    Args:
        times: ``(frame, t_s)`` in order.
        every_s: Seconds between picked frames.

    Returns:
        The picked frame numbers.

    Raises:
        ValueError: If ``every_s`` is not positive.
    """
    if every_s <= 0.0:
        raise ValueError(f"every_s must be > 0, got {every_s}")
    picked, next_t = [], None
    for frame, t in times:
        if next_t is None or t >= next_t - 1e-9:
            picked.append(frame)
            next_t = t + every_s
    return picked


def export_minimap(
    recording: Path,
    out: Path,
    layout: ScreenLayout,
    *,
    every_s: float = 1.0,
) -> ExportSummary:
    """Save the map crop of one frame every ``every_s`` seconds of a race.

    Args:
        recording: A folder of frames with its ``frames.csv``.
        out: Where the crops go (created if needed).
        layout: Where the map is.
        every_s: Seconds between crops.

    Returns:
        What was saved and what was skipped.
    """
    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for frame in pick_frames(frame_times(recording), every_s):
        path = next(recording.glob(f"frame_{frame:06d}.*"))
        image = np.asarray(iio.imread(path))
        if not is_race_frame(image, layout):
            skipped += 1  # a menu, a loading screen
            continue
        crop = layout.crop(image, "minimap")
        assert crop is not None  # a fixed region, always there
        iio.imwrite(out / f"{recording.name}_{frame:06d}.png", crop)
        written += 1
    return ExportSummary(written, skipped, out)


def main(argv: Sequence[str] | None = None) -> ExportSummary:
    """Parse the command line and export.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        What was exported.
    """
    parser = argparse.ArgumentParser(
        description="Cut course-map crops out of a recording, for the detector."
    )
    parser.add_argument("recording", type=Path, help="a folder of frames")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / DEFAULT_OUT)
    parser.add_argument("--every", type=float, default=1.0, help="seconds per crop")
    args = parser.parse_args(argv)
    summary = export_minimap(
        args.recording, args.out, load_layout(), every_s=args.every
    )
    print(
        f"Saved {summary.written} map crops to {summary.directory} "
        f"({summary.skipped} frames skipped: not a race)"
    )
    return summary


if __name__ == "__main__":
    main()
