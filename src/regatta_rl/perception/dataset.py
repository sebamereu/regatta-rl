"""Pictures for the detector's dataset: the 3D view, and the course map.

The detector finds boats and marks in **the 3D view** (the game seen from
behind the boat); the course map (the radar, top left) is only a fallback
for a mark outside the view. This module cuts both out of recordings:

* :func:`export_view`: whole race frames with the HUD blacked out
  (``hud_*`` in ``configs/screen.yaml``, and the leaderboard when it is
  open), so the detector learns the scene, not the interface drawn over
  it. Each blacked-out box is as small as the HUD allows: far boats and
  marks sit on the horizon, right next to it. JPEG: a
  whole frame as PNG is ~1 MB. These frames show other players' names in
  the scene itself, so they never leave the machine (``docs/ETHICS.md``).
* :func:`export_minimap`: crops of the radar, for the fallback.

Both:

* one crop every ``every_s`` seconds of a recording (one a second by
  default: frames half a second apart are near duplicates, and a dataset
  of near duplicates teaches less than it seems);
* only frames of a race (:func:`is_race_frame`): the white wind row is
  there, and the boat-speed panel shows white digits. The row alone is
  not enough: a menu ("Sfide") has a white patch where the row would be;
* named ``<recording>_<frame>`` so every picture can be traced back to
  its frame, under ``data/datasets/`` (git-ignored).

Run it::

    uv run python -m regatta_rl.perception.dataset view data/recordings/<rec>
    uv run python -m regatta_rl.perception.dataset minimap data/recordings/<rec>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from regatta_rl.config import PROJECT_ROOT
from regatta_rl.perception.layout import ScreenLayout, load_layout

#: Where pictures go by default, per kind.
DEFAULT_OUT = {
    "view": "data/datasets/view/images",
    "minimap": "data/datasets/minimap/images",
}

#: The HUD's regions in ``configs/screen.yaml``, always blacked out of 3D
#: frames. The leaderboard is blacked out only when open
#: (:func:`leaderboard_open`): closed, its box is a third of the sea.
HUD_REGIONS = (
    "hud_top_left",
    "hud_menu",
    "hud_panel",
    "hud_right_buttons",
    "hud_bottom_left",
)

#: The open leaderboard's rows of names make about 5% of its box white;
#: closed, spray and wakes make well under 1%.
LEADERBOARD_WHITE = 0.02


def leaderboard_open(frame: np.ndarray, layout: ScreenLayout) -> bool:
    """Whether the leaderboard (other players' names) is open in ``frame``.

    Args:
        frame: A screenshot.
        layout: Where the leaderboard is.

    Returns:
        ``True`` if its box is more than :data:`LEADERBOARD_WHITE` white
        (bright, colourless) pixels.
    """
    box = layout.crop(frame, "leaderboard")
    if box is None or box.size == 0:
        return False
    rgb = box[..., :3].astype(np.int16)
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    white = (low > 200) & (high - low < 40)
    return bool(white.mean() > LEADERBOARD_WHITE)


#: JPEG quality of exported 3D frames.
VIEW_JPEG_QUALITY = 95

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


def export_view(
    recording: Path,
    out: Path,
    layout: ScreenLayout,
    *,
    every_s: float = 1.0,
) -> ExportSummary:
    """Save one whole race frame every ``every_s`` seconds, HUD blacked out.

    Args:
        recording: A folder of frames with its ``frames.csv``.
        out: Where the frames go (created if needed).
        layout: Where the HUD is.
        every_s: Seconds between frames.

    Returns:
        What was saved and what was skipped.
    """
    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for frame in pick_frames(frame_times(recording), every_s):
        path = next(recording.glob(f"frame_{frame:06d}.*"))
        image = np.asarray(iio.imread(path))[..., :3]
        if not is_race_frame(image, layout):
            skipped += 1  # a menu, a loading screen
            continue
        hide = [
            *HUD_REGIONS,
            *(["leaderboard"] if leaderboard_open(image, layout) else []),
        ]
        masked = layout.mask(image, hide)
        iio.imwrite(
            out / f"{recording.name}_{frame:06d}.jpg",
            masked,
            quality=VIEW_JPEG_QUALITY,
        )
        written += 1
    return ExportSummary(written, skipped, out)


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
        description="Cut the detector's pictures out of a recording."
    )
    parser.add_argument(
        "kind", choices=sorted(DEFAULT_OUT), help="3D view frames or radar crops"
    )
    parser.add_argument("recording", type=Path, help="a folder of frames")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--every", type=float, default=1.0, help="seconds apart")
    args = parser.parse_args(argv)
    out = args.out or PROJECT_ROOT / DEFAULT_OUT[args.kind]
    export = export_view if args.kind == "view" else export_minimap
    summary = export(args.recording, out, load_layout(), every_s=args.every)
    print(
        f"Saved {summary.written} {args.kind} pictures to {summary.directory} "
        f"({summary.skipped} frames skipped: not a race)"
    )
    return summary


if __name__ == "__main__":
    main()
