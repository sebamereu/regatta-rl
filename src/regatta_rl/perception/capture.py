"""Recording the game while a human plays it: the raw material of Phase 3.

Perception is learned and checked on screenshots of the real game. This
module opens **one dedicated browser page** with Playwright, lets the
player log in and sail by hand, and saves a screenshot of that page at a
fixed rate.

What it does not do (``docs/ETHICS.md``)
----------------------------------------
* **No inputs.** Nothing here presses a key or clicks: until Phase 5 the
  game is touched only by the human player. A test reads this module's
  source and fails if it ever mentions Playwright's keyboard or mouse.
* **No global capture.** Playwright screenshots the page it opened, not the
  screen: other windows, notifications and the desktop are never recorded.
* **No game internals.** Pixels of the page only: no network traffic, no
  JavaScript, no DOM queries.

What a recording is
-------------------
``data/recordings/<date-time>/``, git-ignored:

* ``frame_000000.jpg``, ``frame_000001.jpg``, ...
* ``frames.csv``: ``frame, t_s, wall_time``; ``t_s`` is seconds since the
  first frame on a monotonic clock, ``wall_time`` the local time.

The timing
----------
Frames are due every ``interval_s`` from the start, on a fixed schedule
(frame ``i`` at ``i * interval_s``), not "``interval_s`` after the last
one": a slow screenshot does not push every later frame back. If one is so
slow that a deadline passes entirely, that frame is skipped and counted,
never taken late in a burst. The real time of each frame is recorded, so
nothing downstream has to trust the schedule.

Run it::

    uv run python -m regatta_rl.perception.capture
    uv run python -m regatta_rl.perception.capture --seconds 600

Stop with Ctrl+C in the terminal, or by closing the browser window.
"""

import argparse
import contextlib
import csv
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from regatta_rl.config import PROJECT_ROOT, load_structured
from regatta_rl.controls import Viewport, load_controls

#: Image formats a recording can be saved in.
IMAGE_FORMATS = ("jpeg", "png")


@dataclass
class CaptureConfig:
    """``configs/capture.yaml``, validated. Each setting is explained there.

    Attributes:
        url: Where the window opens.
        interval_s: Seconds between frames.
        image_format: ``"jpeg"`` or ``"png"``.
        jpeg_quality: 1-100, for JPEG.
        output_dir: Where recordings go (relative to the repo).
        profile_dir: The browser profile, kept so the login persists.
    """

    url: str = "about:blank"
    interval_s: float = 0.5
    image_format: str = "jpeg"
    jpeg_quality: int = 95
    output_dir: str = "data/recordings"
    profile_dir: str = "data/browser-profile"

    @property
    def suffix(self) -> str:
        """The frames' file extension."""
        return ".jpg" if self.image_format == "jpeg" else ".png"


def load_capture_config(
    name: str = "capture", overrides: Sequence[str] = ()
) -> CaptureConfig:
    """Load and validate the capture settings.

    Args:
        name: Config name or path.
        overrides: Dotted-path assignments, e.g. ``["interval_s=1.0"]``.

    Returns:
        The validated settings.

    Raises:
        ValueError: If a setting is out of range.
    """
    cfg = load_structured(name, CaptureConfig, overrides)
    if cfg.interval_s <= 0.0:
        raise ValueError(f"interval_s must be > 0, got {cfg.interval_s}")
    if cfg.image_format not in IMAGE_FORMATS:
        raise ValueError(
            f"image_format must be one of {IMAGE_FORMATS}, got {cfg.image_format!r}"
        )
    if not 1 <= cfg.jpeg_quality <= 100:
        raise ValueError(f"jpeg_quality must be in 1-100, got {cfg.jpeg_quality}")
    return cfg


@dataclass(frozen=True)
class RecordingSummary:
    """What a recording session produced.

    Attributes:
        directory: Where the frames are.
        frames: Frames saved.
        skipped: Deadlines missed entirely (a screenshot took too long).
        duration_s: Seconds from the first frame to the last.
    """

    directory: Path
    frames: int
    skipped: int
    duration_s: float


class Recorder:
    """Saves frames on a fixed schedule; knows nothing about browsers.

    Args:
        directory: Where frames and ``frames.csv`` go; created if needed.
        interval_s: Seconds between frames.
        suffix: The frames' file extension, e.g. ``".jpg"``.
        clock: Monotonic seconds (replaceable in tests).
        sleep: Waits that many seconds (replaceable in tests).
        wall_clock: Local time for the log (replaceable in tests).
    """

    def __init__(
        self,
        directory: Path,
        interval_s: float,
        suffix: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.directory = directory
        self.interval_s = interval_s
        self.suffix = suffix
        self._clock, self._sleep, self._wall = clock, sleep, wall_clock

    def record(
        self,
        grab: Callable[[Path], bool],
        *,
        max_seconds: float | None = None,
    ) -> RecordingSummary:
        """Grab frames until ``grab`` reports the page has gone, or time is up.

        Args:
            grab: Saves one screenshot to the path given; returns ``False``
                when there is nothing left to grab (the window was closed).
            max_seconds: Stop after this long; ``None`` records until
                ``grab`` returns ``False`` or Ctrl+C.

        Returns:
            What was recorded.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        frames = skipped = 0
        start = self._clock()
        last_t = 0.0
        with (self.directory / "frames.csv").open("w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(["frame", "t_s", "wall_time"])
            due = start
            try:
                while max_seconds is None or due - start <= max_seconds + 1e-9:
                    now = self._clock()
                    if now < due:
                        self._sleep(due - now)
                    path = self.directory / f"frame_{frames:06d}{self.suffix}"
                    taken = self._clock()
                    if not grab(path):
                        break
                    last_t = taken - start
                    writer.writerow([frames, f"{last_t:.3f}", self._wall().isoformat()])
                    frames += 1
                    # The next deadline on the fixed schedule; any wholly
                    # missed are skipped, never caught up in a burst.
                    due += self.interval_s
                    now = self._clock()
                    while due < now:
                        due += self.interval_s
                        skipped += 1
            except KeyboardInterrupt:
                pass  # Ctrl+C: a normal way to stop
        return RecordingSummary(self.directory, frames, skipped, last_t)


def record_game(
    cfg: CaptureConfig,
    viewport: Viewport,
    *,
    max_seconds: float | None = None,
    headless: bool = False,
) -> RecordingSummary:
    """Open the dedicated browser page and record it while the human plays.

    Args:
        cfg: The capture settings.
        viewport: The page size (from ``configs/controls.yaml``).
        max_seconds: Stop after this long; ``None`` until closed or Ctrl+C.
        headless: No visible window (for tests on a local page only).

    Returns:
        What was recorded.
    """
    # Imported here: only recording needs the `live` extra.
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = PROJECT_ROOT / cfg.output_dir / stamp
    profile = PROJECT_ROOT / cfg.profile_dir
    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile),
            headless=headless,
            viewport={"width": viewport.width, "height": viewport.height},
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(cfg.url)

        def grab(path: Path) -> bool:
            if page.is_closed():
                return False
            try:
                if cfg.image_format == "jpeg":
                    page.screenshot(
                        path=str(path), type="jpeg", quality=cfg.jpeg_quality
                    )
                else:
                    page.screenshot(path=str(path), type="png")
            except PlaywrightError:
                return False  # the window was closed mid-screenshot
            return True

        summary = Recorder(directory, cfg.interval_s, cfg.suffix).record(
            grab, max_seconds=max_seconds
        )
        with contextlib.suppress(PlaywrightError):  # closed by the player
            context.close()
    return summary


def main(argv: Sequence[str] | None = None) -> RecordingSummary:
    """Parse the command line and record.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        What was recorded.
    """
    parser = argparse.ArgumentParser(
        description="Record screenshots of the game page while you play it."
    )
    parser.add_argument(
        "--seconds", type=float, default=None, help="stop after this long"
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
    viewport = load_controls().viewport
    print(
        f"Opening {cfg.url} at {viewport.width}x{viewport.height}. Log in and "
        "sail by hand (tutorial or practice modes only). Nothing is sent to "
        "the game. Ctrl+C or close the window to stop.",
        flush=True,
    )
    summary = record_game(cfg, viewport, max_seconds=args.seconds)
    print(
        f"Saved {summary.frames} frames over {summary.duration_s:.0f} s "
        f"({summary.skipped} skipped) to {summary.directory}"
    )
    return summary


if __name__ == "__main__":
    main()
