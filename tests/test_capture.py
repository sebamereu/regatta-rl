"""Tests for the recording tool. None of them opens the real game."""

import ast
import csv
from datetime import datetime
from pathlib import Path

import pytest

import regatta_rl.perception.capture as capture_module
from regatta_rl.controls import Viewport
from regatta_rl.perception.capture import (
    CaptureConfig,
    Recorder,
    RecordingSummary,
    load_capture_config,
    main,
    record_game,
)


class FakeTime:
    """A clock that only moves when the recorder sleeps or a grab takes time."""

    def __init__(self) -> None:
        self.now = 100.0

    def clock(self) -> float:
        """The current fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance the fake time."""
        assert seconds >= 0.0
        self.now += seconds


def _recorder(tmp_path: Path, fake: FakeTime, interval_s: float = 0.5) -> Recorder:
    return Recorder(
        tmp_path,
        interval_s,
        ".jpg",
        clock=fake.clock,
        sleep=fake.sleep,
        wall_clock=lambda: datetime(2026, 12, 1, 12, 0, 0),
    )


def _rows(directory: Path) -> list[dict[str, str]]:
    with (directory / "frames.csv").open() as f:
        return list(csv.DictReader(f))


# --- the schedule ---------------------------------------------------------------------


def test_frames_are_taken_on_a_fixed_schedule(tmp_path: Path) -> None:
    fake = FakeTime()
    taken: list[float] = []

    def grab(path: Path) -> bool:
        taken.append(fake.now)
        fake.now += 0.1  # a screenshot takes 100 ms
        path.write_bytes(b"jpeg")
        return True

    summary = _recorder(tmp_path, fake).record(grab, max_seconds=2.0)
    assert summary.frames == 5  # at 0, 0.5, 1.0, 1.5 and 2.0 s
    assert [t - taken[0] for t in taken] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    assert summary.skipped == 0
    assert summary.duration_s == pytest.approx(2.0)


def test_a_slow_frame_does_not_delay_the_ones_after_it(tmp_path: Path) -> None:
    fake = FakeTime()
    taken: list[float] = []
    durations = iter([0.1, 0.4, 0.1, 0.1])  # the second grab is slow

    def grab(_path: Path) -> bool:
        taken.append(fake.now - 100.0)
        fake.now += next(durations)
        return True

    _recorder(tmp_path, fake).record(grab, max_seconds=1.5)
    assert taken == pytest.approx([0.0, 0.5, 1.0, 1.5])


def test_a_missed_deadline_is_skipped_not_caught_up(tmp_path: Path) -> None:
    fake = FakeTime()
    taken: list[float] = []
    durations = iter([1.2, 0.1, 0.1, 0.1])  # the first overruns two deadlines

    def grab(_path: Path) -> bool:
        taken.append(fake.now - 100.0)
        fake.now += next(durations)
        return True

    summary = _recorder(tmp_path, fake).record(grab, max_seconds=2.5)
    assert taken == pytest.approx([0.0, 1.5, 2.0, 2.5])  # 0.5 and 1.0 skipped
    assert summary.skipped == 2


# --- stopping -------------------------------------------------------------------------


def test_closing_the_window_ends_the_recording(tmp_path: Path) -> None:
    fake = FakeTime()
    remaining = iter([True, True, True, False])
    summary = _recorder(tmp_path, fake).record(lambda _: next(remaining))
    assert summary.frames == 3
    assert [r["frame"] for r in _rows(tmp_path)] == ["0", "1", "2"]


def test_ctrl_c_ends_the_recording_and_keeps_what_was_saved(tmp_path: Path) -> None:
    fake = FakeTime()
    calls = 0

    def grab(_path: Path) -> bool:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return True

    summary = _recorder(tmp_path, fake).record(grab)
    assert summary.frames == 2
    assert len(_rows(tmp_path)) == 2


def test_the_log_names_each_frame_with_its_times(tmp_path: Path) -> None:
    fake = FakeTime()
    paths: list[Path] = []

    def grab(path: Path) -> bool:
        paths.append(path)
        return True

    _recorder(tmp_path, fake).record(grab, max_seconds=0.5)
    assert [p.name for p in paths] == ["frame_000000.jpg", "frame_000001.jpg"]
    assert _rows(tmp_path) == [
        {"frame": "0", "t_s": "0.000", "wall_time": "2026-12-01T12:00:00"},
        {"frame": "1", "t_s": "0.500", "wall_time": "2026-12-01T12:00:00"},
    ]


# --- settings -------------------------------------------------------------------------


def test_the_shipped_settings_record_jpeg_twice_a_second_under_data() -> None:
    cfg = load_capture_config()
    assert cfg.interval_s == 0.5
    assert cfg.suffix == ".jpg"
    assert cfg.output_dir.startswith("data/")  # git-ignored
    assert cfg.profile_dir.startswith("data/")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("interval_s=0", "interval_s must be > 0"),
        ("image_format=gif", "image_format must be one of"),
        ("jpeg_quality=0", "jpeg_quality must be in 1-100"),
    ],
)
def test_bad_settings_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_capture_config(overrides=(override,))


def test_png_frames_are_named_png() -> None:
    assert CaptureConfig(image_format="png").suffix == ".png"


# --- the rules (docs/ETHICS.md) -------------------------------------------------------

#: Playwright APIs that send input to the page, or read its internals.
FORBIDDEN = {
    "keyboard", "mouse", "touchscreen", "press", "click", "dblclick", "tap",
    "type", "fill", "check", "select_option", "dispatch_event", "drag_to",
    "evaluate", "evaluate_handle", "add_init_script", "expose_function",
    "expose_binding", "route", "on", "expect_request", "expect_response",
    "query_selector", "locator", "content", "inner_text", "inner_html",
}  # fmt: skip


def test_the_recorder_sends_nothing_and_reads_only_pixels() -> None:
    source = Path(capture_module.__file__).read_text()
    used = {
        node.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
    }
    assert used & FORBIDDEN == set()
    assert "screenshot" in used  # the one thing it does with the page


# --- a real browser, on a local page (never the game) ---------------------------------


def test_it_records_a_real_page_at_the_configured_size(tmp_path: Path) -> None:
    pytest.importorskip("playwright")
    imageio = pytest.importorskip("imageio.v3")
    page = tmp_path / "page.html"
    page.write_text("<html><body style='background:#1b5e8a'>sea</body></html>")
    cfg = CaptureConfig(
        url=page.as_uri(),
        output_dir=str(tmp_path / "recordings"),
        profile_dir=str(tmp_path / "profile"),
    )
    try:
        summary = record_game(
            cfg, Viewport(width=320, height=200), max_seconds=1.0, headless=True
        )
    except Exception as error:  # no browser installed here
        pytest.skip(f"Chromium not available: {error}")
    assert summary.frames >= 2
    frame = imageio.imread(summary.directory / "frame_000000.jpg")
    assert frame.shape[:2] == (200, 320)
    assert summary.directory.parent == tmp_path / "recordings"


def test_the_command_line_records_with_the_shipped_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake_record(
        cfg: CaptureConfig, viewport: Viewport, *, max_seconds: float | None
    ) -> RecordingSummary:
        seen.update(cfg=cfg, viewport=viewport, max_seconds=max_seconds)
        return RecordingSummary(Path("data/recordings/x"), 4, 0, 1.5)

    monkeypatch.setattr(capture_module, "record_game", fake_record)
    summary = main(["--seconds", "2", "--set", "interval_s=1.0"])
    assert summary.frames == 4
    cfg = seen["cfg"]
    assert isinstance(cfg, CaptureConfig) and cfg.interval_s == 1.0
    assert seen["viewport"] == Viewport(width=1280, height=800)  # controls.yaml
    assert seen["max_seconds"] == 2.0
    out = capsys.readouterr().out
    assert "Nothing is sent to the game" in out
    assert "Saved 4 frames" in out
