"""Tests for cutting course-map crops out of recordings."""

import csv
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.perception.dataset import (
    HUD_REGIONS,
    export_minimap,
    export_view,
    is_race_frame,
    leaderboard_open,
    main,
    pick_frames,
)
from regatta_rl.perception.layout import load_layout

iio = pytest.importorskip("imageio.v3")

LAYOUT = load_layout()
WIDTH, HEIGHT = LAYOUT.reference.width, LAYOUT.reference.height


def _frame(*, race: bool, menu_patch: bool = False) -> NDArray[np.uint8]:
    """A race frame (wind row, speed digits, a map) or a menu."""
    frame = np.full((HEIGHT, WIDTH, 3), (20, 70, 110), dtype=np.uint8)
    row = LAYOUT.floating["wind_row"]
    if race or menu_patch:  # a menu can have a white patch there too
        frame[row.reference_top : row.reference_top + row.row_height, 1050:] = 255
    if race:
        b = LAYOUT.box("boat_speed", WIDTH, HEIGHT)
        frame[b.y0 : b.y1, b.x0 : b.x1] = 30
        frame[b.y0 + 8 : b.y1 - 8, b.x0 + 20 : b.x0 + 60] = 255  # digits
        m = LAYOUT.box("minimap", WIDTH, HEIGHT)
        frame[m.y0 : m.y1, m.x0 : m.x1] = (30, 90, 100)
    return frame


def _with_leaderboard(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The frame with the leaderboard open: rows of white names."""
    out = frame.copy()
    b = LAYOUT.box("leaderboard", WIDTH, HEIGHT)
    for y in range(b.y0 + 10, b.y1 - 10, 25):
        out[y : y + 6, b.x0 + 60 : b.x0 + 200] = 255
    return out


def _recording(tmp_path: Path, kinds: list[str], dt: float = 0.5) -> Path:
    recording = tmp_path / "rec"
    recording.mkdir()
    with (recording / "frames.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "t_s", "wall_time"])
        for i, kind in enumerate(kinds):
            frame = _frame(race=kind.startswith("race"), menu_patch=kind == "menu")
            if kind == "race+leaderboard":
                frame = _with_leaderboard(frame)
            iio.imwrite(recording / f"frame_{i:06d}.png", frame)
            writer.writerow([i, f"{i * dt:.3f}", ""])
    return recording


def test_one_frame_is_picked_every_interval() -> None:
    times = [(i, i * 0.5) for i in range(9)]  # 0 to 4 s, every 0.5 s
    assert pick_frames(times, 1.0) == [0, 2, 4, 6, 8]
    assert pick_frames(times, 0.5) == list(range(9))


def test_a_gap_in_the_recording_does_not_shift_the_rest() -> None:
    times = [(0, 0.0), (1, 0.5), (2, 2.6), (3, 3.1), (4, 3.6)]
    assert pick_frames(times, 1.0) == [0, 2, 4]


def test_the_interval_must_be_positive() -> None:
    with pytest.raises(ValueError, match="every_s must be > 0"):
        pick_frames([(0, 0.0)], 0.0)


def test_a_race_frame_needs_the_wind_row_and_the_speed_digits() -> None:
    assert is_race_frame(_frame(race=True), LAYOUT)
    assert not is_race_frame(_frame(race=False), LAYOUT)
    # A menu with a white patch where the wind row would be: still no race.
    assert not is_race_frame(_frame(race=False, menu_patch=True), LAYOUT)


def test_only_race_frames_are_exported_one_a_second(tmp_path: Path) -> None:
    kinds = ["menu", "menu", "race", "race", "race", "race", "none", "none", "race"]
    out = tmp_path / "crops"
    summary = export_minimap(_recording(tmp_path, kinds), out, LAYOUT, every_s=1.0)
    # Picked: frames 0, 2, 4, 6, 8 (one a second); 0 is a menu, 6 is not a
    # race: 2, 4 and 8 are saved.
    assert summary.written == 3 and summary.skipped == 2
    names = sorted(p.name for p in out.glob("*.png"))
    assert names == ["rec_000002.png", "rec_000004.png", "rec_000008.png"]
    crop = iio.imread(out / names[0])
    m = LAYOUT.box("minimap", WIDTH, HEIGHT)
    assert crop.shape[:2] == (m.y1 - m.y0, m.x1 - m.x0)


def test_the_command_line_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = _recording(tmp_path, ["race", "race", "race"])
    out = str(tmp_path / "out")
    summary = main(["minimap", str(recording), "--out", out, "--every", "0.5"])
    assert summary.written == 3
    assert "Saved 3 minimap pictures" in capsys.readouterr().out
    summary = main(["view", str(recording), "--out", out, "--every", "1"])
    assert summary.written == 2


def test_3d_frames_are_whole_with_the_hud_blacked_out(tmp_path: Path) -> None:
    out = tmp_path / "view"
    recording = _recording(tmp_path, ["menu", "race"])
    summary = export_view(recording, out, LAYOUT, every_s=0.5)
    assert summary.written == 1 and summary.skipped == 1
    frame = iio.imread(out / "rec_000001.jpg")
    assert frame.shape[:2] == (HEIGHT, WIDTH)
    for name in HUD_REGIONS:
        b = LAYOUT.box(name, WIDTH, HEIGHT)
        # Black, give or take JPEG's ringing at the edges.
        assert frame[b.y0 + 3 : b.y1 - 3, b.x0 + 3 : b.x1 - 3].max() < 40, name
    # The scene in the middle is kept (the synthetic sea, 20/70/110).
    assert abs(int(frame[HEIGHT // 2, WIDTH // 2, 2]) - 110) < 10


def test_the_leaderboard_is_blacked_out_only_when_open(tmp_path: Path) -> None:
    assert not leaderboard_open(_frame(race=True), LAYOUT)
    assert leaderboard_open(_with_leaderboard(_frame(race=True)), LAYOUT)
    out = tmp_path / "view"
    recording = _recording(tmp_path, ["race", "race+leaderboard"])
    export_view(recording, out, LAYOUT, every_s=0.5)
    b = LAYOUT.box("leaderboard", WIDTH, HEIGHT)
    closed = iio.imread(out / "rec_000000.jpg")[
        b.y0 + 20 : b.y1 - 20, b.x0 + 20 : b.x1 - 20
    ]
    opened = iio.imread(out / "rec_000001.jpg")[
        b.y0 + 20 : b.y1 - 20, b.x0 + 20 : b.x1 - 20
    ]
    assert closed.mean() > 40  # the sea is kept
    assert opened.max() < 40  # the names are gone


def test_the_hud_regions_cover_every_instrument_and_button() -> None:
    hud = [LAYOUT.box(n, WIDTH, HEIGHT) for n in HUD_REGIONS]
    covered = (
        "boat_speed", "timer", "leg", "minimap", "button_best_vmg",
        "button_spinnaker", "twa", "wind_speed",
    )  # fmt: skip
    for name in covered:
        b = LAYOUT.box(name, WIDTH, HEIGHT)
        inside = any(
            h.x0 <= b.x0 and h.y0 <= b.y0 and b.x1 <= h.x1 and b.y1 <= h.y1 for h in hud
        )
        assert inside, name
