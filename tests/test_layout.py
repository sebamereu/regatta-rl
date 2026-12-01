"""Tests for the screen layout: where each instrument is, in any frame."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.perception.layout import (
    FloatingGroup,
    PixelBox,
    ReferenceFrame,
    Region,
    ScreenLayout,
    draw_layout,
    load_layout,
    main,
)

# A small reference frame, so the arithmetic is easy to follow.
REF = ReferenceFrame(width=200, height=100)


def _layout() -> ScreenLayout:
    return ScreenLayout(
        reference=REF,
        regions={
            "left": Region(box=[10, 10, 20, 10], anchor="left"),
            "right": Region(box=[170, 10, 20, 10], anchor="right"),
            "bottom": Region(box=[10, 80, 20, 10], anchor="left"),
            "corner": Region(box=[170, 80, 20, 10], anchor="right"),
            "angle": Region(box=[150, 40, 20, 8], anchor="right"),
        },
        floating={
            "row": FloatingGroup(
                search=[140, 30, 60, 50],
                anchor="right",
                probe=[150, 20],
                reference_top=40,
                row_height=8,
                members=["angle"],
            )
        },
    )


def _frame(width: int, height: int) -> NDArray[np.uint8]:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _white_row(
    frame: NDArray[np.uint8], top: int, height: int, x0: int, x1: int
) -> None:
    frame[top : top + height, x0:x1] = 255


# --- anchors and scaling --------------------------------------------------------------


def test_in_the_reference_frame_a_box_is_where_it_was_measured() -> None:
    lay = _layout()
    assert lay.box("left", 200, 100) == PixelBox(10, 10, 30, 20)
    assert lay.box("right", 200, 100) == PixelBox(170, 10, 190, 20)
    assert lay.box("corner", 200, 100) == PixelBox(170, 80, 190, 90)


def test_a_wider_frame_keeps_each_box_by_its_corner() -> None:
    # 100 px wider, same height: right-anchored boxes move right by 100,
    # left-anchored ones stay; sizes do not change.
    lay = _layout()
    assert lay.box("left", 300, 100) == PixelBox(10, 10, 30, 20)
    assert lay.box("right", 300, 100) == PixelBox(270, 10, 290, 20)
    assert lay.box("corner", 300, 100) == PixelBox(270, 80, 290, 90)


def test_a_taller_frame_scales_everything_by_height() -> None:
    # Twice the height and width: every distance and size doubles.
    lay = _layout()
    assert lay.box("left", 400, 200) == PixelBox(20, 20, 60, 40)
    assert lay.box("right", 400, 200) == PixelBox(340, 20, 380, 40)
    assert lay.box("bottom", 400, 200) == PixelBox(20, 160, 60, 180)


def test_a_box_is_clipped_to_a_narrow_frame() -> None:
    lay = _layout()
    # 30 px from the right edge, 20 wide: in a 15 px frame it would start at
    # -15, so it keeps only the 5 px that are on screen.
    b = lay.box("right", 15, 100)
    assert (b.x0, b.x1) == (0, 5)


def test_an_unknown_region_lists_the_known_ones() -> None:
    with pytest.raises(KeyError, match="regions: left, right"):
        _layout().box("speed", 200, 100)


# --- floating rows --------------------------------------------------------------------


@pytest.mark.parametrize("top", [32, 40, 55, 70])
def test_a_floating_row_is_found_and_its_members_move_with_it(top: int) -> None:
    lay, frame = _layout(), _frame(200, 100)
    _white_row(frame, top, 8, 150, 170)
    assert lay.find_row(frame, "row") == top
    assert lay.locate(frame)["angle"] == PixelBox(150, top, 170, top + 8)


def test_dark_digits_across_the_row_do_not_split_it() -> None:
    lay, frame = _layout(), _frame(200, 100)
    _white_row(frame, 50, 8, 150, 170)
    frame[53:55, 150:170] = 0  # a dark stroke through the middle
    assert lay.find_row(frame, "row") == 50


def test_a_white_patch_of_the_wrong_height_is_not_the_row() -> None:
    lay, frame = _layout(), _frame(200, 100)
    _white_row(frame, 35, 30, 150, 170)  # far taller than a row: not it
    assert lay.find_row(frame, "row") is None


def test_without_the_row_its_members_are_not_located_at_all() -> None:
    # A menu or loading screen: no reading is better than a wrong one.
    lay = _layout()
    boxes = lay.locate(_frame(200, 100))
    assert "angle" not in boxes
    assert "left" in boxes
    assert lay.crop(_frame(200, 100), "angle") is None


def test_the_row_is_found_in_a_bigger_frame() -> None:
    lay, frame = _layout(), _frame(400, 200)
    _white_row(frame, 100, 16, 300, 340)  # the reference's 50, 8 high, doubled
    assert lay.find_row(frame, "row") == 100
    assert lay.locate(frame)["angle"] == PixelBox(300, 100, 340, 116)


# --- crops and masks ------------------------------------------------------------------


def test_a_crop_is_the_region_s_pixels() -> None:
    lay, frame = _layout(), _frame(200, 100)
    frame[10:20, 10:30] = 7
    crop = lay.crop(frame, "left")
    assert crop is not None
    assert crop.shape == (10, 20, 3)
    assert (crop == 7).all()


def test_a_mask_blacks_out_regions_in_a_copy() -> None:
    lay = _layout()
    frame = np.full((100, 200, 3), 200, dtype=np.uint8)
    masked = lay.mask(frame, ["left"])
    assert (masked[10:20, 10:30] == 0).all()
    assert (masked[50, 100] == 200).all()
    assert (frame[10:20, 10:30] == 200).all()  # the original is untouched


# --- the shipped layout ---------------------------------------------------------------


def test_the_shipped_layout_has_every_instrument_perception_needs() -> None:
    lay = load_layout()
    needed = {
        "boat_speed", "twa", "wind_speed", "timer", "leg", "minimap",
        "button_best_vmg", "button_tack", "button_flap", "button_spinnaker",
        "leaderboard",
    }  # fmt: skip
    assert needed <= set(lay.regions)
    assert set(lay.floating["wind_row"].members) == {"twa", "wind_speed"}


def test_on_a_1280x800_window_the_right_hand_readouts_stay_at_the_right_edge() -> None:
    # The live viewport (configs/controls.yaml) is a different shape from the
    # recording the boxes were measured on.
    lay = load_layout()
    b = lay.box("boat_speed", 1280, 800)
    scale = 800 / 644
    assert b.x1 == round(1280 - (1280 - 1263) * scale)
    assert b.y0 == round(117 * scale)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("regions.timer.anchor=top_left", "anchor must be one of"),
        ("regions.timer.box=[1,2,3]", "box must be"),
        ("regions.timer.box=[1270,10,50,10]", "not inside"),
        ("reference.height=0", "reference size must be positive"),
        ("floating.wind_row.members=[speed]", "no regions"),
        ("floating.wind_row.row_height=0", "positive row_height"),
    ],
)
def test_bad_layouts_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_layout(overrides=(override,))


# --- drawing --------------------------------------------------------------------------


def test_drawing_outlines_the_regions_without_changing_the_size(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    iio = pytest.importorskip("imageio.v3")
    frame = _frame(1280, 644)
    drawn = draw_layout(frame, load_layout())
    assert drawn.shape == frame.shape
    b = load_layout().box("timer", 1280, 644)
    assert drawn[b.y0, b.x0 : b.x1].any()  # an outline along the top
    path = tmp_path / "frame.png"
    iio.imwrite(path, frame)
    out = main([str(path), "--out", str(tmp_path / "boxes.png")])
    assert out.is_file()
