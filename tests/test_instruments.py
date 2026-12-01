"""Tests for reading the instruments, on frames drawn here, not the game's.

Pictures of the game stay out of the repository, so these tests draw their
own frames: the game's layout (``configs/screen.yaml``), with the numbers
written in a standard font. They check the whole chain, from cutting the
instruments out to the checked values, and the rules that make a reading
refused rather than wrong.
"""

import csv
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.perception import instruments as ins
from regatta_rl.perception.layout import load_layout

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

LAYOUT = load_layout()
SIZE = (LAYOUT.reference.width, LAYOUT.reference.height)

SEA = (20, 70, 110)
PANEL = (30, 30, 30)
RED = (230, 20, 30)
SKY = (40, 120, 200)
WHITE = (255, 255, 255)
INK = (20, 20, 20)


def _font(height: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=height)


def _write(
    draw: ImageDraw.ImageDraw, name: str, text: str, ink: tuple[int, ...]
) -> None:
    """Write ``text`` right-aligned in region ``name``'s box, as the game does."""
    b = LAYOUT.box(name, *SIZE)
    small = name in ("twa", "wind_speed")  # the white row's narrow boxes
    font = _font(int((b.y1 - b.y0) * (0.6 if small else 0.75)))
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    x = b.x1 - 6 - (right - left) - left
    y = b.y0 + (b.y1 - b.y0 - (bottom - top)) // 2 - top
    draw.text((x, y), text, fill=ink, font=font)


def _game_frame(
    speed: str = "24.2",
    twa: str = "-152",
    wind: str = "24.5",
    timer: str = "00:47",
    leg: str = "2/6",
    *,
    timer_panel: tuple[int, int, int] = PANEL,
) -> NDArray[np.uint8]:
    """A frame laid out like the game's, with these readings on it."""
    picture = Image.new("RGB", SIZE, SEA)
    draw = ImageDraw.Draw(picture)
    for name, colour in (("boat_speed", PANEL), ("timer", timer_panel), ("leg", SKY)):
        b = LAYOUT.box(name, *SIZE)
        draw.rectangle((b.x0 - 4, b.y0 - 4, b.x1 + 3, b.y1 + 3), fill=colour)
    # The white wind row, where it is in the reference frame.
    row = LAYOUT.floating["wind_row"]
    top = row.reference_top
    draw.rectangle((1050, top, 1279, top + row.row_height - 1), fill=WHITE)
    _write(draw, "boat_speed", f"{speed} NDS", WHITE)
    _write(draw, "wind_speed", f"{wind} NDS", INK)
    _write(draw, "twa", twa, INK)
    _write(draw, "timer", timer, WHITE)
    _write(draw, "leg", leg, WHITE)
    return np.array(picture)  # a writable copy


# Readings chosen so every character appears at least twice in the examples.
TRAIN = [
    ("24.2", "-152", "24.5", "00:47", "2/6"),
    ("13.6", "98", "19.0", "-01:20", "0/6"),
    ("7.1", "-87", "8.9", "01:35", "1/6"),
    ("10.8", "175", "26.3", "-00:09", "3/6"),
    ("5.9", "-61", "12.7", "02:58", "4/6"),
    ("16.0", "130", "30.4", "-00:52", "5/6"),
]
NAMES = ("boat_speed", "twa", "wind_speed", "timer", "leg")


@pytest.fixture(scope="module")
def templates() -> ins.Templates:
    examples = [
        (_game_frame(*values), dict(zip(NAMES, values, strict=True)))
        for values in TRAIN
    ]
    built, unusable = ins.build_templates(examples, LAYOUT)
    assert unusable == 0
    return built


# --- the whole chain ------------------------------------------------------------------


def test_it_reads_every_instrument_of_a_frame_it_has_not_seen(
    templates: ins.Templates,
) -> None:
    frame = _game_frame("21.7", "-104", "15.3", "-00:35", "6/6")
    assert ins.read_instruments(frame, LAYOUT, templates) == {
        "boat_speed": 21.7,
        "wind_speed": 15.3,
        "twa": -104.0,
        "timer": -35.0,
        "leg": (6, 6),
    }


def test_a_character_never_seen_in_the_examples_is_not_made_up(
    templates: ins.Templates,
) -> None:
    # No timer in the examples shows a 6: the reader refuses, not guesses.
    assert "6" not in templates.glyphs["rounded"]
    frame = _game_frame(timer="-00:36")
    assert ins.read_field(frame, "timer", LAYOUT, templates) is None


def test_the_timer_is_read_on_its_red_panel_too(templates: ins.Templates) -> None:
    frame = _game_frame(timer="-00:47", timer_panel=RED)
    assert ins.read_field(frame, "timer", LAYOUT, templates) == -47.0


def test_without_the_wind_row_its_readings_are_missing_not_guessed(
    templates: ins.Templates,
) -> None:
    frame = _game_frame()
    frame[180:240, 1040:] = SEA  # a menu over the panel: no white row
    readings = ins.read_instruments(frame, LAYOUT, templates)
    assert readings["twa"] is None and readings["wind_speed"] is None
    assert readings["boat_speed"] == 24.2


def test_a_value_in_the_wrong_format_is_refused(templates: ins.Templates) -> None:
    # "24.2.5" is made of known characters but is not a speed.
    frame = _game_frame(speed="2.4.5")
    assert ins.read_field(frame, "boat_speed", LAYOUT, templates) is None


def test_an_unknown_character_refuses_the_reading(templates: ins.Templates) -> None:
    frame = _game_frame(speed="24.X")
    assert ins.read_field(frame, "boat_speed", LAYOUT, templates) is None


# --- pixels to text -------------------------------------------------------------------


def test_light_text_is_bright_and_colourless_not_just_bright() -> None:
    crop = np.zeros((10, 30, 3), dtype=np.uint8)
    crop[:, :10] = RED  # bright, but red
    crop[:, 10:20] = (180, 220, 250)  # bright (brighter than the cut), but blue
    crop[:, 20:] = PANEL
    crop[4:6, 22:28] = WHITE
    mask = ins.text_mask(crop, ins.FIELDS["timer"])
    assert mask[4:6, 22:28].all()
    assert not mask[:, :20].any()


def test_dark_text_is_looked_for_only_inside_the_white_row() -> None:
    crop = np.full((20, 30, 3), SEA, dtype=np.uint8)  # dark sea around
    crop[5:15, 2:28] = WHITE
    crop[8:12, 10:14] = INK
    mask = ins.text_mask(crop, ins.FIELDS["twa"])
    assert mask[8:12, 10:14].all()
    assert mask.sum() == 16  # nothing from the sea


def test_lines_dividers_edge_pieces_and_specks_are_cleaned_away() -> None:
    mask = np.zeros((20, 60), dtype=bool)
    mask[5:15, 20:26] = True  # a character
    mask[2, 5:55] = True  # a border line, longer than the crop is high
    mask[:, 40] = True  # a full-height divider
    mask[6:12, 0:3] = True  # a piece of a label, cut by the left edge
    mask[18:20, 30:50] = True  # a progress bar below the line of text
    mask[9, 57] = True  # a speck by the right edge
    clean = ins.clean(mask)
    assert clean[5:15, 20:26].all()
    assert clean.sum() == 60  # only the character is left


def test_stacked_pieces_are_one_character_side_by_side_ones_are_not() -> None:
    mask = np.zeros((20, 40), dtype=bool)
    mask[4:7, 5:8] = mask[13:16, 5:8] = True  # a colon: two dots, stacked
    mask[2:18, 15:22] = True  # a character
    mask[2:18, 23:30] = True  # its neighbour, side by side
    assert ins._characters(mask) == [(5, 8), (15, 22), (23, 30)]


def test_two_characters_touching_are_cut_at_their_thinnest_column() -> None:
    mask = np.zeros((16, 40), dtype=bool)
    mask[:, 5:17] = True
    mask[:, 18:30] = True
    mask[7:9, 17] = True  # a one-pixel bridge: one piece, wider than tall
    spans = ins._characters(mask)
    assert len(spans) == 2
    assert spans[0][1] == 17 or spans[1][0] == 17


def test_the_unit_after_the_widest_gap_and_a_degree_sign_are_dropped() -> None:
    mask = np.zeros((20, 80), dtype=bool)
    for x in (5, 15):
        mask[2:18, x : x + 7] = True  # two digits
    for x in (40, 50, 60):
        mask[2:18, x : x + 7] = True  # the unit, after the widest gap
    assert len(ins.split_characters(mask, has_unit=True)) == 2
    angle = np.zeros((20, 40), dtype=bool)
    angle[2:18, 5:12] = True
    angle[2:7, 15:19] = True  # a degree sign, all in the top half
    assert len(ins.split_characters(angle)) == 1


# --- recognising ----------------------------------------------------------------------


def test_the_nearest_example_wins_and_doubt_is_refused() -> None:
    a = np.zeros(ins.GLYPH_SHAPE, dtype=np.float32)
    b = np.zeros(ins.GLYPH_SHAPE, dtype=np.float32)
    a[:, :10] = 1.0
    b[:10, :] = 1.0
    templates = ins.Templates({"f": {"a": a[None], "b": b[None]}})
    assert templates.recognise(a, "f") == "a"
    blend = ((a + b) / 2).astype(np.float32)  # as near to both
    assert templates.recognise(blend, "f") is None
    far = np.ones(ins.GLYPH_SHAPE, dtype=np.float32)
    assert templates.recognise(far, "f") is None
    # With a single character to choose from there is no doubt to refuse
    # on, so only the distance can: far from every example is no reading.
    only_a = ins.Templates({"f": {"a": a[None]}})
    assert only_a.recognise(a, "f") == "a"
    assert only_a.recognise(far, "f") is None
    assert templates.recognise(a, "another font") is None


def test_a_one_cell_shift_does_not_matter() -> None:
    a = np.zeros(ins.GLYPH_SHAPE, dtype=np.float32)
    a[5:15, 5:10] = 1.0
    assert ins._distance(np.roll(a, 1, axis=1), a) == 0.0
    assert ins._distance(np.roll(a, 3, axis=1), a) > 0.0


def test_templates_survive_a_save_and_load(
    templates: ins.Templates, tmp_path: Path
) -> None:
    path = tmp_path / "t.npz"
    templates.save(path)
    loaded = ins.Templates.load(path)
    assert loaded.glyphs.keys() == templates.glyphs.keys()
    for font, chars in templates.glyphs.items():
        for char, examples in chars.items():
            assert np.array_equal(loaded.glyphs[font][char], examples)


@pytest.mark.parametrize(
    ("text", "value"), [("-01:20", -80.0), ("00:47", 47.0), ("12:05", 725.0)]
)
def test_the_timer_is_seconds_negative_before_the_start(
    text: str, value: float
) -> None:
    assert ins._timer_seconds(text) == value


# --- building and measuring from a labelled recording ---------------------------------


def test_build_and_evaluate_from_a_labelled_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Ten frames with values and a menu with none, at an odd position so it
    # is among the frames read, not the ones learned from.
    rows = [*TRAIN, ("21.7", "-104", "15.3", "-00:35", "6/6"), *TRAIN[:4]]
    recording = tmp_path / "rec"
    recording.mkdir()
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", *NAMES])
        for i, values in enumerate(rows):
            Image.fromarray(_game_frame(*values)).save(recording / f"frame_{i:06d}.png")
            writer.writerow([i, *values])
        writer.writerow([len(rows), "", "", "", "", ""])  # a menu: nothing to read
    Image.fromarray(np.full((SIZE[1], SIZE[0], 3), SEA, np.uint8)).save(
        recording / f"frame_{len(rows):06d}.png"
    )

    out = ins.main(
        ["build", str(recording), str(labels), "--out", str(tmp_path / "t.npz")]
    )
    assert out == tmp_path / "t.npz"
    assert "Saved templates" in capsys.readouterr().out

    # Templates from the even frames, readings of the odd ones: 5 frames
    # with values, and the menu, where nothing must be read.
    scores = ins.main(["evaluate", str(recording), str(labels)])
    assert isinstance(scores, dict)
    assert all(s.total == 5 for s in scores.values())
    assert sum(s.absent_ok for s in scores.values()) == len(ins.FIELDS)
    assert sum(s.correct for s in scores.values()) >= 20
