r"""Reading the game's instruments: speed, wind angle, wind, timer, leg.

The game prints its readouts in fixed fonts: a "digital display" font for
the speeds and the wind angle, a rounded one for the timer and the leg.
For a fixed font, comparing each character with a reference picture of
every character (*template matching*) is simpler, faster and easier to
check than general-purpose OCR. One reading, step by step:

1. **Cut** the instrument out of the frame (:mod:`regatta_rl.perception.layout`).
2. **Black and white.** Light text (white or grey digits on a dark or red
   panel, or on the sky) is *bright and colourless*: blue sky and a red
   panel are bright but coloured, so they are not mistaken for text. Dark
   text (black digits on the white wind row) is looked for only inside
   the white row, never in the sea around it.
3. **Clean**: any horizontal stroke much longer than a character (a
   border), a full-height divider, any piece of a neighbouring label cut by
   the box's edge, and anything above or below the line of text (the
   timer's progress bar) are not characters.
4. **Split** into characters: pieces of connected text pixels, with pieces
   stacked one above the other joined (the two dots of a colon, the
   separate segments of a small digital digit, chained through its
   horizontal bars). Not plain gaps between columns: in the
   bold "2/6" the slash leans over its neighbours, so no empty column
   separates them. Drop the unit (``NDS``): it starts after the widest gap.
5. **Recognise** each character: scale it to the line's height, centre it
   in a fixed-size grid of cells, each the fraction of its pixels that is
   text, and find the nearest of the labelled examples, allowing for a
   one-cell shift (the same digit can land a pixel apart in two frames).
   Every example is kept, not their average: averaging the small digital
   digits blurred away the one segment that tells a 9 from a 5. Refused,
   not guessed, when it is far from every example, or about as near to
   two: in a digital font a 6 and an 8 differ by one segment, and a coin
   toss between them is worse than no reading.
6. **Check the format** (a speed is ``24.2``, a timer ``-00:47``) and turn
   it into a number. Anything that does not fit is refused.

A refused reading is ``None``. Downstream, a missing number is handled;
a wrong one would silently mislead the agent.

The templates
-------------
Built from frames whose values were read by hand (``build``), and saved
under ``data/templates/``, which git ignores: they are pictures of the
game's font, cut from the game's screen, and screenshots of the game are
not ours to redistribute (``docs/ETHICS.md``). Anyone using this project
builds their own from their own recordings, with one command::

    uv run python -m regatta_rl.perception.instruments build \\
        data/recordings/<recording> data/labels/<labels>.csv
    uv run python -m regatta_rl.perception.instruments evaluate \\
        data/recordings/<recording> data/labels/<labels>.csv

``evaluate`` builds the templates from every other labelled frame and
reads the rest, so it never scores the reader on the frames it learned
from.
"""

import argparse
import csv
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from regatta_rl.config import PROJECT_ROOT
from regatta_rl.perception.layout import Image, ScreenLayout, load_layout

#: The grid every character is drawn into before comparing: (rows,
#: columns). Characters are scaled to the rows and centred in the columns,
#: so a narrow 1 stays narrow.
GLYPH_SHAPE = (20, 20)

#: A character must be at least this much nearer its best character than
#: its second best (distance ratio), or it is refused as ambiguous.
MIN_MARGIN = 0.85

#: A character farther than this from every example (mean absolute
#: difference of its cells, 0 to 1) is not recognised.
MAX_DISTANCE = 0.2

#: Where templates are saved by default.
DEFAULT_TEMPLATES = "data/templates/instruments.npz"

Mask = NDArray[np.bool_]
Glyph = NDArray[np.float32]


@dataclass(frozen=True)
class Field:
    """How to read one instrument.

    Attributes:
        font: Which set of templates its characters are compared with.
        light_text: Light text on a darker or coloured background (``True``)
            or dark text on the white wind row (``False``).
        threshold: For light text, where between the background (0) and the
            brightest text (1) the cut is, a fraction; for dark text, the
            brightness (brightest channel) text is below, 0-255.
        has_unit: Whether a unit (``NDS``) follows the value, to be dropped.
        pattern: The value's format, a regular expression on the
            recognised characters.
        parse: Turns the matched text into the value.
    """

    font: str
    light_text: bool
    threshold: float
    has_unit: bool
    pattern: str
    parse: Callable[[str], float | tuple[int, int]]


def _timer_seconds(text: str) -> float:
    """``-01:20`` -> -80 (before the start), ``00:47`` -> 47."""
    sign = -1.0 if text.startswith("-") else 1.0
    minutes, seconds = text.lstrip("-").split(":")
    return sign * (int(minutes) * 60 + int(seconds))


def _leg(text: str) -> tuple[int, int]:
    """``2/6`` -> (2, 6): leg 2 of 6."""
    current, total = text.split("/")
    return int(current), int(total)


#: The instruments this module reads, by region name in ``screen.yaml``.
FIELDS: dict[str, Field] = {
    "boat_speed": Field("digital", True, 0.5, True, r"\d{1,2}\.\d", float),
    # Dark digits on the white row: small, so their thinnest segment comes
    # out light; a high cut keeps it (9 and 5 differ by that segment).
    "wind_speed": Field("digital", False, 190, True, r"\d{1,2}\.\d", float),
    # As high, so the strokes of the small digits join up; the degree sign
    # that also appears is dropped as a character wholly in the top half.
    "twa": Field("digital", False, 210, False, r"-?\d{1,3}", float),
    "timer": Field("rounded", True, 0.5, False, r"-?\d\d:\d\d", _timer_seconds),
    "leg": Field("bold", True, 0.5, False, r"\d{1,2}/\d{1,2}", _leg),
}

#: Light text is colourless: its channels differ by less than this. Blue
#: sky and a red panel differ by far more.
MAX_TEXT_COLOUR = 60

#: A pixel of the white wind row: every channel above this.
WHITE_LEVEL = 200


# --- pixels to characters -------------------------------------------------------------


def text_mask(crop: Image, field: Field) -> Mask:
    """Which pixels of an instrument's crop are text.

    Args:
        crop: The instrument, ``(height, width, channels)``.
        field: How it is printed.

    Returns:
        ``True`` for text pixels.
    """
    rgb = crop[..., :3].astype(np.int16)
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    if field.light_text:
        # Between the background (most of the crop) and the brightest text:
        # the timer is grey on black while waiting, white on red or black
        # after, and one fixed level cannot serve all three.
        background = float(np.median(low))
        brightest = float(np.percentile(low, 99))
        bright = low > background + field.threshold * (brightest - background)
        mask: Mask = bright & (high - low < MAX_TEXT_COLOUR)
        return mask
    # Dark text: only inside the white row, never the sea around it.
    white = low > WHITE_LEVEL
    rows = np.flatnonzero(white.mean(axis=1) > 0.3)
    if len(rows) == 0:
        return np.zeros(white.shape, dtype=bool)
    top, bottom = rows[0], rows[-1] + 1
    cols = np.flatnonzero(white[top:bottom].mean(axis=0) > 0.3)
    left, right = cols[0], cols[-1] + 1
    inside = np.zeros(white.shape, dtype=bool)
    inside[top + 1 : bottom - 1, left + 1 : right - 1] = True
    mask = (high < field.threshold) & inside
    return mask


def clean(mask: Mask) -> Mask:
    """Remove what is not a character.

    * a horizontal stroke longer than the crop is high is a line (a
      border): no character is that wide;
    * a column that is text over most of the height is a divider;
    * a piece of text touching the left or right edge is part of a
      neighbouring label the box cut through (only that piece: "0/6" is
      one block of columns, but its "6" is not a piece of the "0");
    * only the tallest band of text rows is kept: a progress bar or a
      speck above or below the line of text is not part of it;
    * a speck of a pixel or two by the left or right edge is noise.

    Args:
        mask: Text pixels of one crop.

    Returns:
        A cleaned copy.
    """
    out = mask.copy()
    height, width = out.shape
    for y in range(height):
        for start, end in _runs(out[y]):
            if end - start > height:
                out[y, start:end] = False
    out[:, out.mean(axis=0) > 0.85] = False
    for x0, y0, x1, y1 in _components(out):
        if x0 == 0 or x1 == width:
            piece = out[y0:y1, x0:x1]
            # Only this piece: clear its pixels inside its own box (another
            # piece can share the box but not the pixels' connectivity).
            out[y0:y1, x0:x1] = piece & ~_component_mask(out, x0, y0, x1, y1)
    bands = _runs(out.any(axis=1))
    if bands:
        top, bottom = max(bands, key=lambda band: band[1] - band[0])
        out[:top] = False
        out[bottom:] = False
        for x0, y0, x1, y1 in _components(out):
            speck = x1 - x0 <= 2 and y1 - y0 <= 0.25 * (bottom - top)
            if speck and (x0 <= 3 or x1 >= width - 3):
                out[y0:y1, x0:x1] = False
    return out


def _runs(line: ArrayLike) -> list[tuple[int, int]]:
    """Runs of ``True``: ``(start, end)``, end exclusive."""
    values = np.asarray(line, dtype=bool)
    runs: list[tuple[int, int]] = []
    start = None
    for x, on in enumerate(values):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def _column_groups(mask: Mask) -> list[tuple[int, int]]:
    """Runs of columns with any text: ``(start, end)``, end exclusive."""
    return _runs(mask.any(axis=0))


def _components(mask: Mask) -> list[tuple[int, int, int, int]]:
    """Bounding boxes ``(x0, y0, x1, y1)`` of 8-connected pieces of text."""
    height, width = mask.shape
    seen = np.zeros_like(mask)
    boxes = []
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        xs, ys = [], []
        while stack:
            y, x = stack.pop()
            xs.append(x)
            ys.append(y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    inside = 0 <= ny < height and 0 <= nx < width
                    if inside and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        boxes.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    return boxes


def _component_mask(mask: Mask, x0: int, y0: int, x1: int, y1: int) -> Mask:
    """The pixels, within a box, of the piece that touches its edge column."""
    box = mask[y0:y1, x0:x1]
    seen = np.zeros_like(box)
    starts = [(y, 0) for y in np.flatnonzero(box[:, 0])]
    starts += [(y, box.shape[1] - 1) for y in np.flatnonzero(box[:, -1])]
    stack = [(int(y), int(x)) for y, x in starts]
    for y, x in stack:
        seen[y, x] = True
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                inside = 0 <= ny < box.shape[0] and 0 <= nx < box.shape[1]
                if inside and box[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return seen


def _characters(mask: Mask) -> list[tuple[int, int]]:
    """Column spans ``(x0, x1)`` of the characters, left to right.

    Connected pieces of text, with pieces that overlap in x while one lies
    wholly above the other joined: the two dots of a colon, the segments
    of a digital digit (its side bars chain through its horizontal ones).
    Pieces side by side at the same height stay apart, even when they
    overlap in x: the leaning slash of "2/6" and its neighbours.
    """
    boxes = _components(mask)
    parent = list(range(len(boxes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, (ax0, ay0, ax1, ay1) in enumerate(boxes):
        for b in range(a + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[b]
            overlaps_x = min(ax1, bx1) > max(ax0, bx0)
            stacked = ay1 <= by0 or by1 <= ay0
            if overlaps_x and stacked:
                parent[root(a)] = root(b)
    spans: dict[int, list[int]] = {}
    for i, (x0, _, x1, _) in enumerate(boxes):
        span = spans.setdefault(root(i), [x0, x1])
        span[0], span[1] = min(span[0], x0), max(span[1], x1)
    rows = np.flatnonzero(mask.any(axis=1))
    line_height = int(rows[-1] - rows[0] + 1) if len(rows) else 0
    cut: list[tuple[int, int]] = []
    for x0, x1 in sorted((x0, x1) for x0, x1 in spans.values()):
        cut.extend(_split_wide(mask, x0, x1, line_height))
    # A piece cut off one character can duplicate another (the top dot of
    # a colon, touching the 1 before it): spans mostly overlapping are one.
    out: list[tuple[int, int]] = []
    for x0, x1 in sorted(cut):
        if out:
            px0, px1 = out[-1]
            if min(px1, x1) - max(px0, x0) >= 0.5 * min(px1 - px0, x1 - x0):
                out[-1] = (px0, max(px1, x1))
                continue
        out.append((x0, x1))
    return out


def _split_wide(
    mask: Mask, x0: int, x1: int, line_height: int
) -> list[tuple[int, int]]:
    """Cut a span wider than the line is tall into characters.

    No character in these fonts is wider than 0.9 of the line's height (the
    widest, a 0 on the timer, is 0.82), so a wider
    piece is two characters touching ("00" on the red timer, "2/" in the
    bold leg counter). Cut at its thinnest column, away from the ends, and
    look again at each half.
    """
    if line_height == 0 or x1 - x0 <= 0.9 * line_height:
        return [(x0, x1)]
    margin = (x1 - x0) // 5
    counts = mask[:, x0 + margin : x1 - margin].sum(axis=0)
    cut = x0 + margin + int(np.argmin(counts))
    return _split_wide(mask, x0, cut, line_height) + _split_wide(
        mask, cut, x1, line_height
    )


def split_characters(mask: Mask, *, has_unit: bool = False) -> list[Glyph]:
    """Cut a cleaned mask into characters, each drawn into :data:`GLYPH_SHAPE`.

    Every character keeps the full height of the text line, not just its
    own: a point sits at the bottom of the line and a minus in the middle,
    and that position is what tells them apart.

    Args:
        mask: Text pixels, cleaned.
        has_unit: Drop everything after the widest gap: the unit (``NDS``),
            set apart from the value by a wider space than any between
            the value's own characters.

    Returns:
        One glyph per character of the value, left to right.
    """
    spans = _characters(mask)
    if has_unit and len(spans) > 1:
        gaps = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
        spans = spans[: int(np.argmax(gaps)) + 1]
    if not spans:
        return []
    rows = np.flatnonzero(mask[:, spans[0][0] : spans[-1][1]].any(axis=1))
    band = mask[rows[0] : rows[-1] + 1]
    # A last character entirely in the top half is a degree sign, not part
    # of the number.
    last_rows = np.flatnonzero(band[:, spans[-1][0] : spans[-1][1]].any(axis=1))
    if len(spans) > 1 and last_rows[-1] < band.shape[0] / 2:
        spans = spans[:-1]
    glyphs = []
    for x0, x1 in spans:
        block = band[:, x0:x1].copy()
        # Only this character's own pixels: a leaning neighbour can reach
        # into its columns.
        glyphs.append(_shrink(block))
    return glyphs


def _shrink(block: Mask) -> Glyph:
    """Draw a character into :data:`GLYPH_SHAPE`, keeping its shape.

    Scaled so the line's height fills the rows, the same scale applied to
    its width, centred in the columns. Each cell is the fraction of the
    pixels it covers that are text.
    """
    out_rows, out_cols = GLYPH_SHAPE
    height, width = block.shape
    scale = out_rows / height
    cols = min(out_cols, max(1, round(width * scale)))
    values = block.astype(np.float32)
    row_edges = np.linspace(0, height, out_rows + 1).astype(int)[:-1]
    col_edges = np.linspace(0, width, cols + 1).astype(int)[:-1]
    sums = np.add.reduceat(
        np.add.reduceat(values, row_edges, axis=0), col_edges, axis=1
    )
    row_sizes = np.diff(np.append(row_edges, height))
    col_sizes = np.diff(np.append(col_edges, width))
    # reduceat on an empty interval returns the element itself: size 1.
    counts = np.outer(np.maximum(row_sizes, 1), np.maximum(col_sizes, 1))
    glyph = np.zeros(GLYPH_SHAPE, dtype=np.float32)
    left = (out_cols - cols) // 2
    glyph[:, left : left + cols] = sums / counts
    return glyph


# --- characters to values -------------------------------------------------------------


def _distance(glyph: Glyph, template: Glyph) -> float:
    """Mean absolute difference, at the best of one-cell shifts each way."""
    best = float("inf")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(glyph, (dy, dx), axis=(0, 1))
            best = min(best, float(np.abs(shifted - template).mean()))
    return best


@dataclass
class Templates:
    """Labelled examples of every character, per font.

    Attributes:
        glyphs: ``font -> character -> examples`` (``(n, rows, cols)``).
    """

    glyphs: dict[str, dict[str, NDArray[np.float32]]]

    def recognise(self, glyph: Glyph, font: str) -> str | None:
        """The character of the nearest example, or ``None`` if unsure.

        Args:
            glyph: One character, :data:`GLYPH_SHAPE`.
            font: Which font's examples to compare with.

        Returns:
            The character, or ``None`` if no example is near, or the nearest
            examples of two characters are about as near (see
            :data:`MIN_MARGIN`).
        """
        distances = sorted(
            (min(_distance(glyph, example) for example in examples), char)
            for char, examples in self.glyphs.get(font, {}).items()
        )
        if not distances or distances[0][0] > MAX_DISTANCE:
            return None
        if len(distances) > 1 and distances[0][0] > MIN_MARGIN * distances[1][0]:
            return None  # about as near to two characters: ambiguous
        return distances[0][1]

    def save(self, path: Path) -> None:
        """Write to an ``.npz`` file (keys ``font|character``).

        Args:
            path: Where to write.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{font}|{char}": examples
            for font, chars in self.glyphs.items()
            for char, examples in chars.items()
        }
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Path) -> "Templates":
        """Read examples written by :meth:`save`.

        Args:
            path: The ``.npz`` file.

        Returns:
            The examples.
        """
        glyphs: dict[str, dict[str, NDArray[np.float32]]] = {}
        with np.load(path) as data:
            for key in data.files:
                font, char = key.split("|", 1)
                glyphs.setdefault(font, {})[char] = data[key].astype(np.float32)
        return cls(glyphs)


def read_text(crop: Image, field: Field, templates: Templates) -> str | None:
    """The characters of an instrument's value, unit dropped.

    Args:
        crop: The instrument's crop.
        field: How it is printed.
        templates: The reference characters.

    Returns:
        The text, or ``None`` if any character is not recognised.
    """
    mask = clean(text_mask(crop, field))
    glyphs = split_characters(mask, has_unit=field.has_unit)
    chars = [templates.recognise(g, field.font) for g in glyphs]
    if not chars or any(c is None for c in chars):
        return None
    return "".join(c for c in chars if c is not None)


def read_field(
    frame: Image, name: str, layout: ScreenLayout, templates: Templates
) -> float | tuple[int, int] | None:
    """Read one instrument from a whole frame.

    Args:
        frame: A screenshot.
        name: An instrument in :data:`FIELDS`.
        layout: Where the instruments are.
        templates: The reference characters.

    Returns:
        The value (knots, degrees, seconds, or ``(leg, legs)``), or
        ``None`` if the instrument is not on screen or not read with
        certainty.
    """
    field = FIELDS[name]
    crop = layout.crop(frame, name)
    if crop is None or crop.size == 0:
        return None
    text = read_text(crop, field, templates)
    if text is None or re.fullmatch(field.pattern, text) is None:
        return None
    return field.parse(text)


def read_instruments(
    frame: Image, layout: ScreenLayout, templates: Templates
) -> dict[str, float | tuple[int, int] | None]:
    """Read every instrument in :data:`FIELDS` from a frame.

    Args:
        frame: A screenshot.
        layout: Where the instruments are.
        templates: The reference characters.

    Returns:
        Value (or ``None``) by instrument name.
    """
    return {name: read_field(frame, name, layout, templates) for name in FIELDS}


# --- learning the examples from labelled frames --------------------------------------


def build_templates(
    examples: Sequence[tuple[Image, dict[str, str]]], layout: ScreenLayout
) -> tuple[Templates, int]:
    """Collect every labelled character as an example.

    Args:
        examples: ``(frame, {instrument: value as printed})``; instruments
            with an empty value are skipped.
        layout: Where the instruments are.

    Returns:
        The templates, and how many labelled readings could not be used
        because their characters did not split into the expected count.
    """
    samples: dict[str, dict[str, list[Glyph]]] = {}
    unusable = 0
    for frame, values in examples:
        for name, value in values.items():
            if name not in FIELDS or not value:
                continue
            field = FIELDS[name]
            crop = layout.crop(frame, name)
            if crop is None:
                unusable += 1
                continue
            mask = clean(text_mask(crop, field))
            glyphs = split_characters(mask, has_unit=field.has_unit)
            chars = value
            if len(glyphs) != len(chars):
                unusable += 1
                continue
            for char, glyph in zip(chars, glyphs, strict=True):
                samples.setdefault(field.font, {}).setdefault(char, []).append(glyph)
    templates: dict[str, dict[str, NDArray[np.float32]]] = {
        font: {char: np.stack(found) for char, found in chars.items()}
        for font, chars in samples.items()
    }
    return Templates(templates), unusable


# --- labelled recordings --------------------------------------------------------------


def load_labelled(
    recording: Path, labels: Path
) -> list[tuple[int, Image, dict[str, str]]]:
    """Frames of a recording with the values read by hand.

    Args:
        recording: A folder of frames (``frame_000123.jpg``).
        labels: A CSV with a ``frame`` column and one column per instrument.

    Returns:
        ``(frame number, frame, values)`` for each labelled row.
    """
    import imageio.v3 as iio

    rows = []
    with labels.open() as f:
        for row in csv.DictReader(f):
            number = int(row.pop("frame"))
            frame = np.asarray(
                iio.imread(next(recording.glob(f"frame_{number:06d}.*")))
            )
            rows.append((number, frame, row))
    return rows


@dataclass(frozen=True)
class FieldScore:
    """How well one instrument was read.

    Attributes:
        correct: Read, and equal to the hand-read value.
        wrong: Read, and different: the dangerous kind of error.
        refused: Not read (``None``) though a value was there.
        absent_ok: No value there, and none read.
    """

    correct: int = 0
    wrong: int = 0
    refused: int = 0
    absent_ok: int = 0

    @property
    def total(self) -> int:
        """Readings that had a value to read."""
        return self.correct + self.wrong + self.refused


def evaluate(
    labelled: Sequence[tuple[int, Image, dict[str, str]]], layout: ScreenLayout
) -> tuple[dict[str, FieldScore], list[str]]:
    """Build templates from every other labelled frame; read the rest.

    Args:
        labelled: From :func:`load_labelled`, in order.
        layout: Where the instruments are.

    Returns:
        A score per instrument, and a line for every wrong reading.
    """
    train = [
        (frame, values) for i, (_, frame, values) in enumerate(labelled) if i % 2 == 0
    ]
    test = [row for i, row in enumerate(labelled) if i % 2 == 1]
    templates, _ = build_templates(train, layout)
    counts = {name: [0, 0, 0, 0] for name in FIELDS}
    mistakes = []
    for number, frame, values in test:
        for name in FIELDS:
            expected_text = values.get(name, "")
            got = read_field(frame, name, layout, templates)
            c = counts[name]
            if not expected_text:
                c[3] += got is None
                if got is not None:
                    c[1] += 1
                    mistakes.append(f"frame {number} {name}: read {got}, nothing there")
                continue
            field = FIELDS[name]
            expected = field.parse(expected_text)
            if got is None:
                c[2] += 1
            elif got == expected:
                c[0] += 1
            else:
                c[1] += 1
                mistakes.append(f"frame {number} {name}: read {got}, was {expected}")
    return {name: FieldScore(*c) for name, c in counts.items()}, mistakes


def main(argv: Sequence[str] | None = None) -> dict[str, FieldScore] | Path:
    """``build`` templates, or ``evaluate`` the reader, from labelled frames.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        The scores (``evaluate``) or where the templates were saved (``build``).
    """
    parser = argparse.ArgumentParser(description="Read the game's instruments.")
    parser.add_argument("command", choices=["build", "evaluate"])
    parser.add_argument("recording", type=Path, help="a folder of frames")
    parser.add_argument("labels", type=Path, help="CSV of hand-read values")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / DEFAULT_TEMPLATES)
    args = parser.parse_args(argv)
    layout = load_layout()
    labelled = load_labelled(args.recording, args.labels)
    if args.command == "build":
        templates, unusable = build_templates(
            [(frame, values) for _, frame, values in labelled], layout
        )
        templates.save(args.out)
        chars = {font: "".join(sorted(c)) for font, c in templates.glyphs.items()}
        print(f"Saved templates {chars} to {args.out} ({unusable} readings unusable)")
        out: Path = args.out
        return out
    scores, mistakes = evaluate(labelled, layout)
    print(f"{'instrument':<12}{'correct':>9}{'wrong':>7}{'refused':>9}")
    for name, s in scores.items():
        print(f"{name:<12}{s.correct:>6}/{s.total:<3}{s.wrong:>6}{s.refused:>9}")
    for line in mistakes:
        print("  " + line)
    return scores


if __name__ == "__main__":
    main()
