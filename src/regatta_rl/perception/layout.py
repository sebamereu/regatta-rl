"""Where each instrument is on the game's screen (``configs/screen.yaml``).

Perception starts by cutting each instrument out of a frame: the speed
readout, the wind angle, the timer, the map, the buttons. This module
knows where they are, for a frame of any size.

Boxes are measured once, by hand, on a *reference* frame. A frame of a
different size is handled the way the game draws its HUD: each box stays
attached to the left or the right edge of the screen (``anchor``), and its
distance from that edge, its height above the top and its size all scale
with the frame's **height**. A readout by the right edge of a 1280x644
frame is therefore still by the right edge of a 1280x800 one, where plain
fractions of the width would put it in the wrong place. That the game
scales its HUD by height is an assumption, written down here so it gets
checked against a recording of another window shape.

Some instruments move. In the top-right panel, rows appear and disappear
above the white wind row (a VMG row, a red row before the start), so the
wind angle and wind speed slide down by whole rows. Those regions belong
to a *floating group*: in each frame the group's row is found by colour
inside a search area, and its members move with it. :meth:`ScreenLayout.locate`
does that; :meth:`ScreenLayout.box` alone gives where a region was in the
reference frame.

Check a layout by eye::

    uv run python -m regatta_rl.perception.layout frame.jpg --out boxes.png
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from regatta_rl.config import load_structured

#: The sides a box can be attached to. Only left or right: with sizes
#: scaling by height, a box measured from the bottom lands exactly where the
#: same box measured from the top does, so up/down needs no anchor.
ANCHORS = ("left", "right")

#: An image as an array: ``(height, width, channels)``.
Image = NDArray[np.uint8]


@dataclass
class ReferenceFrame:
    """The frame the boxes were measured on.

    Attributes:
        width: Its width in pixels.
        height: Its height in pixels.
    """

    width: int = 1280
    height: int = 644


@dataclass
class Region:
    """One instrument's box.

    Attributes:
        box: ``[x, y, width, height]`` in reference-frame pixels.
        anchor: The screen edge the box is attached to: ``left`` or ``right``.
    """

    box: list[int] = field(default_factory=lambda: [0, 0, 1, 1])
    anchor: str = "left"


@dataclass(frozen=True)
class PixelBox:
    """A box in one particular frame's pixels: ``frame[y0:y1, x0:x1]``.

    Attributes:
        x0: Left edge (inclusive).
        y0: Top edge (inclusive).
        x1: Right edge (exclusive).
        y1: Bottom edge (exclusive).
    """

    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class FloatingGroup:
    """Regions that move together with a white row (``floating:``).

    Attributes:
        search: ``[x, y, width, height]`` where the row can be, reference
            pixels.
        anchor: The edge ``search`` is attached to.
        probe: ``[x, width]``: the columns, reference pixels, that are
            white along the row.
        reference_top: The row's top in the reference frame.
        row_height: The row's height in the reference frame.
        members: The regions that move with it.
    """

    search: list[int] = field(default_factory=lambda: [0, 0, 1, 1])
    anchor: str = "left"
    probe: list[int] = field(default_factory=lambda: [0, 1])
    reference_top: int = 0
    row_height: int = 1
    members: list[str] = field(default_factory=list)


#: A pixel counts as white when all three channels are above this.
WHITE_LEVEL = 200

#: A row of pixels belongs to the white row when this fraction of the probe
#: strip is white (digits printed on the row darken the rest).
WHITE_FRACTION = 0.3

#: White stretches this close (reference pixels) are one row: dark digits
#: cut a row into pieces.
MERGE_GAP = 6


@dataclass
class ScreenLayout:
    """``configs/screen.yaml``: every instrument's box.

    Attributes:
        reference: The frame the boxes were measured on.
        regions: Each instrument's box, by name.
        floating: Groups of regions that move together.
    """

    reference: ReferenceFrame = field(default_factory=ReferenceFrame)
    regions: dict[str, Region] = field(default_factory=dict)
    floating: dict[str, FloatingGroup] = field(default_factory=dict)

    def _scaled(
        self, box: Sequence[int], anchor: str, frame_width: int, frame_height: int
    ) -> PixelBox:
        """A reference-frame box, moved and scaled into a frame of this size."""
        ref = self.reference
        x, y, w, h = box
        scale = frame_height / ref.height
        # Distance from the anchored edge, scaled; then back to the left.
        left = frame_width - (ref.width - x) * scale if anchor == "right" else x * scale
        top = y * scale
        x0, y0 = round(left), round(top)
        x1, y1 = round(left + w * scale), round(top + h * scale)
        return PixelBox(
            max(0, x0), max(0, y0), min(frame_width, x1), min(frame_height, y1)
        )

    def find_row(self, frame: Image, group: str) -> int | None:
        """Where a floating group's white row starts in ``frame``, in pixels.

        Args:
            frame: A screenshot.
            group: A group under ``floating:``.

        Returns:
            The row's top (frame pixels), or ``None`` if no white stretch of
            about the row's height is in the search area (the HUD is hidden,
            or the frame is not the race).
        """
        g = self.floating[group]
        height, width = frame.shape[:2]
        scale = height / self.reference.height
        area = self._scaled(g.search, g.anchor, width, height)
        x, w = g.probe
        strip = self._scaled([x, g.search[1], w, g.search[3]], g.anchor, width, height)
        pixels = frame[area.y0 : area.y1, strip.x0 : strip.x1, :3]
        white = (pixels.min(axis=2) > WHITE_LEVEL).mean(axis=1) > WHITE_FRACTION
        runs: list[list[int]] = []
        for y in np.flatnonzero(white):
            if runs and y - runs[-1][1] <= MERGE_GAP * scale:
                runs[-1][1] = int(y)
            else:
                runs.append([int(y), int(y)])
        expected = g.row_height * scale
        for start, end in runs:
            if 0.7 * expected <= end - start + 1 <= 1.4 * expected:
                return area.y0 + start
        return None

    def locate(self, frame: Image) -> dict[str, PixelBox]:
        """Every region's box in ``frame``, floating ones where found.

        Args:
            frame: A screenshot.

        Returns:
            Box by region name. A floating region whose row is not found is
            left out, so a missing reading is never a wrong one.
        """
        height, width = frame.shape[:2]
        scale = height / self.reference.height
        floating_member = {m: g for g, fg in self.floating.items() for m in fg.members}
        boxes: dict[str, PixelBox] = {}
        offsets: dict[str, int | None] = {}
        for name, region in self.regions.items():
            b = self._scaled(region.box, region.anchor, width, height)
            group = floating_member.get(name)
            if group is not None:
                if group not in offsets:
                    top = self.find_row(frame, group)
                    reference = round(self.floating[group].reference_top * scale)
                    offsets[group] = None if top is None else top - reference
                shift = offsets[group]
                if shift is None:
                    continue
                b = PixelBox(
                    b.x0, max(0, b.y0 + shift), b.x1, min(height, b.y1 + shift)
                )
            boxes[name] = b
        return boxes

    def box(self, name: str, frame_width: int, frame_height: int) -> PixelBox:
        """Where instrument ``name`` is in a frame of the given size.

        Args:
            name: A region in ``configs/screen.yaml``.
            frame_width: The frame's width in pixels.
            frame_height: The frame's height in pixels.

        Returns:
            The box, clipped to the frame.

        Raises:
            KeyError: If there is no such region; the message lists them.
        """
        if name not in self.regions:
            raise KeyError(f"no region {name!r}; regions: {', '.join(self.regions)}")
        region = self.regions[name]
        return self._scaled(region.box, region.anchor, frame_width, frame_height)

    def crop(self, frame: Image, name: str) -> Image | None:
        """Cut instrument ``name`` out of ``frame``.

        Args:
            frame: A screenshot, ``(height, width, channels)``.
            name: A region in ``configs/screen.yaml``.

        Returns:
            The crop (a view into ``frame``, not a copy), or ``None`` for a
            floating region whose row is not in this frame.

        Raises:
            KeyError: If there is no such region.
        """
        if name not in self.regions:
            raise KeyError(f"no region {name!r}; regions: {', '.join(self.regions)}")
        b = self.locate(frame).get(name)
        return None if b is None else frame[b.y0 : b.y1, b.x0 : b.x1]

    def mask(self, frame: Image, names: Sequence[str]) -> Image:
        """A copy of ``frame`` with the named regions blacked out.

        For privacy: ``mask(frame, ["leaderboard"])`` hides other players'
        names before a frame leaves this machine (``docs/ETHICS.md``).

        Args:
            frame: A screenshot.
            names: Regions to black out.

        Returns:
            The masked copy; ``frame`` itself is unchanged.
        """
        out = frame.copy()
        for name in names:
            b = self.box(name, frame.shape[1], frame.shape[0])
            out[b.y0 : b.y1, b.x0 : b.x1] = 0
        return out


def load_layout(name: str = "screen", overrides: Sequence[str] = ()) -> ScreenLayout:
    """Load and validate the screen layout.

    Args:
        name: Config name or path.
        overrides: Dotted-path assignments.

    Returns:
        The layout.

    Raises:
        ValueError: If a box or anchor is malformed, or lies outside the
            reference frame.
    """
    layout = load_structured(name, ScreenLayout, overrides)
    ref = layout.reference
    if ref.width < 1 or ref.height < 1:
        raise ValueError(f"reference size must be positive, got {ref}")
    for region_name, region in layout.regions.items():
        if region.anchor not in ANCHORS:
            raise ValueError(
                f"{region_name}: anchor must be one of {ANCHORS}, got {region.anchor!r}"
            )
        if len(region.box) != 4:
            raise ValueError(f"{region_name}: box must be [x, y, width, height]")
        x, y, w, h = region.box
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > ref.width or y + h > ref.height:
            raise ValueError(
                f"{region_name}: box {region.box} is not inside the "
                f"{ref.width}x{ref.height} reference frame"
            )
    for group_name, group in layout.floating.items():
        if group.anchor not in ANCHORS:
            raise ValueError(f"floating {group_name}: unknown anchor {group.anchor!r}")
        missing = [m for m in group.members if m not in layout.regions]
        if missing:
            raise ValueError(f"floating {group_name}: no regions {missing}")
        if len(group.search) != 4 or len(group.probe) != 2 or group.row_height < 1:
            raise ValueError(
                f"floating {group_name}: need search [x, y, w, h], probe [x, w] "
                "and a positive row_height"
            )
    return layout


def draw_layout(frame: Image, layout: ScreenLayout) -> Image:
    """``frame`` with every region outlined and labelled, to check by eye.

    Args:
        frame: A screenshot.
        layout: The layout to draw.

    Returns:
        A new image.
    """
    from PIL import Image as PILImage
    from PIL import ImageDraw

    picture = PILImage.fromarray(frame[..., :3])
    draw = ImageDraw.Draw(picture)
    for name, b in layout.locate(frame).items():
        draw.rectangle((b.x0, b.y0, b.x1 - 1, b.y1 - 1), outline=(255, 0, 255), width=2)
        draw.text((b.x0 + 2, b.y1 + 1), name, fill=(255, 0, 255))
    return np.asarray(picture)


def main(argv: Sequence[str] | None = None) -> Path:
    """Draw the layout on a frame and save the picture.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        Where the picture was saved.
    """
    import imageio.v3 as iio

    parser = argparse.ArgumentParser(
        description="Draw configs/screen.yaml's boxes on a frame, to check them."
    )
    parser.add_argument("frame", type=Path, help="a frame, e.g. frame_000400.jpg")
    parser.add_argument("--out", type=Path, default=Path("boxes.png"))
    args = parser.parse_args(argv)
    iio.imwrite(args.out, draw_layout(iio.imread(args.frame), load_layout()))
    print(f"Saved {args.out}")
    out: Path = args.out
    return out


if __name__ == "__main__":
    main()
