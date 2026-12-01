r"""Reading the game's buttons: is best VMG on, where is the spinnaker?

Two of the four buttons show the boat's state, and the agent observes
both (``best_vmg_on`` and the ``spinnaker_*`` features):

* **Best VMG** is dark teal when off, and turns **green**, with "AUTO"
  above its label, when on. Colour alone decides: the share of the
  button's pixels that are clearly green.
* **The spinnaker button** shows what pressing it would do. **Down**: a
  sail with a curved arrow over it (hoist). **Up**: a big white sail with
  an arrow under it (drop). **Changing**: a ring with the seconds left
  ("2.5s") while it goes up or down. Its white icon is compared with
  hand-labelled examples, the same nearest-example matching as the
  instruments' characters (:mod:`regatta_rl.perception.instruments`).

The tack and flap buttons never change, so they say nothing.

Boats, buoys and the mouse pointer sometimes pass in front of a button.
As with the instruments, an unclear button is ``None``, never a guess.
Which way a "changing" spinnaker is going is not on the button: it is
whichever state came before, which the bridge (Phase 4) can track.

The examples live in ``data/templates/buttons.npz`` (git-ignored: cut from
the game's screen). Build and check them like the instruments'::

    uv run python -m regatta_rl.perception.buttons build \\
        data/recordings/<recording> data/labels/<buttons labels>.csv
    uv run python -m regatta_rl.perception.buttons evaluate \\
        data/recordings/<recording> data/labels/<buttons labels>.csv
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from regatta_rl.config import PROJECT_ROOT
from regatta_rl.perception.instruments import (
    MAX_TEXT_COLOUR,
    Glyph,
    Templates,
    _shrink,
    load_labelled,
)
from regatta_rl.perception.layout import Image, ScreenLayout, load_layout

#: Spinnaker states the button shows.
SPINNAKER_STATES = ("down", "changing", "up")

#: Where the spinnaker examples are saved by default.
DEFAULT_EXAMPLES = "data/templates/buttons.npz"

#: A pixel is "clearly green" when its green channel beats red by this
#: much and blue by :data:`GREEN_OVER_BLUE`; the off button's teal does not.
GREEN_OVER_RED = 50
GREEN_OVER_BLUE = 30

#: Best VMG is on above this share of green pixels, off below
#: :data:`GREEN_OFF`; in between (something in front of it) it is unclear.
GREEN_ON = 0.35
GREEN_OFF = 0.08

#: Whatever its state, the button shows white text or a white icon: with
#: less than this share of white pixels, it is not on screen.
MIN_WHITE = 0.03

#: A pixel of a white label or icon: every channel above this, colourless.
WHITE_LEVEL = 190


def _white(crop: Image) -> NDArray[np.bool_]:
    """White (bright and colourless) pixels: labels and icons."""
    rgb = crop[..., :3].astype(np.int16)
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    white: NDArray[np.bool_] = (low > WHITE_LEVEL) & (high - low < MAX_TEXT_COLOUR)
    return white


def read_best_vmg(frame: Image, layout: ScreenLayout) -> bool | None:
    """Whether the best-VMG autopilot is on.

    Args:
        frame: A screenshot.
        layout: Where the buttons are.

    Returns:
        ``True`` (green), ``False`` (teal), or ``None`` if the button is
        not on screen or something in front of it makes it unclear.
    """
    crop = layout.crop(frame, "button_best_vmg")
    if crop is None:
        return None
    rgb = crop[..., :3].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    green = float(((g - r > GREEN_OVER_RED) & (g - b > GREEN_OVER_BLUE)).mean())
    if green > GREEN_ON:
        return True  # its label is tinted green then, so not "white"
    if green >= GREEN_OFF:
        return None  # partly green: something in front of it
    if _white(crop).mean() < MIN_WHITE:
        return None  # no green and no white label: not on screen
    return False


def spinnaker_glyph(frame: Image, layout: ScreenLayout) -> Glyph | None:
    """The spinnaker button's white icon, drawn into the comparison grid.

    The whole button, not just the icon's own box: where the arrow is (over
    the sail, or under it) is part of what tells hoist from drop.

    Args:
        frame: A screenshot.
        layout: Where the buttons are.

    Returns:
        The icon, or ``None`` if the button is not on screen.
    """
    crop = layout.crop(frame, "button_spinnaker")
    if crop is None:
        return None
    white = _white(crop)
    if white.mean() < MIN_WHITE:
        return None
    return _shrink(white)


def read_spinnaker(
    frame: Image, layout: ScreenLayout, examples: Templates
) -> str | None:
    """The spinnaker state the button shows: down, changing or up.

    Args:
        frame: A screenshot.
        layout: Where the buttons are.
        examples: Labelled spinnaker icons (font ``"spinnaker"``).

    Returns:
        One of :data:`SPINNAKER_STATES`, or ``None`` if unclear.
    """
    glyph = spinnaker_glyph(frame, layout)
    return None if glyph is None else examples.recognise(glyph, "spinnaker")


def build_examples(
    labelled: Sequence[tuple[Image, dict[str, str]]], layout: ScreenLayout
) -> Templates:
    """Collect every labelled spinnaker icon as an example.

    Args:
        labelled: ``(frame, {"spinnaker": state, ...})``; empty states are
            skipped.
        layout: Where the buttons are.

    Returns:
        The examples, under the font ``"spinnaker"``.
    """
    found: dict[str, list[Glyph]] = {}
    for frame, values in labelled:
        state = values.get("spinnaker", "")
        glyph = spinnaker_glyph(frame, layout)
        if state and glyph is not None:
            found.setdefault(state, []).append(glyph)
    return Templates({"spinnaker": {s: np.stack(g) for s, g in found.items()}})


@dataclass(frozen=True)
class ButtonScore:
    """How well one button was read.

    Attributes:
        correct: Read, and equal to the hand-read state.
        wrong: Read, and different.
        refused: Not read though a state was there.
        absent_ok: No button there, and none read.
    """

    correct: int = 0
    wrong: int = 0
    refused: int = 0
    absent_ok: int = 0


def evaluate(
    labelled: Sequence[tuple[int, Image, dict[str, str]]], layout: ScreenLayout
) -> tuple[dict[str, ButtonScore], list[str]]:
    """Learn from every other labelled frame; read the buttons of the rest.

    Args:
        labelled: ``(frame number, frame, values)`` in order.
        layout: Where the buttons are.

    Returns:
        A score per button, and a line for every wrong reading.
    """
    examples = build_examples(
        [(f, v) for i, (_, f, v) in enumerate(labelled) if i % 2 == 0], layout
    )
    counts = {"best_vmg": [0, 0, 0, 0], "spinnaker": [0, 0, 0, 0]}
    mistakes = []
    for i, (number, frame, values) in enumerate(labelled):
        if i % 2 == 0:
            continue
        vmg = read_best_vmg(frame, layout)
        readings: dict[str, str | None] = {
            "best_vmg": None if vmg is None else ("on" if vmg else "off"),
            "spinnaker": read_spinnaker(frame, layout, examples),
        }
        for name, got in readings.items():
            expected, c = values.get(name, ""), counts[name]
            if not expected:
                c[3 if got is None else 1] += 1
                if got is not None:
                    mistakes.append(f"frame {number} {name}: read {got}, none there")
            elif got is None:
                c[2] += 1
            elif got == expected:
                c[0] += 1
            else:
                c[1] += 1
                mistakes.append(f"frame {number} {name}: read {got}, was {expected}")
    return {name: ButtonScore(*c) for name, c in counts.items()}, mistakes


def main(argv: Sequence[str] | None = None) -> dict[str, ButtonScore] | Path:
    """``build`` the spinnaker examples, or ``evaluate`` the button reader.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        The scores (``evaluate``) or where the examples were saved (``build``).
    """
    parser = argparse.ArgumentParser(description="Read the game's buttons.")
    parser.add_argument("command", choices=["build", "evaluate"])
    parser.add_argument("recording", type=Path, help="a folder of frames")
    parser.add_argument("labels", type=Path, help="CSV: frame,best_vmg,spinnaker")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / DEFAULT_EXAMPLES)
    args = parser.parse_args(argv)
    layout = load_layout()
    labelled = load_labelled(args.recording, args.labels)
    if args.command == "build":
        examples = build_examples([(f, v) for _, f, v in labelled], layout)
        examples.save(args.out)
        counts = {s: len(e) for s, e in examples.glyphs["spinnaker"].items()}
        print(f"Saved spinnaker examples {counts} to {args.out}")
        out: Path = args.out
        return out
    scores, mistakes = evaluate(labelled, layout)
    print(f"{'button':<12}{'correct':>9}{'wrong':>7}{'refused':>9}{'absent':>8}")
    for name, s in scores.items():
        print(f"{name:<12}{s.correct:>9}{s.wrong:>7}{s.refused:>9}{s.absent_ok:>8}")
    for line in mistakes:
        print("  " + line)
    return scores


if __name__ == "__main__":
    main()
