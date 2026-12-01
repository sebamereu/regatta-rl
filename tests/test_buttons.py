"""Tests for reading the buttons, on frames drawn here, not the game's."""

import csv
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.perception import buttons as bt
from regatta_rl.perception.instruments import Templates
from regatta_rl.perception.layout import load_layout

pytest.importorskip("PIL")
from PIL import Image, ImageDraw

LAYOUT = load_layout()
SIZE = (LAYOUT.reference.width, LAYOUT.reference.height)
SEA = (20, 70, 110)
TEAL = (36, 64, 70)
GREEN = (40, 170, 60)
BLUE = (40, 150, 200)
WHITE = (255, 255, 255)


def _frame(
    vmg: str | None = "off", spinnaker: str | None = "down"
) -> NDArray[np.uint8]:
    """A frame with the two buttons in these states (``None``: not on screen)."""
    picture = Image.new("RGB", SIZE, SEA)
    draw = ImageDraw.Draw(picture)
    if vmg is not None:
        b = LAYOUT.box("button_best_vmg", *SIZE)
        draw.rectangle((b.x0, b.y0, b.x1, b.y1), fill=GREEN if vmg == "on" else TEAL)
        label = (200, 240, 200) if vmg == "on" else WHITE  # tinted green when on
        draw.text((b.x0 + 20, b.y0 + 30), "BEST VMG", fill=label)
        draw.rectangle((b.x0 + 20, b.y0 + 50, b.x0 + 80, b.y0 + 60), fill=label)
    if spinnaker is not None:
        b = LAYOUT.box("button_spinnaker", *SIZE)
        draw.rectangle((b.x0, b.y0, b.x1, b.y1), fill=BLUE)
        cx, cy = (b.x0 + b.x1) // 2, (b.y0 + b.y1) // 2
        if spinnaker == "down":  # a small sail, the arrow over it
            draw.polygon([(cx, cy - 10), (cx, cy + 25), (cx + 20, cy + 25)], fill=WHITE)
            draw.arc((cx - 30, cy - 40, cx + 30, cy), 200, 340, fill=WHITE, width=5)
        elif spinnaker == "up":  # a big sail, the arrow under it
            draw.polygon(
                [(cx - 25, cy - 30), (cx - 25, cy + 15), (cx + 20, cy + 15)], fill=WHITE
            )
            draw.arc((cx - 30, cy, cx + 30, cy + 40), 20, 160, fill=WHITE, width=5)
        else:  # changing: a ring and the seconds left
            draw.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), outline=WHITE, width=3)
            draw.text((cx - 12, cy - 5), "2.5s", fill=WHITE)
    return np.array(picture)


@pytest.fixture(scope="module")
def examples() -> Templates:
    labelled = [(_frame(spinnaker=s), {"spinnaker": s}) for s in bt.SPINNAKER_STATES]
    return bt.build_examples(labelled, LAYOUT)


# --- best VMG -------------------------------------------------------------------------


@pytest.mark.parametrize(("state", "on"), [("on", True), ("off", False)])
def test_best_vmg_is_on_when_green(state: str, on: bool) -> None:
    assert bt.read_best_vmg(_frame(vmg=state), LAYOUT) is on


def test_without_the_button_best_vmg_is_not_read() -> None:
    assert bt.read_best_vmg(_frame(vmg=None), LAYOUT) is None


def test_a_half_covered_button_is_unclear_not_guessed() -> None:
    frame = _frame(vmg="on")
    b = LAYOUT.box("button_best_vmg", *SIZE)
    # A white sail in front of most of it: some green, some white, neither
    # enough to say.
    frame[b.y0 : b.y1, b.x0 : (b.x0 + b.x1) // 2 + 15] = WHITE
    assert bt.read_best_vmg(frame, LAYOUT) is None


# --- the spinnaker --------------------------------------------------------------------


@pytest.mark.parametrize("state", bt.SPINNAKER_STATES)
def test_each_spinnaker_state_is_recognised(examples: Templates, state: str) -> None:
    assert bt.read_spinnaker(_frame(spinnaker=state), LAYOUT, examples) == state


def test_without_the_button_the_spinnaker_is_not_read(examples: Templates) -> None:
    assert bt.read_spinnaker(_frame(spinnaker=None), LAYOUT, examples) is None


def test_an_icon_like_none_of_the_examples_is_refused(examples: Templates) -> None:
    frame = _frame(spinnaker=None)
    b = LAYOUT.box("button_spinnaker", *SIZE)
    frame[b.y0 : b.y1, b.x0 : b.x1] = BLUE
    frame[b.y0 + 5 : b.y1 - 5, b.x0 + 5 : b.x0 + 25] = WHITE  # a white block
    assert bt.read_spinnaker(frame, LAYOUT, examples) is None


# --- learning and measuring from a labelled recording ---------------------------------


def test_build_and_evaluate_from_a_labelled_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    states: list[tuple[str | None, str | None]] = [
        ("off", "down"),
        ("on", "up"),
        ("on", "changing"),
    ] * 3
    states.append((None, None))  # odd position: among the frames read
    states.append(("off", "down"))
    recording = tmp_path / "rec"
    recording.mkdir()
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "best_vmg", "spinnaker"])
        for i, (vmg, spin) in enumerate(states):
            Image.fromarray(_frame(vmg, spin)).save(recording / f"frame_{i:06d}.png")
            writer.writerow([i, vmg or "", spin or ""])

    saved = tmp_path / "b.npz"
    out = bt.main(["build", str(recording), str(labels), "--out", str(saved)])
    assert out == saved
    assert "Saved spinnaker examples" in capsys.readouterr().out

    scores = bt.main(["evaluate", str(recording), str(labels)])
    assert isinstance(scores, dict)
    for score in scores.values():
        assert score.wrong == 0 and score.refused == 0
        assert score.correct == 4 and score.absent_ok == 1
