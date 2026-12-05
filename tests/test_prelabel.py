"""Tests for pre-labelling: orange proposals, and turning a review into labels."""

import csv
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from regatta_rl.perception import prelabel as pl

pytest.importorskip("cv2")
iio = pytest.importorskip("imageio.v3")

SEA = (20, 70, 110)
ORANGE = (240, 140, 20)


def _image(width: int = 200, height: int = 100) -> np.ndarray:
    return np.full((height, width, 3), SEA, dtype=np.uint8)


def test_files_are_spread_evenly() -> None:
    files = [Path(f"{i}.jpg") for i in range(10)]
    assert [p.stem for p in pl.spread(files, 4)] == ["0", "3", "6", "9"]
    assert pl.spread(files, 20) == files


def test_an_orange_blob_is_proposed_with_a_margin() -> None:
    image = _image()
    image[40:50, 60:66] = ORANGE
    (p,) = pl.orange_proposals(image, "f.jpg")
    assert (p.x0, p.y0, p.x1, p.y1) == (58, 38, 68, 52)
    assert p.source == "orange" and p.score == 60


def test_specks_and_other_colours_are_not_proposed() -> None:
    image = _image()
    image[10, 10] = ORANGE  # one pixel
    image[40:50, 60:70] = (240, 240, 30)  # yellow, outside the hue band
    image[40:50, 100:110] = (200, 30, 30)  # red
    assert pl.orange_proposals(image, "f.jpg") == []


def test_orange_inside_a_likely_boat_is_its_sail() -> None:
    image = _image()
    image[40:50, 60:66] = ORANGE
    assert pl.orange_proposals(image, "f.jpg", boats=[(50, 30, 80, 70)]) == []


def test_pieces_of_a_light_column_are_one_proposal() -> None:
    image = _image(height=200)
    image[20:40, 100:106] = ORANGE
    image[55:80, 101:107] = ORANGE  # 15 px below: the same column
    image[150:160, 20:26] = ORANGE  # far away: another proposal
    proposals = pl.orange_proposals(image, "f.jpg")
    assert len(proposals) == 2
    column = min(proposals, key=lambda p: p.y0)
    assert (column.y0, column.y1) == (18, 82)


def _review(tmp_path: Path, rows: list[tuple[str, int, int, int, int, str]]) -> Path:
    images = tmp_path / "images"
    images.mkdir()
    for name in {r[0] for r in rows}:
        iio.imwrite(images / name, _image())
    review = tmp_path / "review.csv"
    with review.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(pl.REVIEW_FIELDS)
        for i, (name, x0, y0, x1, y1, decision) in enumerate(rows):
            writer.writerow([i, name, x0, y0, x1, y1, "coco-likely", 0.9, decision])
    return review


def test_accepted_proposals_become_yolo_labels(tmp_path: Path) -> None:
    review = _review(
        tmp_path,
        [
            ("a.png", 20, 10, 60, 50, "boat"),
            ("a.png", 100, 40, 120, 80, "mark"),
            ("a.png", 0, 0, 10, 10, "no"),
            ("b.png", 0, 0, 10, 10, "no"),  # reviewed, nothing there
        ],
    )
    frames, boxes = pl.apply(review, tmp_path / "images", tmp_path / "labels")
    assert (frames, boxes) == (2, 2)
    lines = (tmp_path / "labels" / "a.txt").read_text().split("\n")
    assert lines[0] == "0 0.200000 0.300000 0.200000 0.400000"
    assert lines[1].startswith("1 0.550000 0.600000 0.100000 0.400000")
    assert (tmp_path / "labels" / "b.txt").read_text() == ""


def test_a_half_reviewed_frame_is_left_out(tmp_path: Path) -> None:
    review = _review(
        tmp_path, [("a.png", 20, 10, 60, 50, "boat"), ("a.png", 0, 0, 9, 9, "")]
    )
    assert pl.apply(review, tmp_path / "images", tmp_path / "labels") == (0, 0)


def test_an_unknown_decision_is_an_error(tmp_path: Path) -> None:
    review = _review(tmp_path, [("a.png", 20, 10, 60, 50, "buoy")])
    with pytest.raises(ValueError, match="is not one of"):
        pl.apply(review, tmp_path / "images", tmp_path / "labels")


# --- the second round -----------------------------------------------------------------


def test_iou_of_boxes() -> None:
    assert pl.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert pl.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert pl.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


class _FakeBoxes:
    def __init__(
        self, rows: list[tuple[tuple[int, int, int, int], float, int]]
    ) -> None:
        self.xyxy = _List([list(b) for b, _, _ in rows])
        self.conf = _List([s for _, s, _ in rows])
        self.cls = _List([c for _, _, c in rows])


class _List(list):  # type: ignore[type-arg]
    def tolist(self) -> list:  # type: ignore[type-arg]
        return list(self)


class _FakeYOLO:
    """Proposes the same boxes on every frame: airplane, car, a known box, HUD."""

    names: ClassVar[dict[int, str]] = {0: "airplane", 1: "car", 2: "boat"}

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def predict(self, *_: object, **__: object) -> list[object]:
        result: Any = type("R", (), {})()
        result.boxes = _FakeBoxes(
            [
                ((100, 40, 130, 80), 0.6, 0),  # an airplane: a catamaran, kept
                ((140, 40, 160, 80), 0.6, 1),  # a car: never one of ours
                ((20, 10, 60, 50), 0.5, 2),  # overlaps an already reviewed box
                ((0, 60, 30, 99), 0.5, 2),  # on the blacked-out HUD
            ]
        )
        return [result]


def test_the_second_round_keeps_only_new_boxes_of_useful_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ultralytics_models = pytest.importorskip("ultralytics.models")
    monkeypatch.setattr(ultralytics_models, "YOLO", _FakeYOLO)
    review = _review(tmp_path, [("a.png", 20, 10, 60, 50, "boat")])
    image = _image()
    image[60:100, 0:30] = 0  # the blacked-out HUD
    iio.imwrite(tmp_path / "images" / "a.png", image)

    added = pl.propose_more(tmp_path / "images", Path("w.pt"), review)
    assert added == 1
    with review.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    new = rows[-1]
    assert (new["id"], new["source"], new["decision"]) == (
        "1",
        "coco-more:airplane",
        "",
    )
    assert (new["x0"], new["y0"], new["x1"], new["y1"]) == ("100", "40", "130", "80")
