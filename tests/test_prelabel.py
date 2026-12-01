"""Tests for pre-labelling: orange proposals, and turning a review into labels."""

import csv
from pathlib import Path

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
