"""Tests for converting labels to and from Label Studio."""

import json
from pathlib import Path

import numpy as np
import pytest

from regatta_rl.perception import labelstudio as ls
from regatta_rl.perception.prelabel import CLASSES

iio = pytest.importorskip("imageio.v3")

YOLO = "0 0.500000 0.400000 0.100000 0.200000\n2 0.250000 0.750000 0.050000 0.100000\n"


def test_boxes_survive_a_round_trip() -> None:
    boxes = ls.yolo_to_boxes(YOLO, 1280, 644)
    assert [b["value"]["rectanglelabels"] for b in boxes] == [["boat"], ["pin"]]
    first = boxes[0]["value"]
    assert first["x"] == pytest.approx(45.0) and first["y"] == pytest.approx(30.0)
    assert first["width"] == pytest.approx(10.0) and first["height"] == pytest.approx(
        20.0
    )
    assert ls.boxes_to_yolo(boxes) == YOLO


def test_no_boxes_is_an_empty_label_file() -> None:
    assert ls.yolo_to_boxes("", 10, 10) == []
    assert ls.boxes_to_yolo([]) == ""


def test_a_rotated_box_or_an_unknown_class_is_refused() -> None:
    (box,) = ls.yolo_to_boxes("0 0.5 0.5 0.1 0.1\n", 100, 100)
    box["value"]["rotation"] = 15
    with pytest.raises(ValueError, match="rotated"):
        ls.boxes_to_yolo([box])
    box["value"].update(rotation=0, rectanglelabels=["buoy"])
    with pytest.raises(ValueError, match="unknown class"):
        ls.boxes_to_yolo([box])


def test_the_configuration_has_every_class() -> None:
    for name in CLASSES:
        assert f'value="{name}"' in ls.LABEL_CONFIG


def test_tasks_carry_the_labels_as_predictions_and_start_quietly(
    tmp_path: Path,
) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for name in ("a", "b"):
        iio.imwrite(
            tmp_path / "images" / f"{name}.jpg", np.zeros((644, 1280, 3), np.uint8)
        )
    (tmp_path / "labels" / "a.txt").write_text(YOLO)  # b has no labels yet
    out = ls.write_tasks(tmp_path, count=10)
    tasks = json.loads((out / "tasks.json").read_text())
    assert [t["data"]["image"] for t in tasks] == [
        "/data/local-files/?d=images/a.jpg",
        "/data/local-files/?d=images/b.jpg",
    ]
    assert len(tasks[0]["predictions"][0]["result"]) == 2
    assert tasks[1]["predictions"][0]["result"] == []
    start = (out / "start.sh").read_text()
    for key in ls.QUIET_ENV:
        assert key in start
    assert f"LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT={tmp_path.resolve()}" in start
    assert (out / "config.xml").read_text() == ls.LABEL_CONFIG


def test_an_export_becomes_label_files_from_the_latest_annotation(
    tmp_path: Path,
) -> None:
    old = ls.yolo_to_boxes("0 0.5 0.5 0.1 0.1\n", 100, 100)
    new = ls.yolo_to_boxes(YOLO, 100, 100)
    export = [
        {
            "data": {"image": "/data/local-files/?d=images/a.jpg"},
            "annotations": [
                {"id": 1, "updated_at": "2026-12-05T10:00:00", "result": old},
                {"id": 2, "updated_at": "2026-12-05T11:00:00", "result": new},
            ],
        },
        {"data": {"image": "/data/local-files/?d=images/b.jpg"}, "annotations": []},
        {
            "data": {"image": "/data/local-files/?d=images/c.jpg"},
            "annotations": [{"id": 3, "was_cancelled": True, "result": old}],
        },
    ]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(export))
    assert ls.import_export(path, tmp_path / "labels") == 1
    assert (tmp_path / "labels" / "a.txt").read_text() == YOLO
    assert not (tmp_path / "labels" / "b.txt").exists()
    assert not (tmp_path / "labels" / "c.txt").exists()
