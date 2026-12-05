r"""Finishing the labels by hand in Label Studio, on this machine only.

The proposal rounds (:mod:`regatta_rl.perception.prelabel`) label what a
detector or a colour can find; what neither found, and boxes covering two
boats at once, need a person with a mouse. `Label Studio
<https://labelstud.io>`_ is an open-source labelling tool that runs as a
local web server: the frames and the labels never leave the machine, as
the frames show other players' names (``docs/ETHICS.md``).

This module converts both ways:

* ``tasks``: our frames and labels to Label Studio's import format. Each
  label becomes a *prediction*, a box already drawn that the person
  accepts, moves, resizes or deletes, so nothing done so far is redone.
  Also writes the labelling configuration (the four classes, coloured)
  and the command that starts Label Studio.
* ``import``: Label Studio's JSON export back to YOLO label files.

Label Studio reports errors to its developers (Sentry), counts usage and
checks for new versions by default; the start command switches all three
off, and serves the frames from the dataset folder only.

Run it::

    uv run python -m regatta_rl.perception.labelstudio tasks data/datasets/view
    uv run python -m regatta_rl.perception.labelstudio import data/datasets/view \\
        data/datasets/view/labelstudio/export.json
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from regatta_rl.perception.prelabel import CLASSES, spread

#: Box colour per class in Label Studio (the same as the review sheets').
COLOURS = {
    "boat": "#ff00ff",
    "mark": "#ffa000",
    "pin": "#00ff00",
    "committee": "#00c8ff",
}

#: Label Studio's labelling configuration: one image, rectangles in four
#: classes. ``from_name``/``to_name`` in every box refer to these names.
LABEL_CONFIG = (
    "<View>\n"
    '  <Image name="image" value="$image" zoom="true" zoomControl="true"/>\n'
    '  <RectangleLabels name="label" toName="image">\n'
    + "".join(f'    <Label value="{c}" background="{COLOURS[c]}"/>\n' for c in CLASSES)
    + "  </RectangleLabels>\n"
    "</View>\n"
)

#: How Label Studio is told to read files from the dataset folder.
LOCAL_FILES_PREFIX = "/data/local-files/?d="

#: The environment that keeps Label Studio local (see the module docstring).
QUIET_ENV = {
    "LABEL_STUDIO_COLLECT_ANALYTICS": "false",
    "LABEL_STUDIO_SENTRY_DSN": "",
    "LABEL_STUDIO_FRONTEND_SENTRY_DSN": "",
    "LABEL_STUDIO_LATEST_VERSION_CHECK": "false",
    "LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED": "true",
}


def yolo_to_boxes(text: str, width: int, height: int) -> list[dict[str, Any]]:
    """YOLO label lines to Label Studio rectangles (percent of the image).

    Args:
        text: A YOLO label file's contents: ``class cx cy w h``, normalised.
        width: The image's width in pixels.
        height: The image's height in pixels.

    Returns:
        Label Studio ``rectanglelabels`` results.
    """
    boxes = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        x, y = float(cx) - float(w) / 2, float(cy) - float(h) / 2
        boxes.append(
            {
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": width,
                "original_height": height,
                "value": {
                    "x": 100 * x,
                    "y": 100 * y,
                    "width": 100 * float(w),
                    "height": 100 * float(h),
                    "rotation": 0,
                    "rectanglelabels": [CLASSES[int(cls)]],
                },
            }
        )
    return boxes


def boxes_to_yolo(results: Sequence[dict[str, Any]]) -> str:
    """Label Studio rectangles back to YOLO label lines.

    Args:
        results: An annotation's ``result`` list.

    Returns:
        The YOLO label file's contents (empty if no boxes).

    Raises:
        ValueError: If a box has a class not in :data:`CLASSES`, or is rotated.
    """
    lines = []
    for r in results:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        (label,) = v["rectanglelabels"]
        if label not in CLASSES:
            raise ValueError(f"unknown class {label!r}; classes: {CLASSES}")
        if abs(float(v.get("rotation", 0))) > 1e-6:
            raise ValueError("rotated boxes cannot be YOLO boxes: draw them upright")
        x, y = float(v["x"]) / 100, float(v["y"]) / 100
        w, h = float(v["width"]) / 100, float(v["height"]) / 100
        cx, cy = x + w / 2, y + h / 2
        lines.append(f"{CLASSES.index(label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_tasks(dataset: Path, *, count: int = 300) -> Path:
    """Write the import file, the configuration and the start command.

    Args:
        dataset: The dataset folder (``images/``, ``labels/``).
        count: The frames to label: the same spread as the proposal rounds.

    Returns:
        The folder written, ``<dataset>/labelstudio``.
    """
    import imageio.v3 as iio

    out = dataset / "labelstudio"
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for image in spread(sorted((dataset / "images").glob("*.jpg")), count):
        height, width = iio.improps(image).shape[:2]
        label = dataset / "labels" / f"{image.stem}.txt"
        text = label.read_text() if label.exists() else ""
        tasks.append(
            {
                "data": {"image": f"{LOCAL_FILES_PREFIX}images/{image.name}"},
                "predictions": [
                    {
                        "model_version": "prelabel",
                        "result": yolo_to_boxes(text, width, height),
                    }
                ],
            }
        )
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1))
    (out / "config.xml").write_text(LABEL_CONFIG)
    env = dict(QUIET_ENV, LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=str(dataset.resolve()))
    command = " ".join(f"{k}={v!r}" if v == "" else f"{k}={v}" for k, v in env.items())
    (out / "start.sh").write_text(f"#!/bin/sh\n{command} label-studio start\n")
    (out / "start.sh").chmod(0o755)
    return out


def import_export(export: Path, labels: Path) -> int:
    """Write YOLO label files from a Label Studio JSON export.

    Only annotated tasks are written; each uses its latest annotation.

    Args:
        export: Label Studio's export (format "JSON").
        labels: The dataset's ``labels/`` folder.

    Returns:
        How many label files were written.
    """
    labels.mkdir(parents=True, exist_ok=True)
    written = 0
    for task in json.loads(export.read_text()):
        annotations = [
            a for a in task.get("annotations", []) if not a.get("was_cancelled")
        ]
        if not annotations:
            continue
        latest = max(annotations, key=lambda a: a.get("updated_at") or a.get("id", 0))
        name = Path(task["data"]["image"].split("?d=")[-1]).stem
        (labels / f"{name}.txt").write_text(boxes_to_yolo(latest["result"]))
        written += 1
    return written


def main(argv: Sequence[str] | None = None) -> Path | int:
    """``tasks`` for Label Studio, or ``import`` its export.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        The folder written (``tasks``) or label files written (``import``).
    """
    parser = argparse.ArgumentParser(description="Label Studio, both ways.")
    parser.add_argument("command", choices=["tasks", "import"])
    parser.add_argument("dataset", type=Path, help="e.g. data/datasets/view")
    parser.add_argument("export", type=Path, nargs="?", help="for import: the JSON")
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args(argv)
    if args.command == "tasks":
        out = write_tasks(args.dataset, count=args.count)
        print(f"Wrote {out}/tasks.json, config.xml and start.sh")
        return out
    if args.export is None:
        parser.error("import needs the export file")
    n = import_export(args.export, args.dataset / "labels")
    print(f"Wrote {n} label files to {args.dataset / 'labels'}")
    return n


if __name__ == "__main__":
    main()
