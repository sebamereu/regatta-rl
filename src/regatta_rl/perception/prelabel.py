r"""Pre-labelling the 3D frames: proposals first, a person decides.

Drawing every box by hand on hundreds of frames is slow and error-prone.
Instead, two cheap methods *propose* boxes, and a reviewer only decides,
for each proposal, what it is. Every label can then be traced to where it
came from and who accepted it.

The proposals
-------------
* **Boats**, from a detector pretrained on COCO (everyday photos, which
  include a "boat" class) that has never seen the game. Two bands: likely
  (score >= :data:`LIKELY`) and doubtful (from :data:`DOUBTFUL`), the
  second to catch boats the first would miss.
* **Orange things**, by colour: race buoys, the light columns above marks,
  the start-line pin. Also the game's orange icons pointing at marks out
  of view, which the reviewer rejects or keeps as decided. Colour alone
  cannot tell these from the yellow-orange of a sail (their hues overlap,
  9-24 on OpenCV's scale), so orange inside a likely boat is dropped (it
  is that boat's sail), and pieces stacked one above the other (a light
  column comes out in fragments) are joined into one proposal.

The review
----------
A second round (``propose --more``) catches boats the first never
proposed: the COCO classes the game's boats are mistaken for
(:data:`MORE_CLASSES`: a foiling catamaran looks like an airplane to a
model trained on photos), down to :data:`MORE_SCORE`, keeping only boxes
that overlap nothing already reviewed and do not lie on the blacked-out
HUD. They are appended
to ``review.csv`` with empty decisions, source ``coco-more:<COCO class>``.

``propose`` writes ``review.csv``: one row per proposal, with its frame,
box (pixels), source, score and an empty ``decision``. The reviewer fills
``decision`` with a class name (:data:`CLASSES`) or ``no``; ``apply``
turns accepted rows into YOLO label files (one ``.txt`` per frame,
``class cx cy w h`` normalised to the frame), and writes the dataset file
YOLO trains from. A frame whose proposals were all reviewed gets a label
file even if empty: "nothing here" is a label too.

Own boat
--------
The player's boat is labelled ``boat`` like any other: it looks like one,
and a detector taught to ignore one boat in particular would be taught
something false. It is set apart at run time by where it is (always the
centre-bottom of the 3D view), not by the detector.

Run it::

    YOLO_OFFLINE=1 uv run python -m regatta_rl.perception.prelabel propose \\
        data/datasets/view --count 300 --weights data/weights/yolo11n.pt
    uv run python -m regatta_rl.perception.prelabel apply data/datasets/view
"""

import argparse
import csv
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: The detector's classes, in order (their index is the YOLO class id).
CLASSES = ("boat", "mark", "pin", "committee")

#: A reviewer's decision for a proposal that is none of the classes.
REJECT = "no"

#: COCO's class id for "boat".
COCO_BOAT = 8

#: Boat proposals at or above this score are "likely"; from DOUBTFUL up to
#: it, "doubtful".
LIKELY = 0.25
DOUBTFUL = 0.08

#: Orange, in HSV as OpenCV scales it (hue 0-180): the game's buoys and
#: light columns.
ORANGE_HUE = (5, 25)
ORANGE_MIN_SATURATION = 140
ORANGE_MIN_VALUE = 140

#: Orange blobs smaller than this (pixels) are noise.
MIN_ORANGE_AREA = 6

#: The second round's lowest score.
MORE_SCORE = 0.10

#: COCO classes the game's boats are mistaken for (found by looking at a
#: first try with every class): foiling catamarans look like airplanes,
#: surfboards or kites; far sails like people or birds. Others it proposed
#: were always something else: "refrigerator" was the edge of a blacked-out
#: box, "sports ball" small green objects floating on the water.
MORE_CLASSES = frozenset({"boat", "airplane", "surfboard", "kite", "person", "bird"})

#: A new box overlapping an already reviewed one by more than this (IoU) is
#: the same thing, already decided.
SAME_BOX_IOU = 0.3

#: A box whose pixels are mostly this dark lies on the blacked-out HUD.
HUD_DARK = 12

REVIEW_FIELDS = ("id", "image", "x0", "y0", "x1", "y1", "source", "score", "decision")


@dataclass(frozen=True)
class Proposal:
    """A box someone has to decide about.

    Attributes:
        image: The frame's file name.
        x0: Left edge, pixels.
        y0: Top edge, pixels.
        x1: Right edge, pixels.
        y1: Bottom edge, pixels.
        source: ``"coco-likely"``, ``"coco-doubtful"`` or ``"orange"``.
        score: The detector's score, or the blob's area for ``orange``.
    """

    image: str
    x0: int
    y0: int
    x1: int
    y1: int
    source: str
    score: float


def spread(files: Sequence[Path], count: int) -> list[Path]:
    """``count`` files evenly spread over ``files`` (all, if fewer).

    Args:
        files: Candidates, in order (recording, then frame).
        count: How many to keep.

    Returns:
        The kept files, in order.
    """
    if count >= len(files):
        return list(files)
    picks = np.linspace(0, len(files) - 1, count).round().astype(int)
    return [files[i] for i in picks]


def orange_proposals(
    image: NDArray[np.uint8],
    name: str,
    boats: Sequence[tuple[int, int, int, int]] = (),
) -> list[Proposal]:
    """Boxes around orange blobs: buoys, light columns, the pin, icons.

    Args:
        image: An RGB frame.
        name: Its file name, for the proposals.
        boats: Likely boats' boxes ``(x0, y0, x1, y1)``: orange whose centre
            is inside one is that boat's sail, not a proposal.

    Returns:
        One proposal per blob (or stack of blobs) of at least
        :data:`MIN_ORANGE_AREA` pixels.
    """
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lo = np.array([ORANGE_HUE[0], ORANGE_MIN_SATURATION, ORANGE_MIN_VALUE])
    hi = np.array([ORANGE_HUE[1], 255, 255])
    mask = cv2.inRange(hsv, lo, hi)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = x + w / 2, y + h / 2
        in_boat = any(b0 <= cx <= b2 and b1 <= cy <= b3 for b0, b1, b2, b3 in boats)
        if area >= MIN_ORANGE_AREA and not in_boat:
            blobs.append([x, y, x + w, y + h, area])
    pad = 2
    return [
        Proposal(name, max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad,
                 "orange", float(area))
        for x0, y0, x1, y1, area in _stack(blobs)
    ]  # fmt: skip


#: Orange pieces closer than this vertically (pixels), overlapping in x, are
#: one stack: a light column split by the sea's ripples or a sail.
STACK_GAP = 25


def _stack(blobs: list[list[int]]) -> list[list[int]]:
    """Join blobs that overlap in x and sit within :data:`STACK_GAP` vertically."""
    merged = True
    while merged:
        merged = False
        for i in range(len(blobs)):
            for j in range(i + 1, len(blobs)):
                a, b = blobs[i], blobs[j]
                overlaps_x = min(a[2], b[2]) > max(a[0], b[0])
                gap = max(a[1], b[1]) - min(a[3], b[3])
                if overlaps_x and gap <= STACK_GAP:
                    blobs[i] = [
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                        a[4] + b[4],
                    ]
                    del blobs[j]
                    merged = True
                    break
            if merged:
                break
    return blobs


def propose(
    images: Sequence[Path], weights: Path, review: Path, *, imgsz: int = 1280
) -> int:
    """Write ``review.csv`` with every proposal for ``images``.

    Args:
        images: Frames to pre-label.
        weights: A COCO-pretrained YOLO model (e.g. ``yolo11n.pt``).
        review: Where to write the review file.
        imgsz: The detector's input size: the frames' width, so far boats,
            a few pixels tall, are not shrunk further.

    Returns:
        How many proposals were written.
    """
    import imageio.v3 as iio

    os.environ.setdefault("YOLO_OFFLINE", "1")  # no usage statistics sent
    from ultralytics.models import YOLO

    model = YOLO(str(weights))
    rows: list[Proposal] = []
    for path in images:
        image = np.asarray(iio.imread(path))[..., :3]
        # Ultralytics' own types for results are loose: treat them as Any.
        results: Any = model.predict(
            image,
            conf=DOUBTFUL,
            classes=[COCO_BOAT],
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )
        result = results[0]
        for (x0, y0, x1, y1), score in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True
        ):
            source = "coco-likely" if score >= LIKELY else "coco-doubtful"
            rows.append(
                Proposal(path.name, round(x0), round(y0), round(x1), round(y1),
                         source, round(float(score), 3))
            )  # fmt: skip
        likely = [
            (p.x0, p.y0, p.x1, p.y1)
            for p in rows
            if p.image == path.name and p.source == "coco-likely"
        ]
        rows.extend(orange_proposals(image, path.name, likely))
    review.parent.mkdir(parents=True, exist_ok=True)
    with review.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REVIEW_FIELDS)
        for i, p in enumerate(rows):
            writer.writerow([i, p.image, p.x0, p.y0, p.x1, p.y1, p.source, p.score, ""])
    return len(rows)


def apply(review: Path, images: Path, labels: Path) -> tuple[int, int]:
    """Turn reviewed proposals into YOLO label files.

    Args:
        review: The filled ``review.csv``.
        images: The folder of frames (for their sizes).
        labels: Where the ``.txt`` label files go.

    Returns:
        ``(frames labelled, boxes written)``. Frames with any proposal
        still undecided are left out, so half-reviewed frames never train.

    Raises:
        ValueError: If a decision is not a class name or ``no``.
    """
    import imageio.v3 as iio

    by_image: dict[str, list[dict[str, str]]] = {}
    with review.open() as f:
        for row in csv.DictReader(f):
            decision = row["decision"].strip()
            if decision and decision not in (*CLASSES, REJECT):
                raise ValueError(
                    f"proposal {row['id']}: decision {decision!r} is not one of "
                    f"{(*CLASSES, REJECT)}"
                )
            by_image.setdefault(row["image"], []).append(row)
    labels.mkdir(parents=True, exist_ok=True)
    frames = boxes = 0
    for name, rows in sorted(by_image.items()):
        if any(not r["decision"].strip() for r in rows):
            continue  # not fully reviewed
        height, width = np.asarray(iio.imread(images / name)).shape[:2]
        lines = []
        for r in rows:
            decision = r["decision"].strip()
            if decision == REJECT:
                continue
            x0, y0, x1, y1 = (float(r[k]) for k in ("x0", "y0", "x1", "y1"))
            cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
            w, h = (x1 - x0) / width, (y1 - y0) / height
            lines.append(f"{CLASSES.index(decision)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (labels / f"{Path(name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        frames += 1
        boxes += len(lines)
    return frames, boxes


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``(x0, y0, x1, y1)`` boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def propose_more(
    images: Path, weights: Path, review: Path, *, imgsz: int = 1280
) -> int:
    """Append second-round proposals for the frames already in ``review``.

    Args:
        images: The folder of frames.
        weights: A COCO-pretrained YOLO model.
        review: The review file, already holding a first round.
        imgsz: The detector's input size.

    Returns:
        How many proposals were appended.
    """
    import imageio.v3 as iio

    os.environ.setdefault("YOLO_OFFLINE", "1")  # no usage statistics sent
    from ultralytics.models import YOLO

    with review.open() as f:
        old = list(csv.DictReader(f))
    seen: dict[str, list[tuple[float, float, float, float]]] = {}
    for r in old:
        box = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
        seen.setdefault(r["image"], []).append(box)
    next_id = max((int(r["id"]) for r in old), default=-1) + 1
    model = YOLO(str(weights))
    added = []
    for name in sorted(seen):
        image = np.asarray(iio.imread(images / name))[..., :3]
        results: Any = model.predict(
            image, conf=MORE_SCORE, imgsz=imgsz, device="cpu", verbose=False
        )
        boxes = results[0].boxes
        for (x0, y0, x1, y1), score, cls in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
        ):
            box = (round(x0), round(y0), round(x1), round(y1))
            label = str(model.names[int(cls)]).replace(" ", "_")
            if label not in MORE_CLASSES:
                continue
            if any(iou(box, other) > SAME_BOX_IOU for other in seen[name]):
                continue  # already decided
            pixels = image[box[1] : box[3], box[0] : box[2]]
            if pixels.size == 0 or (pixels.max(axis=2) < HUD_DARK).mean() > 0.5:
                continue  # on the blacked-out HUD
            seen[name].append(box)
            source = f"coco-more:{label}"
            added.append([next_id, name, *box, source, round(float(score), 3), ""])
            next_id += 1
    with review.open("a", newline="") as f:
        csv.writer(f).writerows(added)
    return len(added)


def main(argv: Sequence[str] | None = None) -> int | tuple[int, int]:
    """``propose`` boxes for review, or ``apply`` a finished review.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        Proposals written (``propose``), or ``(frames, boxes)`` (``apply``).
    """
    parser = argparse.ArgumentParser(description="Pre-label 3D frames for review.")
    parser.add_argument("command", choices=["propose", "apply"])
    parser.add_argument("dataset", type=Path, help="e.g. data/datasets/view")
    parser.add_argument("--count", type=int, default=300, help="frames to pre-label")
    parser.add_argument("--weights", type=Path, default=Path("data/weights/yolo11n.pt"))
    parser.add_argument(
        "--more", action="store_true", help="second round, appended to review.csv"
    )
    args = parser.parse_args(argv)
    images, review = args.dataset / "images", args.dataset / "review.csv"
    if args.command == "propose" and args.more:
        n = propose_more(images, args.weights, review)
        print(f"Appended {n} second-round proposals to {review}")
        return n
    if args.command == "propose":
        chosen = spread(sorted(images.glob("*.jpg")), args.count)
        n = propose(chosen, args.weights, review)
        print(f"Wrote {n} proposals for {len(chosen)} frames to {review}")
        return n
    frames, boxes = apply(review, images, args.dataset / "labels")
    print(f"Labelled {frames} fully reviewed frames, {boxes} boxes")
    return frames, boxes


if __name__ == "__main__":
    main()
