"""Test setup: a throwaway work directory, and one evaluation run on a tiny synthetic test set."""
from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from types import SimpleNamespace

# ppe.common reads PPE_WORK once, when it is imported. Point it at a temporary directory before
# any test module imports ppe, so the tests never read or write a real work directory.
_WORK = tempfile.mkdtemp(prefix="ppe-work-")
atexit.register(shutil.rmtree, _WORK, ignore_errors=True)
os.environ["PPE_WORK"] = _WORK

import pytest
from PIL import Image

from ppe import evaluate, split
from ppe.common import CID, DATA, RUNS, save_json

FRAME = (320, 240)               # width, height of every synthetic frame
HEAD_PX = (120, 60, 160, 100)    # x0, y0, x1, y1: a 40 px box, 80 px at the 640 network input


def _needs_gpu(*args, **kwargs):
    raise AssertionError("the tiny run must reuse the saved validator output, not run the model")


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """Run evaluate() on 50 synthetic test frames with hand-made labels and validator output.

    frame 0   a helmeted head (head and helmet labelled on the same box); only the helmet is found (0.90)
    frame 1   a bare head that the model calls a helmet (0.70)
    frame 2   a bare head, found (0.85)
    frame 3   a bare head that the model calls a helmet with less confidence (0.60)
    frame 4+  empty, so one false alert is 20 per 1,000 frames: the main budget allows exactly one
    Two more labelled frames sit in train and val and must not be evaluated.
    """
    w, h = FRAME
    x0, y0, x1, y1 = HEAD_PX
    yolo_box = f"{(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
    labels = {0: ["head", "helmet"], 1: ["head"], 2: ["head"], 3: ["head"], 50: ["head"], 51: ["head"]}
    rows = [{"stem": f"frame_{i:03d}"} for i in range(52)]
    for d in ("images", "labels"):
        (DATA / d).mkdir(parents=True)
    for i, r in enumerate(rows):
        Image.new("RGB", FRAME).save(DATA / "images" / f"{r['stem']}.jpg")
        if i in labels:
            (DATA / "labels" / f"{r['stem']}.txt").write_text("".join(f"{CID[n]} {yolo_box}\n" for n in labels[i]))
    split.write_split("group", rows, ["test"] * 50 + ["train", "val"])

    # What the Ultralytics validator leaves behind: COCO-style boxes (left, top, width, height in
    # pixels) with 1-based category ids, and its own summary of the run.
    found = [("frame_000", "helmet", 0.90), ("frame_001", "helmet", 0.70), ("frame_002", "head", 0.85),
             ("frame_003", "helmet", 0.60)]
    val_dir = RUNS / "group_test_val"
    val_dir.mkdir(parents=True)
    (val_dir / "predictions.json").write_text(json.dumps(
        [{"image_id": s, "file_name": f"{s}.jpg", "category_id": CID[n] + 1, "bbox": [x0, y0, x1 - x0, y1 - y0],
          "score": c} for s, n, c in found]))
    weights = RUNS / "group_yolo26s" / "weights" / "best.pt"     # never opened: validation is already saved
    results = tmp_path_factory.mktemp("results")
    save_json({"mAP50": 0.6, "mAP50_95": 0.4, "P": 0.75, "R": 0.5,
               "per_class": {"head": {"P": 1.0, "R": 0.25, "mAP50": 0.5, "mAP50_95": 0.35},
                             "helmet": {"P": 0.5, "R": 1.0, "mAP50": 0.7, "mAP50_95": 0.45}},
               "speed_ms": {}, "save_dir": str(val_dir), "weights": str(weights)},
              results / "group" / "ultralytics_val.json")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "RESULTS", results)        # keep the repository's results/ untouched
        mp.setattr(evaluate, "ultralytics_val", _needs_gpu)
        metrics = evaluate.evaluate(weights, "group")
    return SimpleNamespace(results=results, metrics=metrics)
