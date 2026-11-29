"""Matching, operating points from an alert budget, and the causes of false alerts and misses."""
from __future__ import annotations

import csv
import importlib.util
import random

import numpy as np
import pytest

from ppe.common import CID, NAMES, REPO, load_json
from ppe.evaluate import (confusion_cases, curve, error_breakdown, iou_matrix, lookalike_table, match,
                          operating_points, size_bucket, xywhn_to_xyxy)


def frame(labels, detections):
    """Ground truth and predictions of one image from [(class, box)] and [(class, box, confidence)]."""
    gt = (np.array([b for _, b in labels], float).reshape(-1, 4), np.array([CID[n] for n, _ in labels], int))
    pred = (np.array([b for _, b, _ in detections], float).reshape(-1, 4),
            np.array([CID[n] for n, _, _ in detections], int), np.array([s for _, _, s in detections], float))
    return gt, pred


def run_match(*frames):
    gts, preds = zip(*frames)
    return match(gts, preds, [(640, 640)] * len(frames))


def scored(cls, conf, hits):
    """Prediction records for curve(): one per confidence, true positive where hits is 1."""
    return [(0, CID[cls], c, bool(h), 0.0, 0.0, -1) for c, h in zip(conf, hits)]


# ---------------------------------------------------------------- geometry
def test_iou_matches_hand_computed_overlaps():
    """IoU of corner boxes, and the centre-size to corner conversion that feeds it."""
    a = np.array([[0.0, 0.0, 2.0, 2.0]])
    b = np.array([[0.0, 0.0, 2.0, 2.0],      # identical
                  [1.0, 1.0, 3.0, 3.0],      # overlap 1, union 4 + 4 - 1
                  [0.5, 0.5, 1.5, 1.5],      # inside: 1 of 4
                  [2.0, 0.0, 4.0, 2.0],      # shares an edge only
                  [5.0, 5.0, 6.0, 6.0]])     # apart
    assert iou_matrix(a, b)[0] == pytest.approx([1.0, 1 / 7, 0.25, 0.0, 0.0], abs=1e-9)
    assert iou_matrix(a, np.zeros((0, 4))).shape == (1, 0)
    assert xywhn_to_xyxy([(0.5, 0.5, 0.2, 0.4)])[0] == pytest.approx([0.4, 0.3, 0.6, 0.7])


def test_size_bucket_uses_the_longest_side_at_the_network_input():
    """Buckets split at 16 / 32 / 96 px of the longest box side after scaling the image to 640 px."""
    for side, bucket in ((15.5, "tiny"), (16.5, "small"), (31.5, "small"), (32.5, "medium"), (95.5, "medium"),
                         (96.5, "large")):
        assert size_bucket([0.1, 0.1, 0.1 + side / 640, 0.1 + 5 / 640], 640, 640) == bucket, side
    # 1280 x 720 photo, shown at half scale: 51.2 x 14.4 px becomes 25.6 px, 12.8 x 216 px becomes 108 px
    assert size_bucket([0.50, 0.50, 0.54, 0.52], 1280, 720) == "small"
    assert size_bucket([0.50, 0.50, 0.51, 0.80], 1280, 720) == "large"


# ---------------------------------------------------------------- matching
def test_matching_is_greedy_by_confidence_and_one_to_one():
    """Predictions claim labels in confidence order at IoU >= 0.5, and a label is matched only once."""
    left, right = [0.10, 0.10, 0.30, 0.30], [0.60, 0.60, 0.80, 0.80]
    P, G = run_match(frame(
        [("helmet", left), ("helmet", right)],
        [("helmet", [0.10, 0.10, 0.30, 0.28], 0.60),     # IoU 0.9 with left, but left is taken by the next one
         ("helmet", left, 0.90),                         # IoU 1.0 with left
         ("helmet", [0.60, 0.60, 0.80, 0.74], 0.50),     # IoU 0.7 with right
         ("helmet", [0.60, 0.60, 0.80, 0.68], 0.95)]))   # most confident, but IoU 0.4 with right
    assert [p[3] for p in P] == [False, True, True, False]
    assert [p[4] for p in P] == pytest.approx([0.9, 1.0, 0.7, 0.4])
    assert [g["tp_conf"] for g in G] == [0.90, 0.50]
    assert G[1]["loc"] == [0.95]                         # the loose box is remembered as a poor box on right


# ---------------------------------------------------------------- operating points
def test_operating_point_is_the_lowest_threshold_within_the_budget():
    """With 100 frames a false alert is 10 per 1,000: budgets 5 / 20 / 50 allow 0 / 2 / 5 of them."""
    conf = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]
    hits = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1]
    P = scored("helmet", conf, hits) + scored("head", [0.99, 0.98], [0, 0])     # other classes do not count
    random.Random(0).shuffle(P)
    ops = operating_points(*curve(P, n_gt=8, n_img=100, c=CID["helmet"]))

    assert ops["budget_5"] == pytest.approx({"thr": 0.90, "P": 1.0, "R": 2 / 8, "FP_per_1k": 0.0})
    assert ops["budget_20"] == pytest.approx({"thr": 0.70, "P": 4 / 6, "R": 4 / 8, "FP_per_1k": 20.0})
    assert ops["budget_50"] == pytest.approx({"thr": 0.45, "P": 6 / 11, "R": 6 / 8, "FP_per_1k": 50.0})
    assert ops["conf_0.25"] == pytest.approx({"thr": 0.25, "P": 7 / 13, "R": 7 / 8, "FP_per_1k": 60.0})
    for b in (5, 20, 50):      # one step lower in confidence and the budget is exceeded
        lower = max(c for c in conf if c < ops[f"budget_{b}"]["thr"])
        assert 10 * sum(1 - h for c, h in zip(conf, hits) if c >= lower) > b


def test_no_operating_point_when_the_first_alert_breaks_the_budget():
    """If the most confident prediction is already a false alert, a tight budget has no threshold."""
    ops = operating_points(*curve(scored("helmet", [0.9, 0.8], [0, 1]), n_gt=4, n_img=100, c=CID["helmet"]))
    assert ops["budget_5"] == {"thr": None, "P": None, "R": 0.0, "FP_per_1k": 0.0}
    assert ops["budget_20"] == pytest.approx({"thr": 0.8, "P": 0.5, "R": 0.25, "FP_per_1k": 10.0})


# ---------------------------------------------------------------- error causes
def test_helmet_on_a_helmeted_head_is_not_a_confusion():
    """A helmet predicted on a missed head counts as a look-alike confusion only where no helmet is
    labelled on that head, and only while the prediction passes the helmet threshold."""
    head, helmet = [0.40, 0.20, 0.60, 0.40], [0.40, 0.18, 0.60, 0.34]       # IoU 0.64
    P, G = run_match(frame([("head", head), ("helmet", helmet)], [("helmet", helmet, 0.9)]),
                     frame([("head", head)], [("helmet", helmet, 0.8)]))
    n_gt = {**dict.fromkeys(NAMES, 0), "head": 2, "helmet": 1}
    thr = {CID["head"]: 0.5, CID["helmet"]: 0.5}

    fp, fn, cases = error_breakdown(P, G, thr, 2, ["helmeted.jpg", "bare.jpg"])
    assert (fn["head"]["missed"], fn["head"]["as_other_class"], fn["head"]["predicted_as"]) == (1, 1, {"helmet": 1})
    assert (fp["helmet"]["wrong_class"], fp["helmet"]["confused_with"]) == (1, {"head": 1})
    assert [(c["label"], c["predicted"], c["image"], c["conf"]) for c in cases] == [("head", "helmet", "bare.jpg", 0.8)]
    assert confusion_cases({"confusions": cases}, "head", "helmet") == cases
    table = {(r["gt"], r["predicted_as"]): (r["count"], r["rate"]) for r in lookalike_table(fn, n_gt)}
    assert table[("head", "helmet")] == (1, 0.5) and table[("helmet", "head")] == (0, 0.0)

    _, fn, cases = error_breakdown(P, G, {**thr, CID["helmet"]: 0.85}, 2, ["helmeted.jpg", "bare.jpg"])
    assert (fn["head"]["missed"], fn["head"]["as_other_class"], cases) == (2, 0, [])


def test_misses_are_split_by_cause_and_size():
    """Each true box is found, called a look-alike, boxed poorly or not detected, at the class thresholds."""
    found, lookalike, loose, absent, faint = ([0.05, 0.05, 0.25, 0.25], [0.40, 0.05, 0.44, 0.09],
                                              [0.60, 0.05, 0.64, 0.09], [0.80, 0.05, 0.84, 0.09],
                                              [0.05, 0.50, 0.09, 0.54])
    P, G = run_match(frame(
        [("gloves", b) for b in (found, lookalike, loose, absent, faint)],
        [("gloves", found, 0.9),
         ("hands", lookalike, 0.7),                      # bare hands predicted on a glove
         ("tool", lookalike, 0.6),                       # and a less confident second guess
         ("gloves", [0.62, 0.05, 0.66, 0.09], 0.8),      # IoU 1/3 with the label
         ("gloves", faint, 0.3)]))                       # right box, below the threshold
    thr = dict.fromkeys((CID["gloves"], CID["hands"], CID["tool"]), 0.5)
    _, fn, cases = error_breakdown(P, G, thr, 1, ["frame.jpg"])

    m = fn["gloves"]
    assert (m["detected"], m["as_other_class"], m["poor_box"], m["missed"]) == (1, 1, 1, 2)
    assert m["predicted_as"] == {"hands": 1}
    assert m["recall_by_size"] == {"large": {"n": 1, "recall": 1.0}, "small": {"n": 4, "recall": 0.0}}
    assert [(c["label"], c["predicted"], c["gt"]) for c in cases] == [("gloves", "hands", lookalike)]


def test_false_alerts_are_split_by_cause():
    """Above the threshold, a wrong prediction is a duplicate, another labelled class, a poor box or background."""
    helmet, head = [0.10, 0.10, 0.30, 0.30], [0.60, 0.10, 0.80, 0.30]
    P, G = run_match(frame(
        [("helmet", helmet), ("head", head)],
        [("helmet", helmet, 0.90),                       # the true positive
         ("helmet", [0.10, 0.10, 0.30, 0.29], 0.80),     # second box on the same helmet
         ("helmet", head, 0.70),                         # on a bare head
         ("helmet", [0.25, 0.10, 0.45, 0.30], 0.60),     # IoU 1/7 with the helmet
         ("helmet", [0.10, 0.60, 0.30, 0.80], 0.55),     # nothing labelled there
         ("helmet", [0.60, 0.60, 0.80, 0.80], 0.20)]))   # below the threshold: not an alert
    fp, _, _ = error_breakdown(P, G, {CID["helmet"]: 0.5}, 4, ["frame.jpg"])      # one frame of four has boxes

    assert fp["helmet"] == {"duplicate": 1, "wrong_class": 1, "localisation": 1, "background": 1,
                            "confused_with": {"head": 1}, "per_1k_frames": 1000.0}
    assert fp["head"]["per_1k_frames"] == 0.0


# ---------------------------------------------------------------- the whole evaluation
def test_evaluate_reads_validator_output_and_applies_the_main_budget(tiny_run):
    """evaluate() on the tiny test set of conftest.py: pixel boxes and 1-based class ids are read
    correctly, thresholds come from the 20 / 1,000 budget, and only the test frames are scored."""
    m = tiny_run.metrics
    assert m["n_test_images"] == 50
    assert [m["per_class"][n]["n_gt"] for n in ("head", "helmet", "gloves")] == [4, 1, 0]

    ops = m["operating_points"]
    assert ops["helmet"]["budget_5"] == pytest.approx({"thr": 0.9, "P": 1.0, "R": 1.0, "FP_per_1k": 0.0})
    assert ops["helmet"]["budget_20"] == pytest.approx({"thr": 0.7, "P": 1 / 2, "R": 1.0, "FP_per_1k": 20.0})
    assert ops["helmet"]["budget_50"] == pytest.approx({"thr": 0.6, "P": 1 / 3, "R": 1.0, "FP_per_1k": 40.0})
    assert ops["head"]["budget_20"] == pytest.approx({"thr": 0.85, "P": 1.0, "R": 1 / 4, "FP_per_1k": 0.0})
    assert ops["gloves"]["budget_20"]["thr"] is None

    # frame 0: a helmet is labelled on the head, so no confusion; frame 1: bare head called helmet;
    # frame 2: found; frame 3: the helmet call is below the helmet threshold of the main budget
    head = m["misses"]["head"]
    assert (head["detected"], head["as_other_class"], head["poor_box"], head["missed"]) == (1, 1, 0, 2)
    assert head["recall_by_size"] == {"medium": {"n": 4, "recall": 0.25}}
    assert m["false_positives"]["helmet"]["confused_with"] == {"head": 1}
    assert m["false_positives"]["helmet"]["per_1k_frames"] == 20.0
    assert m["lookalike"][:2] == [{"gt": "helmet", "predicted_as": "head", "count": 0, "n_gt": 1, "rate": 0.0},
                                  {"gt": "head", "predicted_as": "helmet", "count": 1, "n_gt": 4, "rate": 0.25}]

    saved = load_json(tiny_run.results / "group" / "metrics.json")
    assert saved["weights"] == "$PPE_WORK/runs/group_yolo26s/weights/best.pt"
    (case,) = saved["confusions"]
    assert (case["label"], case["predicted"], case["conf"]) == ("head", "helmet", 0.7)
    assert case["image"] == "$PPE_WORK/data/sh17/images/frame_001.jpg"
    assert case["gt"] == pytest.approx([0.375, 0.25, 0.5, 0.41667], abs=1e-5)


def test_container_reads_the_thresholds_evaluate_writes(tiny_run):
    """docker/serve.py loads its per-class thresholds from the operating_points.csv written by evaluate()."""
    path = tiny_run.results / "group" / "operating_points.csv"
    with open(path, newline="") as f:
        rows = {(r["class"], r["point"]): r for r in csv.DictReader(f)}
    assert float(rows[("helmet", "budget_20")]["false_alerts_per_1k_frames"]) == 20.0
    assert rows[("gloves", "budget_20")]["threshold"] == ""

    spec = importlib.util.spec_from_file_location("serve", REPO / "docker" / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    assert serve.load_thresholds(path, "budget_20") == {"helmet": 0.7, "head": 0.85}
    assert serve.load_thresholds(path, "budget_50") == {"helmet": 0.6, "head": 0.85}
