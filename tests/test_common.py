"""Shared helpers: results must not carry paths of the machine that produced them."""
from __future__ import annotations

import os
from pathlib import Path

from ppe.common import WORK, load_json, local, save_json


def test_saved_results_use_the_work_token_instead_of_local_paths(tmp_path):
    """save_json writes work-directory paths as $PPE_WORK/..., and local() maps them back."""
    assert WORK == Path(os.environ["PPE_WORK"])          # the throwaway directory set in conftest.py
    weights = WORK / "runs" / "group_yolo26s" / "weights" / "best.pt"
    save_json({"weights": str(weights), "images": [weights.as_posix(), "docs/figure.png"], "n": 3},
              tmp_path / "out" / "metrics.json")

    saved = load_json(tmp_path / "out" / "metrics.json")
    token = "$PPE_WORK/runs/group_yolo26s/weights/best.pt"
    assert saved == {"weights": token, "images": [token, "docs/figure.png"], "n": 3}
    assert local(token) == weights
    assert local("docs/figure.png") == Path("docs/figure.png")
