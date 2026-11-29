"""README result block: report.build() replaces what is between the markers and nothing else."""
from __future__ import annotations

import shutil
import sys
import types

import ppe
from ppe import report
from ppe.common import save_json

README = """# Sample pilot

[![CI](https://example.invalid/badge.svg)](https://example.invalid/ci)

Hand-written summary with a number, 0.490, that no run may touch.

## Results

<!-- results:begin -->
| stale table |
|---|
| from an earlier run |
<!-- results:end -->

![A figure](results/figures/split_gap.png)

## Reproduce

### Tests

Text below the result block.
"""


def test_build_rewrites_only_the_result_block(tiny_run, tmp_path, monkeypatch):
    """The tables between the markers are regenerated from the metrics; the text around them is kept
    as it is, and a second build changes nothing."""
    results = tmp_path / "results"
    shutil.copytree(tiny_run.results, results)
    side = {"train": {"images": 1}, "val": {"images": 1},
            "test": {"images": 50, "photographers": 3, "largest_photographer_share": 0.34},
            "test_images_whose_photographer_is_in_train": 0.0, "test_images_with_near_duplicate_in_train": 0.0}
    save_json({"group": side, "random": {**side, "test_images_whose_photographer_is_in_train": 0.9}},
              tmp_path / "splits" / "split_summary.json")
    for name, path in (("REPO", tmp_path), ("RESULTS", results), ("FIGURES", results / "figures"),
                       ("SPLITS", tmp_path / "splits")):
        monkeypatch.setattr(report, name, path)
    # Figures and the PDF need matplotlib and reportlab; the README text needs neither.
    for name, entry in (("figures", "make_all"), ("pdf", "build")):
        stub = types.ModuleType(f"ppe.{name}")
        setattr(stub, entry, lambda *args: None)
        monkeypatch.setitem(sys.modules, f"ppe.{name}", stub)
        monkeypatch.setattr(ppe, name, stub, raising=False)
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")

    report.build()
    first = readme.read_text(encoding="utf-8")
    before, rest = first.split(report.BEGIN)
    block, after = rest.split(report.END)
    assert before == README.split(report.BEGIN)[0]
    assert after == README.split(report.END)[1]
    assert "stale table" not in first
    assert block.strip() == (results / "RESULTS.md").read_text(encoding="utf-8").strip()
    assert "| held-out photographers | 50 | 0.600 | 0.400 |" in block      # headline of the tiny run
    assert "| head | helmet | 1 | 4 | 25.0% |" in block                    # its one look-alike confusion
    assert "| test images whose photographer is also in train | 0.0% | 90.0% |" in block

    report.build()
    assert readme.read_text(encoding="utf-8") == first
