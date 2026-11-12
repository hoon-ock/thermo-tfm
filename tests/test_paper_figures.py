"""Guards for the paper figures: no plotted value may be invented.

The rule these enforce is the one the figures were commissioned under — every
number a figure prints must already exist in a committed table, and the figure
must be provably the same computation that produced it. Each figure writes a
sidecar CSV of exactly what it drew; these tests tie that sidecar back to its
source.

The failure they prevent is not hypothetical. This project has twice shipped a
figure whose caption contradicted the picture, and the fix each time was a
fact the caption asserted and nothing checked.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "reports" / "tables"
FIGURES = REPO / "reports" / "figures"


def _rows(name):
    path = TABLES / name
    if not path.exists():
        pytest.skip(f"{name} not built; run its report script")
    return list(csv.DictReader(open(path)))


# -- F2: the shrinkage parity figure ---------------------------------------- #


def test_shrinkage_figure_prints_only_slopes_from_the_committed_table():
    """Every printed slope and r2 must equal `s24_shrinkage.csv`."""
    side = _rows("s24_paper_shrinkage_figure_data.csv")
    src = {(r["dataset"], r["task"], r["method"]): r for r in _rows("s24_shrinkage.csv")}
    assert side, "sidecar is empty"
    for r in side:
        key = ("D2", r["task"], r["method"])
        assert key in src, f"{key} is plotted but absent from s24_shrinkage.csv"
        assert float(r["slope_printed"]) == pytest.approx(float(src[key]["slope"]), abs=5e-5)
        assert float(r["r2"]) == pytest.approx(float(src[key]["r2"]), abs=5e-5)
        assert int(r["n_rows_plotted"]) == int(src[key]["n_rows"]), (
            "the panel drew a different number of points than the slope was fitted on"
        )


def test_shrinkage_figure_covers_both_rungs_and_keeps_the_control():
    """The figure's claim is a *change* with k, with UNIFAC as the null.

    Drop either rung and there is no change to show; drop UNIFAC and nothing
    distinguishes "the models responded to k" from "the row set moved".
    """
    side = _rows("s24_paper_shrinkage_figure_data.csv")
    assert {int(r["k"]) for r in side} == {0, 5}
    assert "unifac" in {r["method"] for r in side}
    by = {(int(r["k"]), r["method"]): float(r["slope_printed"]) for r in side}
    models = [m for m in {r["method"] for r in side} if m != "unifac"]
    for m in models:
        assert by[(5, m)] > by[(0, m)], f"{m} must improve with k for the figure to say so"
    assert abs(by[(5, "unifac")] - by[(0, "unifac")]) < 0.02, (
        "UNIFAC cannot read a measurement; a moving control invalidates the panel"
    )


def test_shrinkage_figure_exists_beside_its_sidecar():
    _rows("s24_paper_shrinkage_figure_data.csv")
    assert (FIGURES / "s24_paper_shrinkage.png").exists()
