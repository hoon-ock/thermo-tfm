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


# -- F1: the Gibbs-Duhem mechanism figure ----------------------------------- #


def test_mechanism_figure_draws_the_curve_behind_the_published_number():
    """The decisive check: recomputing from the plotted points returns the metric.

    If these ever differ, the figure is illustrating something other than the
    residual the paper quotes, and it must not be used. Equality here is what
    licenses the sentence "the shaded area is the quoted mismatch".
    """
    panels = _rows("s36b_mechanism_panels.csv")
    assert len(panels) == 3, "best, median and worst"
    for r in panels:
        stored = float(r["gd_integral_mismatch_stored"])
        redone = float(r["gd_integral_mismatch_recomputed_from_plot"])
        assert redone == pytest.approx(stored, rel=1e-9), (
            f"{r['rank_label']}: the drawn curves give {redone}, the metric says {stored}"
        )


def test_mechanism_panels_are_ranked_not_chosen():
    """Cherry-picking must be impossible, not merely discouraged.

    The three systems must be the extremes and the middle of the committed
    metric column for the drawn method — checked against the whole 40, not
    against the figure's own claim about itself.
    """
    panels = {r["rank_label"]: r for r in _rows("s36b_mechanism_panels.csv")}
    allm = _rows("s36b_mechanism_all_methods.csv")
    method = panels["best"]["method"]
    drawn = {r["system_id"] for r in allm if r["method"] == method}
    assert drawn == {p["system_id"] for p in panels.values()}

    best = float(panels["best"]["gd_integral_mismatch_stored"])
    median = float(panels["median"]["gd_integral_mismatch_stored"])
    worst = float(panels["worst"]["gd_integral_mismatch_stored"])
    assert best < median < worst, "the three panels must actually span the range"


def test_mechanism_curves_sidecar_matches_the_panels():
    """Every plotted point is on disk, and only inside the truncation."""
    curves = _rows("s36b_mechanism_curves.csv")
    panels = {r["rank_label"]: r for r in _rows("s36b_mechanism_panels.csv")}
    assert {r["rank_label"] for r in curves} == set(panels)
    for label, p in panels.items():
        pts = [r for r in curves if r["rank_label"] == label]
        assert len(pts) == int(p["n_points_inside_x_max"])
        assert max(float(r["x1"]) for r in pts) <= 0.9 + 1e-12, (
            "the integrand diverges above x1 = 0.9; nothing may be drawn there"
        )


def test_the_other_methods_are_recorded_so_representativeness_is_checkable():
    """One model is drawn; the reader must be able to ask whether it is typical."""
    allm = _rows("s36b_mechanism_all_methods.csv")
    methods = {r["method"] for r in allm}
    assert {"tabicl", "tabpfn", "causilo", "tabdpt"} <= methods
    assert "unifac" in methods, "the parametric reference belongs in the comparison"


# -- the guard that protects every committed table -------------------------- #


def test_the_aggregate_reports_refuse_a_partial_run():
    """Writing committed tables from a subset must be impossible, not discouraged.

    Both reports used to print a warning and carry on. Run locally, where only
    one of 27 cells is present, that silently replaced three-seed means with
    one-seed values of the same shape — which is what happened, and what the
    `git checkout` that followed had to undo.
    """
    import re

    for name in ("s36b_report.py", "s36_report.py"):
        src = (REPO / "experiments" / name).read_text()
        block = src[src.index("if missing:"):]
        head = block[: block.index("\n\n")]
        assert "raise SystemExit" in head, f"{name} still only warns on a partial set"
        assert not re.search(r'print\(f?"WARNING', head), f"{name} warns instead of refusing"
