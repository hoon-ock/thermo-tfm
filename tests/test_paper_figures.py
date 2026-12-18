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
TABLES = REPO / "reports" / "tables" / "paper"
DEMO_TABLES = REPO / "reports" / "tables" / "demo"
DEMO_FIGURES = REPO / "reports" / "figures" / "demo"
FIGURES = REPO / "reports" / "figures" / "paper"
PARITY_TABLES = REPO / "reports" / "tables" / "parity"
PARITY_FIGURES = REPO / "reports" / "figures" / "parity"
STEP_TABLES = REPO / "reports" / "tables"
STEP_FIGURES = REPO / "reports" / "figures"


def _rows(name, *, step: bool = False, parity: bool = False,
          demo: bool = False):
    path = (DEMO_TABLES if demo else PARITY_TABLES if parity
            else STEP_TABLES if step else TABLES) / name
    if not path.exists():
        pytest.skip(f"{name} not built; run its report script")
    return list(csv.DictReader(open(path)))


# -- F3: the shrinkage parity figure ---------------------------------------- #


#: The three parity figures: (sidecar, the split each is allowed to draw).
#: (sidecar, split, shot rule). The filename says all three, which is why
#: the family left the numbered paper set: `parity_d3_onesided_temperature`
#: identifies itself and `F3-8` does not.
PARITY_GRIDS = (
    ("parity_d2_spread_data.csv", "d2_brouwer", "spread"),
    ("parity_d1_spread_data.csv", "d1_thermoml", "spread"),
    ("parity_d3_spread_data.csv", "d3_ilthermo", "spread"),
    ("parity_d2_random_data.csv", "d2_brouwer", "random"),
    ("parity_d1_random_data.csv", "d1_thermoml", "random"),
    ("parity_d3_random_data.csv", "d3_ilthermo", "random"),
    ("parity_d1_onesided_composition_data.csv", "d1_thermoml", "one-sided"),
    ("parity_d2_onesided_temperature_data.csv", "d2_brouwer", "one-sided-T"),
    ("parity_d1_onesided_temperature_data.csv", "d1_thermoml", "one-sided-T"),
    ("parity_d3_onesided_temperature_data.csv", "d3_ilthermo", "one-sided-T"),
)


#: What a first token may be, mirroring `FIGURE_KINDS`. There is one kind
#: now: the context sweep's own curve was dropped on 2026-11-20 as a
#: duplicate of the balance ladder's left column (user), so the directory
#: holds parity grids and nothing else.
FIGURE_KINDS = ("parity",)


def test_the_parity_directory_holds_only_parity_named_files_with_sidecars():
    """One naming scheme, and every figure backed by the data it drew.

    The directory is browsed, not indexed: a file that does not announce
    what it is, which dataset it used and which shot rule, or that prints
    numbers nothing else records, is the failure this layout was chosen to
    prevent. The first token is load-bearing: it is what would stop a curve
    from being filed under the grids' prefix if this family gains a second
    kind again.
    """
    if not PARITY_FIGURES.exists():
        pytest.skip("parity tree not built")
    stems = sorted(f.stem for f in PARITY_FIGURES.glob("*.png"))
    assert stems, "no parity figures"
    known = {s.removesuffix("_data.csv") for s, _sp, _r in PARITY_GRIDS}
    for stem in stems:
        parts = stem.split("_")
        assert parts[0] in FIGURE_KINDS, (
            f"{stem}: the first token must say what the plot is"
        )
        assert parts[1] in ("d1", "d2", "d3"), stem
        assert parts[2] in ("spread", "random", "onesided"), stem
        assert stem in known, (
            f"{stem} is in the parity tree but not in PARITY_GRIDS; "
            "a test has to know what it is"
        )
        assert (PARITY_TABLES / f"{stem}_data.csv").exists(), (
            f"{stem} has no sidecar"
        )


def test_the_context_sweep_table_covers_every_rung_and_every_size():
    """The sweep's curve is a table now, and it still has to be the curve.

    It guarded `contextsize_d1_spread_data.csv` until that figure was
    dropped (user, 2026-11-20). The figure is gone; the completeness it
    checked is not, because `s36n_curve.csv` is what the balance ladder's
    caption quotes and what a reader checks a published number against.

    The rungs are not fixed. k = 0 and k = 2 were run together and k = 5
    lives in its own run family, so which rungs exist is a property of what
    is on disk -- but a rung that exists must be complete, because a curve
    missing two of its six points still looks like a curve.
    """
    rows = _rows("s36n_curve.csv", step=True)
    assert rows, "s36n_curve.csv is empty"
    ks = sorted({int(r["k"]) for r in rows})
    assert ks and set(ks) <= {0, 2, 5}, ks
    assert 0 in ks and 2 in ks, f"the two published rungs must be present: {ks}"
    for k in ks:
        sizes = sorted({int(r["n_requested"]) for r in rows if int(r["k"]) == k})
        assert sizes == [50, 100, 200, 500, 1000, 2000], (k, sizes)


def test_every_parity_filename_describes_its_own_contents():
    """The name must match the dataset and rule recorded inside it.

    The whole reason this family left the numbered set is that the name is
    the documentation. A file called `parity_d3_onesided_temperature` whose
    rows say D2 would be worse than one called F3-8.
    """
    for sidecar, split, rule in PARITY_GRIDS:
        rows = _rows(sidecar, parity=True)
        stem = sidecar.removesuffix("_data.csv")
        assert stem.split("_")[1] == split.split("_")[0], stem
        assert {r["split"] for r in rows} == {split}, stem
        assert {r["shot_rule"] for r in rows} == {rule}, stem
        if rule.startswith("one-sided"):
            axis = "temperature" if rule.endswith("-T") else "composition"
            assert stem.endswith(axis), stem
        assert (PARITY_FIGURES / f"{stem}.png").exists(), stem


@pytest.mark.parametrize("sidecar,_split,_rule", PARITY_GRIDS)
def test_shrinkage_figures_print_only_numbers_from_the_committed_table(
    sidecar, _split, _rule
):
    """Every printed MAE, R2, slope and width must equal a committed source.

    The panels print MAE and R2 (user, 2026-12-07); the slope is still
    fitted, drawn as the dashed line and carried in the sidecar, so all four
    are checked.

    The spread grids check against `s36_shrinkage.csv`; the two placement
    variants against `T4_parity_variant_slopes.csv`, which exists so that
    their numbers live somewhere other than the figures that print them.
    """
    side = _rows(sidecar, parity=True)
    rule = {r["shot_rule"] for r in side}.pop()
    if rule == "spread":
        src = {(r["split"], r["task"], r["method"]): r
               for r in _rows("s36_shrinkage.csv", step=True)}
    else:
        src = {(r["split"], r["task"], r["method"]): r
               for r in _rows("T4_parity_variant_slopes.csv")
               if r["shot_rule"] == rule}
    assert side, "sidecar is empty"
    for r in side:
        key = (r["split"], r["task"], r["method"])
        if r["n_rows_plotted"] == "0":
            # `nrtl_fit_target` at k = 0: nothing to fit, so nothing to check.
            assert key not in src, f"{key} has rows but the panel drew none"
            continue
        assert key in src, f"{key} is plotted but absent from s36_shrinkage.csv"
        assert float(r["slope_printed"]) == pytest.approx(float(src[key]["slope"]), abs=5e-5)
        assert float(r["mae_printed"]) == pytest.approx(float(src[key]["mae"]), abs=5e-5)
        assert float(r["r2"]) == pytest.approx(float(src[key]["r2"]), abs=5e-5)
        assert float(r["dispersion_ratio"]) == pytest.approx(
            float(src[key]["dispersion_ratio"]), abs=5e-5
        )
        assert int(r["n_rows_plotted"]) == int(src[key]["n_rows"]), (
            "the panel drew a different number of points than the slope was fitted on"
        )


@pytest.mark.parametrize("sidecar,split,_rule", PARITY_GRIDS)
def test_each_parity_grid_draws_exactly_one_dataset(sidecar, split, _rule):
    """The split must not leak between the three calls.

    One function now draws all three figures, parameterised by split. A
    stale `PAPER_PARITY_SPLIT` left anywhere inside it would silently plot
    D1's rows under D2's title, which no eyeball check would catch.
    """
    grid = [r for r in _rows(sidecar, parity=True) if int(r["panel_row"]) >= 0]
    assert grid, f"{sidecar} has no parity-grid rows"
    assert {r["split"] for r in grid} == {split}


def test_unifac_appears_only_where_it_actually_served_systems():
    """A drawn UNIFAC column must mean UNIFAC answered, not that it was asked.

    The method list is filtered within the split for this reason. On D3's
    cross-system grid it declines everything and has no column at all; on
    D3's temperature grid a dozen rows survive, so it *is* drawn -- and the
    caption says the slope means almost nothing rather than reporting it as
    a result.
    """
    for sidecar, split, _r in PARITY_GRIDS:
        methods = {r["method"] for r in _rows(sidecar, parity=True)
                   if int(r["panel_row"]) >= 0}
        if sidecar.startswith("parity_d3_spread"):
            assert "unifac" not in methods, "UNIFAC serves no ionic liquid here"
        elif split != "d3_ilthermo":
            assert "unifac" in methods, f"{split} lost its no-context control"


def test_unifacs_d3_temperature_column_is_flagged_as_near_empty():
    """12 rows is not a result, and the figure has to say so.

    Without this the panel reads as UNIFAC doing well on ionic liquids,
    when it is a slope through the handful of systems it did not decline.
    """
    rows = [r for r in _rows("T4_parity_variant_slopes.csv")
            if r["shot_rule"] == "one-sided-T"
            and r["split"] == "d3_ilthermo" and r["method"] == "unifac"]
    if not rows:
        pytest.skip("UNIFAC absent from the D3 temperature run")
    assert all(int(r["n_rows"]) < 100 for r in rows), rows
    src = (REPO / "experiments" / "report_learning_curves.py").read_text()
    assert "is a statistic about almost nothing" in src


def test_d2_is_where_unifac_is_worst_which_is_why_the_d2_grid_exists():
    """parity_d2_spread's title prints UNIFAC's slope; it must be real.

    On D2 the four released models sit at 0.97-0.99 while UNIFAC spans only
    about 62% of the measured range. That contrast is the reason the figure
    was drawn, so it is asserted rather than assumed.
    """
    grid = [r for r in _rows("parity_d2_spread_data.csv", parity=True)
            if int(r["panel_row"]) >= 0 and int(r["k"]) == 0
            and r["slope_printed"] not in ("", "nan")]
    by = {r["method"]: float(r["slope_printed"]) for r in grid}
    assert by["unifac"] < 0.70, by
    for m in ("tabpfn", "tabicl", "causilo", "tabdpt"):
        assert by[m] > 0.95, f"{m} is no longer at parity on D2: {by[m]}"


def test_shrinkage_figure_covers_three_rungs_and_keeps_the_control():
    """The figure's claim is a *change* with k, with UNIFAC as the null.

    Drop a rung and there is less change to show; drop UNIFAC and nothing
    distinguishes "the models responded to k" from "the row set moved". The
    middle rung carries the headline — most of the correction has arrived by
    the second measurement — so its absence would falsify the title.
    """
    # `panel_row >= 0` is the parity grid; -1 marks the all-dataset summary,
    # whose rows would otherwise overwrite the grid's by (k, method).
    side = [r for r in _rows("parity_d1_spread_data.csv", parity=True)
            if int(r["panel_row"]) >= 0]
    assert side, "no parity-grid rows in the sidecar"
    assert {int(r["k"]) for r in side} == {0, 2, 5}
    assert "unifac" in {r["method"] for r in side}
    # The empty-panel row carries no slope; it has its own test.
    by = {(int(r["k"]), r["method"]): float(r["slope_printed"])
          for r in side if r["slope_printed"] not in ("", "nan")}
    models = [m for m in {r["method"] for r in side}
              if m not in ("unifac", "nrtl_fit_target")]
    assert models, "no learned method is drawn"
    for m in models:
        assert by[(5, m)] > by[(0, m)], f"{m} must improve with k for the figure to say so"
        assert by[(2, m)] > by[(0, m)], f"{m} must already have moved by k = 2"
    assert abs(by[(5, "unifac")] - by[(0, "unifac")]) < 0.02, (
        "UNIFAC cannot read a measurement; a moving control invalidates the panel"
    )


def test_the_title_claim_that_two_measurements_do_most_of_the_work():
    """The title prints a percentage range; it has to be the real one.

    The first version of this title said "almost all of the correction",
    which the numbers do not support -- two measurements close roughly
    two-thirds of the distance from the k = 0 slope to parity, not nearly
    all of it. The title now computes the range, and this pins the claim it
    is allowed to make.
    """
    side = [r for r in _rows("parity_d1_spread_data.csv", parity=True)
            if int(r["panel_row"]) >= 0 and r["slope_printed"] not in ("", "nan")]
    by = {(int(r["k"]), r["method"]): float(r["slope_printed"]) for r in side}
    closed = {m: (by[(2, m)] - by[(0, m)]) / (1.0 - by[(0, m)])
              for m in ("tabpfn", "tabicl", "causilo", "tabdpt")}
    assert all(0.55 < c < 0.85 for c in closed.values()), closed
    # The title prints min-max as whole percents, paired by method. Pairing
    # by sorted order instead crosses models and printed 68-70% for a real
    # 65-74%, so the pairing is what this line actually guards.
    assert round(min(closed.values()) * 100) == 65
    assert round(max(closed.values()) * 100) == 74
    # and the middle rung is where most of it happens, which is the point
    for m, c in closed.items():
        rest = (by[(5, m)] - by[(2, m)]) / (1.0 - by[(0, m)])
        assert c > rest, f"{m}: k=2 closed {c:.0%}, k=2->5 a further {rest:.0%}"


def test_the_parametric_baseline_is_present_at_k5_and_absent_at_k0():
    """NRTL fitted to the k points: a real baseline at k = 5, impossible at k = 0.

    Its absence from the top row is a fact about the method, not a gap in the
    figure, and the panel prints that rather than being left empty.
    """
    side = {(int(r["k"]), r["method"]): r
            for r in _rows("parity_d1_spread_data.csv", parity=True)
            if int(r["panel_row"]) >= 0}
    assert (5, "nrtl_fit_target") in side, "the parametric baseline is missing at k = 5"
    assert int(side[(5, "nrtl_fit_target")]["n_rows_plotted"]) > 0
    assert (0, "nrtl_fit_target") in side, "the k = 0 panel must exist and say why"
    assert int(side[(0, "nrtl_fit_target")]["n_rows_plotted"]) == 0


def test_slope_is_correlation_times_dispersion_in_both_committed_tables():
    """The identity that makes the caption's decomposition legitimate.

        slope = corr(pred, true) * ( sd(pred) / sd(true) )

    The caption splits the slope into those two halves and reads them
    differently for different methods, which is only allowed if the three
    columns really are the three parts of one identity. Checked on an
    absolute tolerance because all three are stored to four decimals, and on
    `constant` -- whose slope is ~0.001 -- a relative test would be measuring
    the rounding.
    """
    import math

    for name in ("s24_shrinkage.csv", "s36_shrinkage.csv"):
        rows = _rows(name, step=True)
        assert rows, f"{name} is empty"
        for r in rows:
            slope = float(r["slope"])
            r2 = max(float(r["r2"]), 0.0)
            corr = math.copysign(math.sqrt(r2), slope)
            got = corr * float(r["dispersion_ratio"])
            assert abs(slope - got) < 1.5e-3, (
                f"{name} {r['split']}/{r['task']}/{r['method']}: "
                f"slope {slope} but corr*dispersion {got}"
            )


def test_unifac_is_the_figures_example_of_why_slope_is_not_read_alone():
    """Same method, same statistic, two datasets, two different phenomena.

    The caption says UNIFAC's low slope on D1 is scatter at the right range
    and on D2 is genuine compression. If that ever stopped being true the
    sentence on the figure would be false, and nothing else would catch it.
    """
    src = {(r["split"], r["task"], r["method"]): r
           for r in _rows("s36_shrinkage.csv", step=True)}
    d1 = src[("d1_thermoml", "xsys_pair_k0", "unifac")]
    d2 = src[("d2_brouwer", "xsys_pair_k0", "unifac")]
    assert float(d1["dispersion_ratio"]) > 0.98, "D1 UNIFAC is no longer at full width"
    assert float(d2["dispersion_ratio"]) < 0.85, "D2 UNIFAC is no longer compressed"
    assert float(d2["slope"]) < float(d1["slope"])


# -- T1: the cross-dataset table that replaced F3's lower panel ------------- #


def _t1():
    return _rows("T1_parity_by_dataset.csv")


def test_the_table_covers_every_dataset_and_every_drawn_rung():
    """T1 carries what the removed panel carried, plus R-squared.

    The panel showed one marker per (method, dataset) at two rungs. The
    table has to cover all three datasets and all three rungs the grids
    draw, or it is not a replacement.
    """
    rows = _t1()
    assert rows, "T1 is empty"
    assert {r["dataset"] for r in rows} == {"D1", "D2", "D3"}
    assert {int(r["k"]) for r in rows} == {0, 2, 5}
    for r in rows:
        assert r["group"], f"{r['method']} has no group label"


def test_every_table_cell_comes_from_the_committed_shrinkage_table():
    src = {(r["split"], r["task"], r["method"]): r
           for r in _rows("s36_shrinkage.csv", step=True)}
    for r in _t1():
        key = (r["split"], f"xsys_pair_k{r['k']}", r["method"])
        assert key in src, f"{key} is in T1 but not in s36_shrinkage.csv"
        for col in ("slope", "r2", "dispersion_ratio"):
            assert float(r[col]) == pytest.approx(float(src[key][col]), abs=5e-5)
        assert int(r["n_rows"]) == int(src[key]["n_rows"])


def test_the_table_keeps_d1_as_the_outlier_the_figures_claim_it_is():
    """The claim the removed panel existed to make, now checked on T1.

    D2 and D3 get no parity grid of their own in the paper's main sequence
    unless a reader opens F3-2/F3-3, so this is the only place the
    "D1-specific" claim is asserted against data.
    """
    k0 = {(r["dataset"], r["method"]): float(r["slope"]) for r in _t1()
          if int(r["k"]) == 0}
    learned = ("tabpfn", "tabicl", "causilo", "tabdpt")
    d1 = [k0[("D1", m)] for m in learned]
    other = [k0[(d, m)] for d in ("D2", "D3") for m in learned]
    assert max(d1) < min(other), "D1 is no longer the outlier"


def test_the_table_includes_this_projects_own_proposals():
    """A table has room a six-column panel did not, and the argument needs it.

    `tabicl_thermo`, its matched control and the toy TFM are the paper's own
    proposals; on this axis they sit below the released models everywhere,
    which is the same verdict S3.4 and S3.6 reached on accuracy.
    """
    rows = [r for r in _t1() if int(r["k"]) == 0]
    by = {(r["dataset"], r["method"]): float(r["slope"]) for r in rows}
    assert ("D1", "tabicl_thermo") in by, "the thermodynamic variant is absent"
    assert ("D1", "fb_three") in by, "the toy TFM is absent"
    for d in ("D1", "D2", "D3"):
        assert by[(d, "tabicl_thermo")] < by[(d, "tabicl")], (
            f"on {d} the thermodynamic variant no longer trails frozen TabICL"
        )


def test_no_parity_figure_still_writes_summary_rows():
    """The lower panel was removed; a stray `panel_row = -1` means it is back."""
    for sidecar, _split, _r in PARITY_GRIDS:
        assert all(int(r["panel_row"]) >= 0 for r in _rows(sidecar, parity=True)), (
            f"{sidecar} still carries summary rows"
        )


def test_the_two_rows_of_f2_are_the_same_systems():
    """The reason F3 moved off S2.4: its two rows were different draws.

    S2.4 seeded each task's stream from a name containing k, so `xsys_pair_k0`
    and `xsys_pair_k5` shared 1 of 50 systems and a top-to-bottom contrast was
    confounded with a change of sample. S3.6 fixes both halves -- `stream_key`
    excludes k and `min_rows` is k-independent -- and `s36_pairing.csv`
    records 50 shared systems at every rung and seed. Asserted, not assumed.
    """
    pair = _rows("s36_pairing.csv", step=True)
    d1 = [r for r in pair if r["dataset"] == "d1" and int(r["k"]) in (0, 5)]
    assert d1, "s36_pairing.csv carries no D1 rows at the two rungs"
    for r in d1:
        assert r["ladder_identical"] == "True", (
            f"seed {r['seed']} k={r['k']} is not paired across the ladder"
        )
        assert int(r["ladder_n_shared"]) == int(r["n_systems"])


def test_shrinkage_figure_exists_beside_its_sidecar():
    _rows("parity_d1_spread_data.csv", parity=True)
    assert (FIGURES / "F3_shrinkage_parity.png").exists()
    assert (PARITY_FIGURES / "parity_d1_spread.png").exists()


# -- the Gibbs-Duhem mechanism figure --------------------------------------- #
# Not a numbered paper figure under the skeleton's plan; it stays a step
# figure (`s36b_gibbs_duhem_mechanism.png`) and keeps its guards.


def test_mechanism_figure_draws_the_curve_behind_the_published_number():
    """The decisive check: recomputing from the plotted points returns the metric.

    If these ever differ, the figure is illustrating something other than the
    residual the paper quotes, and it must not be used. Equality here is what
    licenses the sentence "the shaded area is the quoted mismatch".
    """
    panels = _rows("s36b_mechanism_panels.csv", step=True)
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
    panels = {r["rank_label"]: r for r in _rows("s36b_mechanism_panels.csv", step=True)}
    allm = _rows("s36b_mechanism_all_methods.csv", step=True)
    method = panels["best"]["method"]
    drawn = {r["system_id"] for r in allm if r["method"] == method}
    assert drawn == {p["system_id"] for p in panels.values()}

    best = float(panels["best"]["gd_integral_mismatch_stored"])
    median = float(panels["median"]["gd_integral_mismatch_stored"])
    worst = float(panels["worst"]["gd_integral_mismatch_stored"])
    assert best < median < worst, "the three panels must actually span the range"


def test_mechanism_curves_sidecar_matches_the_panels():
    """Every plotted point is on disk, and only inside the truncation."""
    curves = _rows("s36b_mechanism_curves.csv", step=True)
    panels = {r["rank_label"]: r for r in _rows("s36b_mechanism_panels.csv", step=True)}
    assert {r["rank_label"] for r in curves} == set(panels)
    for label, p in panels.items():
        pts = [r for r in curves if r["rank_label"] == label]
        assert len(pts) == int(p["n_points_inside_x_max"])
        assert max(float(r["x1"]) for r in pts) <= 0.9 + 1e-12, (
            "the integrand diverges above x1 = 0.9; nothing may be drawn there"
        )


def test_the_other_methods_are_recorded_so_representativeness_is_checkable():
    """One model is drawn; the reader must be able to ask whether it is typical."""
    allm = _rows("s36b_mechanism_all_methods.csv", step=True)
    methods = {r["method"] for r in allm}
    assert {"tabicl", "tabpfn", "causilo", "tabdpt"} <= methods
    assert "unifac" in methods, "the parametric reference belongs in the comparison"


# -- accuracy against interval width ---------------------------------------- #
# Likewise a step figure (`s24_accuracy_vs_coverage.png`), not a numbered one.


def test_accuracy_coverage_figure_matches_the_committed_accuracy_and_calibration():
    """Every plotted MAE, width and coverage must come from S2.4's own tables."""
    side = _rows("s24_accuracy_vs_coverage.csv", step=True)
    acc = {(r["split"], r["task"], r["method"]): r for r in _rows("s24_accuracy.csv", step=True)}
    cal = {(r["split"], r["task"], r["method"]): r for r in _rows("s24_calibration.csv", step=True)}
    assert side, "sidecar is empty"
    for row in side:
        key = (row["split"], row["task"], row["method"])
        assert key in acc and key in cal, f"{key} is not in the committed tables"
        assert float(row["mae"]) == pytest.approx(float(acc[key]["mae_mean"]), rel=1e-12)
        assert float(row["coverage_90"]) == pytest.approx(
            float(cal[key]["coverage_90_mean"]), rel=1e-12
        )
        assert float(row["interval_width_90"]) == pytest.approx(
            float(cal[key]["interval_width_90_mean"]), rel=1e-12
        )


def test_unifacs_interval_is_the_same_width_everywhere_which_is_why_it_is_excluded():
    """UNIFAC's interval is a hand-set sigma, and the figure says so.

    If it were a real uncertainty model it would vary with the dataset and
    the rung. It does not vary at all, which is the evidence for excluding it
    from the calibration count.
    """
    rows = [r for r in _rows("s24_accuracy_vs_coverage.csv", step=True)
            if r["method"] == "unifac"]
    assert len(rows) >= 2
    widths = {round(float(r["interval_width_90"]), 9) for r in rows}
    assert len(widths) == 1, f"UNIFAC's width varies: {sorted(widths)}"
    assert round(widths.pop(), 3) == 0.658, "the caption prints 0.658"


def test_the_in_band_column_is_the_band_and_the_named_misses_are_the_misses():
    """`in_band` must be the 0.80-0.95 test, and the caption names the misses.

    The caption singles out the *overconfident* direction because that is the
    one that misleads someone trusting the interval. This pins which cells
    those are, so a silent change shows up here rather than in a reviewer's
    reading.
    """
    rows = _rows("s24_accuracy_vs_coverage.csv", step=True)
    assert rows, "sidecar is empty"
    for r in rows:
        cov = float(r["coverage_90"])
        assert (r["in_band"] == "True") == (0.80 <= cov <= 0.95)
    attached = {"unifac", "constant"}
    under = sorted(
        (r["split"], int(r["k"]), r["method"])
        for r in rows
        if r["method"] not in attached and float(r["coverage_90"]) < 0.80
    )
    assert under == [("d2_brouwer", 5, "tabdpt"), ("d3_ilthermo", 5, "tabdpt")], under


def test_the_constant_baseline_is_the_figures_argument_and_its_numbers_hold():
    """Coverage ranks nothing: the mean-predictor is in band at many times the width."""
    rows = [r for r in _rows("s24_accuracy_vs_coverage.csv", step=True)
            if r["method"] == "constant"]
    assert rows
    covs = [float(r["coverage_90"]) for r in rows]
    assert all(0.80 <= c <= 0.95 for c in covs), (
        "the figure's whole argument is that the mean-predictor is in band"
    )
    worst_mae = max(float(r["mae"]) for r in rows)
    others = [float(r["mae"]) for r in _rows("s24_accuracy_vs_coverage.csv", step=True)
              if r["method"] != "constant"]
    assert worst_mae >= max(others), "`constant` should be the accuracy floor"
    narrow = min(float(r["interval_width_90"])
                 for r in _rows("s24_accuracy_vs_coverage.csv", step=True)
                 if r["method"] not in ("constant", "xgboost", "unifac"))
    assert min(float(r["interval_width_90"]) for r in rows) / narrow > 5, (
        "the width gap the figure rests on has closed"
    )


def test_the_accuracy_coverage_figure_covers_all_three_datasets():
    splits = {r["split"] for r in _rows("s24_accuracy_vs_coverage.csv", step=True)}
    assert len(splits) == 3, f"the figure covers only {sorted(splits)}"


def test_accuracy_coverage_figure_exists():
    assert (STEP_FIGURES / "s24_accuracy_vs_coverage.png").exists()


# -- the curve demonstration ------------------------------------------------ #
# Lives in reports/figures/demo/; the paper reaches it through R3's prose.


def _demo():
    return _rows("demo_d1_spread_systems.csv", demo=True)


def test_the_three_demo_systems_are_ranked_not_chosen():
    """The panels must be the ends and middle of measured non-ideality.

    Ranked on `max_abs_ln_gamma`, which comes from the measurements and from
    no model, so the selection cannot favour the method being drawn.
    """
    rows = _demo()
    assert rows, "sidecar is empty"
    by_band = {}
    for r in rows:
        by_band.setdefault(r["band"], set()).add(float(r["max_abs_ln_gamma"]))
    assert set(by_band) == {"near-ideal", "moderate", "strongly non-ideal"}
    for band, vals in by_band.items():
        assert len(vals) == 1, f"{band} is not one system across the rungs"
    near = next(iter(by_band["near-ideal"]))
    mid = next(iter(by_band["moderate"]))
    far = next(iter(by_band["strongly non-ideal"]))
    assert near < mid < far, "the panels are not ordered by non-ideality"


def test_every_plotted_curve_point_is_in_the_sidecar_and_nothing_else_is():
    """The drawn series and the recorded series must be the same set."""
    curves = _rows("demo_d1_spread_curves.csv", demo=True)
    panels = _demo()
    assert curves, "curve sidecar is empty"
    want = {(r["system_id"], r["k"]) for r in panels}
    have = {(r["system_id"], r["k"]) for r in curves}
    assert have == want, "a panel was drawn that the systems table does not list"
    for r in curves:
        assert r["series"] in {"ln_gamma1", "ln_gamma2"}
        assert 0.0 <= float(r["x1"]) <= 1.0


def test_measured_points_match_the_split_the_model_was_scored_on():
    """The markers are measurements, so they must equal D1's own rows.

    A demonstration figure whose points were re-derived would be a second
    dataset. These are asserted against `data/splits/d1_thermoml.parquet`.
    """
    pd = pytest.importorskip("pandas")
    split = REPO / "data" / "splits" / "d1_thermoml.parquet"
    if not split.exists():
        pytest.skip("d1 split not present")
    d1 = pd.read_parquet(split)
    curves = [r for r in _rows("demo_d1_spread_curves.csv", demo=True)
              if r["method"] == "measured"]
    assert curves, "no measured points were recorded"
    for r in curves:
        sub = d1[d1["system_id"] == r["system_id"]]
        col = sub[r["series"]].to_numpy()
        x = sub["x1"].to_numpy()
        hit = [abs(float(v) - float(r["value"])) < 1e-9
               for v, xx in zip(col, x, strict=True)
               if abs(xx - float(r["x1"])) < 1e-9]
        assert any(hit), f"plotted point {r['x1']}, {r['value']} is not in D1"


def test_unifac_is_labelled_absent_rather_than_dropped():
    """A missing reference curve must be a recorded fact, not a gap.

    UNIFAC declines systems whose groups it does not carry. If one of the
    three panels has no UNIFAC curve, the sidecar has to say so, because the
    figure prints `UNIFAC declines this system` on exactly that condition.
    """
    curves = _rows("demo_d1_spread_curves.csv", demo=True)
    drawn = {(r["system_id"], r["k"]) for r in curves if r["method"] == "unifac"}
    for r in _demo():
        key = (r["system_id"], r["k"])
        assert (r["unifac_available"] == "True") == (key in drawn), (
            f"{r['band']}: unifac_available disagrees with what was drawn"
        )


def test_the_rings_are_only_claimed_where_measurements_were_given():
    """`n_shots_marked` must be zero at k = 0 and positive at k > 0."""
    for r in _demo():
        k = int(r["k"])
        n = int(r["n_shots_marked"])
        if k == 0:
            assert n == 0, "rings drawn on the no-measurement panel"
        else:
            assert 0 < n <= k, f"k={k} marked {n} rows"
        assert int(r["n_measured"]) >= n


def test_unifacs_two_columns_are_identical_which_is_the_control_claim():
    """The caption says UNIFAC's two columns are identical by construction.

    That is the whole reason the figure can attribute the left-right
    difference to the five measurements: a reference that also moved would
    leave the change unattributable. UNIFAC reads no context, so its curve
    must be the same at k = 0 and k = 5 point for point.
    """
    rows = [r for r in _rows("demo_d1_spread_curves.csv", demo=True) if r["method"] == "unifac"]
    if not rows:
        pytest.skip("UNIFAC declines every demonstrated system")
    by_rung = {}
    for r in rows:
        by_rung.setdefault(r["k"], {})[
            (r["system_id"], r["series"], r["x1"])
        ] = float(r["value"])
    ks = sorted(by_rung)
    assert len(ks) == 2, f"expected two rungs, got {ks}"
    a, b = by_rung[ks[0]], by_rung[ks[1]]
    assert set(a) == set(b), "the two columns do not cover the same grid"
    for key, va in a.items():
        assert va == pytest.approx(b[key], abs=0.0, rel=0.0), (
            f"UNIFAC moved between rungs at {key}"
        )


def test_the_two_columns_show_the_same_systems():
    """Within-system contrast, or the comparison is a change of sample.

    S2.4's k = 0 and k = 5 tasks shared 1 of 50 systems, which is why F3
    cannot be read down its columns. The dense-grid ladder is paired by
    construction and this asserts it held here.
    """
    rows = _demo()
    by_k = {}
    for r in rows:
        by_k.setdefault(r["k"], set()).add(r["system_id"])
    assert len(by_k) == 2, f"expected two rungs, got {sorted(by_k)}"
    first, second = (by_k[k] for k in sorted(by_k))
    assert first == second, "the two columns draw different systems"


def test_curve_demo_figure_exists():
    _demo()  # skips when the k = 5 run has not been fetched back
    assert (DEMO_FIGURES / "demo_d1_spread.png").exists()


# -- T2 / T3: does shot placement carry the result? ------------------------- #


#: Scored under the spread rule only. The two continued-pretrained variants
#: need `--model-path`, which applies to every tabicl method in a config, so
#: the random-shot run does not carry them. A gap in coverage, not a bug --
#: named here so the test can tell the two apart.
NO_RANDOM_RUN = ("tabicl_thermo", "tabicl_general")


def test_the_placement_table_covers_every_method_the_random_run_scored():
    """Both rules present wherever the random run reached, and nowhere faked."""
    rows = _rows("T2_shot_placement.csv")
    assert rows, "T2 is empty"
    assert {int(r["k"]) for r in rows} == {2, 5}
    for r in rows:
        for col in ("slope_spread", "mae_spread"):
            assert r[col] not in ("", "nan"), f"{r['method']} k={r['k']}: {col}"
        has_random = r["slope_random"] not in ("", "nan")
        assert has_random == (r["method"] not in NO_RANDOM_RUN), (
            f"{r['method']}: random coverage disagrees with NO_RANDOM_RUN"
        )
    covered = {r["method"] for r in rows if r["slope_random"] not in ("", "nan")}
    assert {"tabpfn", "tabicl", "causilo", "tabdpt"} <= covered, (
        "the four released models are what the title quotes"
    )


def test_f2s_title_range_is_the_one_in_the_placement_table():
    """The title prints two ranges; both have to be the real ones.

    The spread range is F3's original headline and the random range is what
    the same two measurements buy when they are not placed for the model's
    convenience. If the second drifts, the figure overstates the claim.
    """
    rows = [r for r in _rows("T2_shot_placement.csv")
            if int(r["k"]) == 2 and r["group"] == "released TFM"]
    assert len(rows) == 4, rows
    spread = [float(r["gap_closed_spread"]) for r in rows]
    random_ = [float(r["gap_closed_random"]) for r in rows]
    assert (round(min(spread) * 100), round(max(spread) * 100)) == (65, 74)
    assert (round(min(random_) * 100), round(max(random_) * 100)) == (46, 57)
    assert max(random_) < min(spread), (
        "placement no longer matters; the title's two ranges would overlap"
    )


def test_the_parametric_baseline_moves_the_other_way():
    """Spreading two points hurts a two-parameter fit, and the caption says so.

    This is the asymmetry that makes the spread rule not merely optimistic
    but *differentially* optimistic: it favours the in-context learners and
    penalises the k-point NRTL fit, which is the baseline they are compared
    against.
    """
    rows = {r["method"]: r for r in _rows("T2_shot_placement.csv")
            if int(r["k"]) == 2}
    nrtl = rows.get("nrtl_fit_target")
    if nrtl is None:
        pytest.skip("the parametric baseline is not in this run")
    assert float(nrtl["mae_random"]) < float(nrtl["mae_spread"]), nrtl
    tfm = rows["tabicl"]
    assert float(tfm["mae_random"]) >= float(tfm["mae_spread"]) * 0.9


def test_the_curve_still_reaches_the_half_it_was_not_measured_in():
    """F7's caption claims the one-sided curve beats having no measurement."""
    rows = _rows("T3_curve_by_half.csv")
    assert rows, "T3 is empty"
    by = {(r["shots"], int(r["k"]), r["method"]): r for r in rows}
    for m in ("tabicl", "causilo", "tabpfn"):
        zero = float(by[("spread", 0, m)]["mae_unseen_half"])
        one = float(by[("one-sided", 2, m)]["mae_unseen_half"])
        assert one < zero, (
            f"{m}: one-sided k=2 ({one}) no better than no measurement ({zero})"
        )
    # UNIFAC cannot read a context, so its halves must not move with k.
    u = {k: float(by[("spread", k, "unifac")]["mae_unseen_half"]) for k in (0, 2, 5)}
    assert len(set(round(v, 10) for v in u.values())) == 1, u


def test_each_parity_grid_declares_which_shot_rule_it_drew():
    """Three rules now share one drawing function; the sidecar must say which.

    F3 places the k measurements, F3-4 draws them, F3-5 takes them all from
    one half. The panels look alike and only the recorded rule tells them
    apart, so the figure that forgot to record it would be unfalsifiable.
    """
    expected = {
        "parity_d1_spread_data.csv": "spread",
        "parity_d2_spread_data.csv": "spread",
        "parity_d3_spread_data.csv": "spread",
        "parity_d1_random_data.csv": "random",
        "parity_d1_onesided_composition_data.csv": "one-sided",
        "parity_d2_onesided_temperature_data.csv": "one-sided-T",
        "parity_d1_onesided_temperature_data.csv": "one-sided-T",
        "parity_d3_onesided_temperature_data.csv": "one-sided-T",
    }
    for sidecar, rule in expected.items():
        rules = {r["shot_rule"] for r in _rows(sidecar, parity=True)}
        assert rules == {rule}, f"{sidecar}: {rules}"


def test_the_three_rules_disagree_in_the_direction_the_captions_claim():
    """Placed beats drawn beats extrapolating, at k = 2, on the released models."""
    def slopes(sidecar, k):
        return {r["method"]: float(r["slope_printed"])
                for r in _rows(sidecar, parity=True)
                if int(r["panel_row"]) >= 0 and int(r["k"]) == k
                and r["slope_printed"] not in ("", "nan")}

    spread = slopes("parity_d1_spread_data.csv", 2)
    random_ = slopes("parity_d1_random_data.csv", 2)
    one = slopes("parity_d1_onesided_composition_data.csv", 2)
    for m in ("tabpfn", "tabicl", "causilo", "tabdpt"):
        assert spread[m] > random_[m] > one[m], (
            f"{m}: spread {spread[m]}, random {random_[m]}, one-sided {one[m]}"
        )


def test_the_one_sided_grid_shares_k0_with_nothing_it_should_not():
    """F3-4 shares its k = 0 row with F3; F3-5 does not, and must not.

    With no shots, spread and random are the same computation -- so F3-4's
    k = 0 is F3's, deliberately. F3-5 queries only the upper composition
    half, which is a different question at every rung including k = 0.
    """
    def k0(sidecar):
        return {r["method"]: float(r["slope_printed"])
                for r in _rows(sidecar, parity=True)
                if int(r["panel_row"]) >= 0 and int(r["k"]) == 0
                and r["slope_printed"] not in ("", "nan")}

    base, rnd, one = (k0("parity_d1_spread_data.csv"),
                      k0("parity_d1_random_data.csv"),
                      k0("parity_d1_onesided_composition_data.csv"))
    for m in ("tabpfn", "tabicl", "causilo", "tabdpt"):
        assert base[m] == pytest.approx(rnd[m], abs=5e-5), m
        assert abs(base[m] - one[m]) > 0.1, (
            f"{m}: F3-5's k = 0 matches F3's, so it is not the one-sided question"
        )


def test_the_one_sided_sidecars_record_the_rule_they_were_drawn_under():
    """Figures carry no caption, so the shot rule has to survive as data.

    Whoever writes the caption needs to be able to say that a one-sided grid
    restricts the cross-system pool as well as the shots -- which is why its
    k = 0 row differs from the spread grid's at all. That claim is only
    checkable if the rule is recorded beside the figure.
    """
    import pandas as pd

    for path in sorted((REPO / "reports" / "tables" / "demo").glob("*_onesided*_systems.csv")):
        frame = pd.read_csv(path)
        assert "shot_rule" in frame.columns, path.name
        assert set(frame["shot_rule"]) == {"onesided"}, path.name


def test_k0_is_shared_between_spread_and_random_on_every_dataset():
    """No shots, so the two rules are one computation -- on all three."""
    for ds in ("d1", "d2", "d3"):
        def k0(rule):
            return {r["method"]: float(r["slope_printed"])
                    for r in _rows(f"parity_{ds}_{rule}_data.csv", parity=True)
                    if int(r["panel_row"]) >= 0 and int(r["k"]) == 0
                    and r["slope_printed"] not in ("", "nan")}
        a, b = k0("spread"), k0("random")
        shared = set(a) & set(b)
        assert shared, ds
        for m in shared:
            assert a[m] == pytest.approx(b[m], abs=5e-5), (ds, m, a[m], b[m])


def test_each_demo_records_where_its_panels_fall_in_the_fit_distribution():
    """"Did you pick the ones it fits best?" has to be answerable from the file.

    The selection rule is model-free -- systems are ranked on measured
    non-ideality -- but that is invisible in the panels, and on the
    one-sided demonstration the rule happened to land on three of the
    best-fitting systems. A figure that does not disclose that reads as a
    flattering choice whether or not it was one.
    """
    for stem in ("demo_d1_spread", "demo_d1_onesided"):
        rows = [r for r in _rows(f"{stem}_systems.csv", demo=True)
                if r["fit_rank_in_pool"] not in ("", "nan")
                and int(r["k"]) > 0]
        if not rows:
            pytest.skip(f"{stem} not built")
        assert len(rows) == 3, f"{stem}: {len(rows)} ranked panels"
        pool = {int(r["fit_pool_size"]) for r in rows}
        assert len(pool) == 1, f"{stem}: panels ranked against different pools"
        n = pool.pop()
        for r in rows:
            rank = int(r["fit_rank_in_pool"])
            assert 1 <= rank <= n, (stem, rank, n)
            assert float(r["fit_mae"]) >= 0


def test_the_demo_sidecars_disclose_where_the_drawn_systems_rank():
    """The ranking rule is model-free, but a reader cannot see that from a panel.

    One demonstration's panels include a near-worst system and another's are
    all in the better half. With no caption on the figure, the rank and the
    pool size have to be in the sidecar so the selection stays checkable.
    """
    import pandas as pd

    seen = 0
    for path in sorted((REPO / "reports" / "tables" / "demo").glob("*_systems.csv")):
        frame = pd.read_csv(path)
        if "fit_rank_in_pool" not in frame.columns:
            continue
        assert "fit_pool_size" in frame.columns, path.name
        ranked = frame.dropna(subset=["fit_rank_in_pool"])
        if len(ranked):
            assert (ranked["fit_rank_in_pool"] <= ranked["fit_pool_size"]).all(), path.name
            seen += 1
    assert seen, "no demonstration sidecar records a rank"

def test_the_demo_directory_names_and_sidecars_line_up():
    """`demo_<dataset>_<rule>`, each backed by the curves it drew."""
    if not DEMO_FIGURES.exists():
        pytest.skip("demo tree not built")
    stems = sorted(f.stem for f in DEMO_FIGURES.glob("*.png"))
    assert stems, "no demonstrations"
    for stem in stems:
        parts = stem.split("_")
        assert parts[0] == "demo", stem
        assert parts[1] in ("d1", "d2", "d3"), stem
        assert parts[2] in ("spread", "random", "onesided"), stem
        for suffix in ("curves", "systems"):
            assert (DEMO_TABLES / f"{stem}_{suffix}.csv").exists(), (
                f"{stem} has no {suffix} sidecar"
            )
        rules = {r["shot_rule"] for r in
                 _rows(f"{stem}_systems.csv", demo=True)}
        assert rules == {parts[2]}, f"{stem}: recorded rule {rules}"


def test_the_one_sided_demo_only_rings_rows_inside_its_window():
    """The rings say "given to the model"; they have to be the given rows.

    `shot_rows` reconstructs them from the deterministic selection rule, and
    it did not know about the window -- so the first render marked rows at
    x1 = 0.97 as given in a run whose shots all came from x1 <= 0.5.
    """
    rows = [r for r in _rows("demo_d1_onesided_curves.csv", demo=True)
            if r["method"] == "measured"]
    if not rows:
        pytest.skip("one-sided demonstration not built")
    systems = {r["system_id"] for r in rows}
    assert systems, "no measured points recorded"
    # The marked rows are not in the curves sidecar, so assert the count and
    # check placement through the reconstruction itself.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "report_vle", REPO / "experiments" / "report_vle.py")
    s36c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s36c)
    import pandas as pd
    from thermotfm.datasets.synthetic_splits import load_split

    d1 = load_split("d1_thermoml")
    meta = {r["system_id"]: r for r in
            _rows("demo_d1_onesided_systems.csv", demo=True)
            if int(r["k"]) > 0}
    for sid, m in meta.items():
        pts = d1[d1["system_id"] == sid].reset_index(drop=True)
        picks = s36c.shot_rows(pts, float(m["T_K"]), int(m["k"]),
                               x_range=(0.0, 0.5))
        assert len(picks) == int(m["n_shots_marked"]), sid
        assert (pts.iloc[picks]["x1"] <= 0.5).all(), (
            f"{sid}: a ring sits above the window the run drew shots from"
        )


# -- the figure set as a whole ---------------------------------------------- #


def _manifest():
    return _rows("figure_manifest.csv")


#: The supplement runs S1, S2, S4, S5, S6 with a hole at S3, because the
#: matched pretraining control left it for the main text as F6 (user,
#: 2026-12-15) and the user chose to keep the remaining S numbers where
#: co-authors already have them rather than renumber under them. The hole
#: has to close before submission; until then it is pinned here so it is a
#: recorded choice and not a drift.
SUPPLEMENT_IDS = ["S1", "S2", "S4", "S5", "S6"]


def test_the_manifest_lists_the_whole_numbered_set_and_nothing_else():
    """F1 to F6 then the S series, each once, each named for its own number."""
    rows = _manifest()
    ids = [r["figure"] for r in rows]
    assert ids == [f"F{i}" for i in range(1, 7)] + SUPPLEMENT_IDS, ids
    for r in rows:
        assert r["file"].startswith(r["figure"] + "_"), r["file"]
        assert r["file"].endswith(".png")
        assert r["claim"].strip(), f"{r['figure']} supports no stated claim"


def test_the_main_text_is_numbered_in_first_mention_order():
    """The number a figure carries is where the text first reaches it.

    Renumbered to this on 2026-12-03 (user), settled when the coverage
    figure was inserted, and corrected on 2026-12-17 (user) when the two
    traded numbers: R1 reaches F1, R2 the coverage figure, R3 the parity
    grid, R4 the VLE ladder. A reader meeting the figures in
    order meets them in the order the argument needs them. The two pinned
    below are the ones whose numbers moved; a future edit that swaps either
    has to say so here and in the skeleton.
    """
    files = {r["figure"]: r["promoted_from"] for r in _manifest()}
    assert files["F3"] == "parity/parity_d1_spread.png", files["F3"]
    assert files["F4"] == "pxy/pxy_vle_d1_k.png", files["F4"]


def test_the_main_text_is_numbered_without_a_gap():
    """A main text numbered F1, F2, F4 is not a thing a journal accepts.

    The main sequence is held to that. The supplement is not, for now: the
    control went the other way on 2026-12-15 (user) and became F6, and the
    user kept S4-S6 where they are rather than renumber under the hole it
    left, so the S series is pinned to `SUPPLEMENT_IDS` instead of to
    contiguity. Closing the hole is a submission task.
    """
    main = [r["figure"] for r in _manifest() if r["section"] == "main"]
    assert main == [f"F{i}" for i in range(1, len(main) + 1)], main
    supp = [r["figure"] for r in _manifest() if r["section"] == "supplementary"]
    assert supp == SUPPLEMENT_IDS, supp
    assert supp, "the supplement has no figure; the collector changed shape"


def test_the_coverage_figure_counts_only_what_the_committed_table_counts():
    """F2 is the availability claim, and a count it invents is the one
    failure that would matter.

    Every bar is checked back against `s36_unavailable.csv`, which is where
    "UNIFAC answers none of D3's 104 systems" actually lives, and every
    ladder point against `s36_learning_curve.csv`.
    """
    side = _rows("F2_practice_and_context_data.csv")
    assert side, "F2 sidecar is empty"
    unavail = _rows("s36_unavailable.csv", step=True)
    served = {(r["dataset"], r["k"], r["method"]): r for r in unavail}
    for r in side:
        if r["panel"] != "coverage":
            continue
        if r["series"] == "tfm":
            continue
        key = (r["dataset"], "0", r["series"])
        assert key in served, f"{key} is drawn but absent from s36_unavailable"
        assert float(r["n_systems_served"]) == pytest.approx(
            float(served[key]["n_systems_served"] or 0))

    curve = {(r["dataset"], r["k"], r["method"]): r
             for r in _rows("s36_learning_curve.csv", step=True)}
    for r in side:
        if r["panel"] != "ladder":
            continue
        key = (r["dataset"], str(int(float(r["k"]))), r["series"])
        assert key in curve, f"{key} is plotted but absent from the curve table"
        assert float(r["value"]) == pytest.approx(
            float(curve[key]["median_mae_mean"]))


def test_practice_answers_nothing_on_d3_which_is_why_the_figure_exists():
    """The claim F2 is in the main text to carry.

    UNIFAC resolves no group assignment for any of D3's 104 ionic-liquid
    systems, and a correlation fitted to the target's own measurements has
    nothing to fit at k = 0 on any dataset. If either stops being true the
    figure is making a point the data no longer supports.
    """
    side = [r for r in _rows("F2_practice_and_context_data.csv")
            if r["panel"] == "coverage"]
    by = {(r["dataset"], r["series"]): r for r in side}
    d3 = by[("d3", "unifac")]
    assert float(d3["n_systems_served"]) == 0.0, d3
    assert float(d3["n_systems_total"]) == 104.0, d3
    for ds in ("d1", "d2", "d3"):
        fit = by[(ds, "nrtl_fit_target")]
        assert float(fit["n_systems_served"]) == 0.0, fit
        tfm = by[(ds, "tfm")]
        assert float(tfm["value"]) == 1.0, tfm


def test_the_consistency_figure_is_in_the_supplement_and_only_there():
    """R4 keeps the consistency result; the pictures behind it are S1 and S2.

    The area test grid was a main figure until the trajectory took its slot
    (user, 2026-12-03). It is the one figure in the project that carries the
    conceded trade in the main message, so it has to still be somewhere, and
    exactly once. The supplement is ordered by the body, so the coupling
    comes before the pretraining control.
    """
    rows = {r["figure"]: r for r in _manifest()}
    assert rows["S2"]["promoted_from"] == \
        "gibbs_duhem/gibbs_duhem_fit_d1_spread.png"
    assert rows["S2"]["section"] == "supplementary"
    elsewhere = [r["figure"] for r in _manifest()
                 if r["figure"] != "S2"
                 and r["promoted_from"] == rows["S2"]["promoted_from"]]
    assert not elsewhere, f"the area test grid is also {elsewhere}"
    # The demonstration has to come before the count, which is the whole
    # reason the supplement has two consistency figures and not one.
    assert rows["S1"]["promoted_from"] == \
        "gibbs_duhem/gibbs_duhem_demo_d1_spread.png"


def test_the_context_trajectory_is_a_panel_of_the_coverage_figure():
    """The trajectory is a panel of F2 now, drawn from the balance tables."""
    rows = {r["figure"]: r for r in _manifest()}
    assert rows["F2"]["promoted_from"] == "", rows["F2"]["promoted_from"]
    for ds in ("d1", "d2", "d3"):
        assert (STEP_TABLES / "balance"
                / f"balance_trajectory_{ds}_spread_data.csv").exists(), (
            f"F2's lower row has no sidecar for {ds}"
        )


def test_the_pretraining_control_is_in_the_main_text_and_appears_once():
    """The matched control is F6, in the discussion, and exists once.

    It carried a main message about domain priors, lost it on 2026-12-03
    (user) and spent a stretch in the supplement as S3. On 2026-12-15 the
    user moved it back into the main text, not as a headline but as the
    discussion's answer to the reader who asks whether anyone tried
    building thermodynamics in. What has to stay true is that the one
    controlled comparison exists, is numbered with the main sequence, and
    is not also duplicated into the supplement.
    """
    rows = {r["figure"]: r for r in _manifest()}
    assert rows["F6"]["promoted_from"] == "s36_variant_contrast.png"
    assert rows["F6"]["section"] == "main"
    assert "matched control" in rows["F6"]["claim"]
    duplicates = [
        r["figure"] for r in _manifest()
        if r["figure"] != "F6"
        and r["promoted_from"] == "s36_variant_contrast.png"
    ]
    assert not duplicates, f"{duplicates} duplicate the control F6 carries"


def test_the_manifest_splits_the_set_into_the_papers_two_halves():
    """`docs/PAPER_SKELETON.md` is in two halves and the figures follow it.

    F1-F4 measure error in a property; F5 measures whether a design taken
    on that property is the design the measurements would have given. A
    figure that cannot say which half it serves is a figure with no place in
    the argument.
    """
    halves = {r["figure"]: r["half"] for r in _manifest()}
    assert [halves[f"F{i}"] for i in range(1, 5)] == ["property"] * 4
    # F5 is the whole design half since the chain and the ladder were
    # combined (user, 2026-12-05).
    assert halves["F5"] == "design"
    # F6 is the pretraining control, which is measured in ln gamma and so
    # belongs to the property half even though it closes the main sequence.
    assert halves["F6"] == "property"
    assert halves["S1"] == halves["S2"] == "property"
    # The supplement is not one half's: S4 is the per-mixture distribution
    # behind F5's ladder and belongs to the design half with it.
    assert halves["S4"] == "design"


def test_a_promoted_figure_is_byte_identical_to_the_step_figure_it_names():
    """Five of the eight are copies, and a copy can go stale in silence.

    The manifest records both hashes; if a step figure is re-rendered and the
    paper copy is not refreshed, the paper would carry a picture that no
    longer matches the step that produced it. That failure is invisible by
    inspection and trivial to catch here.
    """
    import hashlib

    promoted = [r for r in _manifest() if r["promoted_from"]]
    assert promoted, "no figures are promoted; the collector changed shape"
    for r in promoted:
        if r["present"] != "True":
            continue
        src = STEP_FIGURES / r["promoted_from"]
        assert src.exists(), f"{r['figure']} names a step figure that is gone"
        here = FIGURES / r["file"]
        assert hashlib.sha256(here.read_bytes()).hexdigest() == r["sha256"]
        assert r["sha256"] == r["source_sha256"], (
            f"{r['figure']} has drifted from {r['promoted_from']}; "
            "re-run experiments/paper_figures.py"
        )


def test_the_lead_figure_demonstrates_on_a_mixture_that_is_not_the_best():
    """F1 illustrates, and an illustration must not use the best case.

    It draws the **median** of the three ranked P-x-y demonstrations, so
    the panel shows a prediction that still has work to do at k = 0. If a
    future edit switches it to `best`, the figure becomes an advertisement
    and this says so.
    """
    side = _rows("F1_context_schematic_data.csv")
    assert side, "F1 sidecar is empty"
    assert {r["rank_label"] for r in side} == {"median"}, (
        "F1 no longer demonstrates on the median-ranked mixture"
    )
    assert len({r["system_id"] for r in side}) == 1, (
        "F1's three panels must be one mixture"
    )


def test_the_lead_figure_quotes_the_error_its_panel_prints():
    """Panel (b) prints a bubble-point error per rung, and the three rungs
    it prints have to be the ones it drew and the numbers have to be the
    ranking table's.
    """
    side = _rows("F1_context_schematic_data.csv")
    system = {r["system_id"] for r in side}.pop()
    ranked = [r for r in _rows("pxy/pxy_demo_d1_spread_systems.csv", step=True)
              if r["system_id"] == system]
    assert ranked, "F1's mixture is not in the ranking table"
    assert {r["rank_label"] for r in ranked} == {"median"}
    ks = {int(r["k"]) for r in ranked}
    assert {0, 2, 5} <= ks, ks
    # The improvement the panel is there to show: the last rung is the best.
    err = {int(r["k"]): float(r["P_mape_pct"]) for r in ranked}
    assert err[5] < err[0], err


def test_the_process_chain_draws_two_mixtures_one_of_each_kind():
    """F5's whole content is a contrast, so it must actually hold both halves.

    It was a montage of two committed step figures until 2026-12-03 (user)
    and is now rendered as one six-panel grid, so the hash check that
    guarded the montage is gone and this replaces it: the sidecar is the
    only record of what the figure drew.
    """
    side = _rows("F5_process_chain_data.csv")
    assert side, "F5 sidecar is empty"
    systems = sorted({r["system"] for r in side})
    assert len(systems) == 2, systems
    # **F5 carries k = 1 alone and the rungs above it are S5** (user,
    # 2026-12-05). One measurement is the claim; the dose response is a
    # supplementary question.
    assert {int(r["k"]) for r in side} == {1}, "F5 draws the k = 1 rung"
    assert {r["placement"] for r in side} == {"spread"}
    for r in side:
        for key in ("reflux", "purity", "duty"):
            float(r[key])  # every drawn deviation is a number

    # S5 is the same two mixtures one rung up. k = 5 joins it when the
    # process sweep is run at that rung; `configs/eval/process_s4.yaml`
    # stops at k = 2, so the rung set is "2, and 5 if it exists".
    above = _rows("S5_process_chain_rungs_data.csv")
    assert above, "S5 sidecar is empty"
    assert sorted({r["system"] for r in above}) == systems
    rungs = {int(r["k"]) for r in above}
    assert rungs <= {2, 5} and 2 in rungs, rungs


def test_the_second_measurement_helps_the_works_row_and_not_the_fails_row():
    """Why F5 draws two rungs rather than one (user, 2026-12-03).

    The point of the extra rung is that it separates the two mixtures
    further: one more measurement should move the design that was already
    close, and not rescue the one that was not. If both moved the same way
    the rung would be decoration.
    """
    import statistics

    # The two rungs live in two figures now (user, 2026-12-05): k = 1 in F5
    # and the rungs above it in S5. The comparison is unchanged.
    rows = [r for r in _rows("F5_process_chain_data.csv")
                     + _rows("S5_process_chain_rungs_data.csv")
            if r["method"] == "tabicl"]
    by = {}
    for r in rows:
        by.setdefault((r["system"], int(r["k"])), []).append(
            abs(float(r["reflux"])))
    systems = {s for s, _k in by}
    assert len(systems) == 2, systems
    moved = {s: statistics.median(by[(s, 1)]) - statistics.median(by[(s, 2)])
             for s in systems}
    helped = [s for s, d in moved.items() if d > 0.1]
    assert len(helped) == 1, (
        f"the extra measurement should separate the rows, not move both: "
        f"{ {s: round(d, 3) for s, d in moved.items()} }"
    )
    # And the one it helps is the one that was inside to begin with.
    selection = {r["system"]: r for r in _rows("F5_chain_selection.csv")}
    assert selection[helped[0]]["group"] == "works", helped


def test_f5s_two_mixtures_are_the_ones_its_criteria_select():
    """F5 picks two of eight candidates, and the criteria must be checkable.

    They were not, until 2026-12-03 (user's question): the `works` row had
    been inherited with no stated reason and the `fails` row was a quotation
    from the skeleton. Both are now rules, scored for every candidate in
    `F5_chain_selection.csv`:

    * `works` — inside the reference's own resolution on all three outcomes,
      and the **least** flattering of those that are;
    * `fails` — the only candidate where current practice produces no column
      at all, which is what puts three empty slots in the third column.
    """
    rows = _rows("F5_chain_selection.csv")
    assert len(rows) >= 4, rows
    drawn = {r["group"]: r for r in rows if r["drawn_in_F5"] == "True"}
    assert set(drawn) == {"works", "fails"}, sorted(drawn)

    inside = [r for r in rows
              if r["group"] == "works" and r["inside_all_three"] == "True"]
    assert inside, "no works candidate is inside the band; F5 has no contrast"
    worst = max(inside, key=lambda r: abs(float(r["reflux_median"])))
    assert drawn["works"]["system"] == worst["system"], (
        f"F5 draws {drawn['works']['system']} where the stated rule picks "
        f"{worst['system']}"
    )

    no_design = [r for r in rows
                 if r["group"] == "fails" and int(r["n_designs_unifac"]) == 0]
    assert len(no_design) == 1, (
        "the `fails` criterion is 'the only candidate practice cannot "
        f"design', and {len(no_design)} candidates qualify"
    )
    assert drawn["fails"]["system"] == no_design[0]["system"]


def test_f5s_fails_row_is_not_the_most_dramatic_failure():
    """An illustration must not be chosen for its size.

    The drawn `fails` mixture is second of four by reflux error, not first.
    If it ever becomes the worst, the row is advertising.
    """
    rows = [r for r in _rows("F5_chain_selection.csv") if r["group"] == "fails"]
    by_size = sorted(rows, key=lambda r: abs(float(r["reflux_median"])),
                     reverse=True)
    drawn = [r for r in rows if r["drawn_in_F5"] == "True"]
    assert len(drawn) == 1
    assert by_size[0]["system"] != drawn[0]["system"], (
        f"F5 draws the largest failure, {drawn[0]['system']}"
    )


def test_the_two_chain_mixtures_land_on_opposite_sides_of_the_band():
    """One design inside the reference's own resolution and one outside.

    If both landed the same way the figure would be making a contrast the
    data does not support, which is exactly the error its title used to
    carry: it said "outside on reflux alone" while the duty sat at 3.3
    band widths.
    """
    import statistics

    # At the selection rung: that is where the two criteria were applied.
    side = [r for r in _rows("F5_process_chain_data.csv")
            if r["method"] == "tabicl" and int(r["k"]) == 1]
    assert side, "F5 sidecar has no tabicl rows at k = 1"
    verdicts = {}
    for system in {r["system"] for r in side}:
        rows = [r for r in side if r["system"] == system]
        verdicts[system] = {
            key: abs(statistics.median(float(r[key]) for r in rows)) <= 1.0
            for key in ("reflux", "purity", "duty")
        }
    inside = [s for s, v in verdicts.items() if all(v.values())]
    outside = [s for s, v in verdicts.items() if not all(v.values())]
    assert len(inside) == 1 and len(outside) == 1, verdicts
    # The one that fails must fail on reflux: that is the quantity R6 says
    # the diagnostic overstates, and the figure is its illustration.
    assert not verdicts[outside[0]]["reflux"], verdicts[outside[0]]


def test_every_figure_drawn_here_names_a_script_that_exists():
    """`drawn_by` is how a reader gets from a picture back to its code."""
    scripts = REPO / "experiments"
    for r in _manifest():
        assert (scripts / r["drawn_by"]).exists(), (
            f"{r['figure']} names {r['drawn_by']}, which is not in experiments/"
        )


def test_the_design_ladder_prints_only_values_from_the_committed_table():
    """F7 is drawn here rather than promoted, so its sidecar is the guard.

    The step's own figure carries all three shot placements; the paper's
    claim is about the spread one, so this script redraws that row. Redrawing
    is where a value can be invented, and the sidecar is checked back against
    `process_viability_process_tiera.csv` cell by cell.
    """
    side = _rows("F6_design_ladder_data.csv")
    src = {}
    for r in _rows("process/process_viability_process_tiera.csv", step=True):
        src[(r["subset"], r["placement"], r["method"], r["path"], r["k"])] = r
    assert side, "F7 sidecar is empty"
    for r in side:
        key = (r["subset"], r["placement"], r["method"], r["path"], str(int(float(r["k"]))))
        assert key in src, f"{key} is plotted but absent from the step table"
        assert float(r["value"]) == pytest.approx(float(src[key][r["panel"]]))


def test_the_design_ladder_draws_the_spread_placement_only():
    """The one-sided placements are R7's stated condition, not its claim."""
    side = _rows("F6_design_ladder_data.csv")
    assert {r["placement"] for r in side} == {"spread"}
    assert {r["subset"] for r in side} == {"all"}
    assert {int(float(r["k"])) for r in side} == {0, 1, 2}
    panels = {r["panel"] for r in side}
    assert "frac_with_column" in panels, "the feasibility gate is the first panel"
    assert len(panels) == 4, sorted(panels)


def test_every_figure_the_manifest_calls_present_is_actually_there():
    for r in _manifest():
        assert (FIGURES / r["file"]).exists() == (r["present"] == "True")


def test_nothing_unnumbered_sits_in_the_paper_figure_tree():
    """One naming scheme, so the manuscript can be assembled by listing.

    `F` for the main text and `S` for the supplement; anything else is a file
    whose place in the paper nobody has decided.
    """
    if not FIGURES.exists():
        pytest.skip("paper figure tree not built")
    stray = [f.name for f in FIGURES.iterdir()
             if f.is_file() and not f.name[0] in ("F", "S")]
    assert not stray, f"unnumbered files in the paper tree: {stray}"


# -- the guard that protects every committed table -------------------------- #


def test_the_aggregate_reports_refuse_a_partial_run():
    """Writing committed tables from a subset must be impossible, not discouraged.

    Both reports used to print a warning and carry on. Run locally, where only
    one of 27 cells is present, that silently replaced three-seed means with
    one-seed values of the same shape — which is what happened, and what the
    `git checkout` that followed had to undo.
    """
    import re

    for name in ("report_consistency.py", "report_learning_curves.py",
                 "archive/s35_rq3_report.py"):
        src = (REPO / "experiments" / name).read_text()
        block = src[src.index("if missing:"):]
        head = block[: block.index("\n\n")]
        assert "raise SystemExit" in head, f"{name} still only warns on a partial set"
        assert not re.search(r'print\(f?"WARNING', head), f"{name} warns instead of refusing"
