"""The coupling between the two activity coefficients, as its own evaluation.

    python experiments/report_gibbs_duhem.py

The area test against the literature band, and what a consistent fit to the
measurements cannot beat. Writes the `gibbs_duhem` figure family.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.reports import grid as grid_io
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.eval import calibrate, consistency, floors, guards
from thermotfm.reports.figures import (GIBBS_DUHEM_FIGURE_DIR, GIBBS_DUHEM_TABLE_DIR,
                                       TYPE, panel_tag,
                                       DEMO_TYPE, _color, _style,
                                       gibbs_duhem_name, method_label,
                                       mixture_label, row_headers)

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36d"

#: The ladder this reads, and the only one with dense grids on D1. Same runs
#: The consistency-against-k run scored, so a cell here is the same cell there and the recomputation
#: can be checked against the published consistency columns -- which
#: :func:`verify_against_stored` does, and refuses on.
#: The run the base pass reads, and the family name the bubble-point
#: table files its rows under.
KS = (0, 2, 5)
SEEDS = (0, 1, 2)

#: Written by both the continued-pretraining run variants under one name; the run says which.
VARIANT_METHOD = "tabicl_s34"

SPLIT = "d1_thermoml"

#: Every figure here is the spread ladder, which is what the `rule` token in
#: The family's names records.
RULE = "spread"

#: The one-sided twin of the ladder: the same 40 systems and the same grid,
#: but the k shots come only from ``x1 <= ONE_SIDED_CUTOFF``, so everything
#: the curve draws above it is extrapolation. Only the demonstration is drawn
#: this way (user, 2026-11-21) -- the aggregate tables stay on the spread
#: ladder, which is the one every published consistency number was measured
#: on.
#:
#: **k = 0 is not repeated and is not missing.** With no shots the rule
#: cannot matter, so that rung is the spread run itself, and the two figures
#: therefore share it exactly.
ONE_SIDED_RUNGS = (2, 5)
ONE_SIDED_CUTOFF = 0.5

#: The window `DenseGridTask` uses, and therefore the window the measured
#: reference has to be read in: the grid is built at one temperature and most
#: ThermoML VLE is isobaric.
WINDOW_K = 8.0

#: The data's own answer needs enough points to integrate at all. Four is the
#: minimum the end closure can fit a line through on each side.
MIN_MEASURED_ROWS = 6

#: Drawn in the figures. `constant` is in the *tables* on purpose -- it is the
#: collapse check, and the area test is the one metric that refuses to grade a
#: flat pair rather than scoring it perfect -- but it cannot be drawn on an
#: axis whose other entries are real curves.
DRAWN = (
    "tabicl", "tabpfn", "causilo", "tabdpt",
    "tabicl_general", "tabicl_thermo", "xgboost", "unifac",
)

#: Left out of the `fit` figure (user, 2026-11-18). The two the continued-pretraining
#: run checkpoints
#: Are this project's own proposals and have their own figures -- F3, the continued-pretraining run
#: report, and the `area` panel here; on a two-axis plot of accuracy against
#: consistency they add two more tracks to an already crowded corner without
#: adding a reading. The same exclusion the bubble-point step applies to its error figures.
#: **They stay in `gibbs_duhem_accuracy.csv`**, which is where their numbers are
#: quoted from.
NOT_DRAWN_FIT = ("tabicl_general", "tabicl_thermo")

#: How the rung is drawn once the text labels come off (user, 2026-11-18):
#: ``{k: (marker fill fraction, size)}``, open and small at k = 0, solid and
#: large at k = 5.
#:
#: **Fill and size, not shape** -- and that is a measured constraint, not a
#: preference. Shape is the *method's* secondary channel, and
#: `experiments/archive/palette_check.py` on exactly the six methods this figure draws
#: puts `tabicl` against `unifac` at dE 6.4 under protanopia, inside the band
#: `figures.py` permits **only** with a secondary channel. Moving shape onto k
#: would leave those two separated by hue alone for a red-blind reader. Fill
#: and size are both unused here and both monotone, so the ladder reads in
#: order without a legend lookup.
RUNG_FILL = {0: (0.0, 6.0), 2: (0.5, 7.5), 5: (1.0, 9.0)}


def _blend(hex_colour: str, fraction: float) -> str:
    """`fraction` of the colour over white; 0 is white, 1 is the colour."""
    h = hex_colour.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(255 + (c - 255) * fraction) for c in rgb]
    return "#%02x%02x%02x" % tuple(mixed)

#: The mechanism figure's model and rung source. One model keeps three panels
#: readable; the sidecar carries the others.
DEMO_METHOD = "tabicl"

#: Metrics recomputed per system. The first four are what the consistency-against-k run
#: published, so
#: they are the ones the stored-value check can compare.
SHARED_METRICS = (
    "gd_integral_mismatch",
    "gd_residual_norm",
    "pure_limit_max",
    "slope_oscillation",
)
AREA_METRICS = ("area_test_D_pct", "area_test_D_pct_grid", "area_net", "area_gross")

#: Tolerances for :func:`verify_against_stored`. `ATOL` sits nine orders below
#: The smallest real value in these columns (UNIFAC's Gibbs-Duhem residual,
#: ~2e-5) and above the ~1e-14 noise a flat prediction produces, so it
#: separates "read the grid differently" from "two different roundings of
#: zero". `RTOL` is what everything above the floor is held to.
VERIFY_ATOL = 1e-12
VERIFY_RTOL = 1e-9


# -- loading ---------------------------------------------------------------- #


#: The dataset and context size every figure here is drawn at.
DATASET = "d1"
N_CONTEXT = 1000
BASE_RUN = f"{DATASET}_spread_n{N_CONTEXT}"

#: ``pass -> source``. The base pass is a grid cell; the two variants are runs
#: of their own, because each scores a different checkpoint. All three carry
#: `k` and the seed as columns, so a pass is one source and not nine.
SOURCES = {
    "base": ("grid", "spread"),
    "s34_thermo": ("satellite", f"variant_thermo_{DATASET}_n{N_CONTEXT}"),
    "s34_general": ("satellite", f"variant_general_{DATASET}_n{N_CONTEXT}"),
}


def _read(kind: str, rule: str = "spread") -> pd.DataFrame:
    """One grid cell's ``curves`` or ``consistency``, by shot rule.

    A rule other than ``spread`` has no k = 0 rung of its own and borrows the
    shared one, which `reports.grid` attaches over the cells it was asked for
    -- so the spread cell has to be among them even when only the other
    rule's rows are wanted.
    """
    load = grid_io.load_consistency if kind == "consistency" else grid_io.load_curves
    rules = (rule,) if rule == "spread" else ("spread", rule)
    frame = load(datasets=(DATASET,), rules=rules, sizes=(N_CONTEXT,),
                 require=False, share_rule_free_k=True)
    if not len(frame):
        return frame
    return frame[frame["rule"] == rule].reset_index(drop=True)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(curves, stored_consistency, cells)`` over every pass present on disk.

    **This does not refuse a partial ladder, and says so in a committed
    table.** The consistency-against-k report refuses, because its aggregates
    are three-seed means and a one-seed table that looks the same is a silent
    substitution. Here the refusal would instead hide which cells exist, so
    `gibbs_duhem_cells.csv` records present and absent cell by cell and every
    aggregate carries its own ``n_seeds``. A table that declares its own
    coverage can be read; one that cannot be written cannot.
    """
    curves, stored, cells = [], [], []
    for pass_name, (kind, key) in SOURCES.items():
        variant = None if pass_name == "base" else pass_name.removeprefix("s34_")
        if kind == "grid":
            label = f"{DATASET}_{key}_n{N_CONTEXT}"
            d, c = _read("curves", key), _read("consistency", key)
        else:
            label = key
            try:
                d = grid_io.satellite(key, "curves")
                c = grid_io.satellite(key, "consistency")
            except FileNotFoundError:
                d = c = pd.DataFrame()
        have = set() if not len(d) else set(zip(d["k"], d["seed"], strict=True))
        for k in KS:
            for seed in SEEDS:
                cells.append({"run": label, "pass": pass_name, "k": k,
                              "seed": seed, "present": (k, seed) in have})
        if not len(d):
            continue
        for frame in (d, c):
            if len(frame):
                frame["run"] = label
                if variant is not None:
                    frame.loc[frame["method"] == VARIANT_METHOD, "method"] = \
                        f"tabicl_{variant}"
        d["pass"] = pass_name
        curves.append(d[d["k"].isin(KS)])
        if len(c):
            stored.append(c[c["k"].isin(KS)])

    cells = pd.DataFrame(cells)
    if not curves:
        raise SystemExit(
            "no dense-grid curves found. This step reads the D1 grid cell and "
            "the two variant runs; rsync results/eval/ back first."
        )
    return (
        pd.concat(curves, ignore_index=True),
        pd.concat(stored, ignore_index=True) if stored else pd.DataFrame(),
        cells,
    )


#: The bubble-point step reconstructs which rows were handed to the model as its k shots, and
#: This step needs the same answer for the same reason: a per-system accuracy
#: computed on the model's own context is not an accuracy. Loaded by path
#: because `experiments/` is a directory of scripts rather than a package --
#: The idiom `tests/` already uses.
def _s36c():
    path = REPO_ROOT / "experiments" / "report_vle.py"
    spec = importlib.util.spec_from_file_location("report_vle", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("report_vle", module)
    spec.loader.exec_module(module)
    return module


# -- per-system metrics ----------------------------------------------------- #


def per_system(curves: pd.DataFrame) -> pd.DataFrame:
    """Every consistency metric, the area test included, per curve pair.

    Recomputed from the curves rather than read from `consistency.parquet`,
    for one reason: the area test was added after those files were written, and
    a table half recomputed and half loaded cannot be checked against itself.
    :func:`verify_against_stored` then asserts the recomputation reproduces the
    published columns, so the new metric arrives on the same footing as the old
    ones instead of beside them.
    """
    measured = load_split(SPLIT)
    measured = measured[~measured[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    s36c = _s36c()

    rows = []
    # **`run` is part of the key, not a column read off the first row.** All
    # Three passes score `constant` and `unifac` on the same systems, so
    # without it two different cells' curves land in one group and
    # `_sorted_unique` silently averages them -- a curve that was never
    # predicted. They happen to be identical here, because neither method
    # depends on the checkpoint, but "happens to be identical" is not a
    # grouping rule.
    group = ["method", "k", "seed", schema.SYSTEM_ID, "run"]
    for key, g in curves.groupby(group, sort=False):
        g = g.sort_values("x1")
        x = g["x1"].to_numpy()
        g1 = g["ln_gamma1"].to_numpy()
        g2 = g["ln_gamma2"].to_numpy()
        row = dict(zip(group, key))
        T_grid = float(g["T_K"].iloc[0])
        row["T_K"] = T_grid
        row["pass"] = str(g["pass"].iloc[0]) if "pass" in g else ""
        row["curve_span"] = float(np.ptp(g1))
        row.update(consistency.consistency_metrics(x, g1, g2))

        # The accuracy control the link table needs: without it, "the
        # violation predicts the pressure error" cannot be separated from
        # "a mixture this model gets wrong, it gets wrong everywhere".
        sub = measured[measured[schema.SYSTEM_ID] == row[schema.SYSTEM_ID]]
        sub = sub.reset_index(drop=True)
        in_window = np.flatnonzero(
            (sub[schema.T_K] - T_grid).abs().to_numpy() <= WINDOW_K
        )
        shots = s36c.shot_rows(sub, T_grid, int(row["k"]))
        held = np.setdiff1d(in_window, shots)
        if held.size:
            sc = sub.iloc[held]
            xm = sc["x1"].to_numpy()
            e1 = np.abs(np.interp(xm, x, g1) - sc["ln_gamma1"].to_numpy())
            e2 = np.abs(np.interp(xm, x, g2) - sc["ln_gamma2"].to_numpy())
            # Both coefficients separately as well as pooled. The pooled
            # number is what the correlation control needs; the split one is
            # What the consistency argument needs, because a pair that
            # disagrees with itself can fit one curve and miss the other, and
            # The asymmetry is invisible once they are averaged.
            row["ln_gamma1_mae"] = float(np.mean(e1))
            row["ln_gamma2_mae"] = float(np.mean(e2))
            row["ln_gamma_mae"] = float(np.mean(np.concatenate([e1, e2])))
            row["ln_gamma_mae_asymmetry"] = float(abs(np.mean(e1) - np.mean(e2)))
            row["n_scored_rows"] = int(held.size)
            row["n_shot_excluded"] = int(in_window.size - held.size)
        else:
            for c in ("ln_gamma1_mae", "ln_gamma2_mae", "ln_gamma_mae",
                      "ln_gamma_mae_asymmetry"):
                row[c] = float("nan")
            row["n_scored_rows"] = 0
            row["n_shot_excluded"] = int(in_window.size)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["area_test_pass"] = out["area_test_D_pct"] <= consistency.AREA_TEST_D_LIMIT
    return out


#: The pass whose rows are kept when a method appears in more than one.
BASE_PASS = "base"


def dedupe_passes(per: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, k, seed, system): the base pass where it exists.

    `unifac` and `constant` ride along in all three passes and are the same
    prediction in each -- they do not read a checkpoint. Keeping all three
    would weight them triple in a median over systems, so the aggregates read
    the base pass for any method that has one. The discarded rows stay in
    `gibbs_duhem_per_system.csv`, which is keyed by run.
    """
    if "pass" not in per.columns:
        return per
    keys = ["method", "k", "seed", schema.SYSTEM_ID]
    order = per["pass"].ne(BASE_PASS).astype(int)
    return (
        per.assign(_rank=order)
        .sort_values(keys + ["_rank", "run"])
        .drop_duplicates(keys, keep="first")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def verify_against_stored(per: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Does the recomputation reproduce the published consistency columns?

    The gate that makes the area test comparable to the metrics beside it. If
    the dense grid is read differently here than it was in the consistency-against-k run
    -- a different
    sort, a different duplicate rule, a different window -- then a new column
    computed here is not on the same footing as the old ones, and the whole
    point of adding it is lost.

    Refuses rather than warns: a mismatch means one of the two tables is
    describing something else.

    **The key includes the run.** `(method, k, seed, system_id)` is not unique
    across the three passes -- all of them score `constant` and `unifac` on the
    same systems -- so merging on it alone fans each of those rows out against
    every pass and compares a cell with a different cell. Caught when the full
    27-cell set arrived and the three-cell subset had hidden it.

    **The tolerance is absolute *and* relative.** A flat prediction's
    Gibbs-Duhem residual is floating-point noise around 1e-14, where a relative
    comparison between two different noise values is meaningless -- 3.5e-14
    against 1.7e-14 is a 100% "disagreement" about nothing. The smallest real
    value in these columns is UNIFAC's residual at ~2e-5, nine orders above
    `ATOL`, so a genuine difference in how the grid is read cannot hide under
    it.
    """
    return guards.require_match(
        per,
        stored,
        keys=["method", "k", "seed", schema.SYSTEM_ID, "run"],
        columns=SHARED_METRICS,
        atol=VERIFY_ATOL,
        rtol=VERIFY_RTOL,
        what="the consistency columns already published",
    )


def measured_reference(per: pd.DataFrame, curves: pd.DataFrame,
                       split: str = SPLIT) -> pd.DataFrame:
    """The area test on **the data itself**, system by system.

    The literature applies this test to experimental sets, not to models, and
    a measurement that fails it bounds what any model can be asked for. So the
    same statistic is computed on D1's own ``ln gamma`` in the same temperature
    window the grid was built in.

    Two caveats are columns rather than prose. The measured rows span a
    temperature range -- most ThermoML VLE is isobaric -- so Herington's
    thermal term ``J`` is reported beside ``D`` and ``|D - J|`` is the
    criterion that applies to them (accept under 10). And the rows are sparse
    where the model's grid is dense, so ``n_rows`` says how many points the
    integral rests on.

    **The sparse control is the column that decides how to read this table.**
    A measured set can look inconsistent for two unrelated reasons: the data
    really is, or ten points cannot resolve an integral that two hundred can.
    So UNIFAC's own dense curve -- which scores ``D = 0.001%`` and *cannot* be
    inconsistent, being a derivative of ``G^E`` -- is read at each system's
    measured compositions and area-tested the same way. Whatever that scores
    is the part of the measured ``D`` that comes from the grid rather than
    from the data, and it is reported in the same row.
    """
    data = load_split(split)
    data = data[~data[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    wanted = per[[schema.SYSTEM_ID, "T_K"]].drop_duplicates()
    # The structurally consistent curve, to be read at the measured points.
    dense = curves[curves["method"] == "unifac"]
    rows = []
    for sid, T_grid in wanted.itertuples(index=False):
        sub = data[data[schema.SYSTEM_ID] == sid]
        sub = sub[(sub[schema.T_K] - T_grid).abs() <= WINDOW_K]
        if len(sub) < MIN_MEASURED_ROWS:
            rows.append(
                {schema.SYSTEM_ID: sid, "T_grid_K": T_grid, "n_rows": int(len(sub)),
                 "too_few_rows": True}
            )
            continue
        sub = sub.sort_values("x1")
        a = consistency.area_test(
            sub["x1"].to_numpy(), sub["ln_gamma1"].to_numpy(), sub["ln_gamma2"].to_numpy()
        )
        J = consistency.herington_J_pct(sub[schema.T_K].to_numpy())
        ctrl = dense[dense[schema.SYSTEM_ID] == sid].sort_values("x1")
        control_D = float("nan")
        if len(ctrl) > 3:
            xm = sub["x1"].to_numpy()
            c = consistency.area_test(
                xm,
                np.interp(xm, ctrl["x1"].to_numpy(), ctrl["ln_gamma1"].to_numpy()),
                np.interp(xm, ctrl["x1"].to_numpy(), ctrl["ln_gamma2"].to_numpy()),
            )
            control_D = c["area_test_D_pct"]
        rows.append(
            {
                schema.SYSTEM_ID: sid,
                "T_grid_K": float(T_grid),
                "n_rows": int(len(sub)),
                "too_few_rows": False,
                "x1_span": float(np.ptp(sub["x1"].to_numpy())),
                "herington_J_pct": J,
                "herington_DJ": abs(a["area_test_D_pct"] - J),
                "sparse_control_D_pct": control_D,
                **a,
            }
        )
    out = pd.DataFrame(rows)
    # Every system can be too thin to integrate, in which case the scored
    # columns were never created and there is nothing to flag.
    if "area_test_D_pct" not in out.columns:
        return out
    ok = ~out["too_few_rows"].astype(bool)
    out.loc[ok, "area_test_pass"] = (
        out.loc[ok, "area_test_D_pct"] <= consistency.AREA_TEST_D_LIMIT
    )
    out.loc[ok, "herington_pass"] = (
        out.loc[ok, "herington_DJ"] <= consistency.HERINGTON_DJ_LIMIT
    )
    return out


#: How many analytic systems the floor is measured over, per model. The
#: oscillation ceiling in `smoothness` was fixed the same way -- by generating
#: exact curves and reading the worst value -- so the area test's floor is
#: established on the same footing rather than asserted.
FLOOR_DRAWS = 100


def area_floor(n_draws: int = FLOOR_DRAWS) -> pd.DataFrame:
    """What an **exact** curve scores on the area test, and why it is closed.

    A pass band is only worth having if the arithmetic cannot break it. These
    rows are noise-free NRTL, Wilson and UNIQUAC curves on the same
    0.005-0.995 grid the models are scored on: whatever they score is the
    floor, and the ``_grid`` column is what the same curves score when the
    integral is **not** closed onto [0, 1].

    Deterministic: every draw comes from `rng_for`, so this table regenerates
    bit-identically.
    """
    per = calibrate.metric_floor(
        lambda x, g1, g2: consistency.area_test(x, g1, g2),
        calibrate.analytic_curves(n_draws, namespace="s36d/area_floor"),
    )
    out = (
        per.groupby("model")
        .agg(
            n_draws=("seed", "nunique"),
            D_median=("area_test_D_pct", "median"),
            D_p99=("area_test_D_pct", lambda s: float(np.nanpercentile(s, 99))),
            D_max=("area_test_D_pct", "max"),
            D_grid_median=("area_test_D_pct_grid", "median"),
            D_grid_max=("area_test_D_pct_grid", "max"),
            tail_bound_median=("area_tail_bound", "median"),
        )
        .reset_index()
    )
    allrows = pd.DataFrame(
        [
            {
                "model": "all", "n_draws": int(len(per)),
                "D_median": float(per["area_test_D_pct"].median()),
                "D_p99": float(np.nanpercentile(per["area_test_D_pct"], 99)),
                "D_max": float(per["area_test_D_pct"].max()),
                "D_grid_median": float(per["area_test_D_pct_grid"].median()),
                "D_grid_max": float(per["area_test_D_pct_grid"].max()),
                "tail_bound_median": float(per["area_tail_bound"].median()),
            }
        ]
    )
    out = pd.concat([out, allrows], ignore_index=True)
    out["D_limit_pct"] = consistency.AREA_TEST_D_LIMIT
    return out


#: Polynomial orders the consistency floor is fitted at. The point is not to
#: pick one: the quantity the argument rests on is the **gap** between the
#: coupled and uncoupled fits, which is flat across the whole range, so the
#: table carries the curve and the reader can see it saturate.
FLOOR_ORDERS = tuple(range(0, 9))

#: A system needs enough points that a high-order fit is still a fit.
MIN_FLOOR_ROWS = 8

#: The order quoted in summaries. Chosen for parsimony inside the plateau, not
#: by fit: the coupled residual is within 15% of its best here and the gap has
#: already been flat for three orders.
FLOOR_ORDER = 4

#: The most flexible coupled fit the sweep reaches. Reported beside
#: ``FLOOR_ORDER`` so the floor cannot be read as a bound: fewer systems carry
#: a fit this flexible, so the two columns are not scored on the same mixtures.
FLOOR_ORDER_HI = max(FLOOR_ORDERS)


#: Both design matrices, and the solve, are `thermotfm.eval.floors`: the
#: coupled one is a Redlich-Kister ``G^E`` differentiated into both
#: coefficients, the uncoupled one the same function space per curve with the
#: coupling removed. Aliased rather than re-imported so the tests that assert
#: The subspace property keep naming them here.
_rk_coupled = floors.rk_coupled_design
_rk_uncoupled = floors.rk_uncoupled_design


def consistency_floor(per: pd.DataFrame, split: str = SPLIT,
                      x_range: tuple[float, float] | None = None) -> pd.DataFrame:
    """What it costs to be Gibbs-Duhem consistent on **this data**, per system.

    The question this answers was put by the user (2026-11-18): satisfying
    Gibbs-Duhem does not mean fitting the measurements, because *the
    measurements themselves do not satisfy it*. So a model's accuracy cannot be
    read against zero; it has to be read against the best any consistent
    description could do.

    Both fits are made to the measured pair directly -- in sample, which makes
    the floor generous in the right direction: if even a curve fitted to the
    answer cannot get below it, no predictor can. Residuals are then reported
    twice: over every row in the window, and over the rows each rung actually
    scored, so the comparison with a model at k = 2 or 5 is on the same points.

    Returns one row per (system, order) with both residuals and, for each rung,
    the coupled and uncoupled residual on that rung's scored rows.

    `x_range` is the window the k shots were drawn from, and it is **not
    cosmetic**: the per-rung columns are read on the rows a rung scored, so
    a one-sided ladder scores different rows and gets a different floor.
    Passing the spread rule's shots against one-sided predictions would
    compare a model with a floor measured somewhere else.
    """
    data = load_split(split)
    data = data[~data[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    s36c = _s36c()
    wanted = per[[schema.SYSTEM_ID, "T_K"]].drop_duplicates()
    ks = sorted(int(k) for k in per["k"].unique())

    rows = []
    for sid, T_grid in wanted.itertuples(index=False):
        sub = data[data[schema.SYSTEM_ID] == sid].reset_index(drop=True)
        in_window = np.flatnonzero(
            (sub[schema.T_K] - T_grid).abs().to_numpy() <= WINDOW_K
        )
        if in_window.size < MIN_FLOOR_ROWS:
            continue
        win = sub.iloc[in_window].sort_values("x1")
        x = win["x1"].to_numpy()
        # Which of the window rows each rung scored, so the floor can be read
        # on exactly the points a model was graded on.
        order_in_window = np.argsort(win.index.to_numpy())
        scored = {}
        for k in ks:
            shots = s36c.shot_rows(sub, T_grid, k, x_range=x_range)
            held = np.setdiff1d(in_window, shots)
            mask = np.isin(win.index.to_numpy(), held)
            if mask.any():
                scored[k] = np.concatenate([mask, mask])
        del order_in_window

        for order in FLOOR_ORDERS:
            fit = floors.fit_floor(x, win["ln_gamma1"].to_numpy(),
                                   win["ln_gamma2"].to_numpy(), order)
            if fit is None:
                continue
            row = {schema.SYSTEM_ID: sid, **{k: v for k, v in fit.items()
                                             if k != "gibbs_duhem_cost"}}
            # The same residuals read on the rows each rung actually scored, so
            # The comparison with a model at k = 2 or 5 is on the same points.
            for k, mask in scored.items():
                per_rung = floors.fit_floor(
                    x, win["ln_gamma1"].to_numpy(), win["ln_gamma2"].to_numpy(),
                    order, row_mask=mask,
                )
                if per_rung is None:
                    continue
                for name in ("coupled", "uncoupled"):
                    row[f"{name}_mae_k{k}"] = per_rung[f"{name}_mae_masked"]
            rows.append(row)
    frame = pd.DataFrame(rows)
    # Column order is part of a published artifact, so it is asserted rather
    # than inherited from the order the two fits happen to be computed in.
    lead = [schema.SYSTEM_ID, "order", "n_params_coupled", "n_params_uncoupled",
            "n_rows"]
    rungs = sorted(int(c.split("_k")[1]) for c in frame.columns
                   if c.startswith("coupled_mae_k"))
    ordered = lead + [
        c for name in ("coupled", "uncoupled")
        for c in [f"{name}_mae"] + [f"{name}_mae_k{k}" for k in rungs]
    ]
    return frame[[c for c in ordered if c in frame.columns]]


def floor_paired(floor: pd.DataFrame, lo: int = FLOOR_ORDER,
                 hi: int = FLOOR_ORDER_HI) -> pd.DataFrame:
    """The two orders compared on the mixtures that carry both.

    ``floor_summary`` reports each order over whatever systems support it, so
    its rows sit on different sets and a reader subtracting them is comparing
    populations. This pairs them per system, which is the form the claim "more
    flexibility lowers the floor" actually needs. ``*_k5`` is the column that
    matches a model scored at five measurements, because it excludes the same
    five rows.
    """
    if floor.empty or "order" not in floor.columns:
        return pd.DataFrame()
    rows = []
    for col, rung in (("coupled_mae", None), ("coupled_mae_k5", 5)):
        if col not in floor.columns:
            continue
        a = floor[floor["order"] == lo][[schema.SYSTEM_ID, col]]
        b = floor[floor["order"] == hi][[schema.SYSTEM_ID, col]]
        j = a.merge(b, on=schema.SYSTEM_ID, suffixes=("_lo", "_hi")).dropna()
        if not len(j):
            continue
        rows.append({
            "fit_column": col,
            "model_rung": rung if rung is not None else "all_rows",
            "order_lo": lo, "order_hi": hi,
            "n_systems_paired": int(j[schema.SYSTEM_ID].nunique()),
            "median_lo": float(j[f"{col}_lo"].median()),
            "median_hi": float(j[f"{col}_hi"].median()),
            "n_hi_lower": int((j[f"{col}_hi"] < j[f"{col}_lo"]).sum()),
            "frac_hi_lower": float((j[f"{col}_hi"] < j[f"{col}_lo"]).mean()),
        })
    return pd.DataFrame(rows)


def floor_summary(floor: pd.DataFrame) -> pd.DataFrame:
    """Median coupled and uncoupled residual against order, and the gap.

    The gap is the number the argument rests on, and it is quoted because it is
    **order-independent**: the coupled fit keeps improving slowly with more
    parameters and so does the uncoupled one, while the distance between them
    barely moves. That is what makes it a property of the data rather than of
    the basis.

    **Each row is a different set of mixtures**, because a thin system cannot
    carry a high order and drops out: 83 at five parameters, 65 at nine. So the
    two medians cannot be subtracted, and the one claim that needs them
    subtracted -- that more flexibility lowers the floor, rather than the floor
    being a bound -- needs a paired row. :func:`floor_paired` writes it.
    """
    if floor.empty:
        return pd.DataFrame()
    rows = []
    for order, g in floor.groupby("order"):
        ok = g["coupled_mae"].notna() & g["uncoupled_mae"].notna()
        if not ok.any():
            continue
        g = g[ok]
        rows.append(
            {
                "order": int(order),
                "n_params_coupled": int(g["n_params_coupled"].iloc[0]),
                "n_params_uncoupled": int(g["n_params_uncoupled"].iloc[0]),
                "n_systems": int(g[schema.SYSTEM_ID].nunique()),
                "coupled_mae_median": float(g["coupled_mae"].median()),
                "uncoupled_mae_median": float(g["uncoupled_mae"].median()),
                "gap_median": float((g["coupled_mae"] - g["uncoupled_mae"]).median()),
                "gap_p25": float((g["coupled_mae"] - g["uncoupled_mae"]).quantile(0.25)),
                "gap_p75": float((g["coupled_mae"] - g["uncoupled_mae"]).quantile(0.75)),
            }
        )
    return pd.DataFrame(rows)


def accuracy_against_consistency(per: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    """Per method and rung: how well it fits, how consistent it is, and the floor.

    The table the figure draws. ``below_floor_rate`` is the one to read twice,
    and the obvious reading of it is wrong: a method under the floor fits the
    measurements more closely than a **FLOOR_ORDER-parameter** consistent
    description of them, which takes flexibility and not inconsistency. The
    coupled fit keeps improving with order -- 0.0164 at five parameters, 0.0129
    at nine -- so the floor is one flexibility rather than a bound. The
    ``*_hi`` columns repeat the comparison at ``FLOOR_ORDER_HI`` on the thinner
    set of systems that supports it, which is what makes that readable.
    """
    cols = ("ln_gamma1_mae", "ln_gamma2_mae", "ln_gamma_mae",
            "ln_gamma_mae_asymmetry", "area_test_D_pct", "gd_integral_mismatch")
    have = [c for c in cols if c in per.columns]
    rows = []
    for (method, k), g in per.groupby(["method", "k"]):
        k = int(k)
        col = f"coupled_mae_k{k}"
        fl = floor[floor["order"] == FLOOR_ORDER] if len(floor) else pd.DataFrame()
        row = {"method": method, "k": k,
               "n_systems": int(g[schema.SYSTEM_ID].nunique()),
               "n_seeds": int(g["seed"].nunique())}
        for c in have:
            row[f"{c}_median"] = float(g[c].median())
        for order, sfx in ((FLOOR_ORDER, ""), (FLOOR_ORDER_HI, "_hi")):
            fo = floor[floor["order"] == order] if len(floor) else pd.DataFrame()
            if not len(fo) or col not in fo.columns:
                continue
            j = g.merge(fo[[schema.SYSTEM_ID, col]], on=schema.SYSTEM_ID, how="inner")
            j = j.dropna(subset=["ln_gamma_mae", col])
            if not len(j):
                continue
            row[f"floor_order{sfx}"] = int(order)
            row[f"floor_mae_median{sfx}"] = float(j[col].median())
            row[f"below_floor_rate{sfx}"] = float((j["ln_gamma_mae"] < j[col]).mean())
            row[f"mae_over_floor{sfx}"] = float(
                (j["ln_gamma_mae"] / j[col].replace(0.0, np.nan)).median()
            )
            row[f"n_floor_systems{sfx}"] = int(j[schema.SYSTEM_ID].nunique())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["method", "k"]).reset_index(drop=True)


def measured_summary(measured: pd.DataFrame) -> pd.DataFrame:
    """One row: how the data's own score reads once the grid is accounted for.

    Both halves belong in the same row. The measured sets fail the band often,
    and a structurally consistent curve read at the same sparse points fails
    it too -- so the honest statement is the pair, not either number alone.

    **Which band applies is a property of the data, and these sets are not all
    one kind.** ``D <= 2`` is the isothermal test; Herington's composite
    ``|D - J| <= 10`` is the one for data taken along a pressure. ``J`` is built
    from the temperature span of the rows actually scored, so a windowed set
    that happens to sit at one temperature has ``J = 0`` and is isothermal
    whatever the original measurement intended. Scoring the whole population
    under the composite therefore hands a band five times looser to the subset
    that does not need it, which is why the split is counted here rather than
    left to a reader: ``n_isothermal_rows`` is the count at ``J < 1``, and each
    subgroup carries its pass rate under both bands.
    """
    if "too_few_rows" not in measured.columns or "area_test_D_pct" not in measured:
        return pd.DataFrame()
    ok = measured[~measured["too_few_rows"].astype(bool)]
    if ok.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "n_systems": int(len(ok)),
                "n_too_few_rows": int(len(measured) - len(ok)),
                "median_n_rows": float(ok["n_rows"].median()),
                "D_median": float(ok["area_test_D_pct"].median()),
                "D_p75": float(ok["area_test_D_pct"].quantile(0.75)),
                "pass_rate": float(ok["area_test_pass"].mean()),
                "sparse_control_D_median": float(ok["sparse_control_D_pct"].median()),
                "sparse_control_D_max": float(ok["sparse_control_D_pct"].max()),
                "sparse_control_pass_rate": float(
                    (ok["sparse_control_D_pct"] <= consistency.AREA_TEST_D_LIMIT).mean()
                ),
                "herington_J_median": float(ok["herington_J_pct"].median()),
                "herington_pass_rate": float(ok["herington_pass"].mean()),
                "D_limit_pct": consistency.AREA_TEST_D_LIMIT,
                "herington_DJ_limit": consistency.HERINGTON_DJ_LIMIT,
                **_band_split(ok),
            }
        ]
    )


#: A windowed set whose rows span less than this in ``J`` is read as
#: isothermal. Not zero, because ``J`` is a percentage built from a
#: temperature ratio and a set spanning a fraction of a kelvin is isothermal
#: for every purpose the area test has.
ISOTHERMAL_J_PCT = 1.0


def _band_split(ok: pd.DataFrame) -> dict[str, float]:
    """The isothermal/isobaric split of the scored sets, each under both bands.

    The paper rests a defence of the models' rejection rate on how often the
    measurements themselves are accepted, so which band that acceptance was
    scored under has to be visible rather than pooled away.
    """
    iso = ok[ok["herington_J_pct"] < ISOTHERMAL_J_PCT]
    nio = ok[ok["herington_J_pct"] >= ISOTHERMAL_J_PCT]
    out: dict[str, float] = {
        "isothermal_J_limit_pct": ISOTHERMAL_J_PCT,
        "n_J_exactly_zero": int((ok["herington_J_pct"] == 0.0).sum()),
        "n_isothermal_rows": int(len(iso)),
        "n_isobaric_rows": int(len(nio)),
    }
    for name, g in (("isothermal", iso), ("isobaric", nio)):
        out[f"{name}_pass_rate_D"] = (
            float(g["area_test_pass"].mean()) if len(g) else float("nan")
        )
        out[f"{name}_pass_rate_herington"] = (
            float(g["herington_pass"].mean()) if len(g) else float("nan")
        )
    #: Each subgroup judged by the band that applies to it, pooled -- the one
    #: number the paper should quote if it quotes only one.
    n = len(ok)
    if n:
        out["pass_rate_applicable_band"] = float(
            (int(iso["area_test_pass"].sum()) + int(nio["herington_pass"].sum())) / n
        )
    return out


# -- aggregates ------------------------------------------------------------- #


def area_ladder(per: pd.DataFrame) -> pd.DataFrame:
    """The area test against k: median over systems, then mean +/- std over seeds.

    the consistency-against-k run's statistic, for the same reason -- D1 systems differ
    by an order of
    magnitude in row count, so a row-weighted mean lets the largest few decide
    it -- and the pass **rate** is computed per seed first for the same reason.
    """
    per_seed = (
        per.groupby(["method", "k", "seed"])
        .agg(
            D_pct=("area_test_D_pct", "median"),
            D_pct_grid=("area_test_D_pct_grid", "median"),
            area_net=("area_net", "median"),
            area_gross=("area_gross", "median"),
            pass_rate=("area_test_pass", "mean"),
            n_systems=(schema.SYSTEM_ID, "nunique"),
            n_undefined=("area_test_D_pct", lambda s: int(s.isna().sum())),
        )
        .reset_index()
    )
    cols = ("D_pct", "D_pct_grid", "area_net", "area_gross", "pass_rate")
    agg = {f"{c}_mean": (c, "mean") for c in cols}
    agg |= {f"{c}_std": (c, "std") for c in cols}
    agg |= {
        "n_systems": ("n_systems", "max"),
        "n_undefined": ("n_undefined", "max"),
        "n_seeds": ("seed", "nunique"),
    }
    out = per_seed.groupby(["method", "k"]).agg(**agg).reset_index()
    out["D_limit_pct"] = consistency.AREA_TEST_D_LIMIT
    return out.sort_values(["method", "k"]).reset_index(drop=True)


def distribution(per: pd.DataFrame) -> pd.DataFrame:
    """Quantiles over systems of each coupling metric, pooled across seeds.

    The figures draw this. A median alone cannot answer "is the violation a
    property of most mixtures or of a tail", and that question is the whole
    reason this step exists, so the deciles are a committed column rather than
    something a figure computes privately.
    """
    rows = []
    metrics = ("gd_integral_mismatch", "gd_residual_norm", "area_test_D_pct")
    for (method, k), g in per.groupby(["method", "k"]):
        row = {"method": method, "k": int(k),
               "n_systems": int(g[schema.SYSTEM_ID].nunique()),
               "n_seeds": int(g["seed"].nunique()), "n_rows": int(len(g))}
        for m in metrics:
            v = g[m].to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            for q in (10, 25, 50, 75, 90):
                row[f"{m}_p{q}"] = float(np.percentile(v, q))
            row[f"{m}_n"] = int(v.size)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["method", "k"]).reset_index(drop=True)


#: Where the per-system bubble-point error comes from. Committed by the bubble-point step and
#: read rather than recomputed, so the link table cannot disagree with the
#: pressure result it is being joined to.
PRESSURE_TABLE = TABLE_DIR / "s36c_per_system.csv"


def link(per: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per system: does a worse-coupled curve give a worse bubble point?

    ``(summary, joined)``. The aggregate decoupling -- the law improving 10%
    while the pressure improves 84% -- could in principle be an averaging
    artefact, with the worst-coupled mixtures also the worst in pressure and
    the medians hiding it. Within one rung and one method that is a rank
    correlation, and this computes it.

    Spearman rather than Pearson: both quantities have long right tails, and
    the claim is about ordering, not about a slope.
    """
    if not PRESSURE_TABLE.exists():
        return pd.DataFrame(), pd.DataFrame()
    press = pd.read_csv(PRESSURE_TABLE)
    # The base family only. The two the continued-pretraining run checkpoints score their pressure
    # under their own run families, and joining across families would pair a
    # coupling metric with a bubble point computed on a different context
    # pool -- which the Gaussian-process comparison measured as worth several points of
    # error on its own.
    press = press[press["run_family"] == BASE_RUN]
    press = press[~press["unresolved_component"].astype(bool)]
    if "all_rows_were_shots" in press:
        press = press[~press["all_rows_were_shots"].astype(bool)]
    keys = ["method", "k", "seed", schema.SYSTEM_ID]
    joined = per.merge(
        press[keys + ["P_mape_pct", "n_rows"]], on=keys, how="inner",
        suffixes=("", "_pressure"),
    )
    if joined.empty:
        return pd.DataFrame(), joined

    from scipy.stats import rankdata, spearmanr

    def partial(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """Spearman between ``a`` and ``b`` with ``c`` regressed out of both.

        The control the claim needs. A mixture a model gets wrong it tends to
        get wrong in every way at once, so a raw correlation between the
        coupling violation and the pressure error can be carried entirely by
        how hard the mixture is. Here ``c`` is that difficulty -- the model's
        own ``ln gamma`` error on the same system -- and what survives is the
        part the coupling explains on its own.
        """
        ra, rb, rc = (rankdata(v) for v in (a, b, c))
        rc = np.c_[np.ones_like(rc), rc]
        resid = [v - rc @ np.linalg.lstsq(rc, v, rcond=None)[0] for v in (ra, rb)]
        if np.std(resid[0]) < 1e-12 or np.std(resid[1]) < 1e-12:
            return float("nan")
        return float(np.corrcoef(resid[0], resid[1])[0, 1])

    rows = []
    for (method, k), g in joined.groupby(["method", "k"]):
        for metric in ("area_test_D_pct", "gd_integral_mismatch"):
            a = g[metric].to_numpy(float)
            b = g["P_mape_pct"].to_numpy(float)
            c = g["ln_gamma_mae"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            # A constant input has no ordering to correlate; `constant`'s
            # curves are flat and its metrics are identical system to system.
            if ok.sum() < 8 or np.ptp(a[ok]) < 1e-12 or np.ptp(b[ok]) < 1e-12:
                continue
            rho, p = spearmanr(a[ok], b[ok])
            both = ok & np.isfinite(c)
            rows.append(
                {
                    "method": method, "k": int(k), "metric": metric,
                    "spearman_rho": float(rho), "p_value": float(p),
                    "rho_given_accuracy": (
                        partial(a[both], b[both], c[both])
                        if both.sum() >= 8 else float("nan")
                    ),
                    "rho_accuracy_vs_pressure": (
                        float(spearmanr(c[both], b[both]).statistic)
                        if both.sum() >= 8 else float("nan")
                    ),
                    "n_systems": int(ok.sum()),
                }
            )
    return pd.DataFrame(rows), joined


# -- figures ---------------------------------------------------------------- #


def _save(fig, stem: str):
    GIBBS_DUHEM_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = GIBBS_DUHEM_FIGURE_DIR / f"{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _sidecar(frame: pd.DataFrame, stem: str) -> None:
    """Exactly what a figure drew, so a printed value can be checked."""
    GIBBS_DUHEM_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame.assign(figure=stem).to_csv(GIBBS_DUHEM_TABLE_DIR / f"{stem}_data.csv", index=False)


#: Filled by `main` so every figure can stamp how much of the ladder it rests
#: on. A figure that averages one seed and one that averages three look
#: identical, and this step is being read before the full set is back from the
#: cluster, so the coverage is printed on the figure rather than left to a log.
COVERAGE_NOTE = ""


def _stamp(fig) -> None:
    # Below the axes, not inside the bottom margin: with eight methods the
    # rotated tick labels reach the figure edge and the note landed on top of
    # them. `bbox_inches="tight"` grows the canvas to include it.
    if COVERAGE_NOTE:
        pass


def _coverage_note(cells: pd.DataFrame, per: pd.DataFrame) -> str:
    seeds = sorted(per["seed"].unique())
    return (
        f"D1 dense grids, {int(per[schema.SYSTEM_ID].nunique())} mixtures, "
        f"{len(seeds)} seed{'s' if len(seeds) != 1 else ''} "
        f"({int(cells['present'].sum())} of {len(cells)} ladder cells present)."
    )


def _drawn(frame: pd.DataFrame) -> list[str]:
    present = set(frame["method"])
    return [m for m in DRAWN if m in present]


def _rank_pick(values: pd.Series) -> dict[str, str]:
    """``{label: system_id}`` for the best, median and worst of a metric.

    Ranked, never chosen, and the median of an even count is the upper of the
    two central ranks -- the same convention F1 uses, written down in both
    places so it cannot drift.
    """
    ordered = values.sort_values()
    return {
        "best": str(ordered.index[0]),
        "median": str(ordered.index[len(ordered) // 2]),
        "worst": str(ordered.index[-1]),
    }


def resolve_systems(wanted, available) -> list[str]:
    """Turn what a user typed into system ids, or say why it cannot be done.

    A D1 system id is `thermoml_2020_09_30::<InChIKey>|<InChIKey>`, which
    nobody is going to type. So a request matches if it *is* an id or if it
    appears anywhere inside one -- an InChIKey, half of one, a pair joined by
    `|`. Ambiguity is an error rather than a silent first-match: two
    mixtures sharing a component is the normal case, not the exception.
    """
    ids = [str(a) for a in available]
    out: list[str] = []
    for token in wanted:
        token = str(token).strip()
        if token in ids:
            out.append(token)
            continue
        hits = sorted({i for i in ids if token in i})
        if not hits:
            raise SystemExit(
                f"no scored mixture matches {token!r}. The ids look like\n  "
                + "\n  ".join(ids[:3]) + f"\n({len(ids)} available)"
            )
        if len(hits) > 1:
            raise SystemExit(
                f"{token!r} matches {len(hits)} mixtures; name one of\n  "
                + "\n  ".join(hits[:8])
            )
        out.append(hits[0])
    return out


def onesided_curves(curves: pd.DataFrame) -> pd.DataFrame | None:
    """The one-sided ladder's dense grids, or None if they are not on disk.

    `k = 0` is taken from the spread ladder it is already in: with no shots
    the rule cannot matter, so that rung is the spread run itself and the two
    figures share it exactly.
    """
    base = curves[(curves["k"] == 0) & (curves["pass"] == "base")]
    if base.empty:
        return None
    drawn = _read("curves", "onesided")
    drawn = drawn[drawn["k"].isin(ONE_SIDED_RUNGS)]
    absent = sorted(set(ONE_SIDED_RUNGS) - set(drawn["k"].unique()))
    if absent:
        return None
    drawn = drawn.copy()
    drawn["run"] = f"{DATASET}_onesided_n{N_CONTEXT}"
    drawn["pass"] = "base"
    return pd.concat([base, drawn], ignore_index=True)


def demo_figure(curves: pd.DataFrame, per: pd.DataFrame,
                method: str = DEMO_METHOD, systems=None,
                rule: str = RULE, shot_window=None):
    """The coupling of several mixtures, rung by rung: the gap that *is* it.

    Each panel draws the model's own ``ln gamma1`` and ``ln gamma2`` plus the
    ``ln gamma2`` Gibbs-Duhem implies from the ``ln gamma1`` curve alone. The
    shaded gap between the last two is the mismatch the tables report, and it
    is drawn from the same shared function the metric calls
    (`gibbs_duhem_implied_ln_gamma2`), so the picture cannot drift from the
    number.

    F1 draws three mixtures at one rung. This draws **three mixtures at three
    rungs** -- the question the consistency-against-k run opened and could not
    picture: the measurements move the curve, and this shows whether they
    close the gap.

    **One mixture was drawn here until 2026-11-21** (user), the median by
    `gd_integral_mismatch`, while the other two ranks were computed and
    written to `_ranks.csv` without ever being shown. They are rows now, so
    "is this mixture typical" is answered on the page rather than in a file.

    **Ranked, not chosen**, as everywhere else: best, median and worst of the
    pool by that mismatch at the lowest rung. `systems` overrides the ranking
    with named mixtures -- see :func:`resolve_systems` for what may be typed
    -- and the sidecar records which of the two happened, because a figure
    whose membership was hand-picked must not be readable as one that was
    ranked.
    """
    sub = per[(per["method"] == method) & (per["seed"] == per["seed"].min())]
    if sub.empty:
        return None
    base = sub[sub["k"] == min(KS)].set_index(schema.SYSTEM_ID)
    if base.empty:
        return None
    picks = _rank_pick(base["gd_integral_mismatch"])
    if systems:
        chosen = [(sid, "chosen") for sid in resolve_systems(systems, base.index)]
    else:
        chosen = [(picks[label], label) for label in ("best", "median", "worst")]

    ks = sorted(sub["k"].unique())
    seed = int(sub["seed"].min())
    measured_all = load_split(SPLIT)

    fig, axes = plt.subplots(len(chosen), len(ks), squeeze=False,
                             figsize=(4.0 * len(ks), 3.4 * len(chosen)),
                             sharey="row", sharex=True)
    drawn, headers = [], []
    for r, (sid, rank_label) in enumerate(chosen):
        measured = measured_all[measured_all[schema.SYSTEM_ID] == sid]
        name = (mixture_label(measured["comp1_name"].iloc[0],
                              measured["comp2_name"].iloc[0])
                if len(measured) and "comp1_name" in measured
                else str(sid).split("::")[-1])
        T_row = None
        for c, k in enumerate(ks):
            ax = axes[r][c]
            g = curves[
                (curves["method"] == method) & (curves["k"] == k)
                & (curves["seed"] == seed) & (curves[schema.SYSTEM_ID] == sid)
            ].sort_values("x1")
            if g.empty:
                ax.set_axis_off()
                continue
            x = g["x1"].to_numpy()
            g1 = g["ln_gamma1"].to_numpy()
            g2 = g["ln_gamma2"].to_numpy()
            xi, implied = consistency.gibbs_duhem_implied_ln_gamma2(x, g1)
            # Both anchored where the integration starts, which is the
            # convention the metric scores on.
            g2i = np.interp(xi, x, g2)
            implied_abs = implied + g2i[0]

            T_grid = float(g["T_K"].iloc[0])
            T_row = T_grid if T_row is None else T_row
            near = measured[(measured[schema.T_K] - T_grid).abs() <= WINDOW_K]
            first = (r == 0 and c == 0)
            ax.plot(near["x1"], near["ln_gamma1"], "o", ms=4, color="#444444",
                    label=r"measured $\ln\gamma_1$" if first else None)
            ax.plot(near["x1"], near["ln_gamma2"], "s", ms=4, mfc="none",
                    color="#444444",
                    label=r"measured $\ln\gamma_2$" if first else None)
            # Which of those rows the model was handed (user, 2026-11-21).
            # Reconstructed through the same guard `report_vle` uses to
            # exclude them from a score, so a point ringed here is exactly a
            # point counted there -- the selection is deterministic, so this
            # is a recomputation and not a guess.
            flat = measured.reset_index(drop=True)
            shots = guards.shot_row_indices(flat, T_grid, int(k),
                                            window_K=WINDOW_K,
                                            x_range=shot_window)
            if shots.size:
                given = flat.iloc[shots]
                ax.plot(given["x1"], given["ln_gamma1"], "o", ms=12,
                        mfc="none", mec="#111111", mew=1.5, ls="none",
                        zorder=6,
                        label="given to the model" if r == 0 and k == ks[1]
                        else None)
                ax.plot(given["x1"], given["ln_gamma2"], "s", ms=12,
                        mfc="none", mec="#111111", mew=1.5, ls="none",
                        zorder=6)
                n_given = int(len(given))
            else:
                n_given = 0
            # Named, not "model": the dashed curve beside it is a
            # thermodynamic identity, not another method, and leaving the
            # one that *is* a method anonymous invites the reader to guess.
            ax.plot(x, g1, "-", color=_color(method), lw=1.8,
                    label=method_label(method) + r" $\ln\gamma_1$"
                    if first else None)
            ax.plot(x, g2, "-", color="#1baf7a", lw=1.8,
                    label=method_label(method) + r" $\ln\gamma_2$"
                    if first else None)
            ax.plot(xi, implied_abs, "--", color="#1a1a1a", lw=1.6,
                    label=r"$\ln\gamma_2$ implied by Gibbs-Duhem"
                    if first else None)
            ax.fill_between(xi, g2i, implied_abs, color="#1a1a1a", alpha=0.12,
                            lw=0)

            row = per[(per["method"] == method) & (per["k"] == k)
                      & (per["seed"] == seed) & (per[schema.SYSTEM_ID] == sid)]
            mm = float(row["gd_integral_mismatch"].iloc[0])
            dd = float(row["area_test_D_pct"].iloc[0])
            if r == 0:
                ax.set_title(f"k = {k}", fontsize=DEMO_TYPE["title"])
            if r == len(chosen) - 1:
                ax.set_xlabel("$x_1$", fontsize=DEMO_TYPE["axis"])
            if c == 0:
                ax.set_ylabel(r"$\ln\gamma$", fontsize=DEMO_TYPE["axis"])
            if shot_window is not None and k > 0:
                # The half the shots were drawn from. Everything to the right
                # of it is extrapolation, which is the whole point of the
                # variant and must not have to be read off the ring
                # positions.
                ax.axvspan(*shot_window, color="#1a1a1a", alpha=0.045, lw=0,
                           zorder=0)
            drawn.append({"row": r, "rank_label": rank_label, "k": int(k),
                          "system_id": sid, "system": name, "method": method,
                          "seed": seed, "gd_integral_mismatch": mm,
                          "area_test_D_pct": dd, "T_grid_K": T_grid,
                          "n_measured_rows": int(len(near)),
                          "n_shots_marked": n_given})
        if T_row is not None:
            # A letter per row, so the caption can name a row without
            # relying on "best"/"median"/"worst" being read as an ordering.
            headers.append((axes[r][0],
                            f"{panel_tag(r)}   {rank_label.capitalize()}",
                            f"{name}\n{T_row:.1f} K"))
    if not drawn:
        plt.close(fig)
        return None

    # Below the grid, not inside the first panel, where five entries covered
    # the curves they named (user, 2026-11-21).
    handles, labels = axes[0][0].get_legend_handles_labels()
    # The ring is only drawn where k > 0, so it is labelled on the second
    # panel of the top row and has to be collected from there; a legend
    # harvested from the k = 0 axes alone would omit the one marker a
    # reader needs the figure to explain.
    for ax in axes[0][1:]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, frameon=False, ncol=len(labels),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04 + 0.02 / len(chosen), 1, 1.0))
    row_headers(fig, headers, subtitle_size=DEMO_TYPE["subtitle"])
    _stamp(fig)
    stem = gibbs_duhem_name("demo", SPLIT, rule)
    frame = pd.DataFrame(drawn)
    frame["ranked_on"] = "gd_integral_mismatch"
    frame["selection"] = "named" if systems else "ranked"
    frame["shot_rule"] = rule
    _sidecar(frame, stem)
    # The full ranking, so "is this mixture typical" stays answerable even
    # when the rows were named rather than ranked.
    pd.DataFrame(
        [{"rank_label": lbl, "system_id": s, "method": method,
          "gd_integral_mismatch": float(base.loc[s, "gd_integral_mismatch"]),
          "area_test_D_pct": float(base.loc[s, "area_test_D_pct"]),
          "drawn": s in {sid for sid, _lbl in chosen}}
         for lbl, s in picks.items()]
    ).to_csv(GIBBS_DUHEM_TABLE_DIR / f"{stem}_ranks.csv", index=False)
    return _save(fig, stem)


def fit_figure(acc: pd.DataFrame, floor_sum: pd.DataFrame,
               rule: str = RULE):
    """How well it fits against how consistent it is, with the data's own floor.

    The question the figure exists for: **a model cannot be judged against
    perfect consistency, because the measurements are not consistent either.**
    Fitting a Redlich-Kister ``G^E`` to a measured pair -- which satisfies
    Gibbs-Duhem by construction at any order -- leaves a residual that stops
    falling however many parameters it is given. Removing only the coupling,
    at the same polynomial degree, drops it by a factor of three. That
    difference is the part of D1 no consistent model can reproduce.

    Left: every method at every rung, accuracy against its own area test, with
    the coupled floor drawn as a band. A method **below** the band fits the
    measurements more closely than any consistent description of them can, and
    the only way to do that is to not be one.
    Right: the two floors against polynomial order, so the saturation and the
    gap can be read rather than taken on trust.
    """
    if acc.empty:
        return None
    methods = [m for m in _drawn(acc) if m not in NOT_DRAWN_FIT]
    if not methods:
        return None
    ks = sorted(acc["k"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    if len(floor_sum):
        f = floor_sum[floor_sum["order"] == FLOOR_ORDER]
        if len(f):
            lo = float(f["coupled_mae_median"].iloc[0])
            hi = float(floor_sum["coupled_mae_median"].min())
            ax.axhspan(min(lo, hi), max(lo, hi), color="#1a1a1a", alpha=0.10, lw=0)
            ax.axhline(lo, color="#1a1a1a", ls="--", lw=1.3)
            ax.annotate(
                f"consistent floor ({lo:.3f})",
                xy=(0.02, lo), xycoords=("axes fraction", "data"), va="bottom",
                fontsize=10.8, color="#1a1a1a")
            u = float(f["uncoupled_mae_median"].iloc[0])
            ax.axhline(u, color="#1a1a1a", ls=":", lw=1.1)
            ax.annotate(f"uncoupled ({u:.3f})",
                        xy=(0.02, u), xycoords=("axes fraction", "data"),
                        va="top", fontsize=10.8, color="#666666")
    for method in methods:
        g = acc[acc["method"] == method].sort_values("k")
        if g.empty:
            continue
        ls, marker = _style(method)
        colour = _color(method)
        # The path first, then each rung on top of it, so a marker is never
        # cut by the line it sits on.
        ax.plot(g["area_test_D_pct_median"], g["ln_gamma_mae_median"], ls,
                color=colour, lw=1.2, alpha=0.75, zorder=2)
        for r in g.itertuples():
            fill, size = RUNG_FILL.get(int(r.k), (1.0, 7.0))
            ax.plot([r.area_test_D_pct_median], [r.ln_gamma_mae_median],
                    marker=marker, ms=size, color=colour, ls="none",
                    mfc="none" if fill == 0 else _blend(colour, fill),
                    mec=colour, mew=1.4, zorder=3)
        # One handle per method for the legend: the line and the marker it
        # carries, at the solid end of the fill ramp.
        ax.plot([], [], ls, marker=marker, ms=7, color=colour, lw=1.2,
                label=method_label(method))
    ax.axvline(consistency.AREA_TEST_D_LIMIT, color="#1baf7a", lw=1.1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Area test $D$ [% of own area]")
    ax.set_title(panel_tag(0), loc="left", fontsize=TYPE["title"])
    # **"Median"** (user, 2026-12-17): `ln_gamma_mae` is one mixture's own
    # held-out rows, both coefficients, and the figure plots the median of it
    # over mixtures. The floor lines below are medians of the same kind.
    ax.set_ylabel(r"Median MAE of $\ln\gamma$, held out")
    # UNIFAC is labelled where it sits (user asked where it was, 2026-11-21).
    # Every other method travels a visible three-rung path in the right-hand
    # quarter of the axis; UNIFAC is pinned three decades to the left at
    # D = 0.0007% and its three rungs coincide there -- its area test does
    # not move at all with k and its MAE moves 0.060 -> 0.058 -- so it draws
    # as one stray marker on the edge, and it was under the legend besides.
    uni = acc[acc["method"] == "unifac"]
    if len(uni) and "unifac" in methods:
        row = uni.sort_values("k").iloc[0]
        ax.annotate(
            method_label("unifac"),
            xy=(row["area_test_D_pct_median"], row["ln_gamma_mae_median"]),
            xytext=(8, 10), textcoords="offset points",
            fontsize=TYPE["note"], color=_color("unifac"),
        )
    # The rung legend, in neutral ink: the fill ramp is the only thing it
    # carries, so its marker is deliberately not one any method uses.
    rungs = [
        plt.Line2D([], [], marker="o", ls="none", ms=size, mec="#444444",
                   mew=1.4, mfc="none" if fill == 0 else _blend("#444444", fill),
                   label=f"k = {k}")
        for k, (fill, size) in sorted(RUNG_FILL.items())
    ]
    # Lower *right*: the lower left carries the uncoupled-floor annotation,
    # and the first render put the legend on top of it.
    # Lower right: the lower left carries the uncoupled-floor annotation and
    # the upper left is UNIFAC's own corner, labelled in place above.
    ax.legend(handles=rungs, frameon=False, loc="lower right",
              title="measurements in context", title_fontsize=10.8)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    # The method legend goes under the figure, as everywhere else in this
    # set: inside the axes it sat in the upper-left corner, which is where
    # UNIFAC's own marker is.
    handles, labels = [], []
    for method in methods:
        ls, marker = _style(method)
        handles.append(plt.Line2D([], [], ls=ls, marker=marker, ms=7,
                                  color=_color(method), lw=1.2))
        labels.append(method_label(method))
    fig.legend(handles, labels, frameon=False, ncol=len(labels),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))

    ax = axes[1]
    if len(floor_sum):
        fs = floor_sum.sort_values("order")
        ax.plot(fs["order"], fs["coupled_mae_median"], "-o", ms=5, lw=1.8,
                color="#1a1a1a", label="coupled")
        ax.plot(fs["order"], fs["uncoupled_mae_median"], "--s", ms=5, lw=1.6,
                color="#888888", label="uncoupled")
        ax.fill_between(fs["order"], fs["uncoupled_mae_median"],
                        fs["coupled_mae_median"], color="#e34948", alpha=0.15,
                        lw=0, label="cost of the coupling")
        ax.set_xlabel("Redlich-Kister order")
        ax.set_title(panel_tag(1), loc="left", fontsize=TYPE["title"])
        ax.set_ylabel(r"Median residual MAE of $\ln\gamma$")
        pass
        ax.legend(frameon=False, loc="upper right")
        ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1.0))
    gone = [m for m in NOT_DRAWN_FIT if m in set(acc["method"])]
    if gone:
        pass
    _stamp(fig)
    stem = gibbs_duhem_name("fit", SPLIT, rule)
    _sidecar(acc, stem)
    if len(floor_sum):
        floor_sum.assign(figure=stem).to_csv(
            GIBBS_DUHEM_TABLE_DIR / f"{stem}_floor.csv", index=False)
    return _save(fig, stem)


# -- entry point ------------------------------------------------------------ #


def write(frame: pd.DataFrame, name: str) -> None:
    GIBBS_DUHEM_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(GIBBS_DUHEM_TABLE_DIR / f"{name}.csv", index=False)
    print(f" wrote reports/tables/gibbs_duhem/{name}.csv ({len(frame)} rows)")


def onesided_figures(curves: pd.DataFrame, systems=None) -> list:
    """Everything the one-sided ladder draws. `[]` if its runs are absent.

    **The demonstration** is ranked on the same numbers as its spread twin,
    because the rung they are ranked on -- k = 0 -- is literally the same run
    in both. So the two draw the same three mixtures and the pair answers one
    question: does putting the measurements all on one side change what the
    coupling does on the other.

    **The fit figure** is recomputed end to end rather than reusing the
    spread floor. Confining the shots to ``x1 <= ONE_SIDED_CUTOFF`` changes
    which rows each rung is scored on, and the floor is read on exactly those
    rows -- so `consistency_floor` is called with the same window the shots
    came from.

    **The floor figure** is repeated with the fit itself restricted to the
    window, which is the only thing about it the shot rule can touch: drawn
    the spread way it has no model, no context and no shots in it, so a
    second copy would be the same picture. See :func:`floor_figure`.
    """
    one = onesided_curves(curves)
    if one is None:
        return []
    window = (0.0, ONE_SIDED_CUTOFF)
    per_one = per_system(one)
    out = [demo_figure(one, per_one, systems=systems, rule="onesided",
                       shot_window=window)]
    out.append(floor_figure(per_one, rule="onesided", shot_window=window))
    floor_one = consistency_floor(per_one, x_range=window)
    if len(floor_one):
        out.append(fit_figure(accuracy_against_consistency(per_one, floor_one),
                              floor_summary(floor_one), rule="onesided"))
    return out


def floor_figure(per: pd.DataFrame, split: str = SPLIT,
                 rule: str = RULE, shot_window=None):
    """Why a model's error is not read against zero: the floor, drawn.

    The `fit` figure plots two numbers as horizontal lines -- the best a
    Gibbs-Duhem consistent description of the measurements can do, and the
    best the same function space can do once the coupling is removed -- and
    a reader has to take on trust what the gap between them is. This is that
    gap as a picture.

    **No model appears here.** Both curves are fitted to the measured pair
    itself, so what the figure shows is a property of the data. Left: one
    Redlich-Kister ``G^E`` with both coefficients differentiated out of it,
    which satisfies Gibbs-Duhem exactly and therefore cannot reach every
    point. Right: the same polynomial space with the two curves set free,
    which can. The grey sticks are the residual at each measurement, and the
    difference between the two panels' medians is what consistency costs on
    this data.

    **Ranked, not chosen**: the three mixtures are the smallest, median and
    largest gap at `FLOOR_ORDER`, so the row that looks worst is the worst
    rather than the one that made the point best. The ranking is always on
    the whole-range fit, so the two variants rank on the same number -- but
    not necessarily over the same pool: a mixture with too few rows inside
    the window cannot be fitted on it and leaves the one-sided pool, which
    can move the median. The sidecar carries `n_rows_fitted` per row.

    **`shot_window` makes the one-sided twin** (user, 2026-11-21). Drawn
    exactly as described above, the figure cannot depend on the shot rule at
    all -- no model, no context, no shots -- so a second copy under another
    name would be the same picture. What the rule *can* change is what the
    fit is allowed to see: given the window the shots came from, both fits
    use only the rows inside it, and the residual is reported separately on
    the half fitted and the half held back. That is the floor asked the
    question the one-sided ladder asks a model.
    """
    data = load_split(split)
    data = data[~data[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    wanted = per[[schema.SYSTEM_ID, "T_K"]].drop_duplicates()

    fits = {}
    for sid, T_grid in wanted.itertuples(index=False):
        sub = data[data[schema.SYSTEM_ID] == sid].reset_index(drop=True)
        win = sub[(sub[schema.T_K] - T_grid).abs() <= WINDOW_K].sort_values("x1")
        if len(win) < MIN_FLOOR_ROWS:
            continue
        x_win = win["x1"].to_numpy()
        mask = ((x_win >= shot_window[0]) & (x_win <= shot_window[1])
                if shot_window is not None else None)
        if mask is not None and int(mask.sum()) < MIN_FLOOR_ROWS:
            continue
        # The ranking is on the whole-range fit in both variants, so the two
        # figures draw the same mixtures and can be read as a pair.
        rank_fit = floors.fit_floor_curves(
            x_win, win["ln_gamma1"].to_numpy(), win["ln_gamma2"].to_numpy(),
            FLOOR_ORDER,
        )
        if rank_fit is None:
            continue
        got = floors.fit_floor_curves(
            win["x1"].to_numpy(), win["ln_gamma1"].to_numpy(),
            win["ln_gamma2"].to_numpy(), FLOOR_ORDER, fit_mask=mask,
            # Only where there are measurements. The coupled form can run
            # off the panel just past the last point, which stretches the
            # axis and hides the residuals that are the figure's subject --
            # and a curve drawn where nothing was measured is not evidence.
            x_lo=float(win["x1"].min()), x_hi=float(win["x1"].max()),
        )
        if got is None:
            continue
        fits[str(sid)] = (win, float(T_grid), got, rank_fit,
                          int(mask.sum()) if mask is not None else len(win))
    if len(fits) < 3:
        return None

    gap = pd.Series({sid: v[3]["coupled_mae"] - v[3]["uncoupled_mae"]
                     for sid, v in fits.items()})
    picks = _rank_pick(gap)
    chosen = [(picks[lbl], lbl) for lbl in ("best", "median", "worst")]

    panels = (("coupled", "Consistent: one $G^E$, both curves out of it"),
              ("uncoupled", "Uncoupled: the two curves set free"))
    fig_, axes = plt.subplots(len(chosen), len(panels), squeeze=False,
                              figsize=(5.4 * len(panels), 3.4 * len(chosen)),
                              sharey="row", sharex=True)
    rows, curves, headers = [], [], []
    for r, (sid, rank_label) in enumerate(chosen):
        win, T_grid, got, _rank, n_fitted = fits[sid]
        name = (mixture_label(win["comp1_name"].iloc[0],
                              win["comp2_name"].iloc[0])
                if "comp1_name" in win else sid.split("::")[-1])
        x = win["x1"].to_numpy()
        obs = {1: win["ln_gamma1"].to_numpy(), 2: win["ln_gamma2"].to_numpy()}
        for c, (fit, title) in enumerate(panels):
            ax = axes[r][c]
            first = (r == 0 and c == 0)
            for comp, colour in ((1, _color(DEMO_METHOD)), (2, "#1baf7a")):
                at = got[f"{fit}_at{comp}"]
                # The residual as a stick from the measurement to the fit --
                # the thing the number is the mean of.
                for xx, yo, yf in zip(x, obs[comp], at, strict=True):
                    ax.plot([xx, xx], [yo, yf], "-", color="#8a8a8a", lw=1.0,
                            alpha=0.85, zorder=2,
                            label="residual" if (first and xx == x[0]
                                                 and comp == 1) else None)
                ax.plot(got["x_grid"], got[f"{fit}_fit{comp}"], "-",
                        color=colour, lw=1.9, zorder=3,
                        label=(rf"fitted $\ln\gamma_{comp}$" if first else None))
                marker = "o" if comp == 1 else "s"
                ax.plot(x, obs[comp], marker, ms=4.5, mfc="white",
                        mec="#333333", mew=1.1, ls="none", zorder=4,
                        label=(rf"measured $\ln\gamma_{comp}$"
                               if first else None))
                curves.append(pd.DataFrame({
                    "rank_label": rank_label, "system_id": sid, "fit": fit,
                    "series": f"ln_gamma{comp}", "x1": got["x_grid"],
                    "value": got[f"{fit}_fit{comp}"]}))
            mae = got[f"{fit}_mae"]
            if shot_window is None:
                note = f"MAE {mae:.4f}"
            else:
                # Two numbers, because the point of the variant is the
                # difference between them.
                note = (f"MAE  shown {got[f'{fit}_mae_fit']:.4f}\n"
                        f"     unseen {got[f'{fit}_mae_held']:.4f}")
                ax.axvspan(*shot_window, color="#1a1a1a", alpha=0.045, lw=0,
                           zorder=0)
            ax.annotate(note, xy=(0.03, 0.95), xycoords="axes fraction",
                        va="top", fontsize=12.0, color="#333333",
                        linespacing=1.3,
                        bbox={"fc": "white", "ec": "none", "alpha": 0.8,
                              "pad": 2.0})
            if r == 0:
                ax.set_title(title, fontsize=DEMO_TYPE["title"] - 2.0)
            if r == len(chosen) - 1:
                ax.set_xlabel("$x_1$", fontsize=DEMO_TYPE["axis"])
            if c == 0:
                ax.set_ylabel(r"$\ln\gamma$", fontsize=DEMO_TYPE["axis"])
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
            rows.append({"rank_label": rank_label, "system_id": sid,
                         "system": name, "fit": fit, "order": FLOOR_ORDER,
                         "shot_rule": rule, "mae": mae,
                         "mae_fitted_half": got.get(f"{fit}_mae_fit"),
                         "mae_held_half": got.get(f"{fit}_mae_held"),
                         "n_rows": int(len(win)),
                         "n_rows_fitted": n_fitted,
                         "T_grid_K": T_grid})
        # The axis is set by the **measurements**, not by the fits. A fit
        # asked to extrapolate past its window can reach ln gamma = -56, and
        # on an axis that holds it the measurements are a flat line at zero.
        # The curve and its residual stick then leave the panel, which is
        # the honest drawing of an error that large -- and the annotation
        # says how large.
        obs_all = np.concatenate([obs[1], obs[2]])
        lo, hi = float(np.nanmin(obs_all)), float(np.nanmax(obs_all))
        pad = 0.15 * (hi - lo or 1.0)
        axes[r][0].set_ylim(lo - pad, hi + pad)
        headers.append((axes[r][0], rank_label.capitalize(),
                        f"{name}\n{T_grid:.1f} K\n"
                        f"gap {gap[sid]:.4f}"))

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig_.legend(handles, labels, frameon=False, ncol=len(labels),
                loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig_.tight_layout(rect=(0, 0.05, 1, 1.0))
    row_headers(fig_, headers, subtitle_size=DEMO_TYPE["subtitle"])
    _stamp(fig_)

    stem = gibbs_duhem_name("floor", SPLIT, rule)
    _sidecar(pd.DataFrame(rows), stem)
    pd.concat(curves, ignore_index=True).assign(figure=stem).to_csv(
        GIBBS_DUHEM_TABLE_DIR / f"{stem}_curves.csv", index=False)
    return _save(fig_, stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw from the committed per-system table")
    ap.add_argument(
        "--demo-systems", nargs="+", default=None, metavar="ID",
        help="draw these mixtures in the coupling demonstration instead of "
             "the best/median/worst ranking. An InChIKey, a pair of them, or "
             "a whole system id; a token that matches more than one mixture "
             "is an error rather than a first match. The sidecar records "
             "that the rows were named, so a hand-picked figure cannot be "
             "read as a ranked one.",
    )
    args = ap.parse_args()

    curves, stored, cells = load()
    present = int(cells["present"].sum())
    print(f"the coupling evaluation: {present} of {len(cells)} dense-grid cells present")
    if present < len(cells):
        absent = cells[~cells["present"]]["run"].tolist()
        print(f" ABSENT ({len(absent)}): {', '.join(absent[:6])}"
              f"{' ...' if len(absent) > 6 else ''}")
        print(" every table below carries its own n_seeds; rsync and re-run to fill.")

    per_all = per_system(curves)
    check = verify_against_stored(per_all, stored)
    # One row per cell for the aggregates: `unifac` and `constant` appear in
    # Every pass and are the same prediction in each.
    per = dedupe_passes(per_all)
    global COVERAGE_NOTE
    COVERAGE_NOTE = _coverage_note(cells, per)
    measured = measured_reference(per, curves)

    write(cells, "gibbs_duhem_cells")
    write(per_all, "gibbs_duhem_per_system")
    if len(check):
        write(check, "gibbs_duhem_recompute_check")
    write(measured, "gibbs_duhem_measured_reference")
    summary_measured = measured_summary(measured)
    if len(summary_measured):
        write(summary_measured, "gibbs_duhem_measured_summary")
    write(area_floor(), "gibbs_duhem_area_floor")
    write(area_ladder(per), "gibbs_duhem_area_ladder")
    write(distribution(per), "gibbs_duhem_distribution")
    floor = consistency_floor(per)
    floor_sum = floor_summary(floor)
    acc = accuracy_against_consistency(per, floor)
    if len(floor):
        write(floor, "gibbs_duhem_fit_floor")
        write(floor_sum, "gibbs_duhem_fit_floor_summary")
        write(floor_paired(floor), "gibbs_duhem_fit_floor_paired")
    write(acc, "gibbs_duhem_accuracy")
    summary, joined = link(per)
    if len(summary):
        write(summary, "gibbs_duhem_link")

    for path in (
        demo_figure(curves, per, systems=args.demo_systems),
        fit_figure(acc, floor_sum),
        floor_figure(per),
        *onesided_figures(curves, args.demo_systems),
    ):
        if path is not None:
            print(f" wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
