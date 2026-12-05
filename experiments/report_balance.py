"""How much cross-system context buys what, and whether the interval stays honest.

    python experiments/report_balance.py

Accuracy, interval width and coverage against the number of context rows.
Writes the `balance` figure family.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm.config import REPO_ROOT
from thermotfm.reports import grid, tables
from thermotfm.reports.figures import (
    BALANCE_FIGURE_DIR,
    BALANCE_TABLE_DIR,
    METHOD_LABELS,
    _color,
    _style,
    balance_name,
    dataset_label,
    plain_log_ticks,
)
from thermotfm.tasks.cross_system import DEFAULT_N_CONTEXT, rung_from_task

EVAL_DIR = REPO_ROOT / "results" / "eval"
EXPERIMENTS = pathlib.Path(__file__).resolve().parent

#: The context-size sweep sweep: held-out pairs, three seeds, k = 0 and k = 2.
SIZES = grid.SIZES
#: Shot rule -> (run-name prefix, the rungs that rule was run at).
#:
#: ``spread`` places the k measurements evenly across the target system's
#: composition range, which is the best case: a query between two shots is
#: interpolation. ``random`` draws them, which is what a practitioner handed
#: measurements they did not choose has.
#:
#: **The random sweep has no k = 0 rung and is not given one.** With no shots
#: the rule cannot act, so that rung would be the spread sweep's own numbers
#: under another name. Drawing only what was measured is the alternative to
#: borrowing a row and hoping the reader notices.
#: Shot rule -> the rungs its panels draw. Separate from what the runs hold:
#: a cell carries k = 0, 1, 2 and 5, and these are the rungs the figures show,
#: kept as published. Adding a rung here adds a panel.
#: Rungs each rule's ladder draws. **k = 0 is in all three** (user,
#: 2026-11-21): with no shots the placement rule cannot matter, so that rung
#: is one measurement shared by the three ladders rather than three. It is
#: the baseline the k = 2 row is read against, and without it the random and
#: one-sided ladders show a level with nothing to be a level above.
RULES = {
    "spread": (0, 2),
    "random": (0, 2),
    "onesided": (0, 2),
}
DEFAULT_RULE = "spread"

#: The datasets the sweep can run on, as `key -> (split, label, run prefix)`.
#: D1 is the one the context-size sweep measured; D2 and D3 were added afterwards (user,
#: 2026-11-16). Nothing here is D1-specific the way F1 is: these figures need
#: Only a prediction, an interval and a log density, all of which D2 and D3
#: have. What they do *not* have is an instrument apiece -- see
#: :func:`_instrument_note`.
DATASETS = {
    "d1": ("d1_thermoml", "D1"),
    "d2": ("d2_brouwer", "D2"),
    "d3": ("d3_ilthermo", "D3"),
}

#: The four released models, which are what the sweep is a statement about.
FROZEN = ("tabpfn", "tabicl", "causilo", "tabdpt")

#: Methods whose predictive interval is their own. The order is the drawing
#: order and the legend order.
INTRINSIC = ("tabpfn", "tabicl", "causilo", "tabdpt", "fb_three", "xgboost")

#: No cross-system context is read, so these are flat by construction, and
#: Their intervals were attached by this project rather than produced by the
#: method (`stage1_calibration_band.csv`). Instruments, not contestants.
FLAT = ("unifac", "nrtl_fit_target", "constant")

#: Measured and tabulated, but not drawn in any figure here (user,
#: 2026-11-17). `constant` predicts the dataset mean, so on an error axis it
#: sits an order of magnitude above everything else and sets the scale the
#: real methods are then squeezed into. It stays in `balance_cells_*.csv`
#: and in the flatness check, where it is still the floor every other
#: number is read against -- what is dropped is the line, not the row.
#: `fb_three` joins it (user, 2026-11-17): the toy TFM under the
#: thermodynamic prior is this project's own proposal, its behaviour has its
#: own figures in the prior ablations and the continued-pretraining run, and on these
#: axes it travels the wrong way
#: and stretches the range the released models are read in. It is in every
#: table here, and the trajectory caption still names it as measured but
#: undrawn -- what is dropped is the line.
NOT_DRAWN = ("constant", "fb_three")

#: The nominal band, as everywhere else in this project.
BAND = (0.80, 0.95)

#: The ladder's columns, as `(value, error, y-axis label, log scale)`.
#:
#: The third field is the y-axis label, not a panel title (user,
#: 2026-11-20). All three quantities are dimensionless -- `ln gamma` is a
#: logarithm of a ratio, and both the interval width and the coverage
#: inherit that -- so no unit is written at all: a bracket holding nothing
#: is one more thing on the axis for a reader to resolve.
#:
#: A module constant rather than a local, because `ladder_limits` computes
#: the shared y range from the same list and the two must not drift.
#: The columns whose quantity *is* an interval. A method whose interval this
#: project attached -- rather than the method producing it -- is not drawn in
#: these two (user, 2026-11-21). UNIFAC's is `2 * 1.645 * DEFAULT_SIGMA` with
#: sigma a constant typed into `models/baselines/unifac.py`, and
#: `nrtl_fit_target`'s is a residual plug-in that ignores parameter
#: uncertainty; plotting either beside a model's own predictive interval
#: invites a comparison between a measurement and a choice. The same
#: judgement §1 of the plan records for the Stage 1 calibration table, and
#: the same one the trajectory figure already applied to UNIFAC.
#:
#: They stay in the **error** column, where their number is their own, and in
#: every `balance_cells_*.csv` row with `uncertainty_source` saying which
#: kind it is.
INTERVAL_COLUMNS = ("interval_width_90_mean", "coverage_90_mean")

LADDER_METRICS = (
    ("mae_mean", "mae_std", r"MAE of $\ln\gamma$", True),
    ("interval_width_90_mean", "interval_width_90_std",
     "Width, 90% interval", True),
    ("coverage_90_mean", "coverage_90_std",
     "Coverage, 90% interval", False),
)


#: Display names live in `thermotfm.reports.figures` so that this file and
#: `report_vle.py` cannot disagree about what a method is called.
LABEL = METHOD_LABELS
INK = "#333333"

#: Methods drawn in the trajectory figure (user, 2026-11-15). The toy TFM
#: and `constant` are measured and kept everywhere else; here they are the
#: Two paths that go nowhere, and both sit in the corner the released models
#: travel to, so dropping them is what makes the travel readable. The ladder
#: and trade-off figures still draw them, and the sidecar CSV carries every
#: method with a `drawn_in_figure` column.
TRAJECTORY_INTRINSIC = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost")
#: UNIFAC is **not drawn here** (user, 2026-11-20). The y axis is interval
#: width, and UNIFAC has no interval of its own: its 0.658 is
#: `2 * 1.645 * DEFAULT_SIGMA` with sigma a constant typed into
#: `models/baselines/unifac.py`, so a point at that height invites a
#: comparison with the models' measured widths that means nothing. The row
#: stays in the sidecar with `drawn_in_figure` False.
TRAJECTORY_FLAT = ("nrtl_fit_target",)

#: Sizes drawn in the trajectory figure. Six points per path crowd the
#: corner the paths converge on, so this one draws four of the six and says
#: so in its caption; the ladder and trade-off figures, whose x axis *is*
#: The context size, draw all of SIZES. The sidecar CSV carries every size
#: with a `drawn_in_figure` column, so nothing is silently dropped.
TRAJECTORY_SIZES = (50, 200, 1000, 2000)

#: Marker size carries the context size, smallest to largest. Shape is
#: already taken by the method and colour by the same, so size is the only
#: channel left -- and it is the one that survives a legend drawn with a
#: different shape.
_MARKER_SIZES = (6.5, 8.5, 11.0, 13.5)


def load(ds: str, rule: str = DEFAULT_RULE) -> pd.DataFrame:
    """Every context size of one dataset's sweep, or none of it.

    A partial sweep is refused rather than drawn: a path missing its middle
    points still looks like a path, and the saturation reading would be of a
    curve nobody measured.
    """
    # The spread cell is requested alongside any other rule, and then
    # dropped: `share_rule_free_k` copies the k = 0 rung *from* spread into
    # the other rules, so asking for one rule alone returns a frame with no
    # k = 0 in it at all. Asking for both and filtering afterwards is what
    # gets the shared rung attached.
    want = (rule,) if rule == grid.RULE_FREE_SOURCE else (grid.RULE_FREE_SOURCE, rule)
    predictions = grid.load_grid(datasets=(ds,), rules=want, sizes=SIZES)
    predictions = predictions[predictions["rule"] == rule]
    # The name this script has always used for the requested size.
    predictions["n_requested"] = predictions["n_context"]
    return predictions


def _in_data(series, names: tuple[str, ...]) -> tuple[str, ...]:
    """`names` this dataset produced at all, drawn or not, in `names` order."""
    have = set(series)
    return tuple(m for m in names if m in have)


def _present_names(series, names: tuple[str, ...],
                   excluded: tuple[str, ...] = NOT_DRAWN) -> tuple[str, ...]:
    """`names` present in `series`, in `names` order, minus what is not drawn."""
    return tuple(m for m in _in_data(series, names) if m not in excluded)


def _undrawn_note(bal: pd.DataFrame, ds: str) -> str:
    """Names the methods the tables carry and this figure leaves out.

    Without it a reader checking a panel against `balance_cells_*.csv`
    finds rows with no line and no reason given.
    """
    gone = [m for m in _in_data(bal["method"], (*INTRINSIC, *FLAT))
            if m in NOT_DRAWN]
    if not gone:
        return ""
    return (", ".join(LABEL.get(m, m) for m in gone)
            + (" is" if len(gone) == 1 else " are")
            + f" measured and in balance_cells_{ds}_*.csv, but not drawn: "
              "each sets the axis range rather than the comparison.")


def _drawn(bal: pd.DataFrame) -> pd.DataFrame:
    """The rows a figure actually puts on the page.

    Caption statistics have to be computed on this and not on `bal`: a
    caption counting cells the figure does not draw sends a reader looking
    for rings that are not there, and naming an undrawn method sends them
    looking for a line.
    """
    return bal[~bal["method"].isin(NOT_DRAWN)]


def _present(bal: pd.DataFrame, names: tuple[str, ...]) -> tuple[str, ...]:
    """`names` this dataset produced predictions for, minus what is not drawn."""
    return _present_names(bal["method"], names)


def _s36n():
    """The context-size sweep's own checks, imported rather than copied.

    `pairing` and `realised` take a DataFrame and are not D1-specific, and
    there must be exactly one definition of "this sweep is paired" -- a
    second copy is a second thing to keep true.
    """
    spec = importlib.util.spec_from_file_location(
        "report_context_size", EXPERIMENTS / "report_context_size.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _instruments(bal: pd.DataFrame) -> tuple[str, ...]:
    """The no-context methods this dataset has **and this figure draws**.

    D3 is the case that forces the distinction: UNIFAC declines every
    ionic-liquid system and `nrtl_fit_target` has nothing to fit at k = 0,
    so once `constant` is undrawn there is no flat line on the page at all.
    A caption naming three instruments regardless would be describing
    another dataset, and one naming `constant` would be describing another
    figure.
    """
    return _present(bal, FLAT)


def _instrument_note(bal: pd.DataFrame) -> str:
    """One sentence on the instruments drawn, what is missing, and why."""
    present = _instruments(bal)
    have = set(bal["method"])
    undrawn = [m for m in FLAT if m in have and m not in present]
    absent = [m for m in FLAT if m not in have]
    tail = ""
    if undrawn:
        tail += ("; " + " and ".join(LABEL.get(m, m) for m in undrawn)
                 + (" reads" if len(undrawn) == 1 else " read")
                 + " no context either and "
                 + ("is" if len(undrawn) == 1 else "are")
                 + " in `balance_cells_{ds}_*.csv`, but "
                 + ("is" if len(undrawn) == 1 else "are") + " not drawn")
    if absent:
        tail += ("; " + " and ".join(LABEL.get(m, m) for m in absent)
                 + (" is" if len(absent) == 1 else " are")
                 + " absent on this dataset, so the control is weaker than "
                   "on D1")
    if not present:
        return ("No flat line is drawn here: nothing that reads zero "
                "cross-system context survives on this dataset" + tail + ".")
    return (", ".join(LABEL.get(m, m) for m in present)
            + (" reads" if len(present) == 1 else " read")
            + " no cross-system context, so a tilt in "
            + ("it" if len(present) == 1 else "any of them")
            + " would mean this sweep measures something other than context "
              "size (`balance_flatness_{ds}_*.csv`)" + tail + ".")


def balance(predictions: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and calibration per (k, method, context size).

    One row is one cell of every figure here. `width_per_mae` is the quantity
    the trade-off panel exists for: an interval that narrows in step with the
    error keeps it constant, one that narrows faster is buying sharpness it
    has not earned.
    """
    out = []
    for n, g in predictions.groupby("n_requested", sort=True):
        a = tables.accuracy_table(g)
        c = tables.calibration_table(g)
        m = a.merge(c.drop(columns=["n_seeds"]), on=["split", "task", "method"])
        m["n_requested"] = int(n)
        out.append(m)
    m = pd.concat(out, ignore_index=True)
    m["k"] = [rung_from_task(t) for t in m["task"]]
    m["width_per_mae"] = m["interval_width_90_mean"] / m["mae_mean"]
    m["in_band"] = (m["coverage_90_mean"] >= BAND[0]) & (
        m["coverage_90_mean"] <= BAND[1]
    )
    m["uncertainty_source"] = np.where(
        m["method"].isin(FLAT), "attached", "intrinsic"
    )
    # `nll_median` is carried because the mean NLL is dominated by its worst
    # points -- `calibration.median_nll_from_log_prob` exists for exactly
    # This reason -- and on D2 and D3 the two differ by nine orders of
    # magnitude. Reporting only the mean would call a model with a few
    # catastrophic outliers "uniformly miscalibrated", which is a different
    # and wrong diagnosis.
    cols = ["split", "k", "task", "method", "uncertainty_source", "n_requested",
            "mae_mean", "mae_std", "interval_width_90_mean",
            "interval_width_90_std", "coverage_90_mean", "coverage_90_std",
            "nll_mean", "nll_std", "nll_median_mean", "width_per_mae",
            "in_band", "n_seeds"]
    return m[cols].sort_values(["k", "method", "n_requested"]).reset_index(
        drop=True
    )


def movement(bal: pd.DataFrame) -> pd.DataFrame:
    """What the sweep did to each method, end to end.

    The three columns the figures are read for, as numbers: how much error and
    how much width the 40x context bought, and whether coverage left the band
    on the way. `width_gain > mae_gain` is the sharpening-faster-than-error
    case; the reverse is a model hedging its way to a lower MAE.
    """
    rows = []
    for (k, method), g in bal.groupby(["k", "method"], sort=True):
        g = g.sort_values("n_requested")
        lo, hi = g.iloc[0], g.iloc[-1]
        cov = g["coverage_90_mean"]
        rows.append({
            "k": int(k), "method": method,
            "uncertainty_source": lo["uncertainty_source"],
            "mae_at_min": lo["mae_mean"], "mae_at_max": hi["mae_mean"],
            "mae_gain": (lo["mae_mean"] - hi["mae_mean"]) / lo["mae_mean"],
            "width_at_min": lo["interval_width_90_mean"],
            "width_at_max": hi["interval_width_90_mean"],
            "width_gain": (
                (lo["interval_width_90_mean"] - hi["interval_width_90_mean"])
                / lo["interval_width_90_mean"]
            ),
            "width_per_mae_at_min": lo["width_per_mae"],
            "width_per_mae_at_max": hi["width_per_mae"],
            "coverage_at_min": lo["coverage_90_mean"],
            "coverage_at_max": hi["coverage_90_mean"],
            "coverage_min": float(cov.min()), "coverage_max": float(cov.max()),
            "n_sizes_in_band": int(g["in_band"].sum()), "n_sizes": len(g),
            "nll_at_min": lo["nll_mean"], "nll_at_max": hi["nll_mean"],
            "max_seed_std_mae": float(g["mae_std"].max()),
            "max_seed_std_coverage": float(g["coverage_90_std"].max()),
        })
    out = pd.DataFrame(rows)
    out["sharpens_faster_than_it_improves"] = out["width_gain"] > out["mae_gain"]
    return out


def crossover(bal: pd.DataFrame) -> pd.DataFrame:
    """The smallest context at which a method beats current practice.

    the k-ladder study reported the crossover against practice as a property of ``k``.
    the context-size sweep showed on D1 that it is also a property of how much cross-system
    context the model was given, and this is that table for any dataset.

    Practice is `min(unifac, nrtl_fit_target)` at each rung, the same
    definition the k-ladder study used, so the baseline keeps its strongest form. Neither
    reads a cross-system context, so the reference is one number per rung --
    and where neither can answer at all, as UNIFAC cannot on D3's ionic
    liquids at k = 0, the cell is recorded with `practice_method` empty
    rather than silently dropped.
    """
    rows = []
    # The rungs this table was built from, not the rule's nominal list: one
    # function, any sweep.
    for k in sorted(bal["k"].unique()):
        g = bal[bal["k"] == k]
        prac = g[g["method"].isin(FLAT) & (g["method"] != "constant")]
        ref, ref_method = np.inf, ""
        for m, mg in prac.groupby("method"):
            v = float(mg["mae_mean"].mean())
            if v < ref:
                ref, ref_method = v, m
        for method in _present(bal, (*FROZEN, "fb_three", "xgboost")):
            mg = g[g["method"] == method].sort_values("n_requested")
            mae = dict(zip(mg["n_requested"], mg["mae_mean"], strict=True))
            # No practice, no crossing. Comparing against an absent baseline
            # would read as "wins from 50 rows" on exactly the dataset where
            # practice cannot answer at all.
            beat = ([n for n in SIZES if n in mae and mae[n] < ref]
                    if ref_method else [])
            rows.append({
                "k": k, "method": method,
                "practice_method": ref_method,
                "practice_mae": None if ref_method == "" else ref,
                "mae_at_min": mae.get(SIZES[0]),
                "mae_at_max": mae.get(SIZES[-1]),
                "crosses_practice_at": min(beat) if beat else None,
                "max_seed_std": float(mg["mae_std"].max()),
            })
    return pd.DataFrame(rows)


def _flat_check(bal: pd.DataFrame) -> pd.DataFrame:
    """The instruments, on the uncertainty columns rather than on MAE.

    `s36n_flatness.csv` already shows the no-context methods are flat in MAE.
    These figures add two axes, and a tilt in either would mean the same
    thing: the sweep is measuring something other than context size.
    """
    rows = []
    for (method, k), g in bal[bal["method"].isin(FLAT)].groupby(
        ["method", "k"], sort=True
    ):
        for col in ("interval_width_90_mean", "coverage_90_mean", "nll_mean"):
            v = g[col].to_numpy()
            rows.append({
                "method": method, "k": int(k), "metric": col,
                "min": float(v.min()), "max": float(v.max()),
                "spread": float(v.max() - v.min()),
                "spread_frac": float((v.max() - v.min()) / abs(v.mean())),
            })
    return pd.DataFrame(rows)


def _panel_axis(ax, sizes=SIZES, *, bottom: bool = True) -> None:
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.minorticks_off()
    if bottom:
        ax.set_xlabel("Number of context rows")
    ax.grid(alpha=0.25, lw=0.5)


def trajectory_figure(bal: pd.DataFrame, ds: str, rule: str = DEFAULT_RULE):
    """F6's plot with the context axis: MAE against width, 50 -> 2,000 rows."""
    rungs = RULES[rule]
    fig, axes = plt.subplots(1, len(rungs), figsize=(6.5 * len(rungs), 6.6),
                             squeeze=False)
    drawn = bal[
        bal["n_requested"].isin(TRAJECTORY_SIZES)
        & bal["method"].isin((*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT))
    ]
    for ax, k in zip(axes[0], rungs, strict=True):
        sub = drawn[drawn["k"] == k]
        for method in _present(bal, TRAJECTORY_INTRINSIC):
            g = sub[sub["method"] == method].sort_values("n_requested")
            if g.empty:
                continue
            colour, (_ls, marker) = _color(method), _style(method)
            x = g["mae_mean"].to_numpy()
            y = g["interval_width_90_mean"].to_numpy()
            ax.plot(x, y, "-", color=colour, lw=1.3, alpha=0.35, zorder=2)
            # Every method has its own marker shape, so "hollow" and "filled"
            # cannot be demonstrated in a legend drawn with one shape. The
            # context size is encoded in marker *size* instead, which reads
            # The same whatever the shape, and the size ramp is spelled out
            # in its own legend.
            for i, (xx, yy) in enumerate(zip(x, y, strict=True)):
                first, last = i == 0, i == len(x) - 1
                ax.plot(xx, yy, marker, ms=_MARKER_SIZES[i],
                        mfc="white" if first else colour, mec=colour,
                        mew=1.7 if first else 1.0, ls="none",
                        alpha=1.0 if first else (0.85 if last else 0.5),
                        zorder=4 if (first or last) else 3)
            ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]),
                        arrowprops=dict(arrowstyle="-|>", color=colour,
                                        lw=1.5, alpha=0.6, shrinkA=4,
                                        shrinkB=9))
            # The two directions are not the same failure. Below the band is
            # overconfidence, which misleads; above it is conservatism.
            for i, (xx, yy, cov) in enumerate(
                zip(x, y, g["coverage_90_mean"], strict=True)
            ):
                ring = _MARKER_SIZES[i] + 7
                if cov < BAND[0]:
                    ax.plot(xx, yy, "o", ms=ring, mfc="none", mec="#c0392b",
                            mew=1.6, ls="none", zorder=6)
                elif cov > BAND[1]:
                    ax.plot(xx, yy, "o", ms=ring, mfc="none", mec="#8e8e8e",
                            mew=1.2, ls="none", alpha=0.8, zorder=5)
            # The method's name is in the figure legend, not on the point:
            # six paths converging on one corner cannot carry six labels
            # there without covering the thing they label.
        # The instruments collapse to one point each: no context is read.
        for method in _present(bal, TRAJECTORY_FLAT):
            g = sub[sub["method"] == method]
            if g.empty:
                continue
            xx = float(g["mae_mean"].mean())
            yy = float(g["interval_width_90_mean"].mean())
            ax.plot(xx, yy, "x", ms=9, mew=2.0, color="#9aa0a6", ls="none",
                    zorder=3)
            ax.annotate(LABEL.get(method, method), (xx, yy), fontsize=10.8,
                        color="#777777", xytext=(9, 0),
                        textcoords="offset points", va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        xlo, xhi = ax.get_xlim(); ax.set_xlim(xlo * 0.9, xhi * 1.45)
        ylo, yhi = ax.get_ylim(); ax.set_ylim(ylo * 0.85, yhi * 1.2)
        plain_log_ticks(ax)
        ax.set_title(f"k = {k}")
        # The same two quantities the ladder draws, so the same two names:
        # a reader moving between the figures should not have to work out
        # that "width of the 90% interval" and "Width, 90% interval" are
        # one thing. The "(log, lower is better)" hints go with them --
        # direction belongs in the text, not stapled to an axis.
        ax.set_xlabel(LADDER_METRICS[0][2])
        ax.grid(alpha=0.25, lw=0.5, which="both")
    axes[0][0].set_ylabel(LADDER_METRICS[1][2])
    size_handles = [
        plt.Line2D([], [], marker="o", mfc="white" if i == 0 else "#555555",
                   mec="#555555", mew=1.7 if i == 0 else 1.0, ls="none",
                   ms=_MARKER_SIZES[i],
                   label=f"{n} rows")
        for i, n in enumerate(TRAJECTORY_SIZES)
    ]
    first = axes[0][0].legend(
        handles=size_handles, loc="upper left", frameon=False,
        labelspacing=0.75, handletextpad=1.0, borderpad=0.2,
        title="one point per context size",
    )
    first._legend_box.align = "left"
    axes[0][0].add_artist(first)
    mark_handles = [
        plt.Line2D([], [], marker="o", mfc="none", mec="#c0392b", mew=1.6,
                   ls="none", ms=11, label="coverage below 0.80"),
        plt.Line2D([], [], marker="o", mfc="none", mec="#8e8e8e", mew=1.2,
                   ls="none", ms=11, label="coverage above 0.95"),
    ]
    # The last panel, not the second: a sweep with one rung has only one.
    axes[0][-1].legend(handles=mark_handles, loc="lower right",
                       frameon=False)
    # One legend for the methods, in the marker and colour each path is drawn
    # in, so a reader identifies a path without hunting for a label on it.
    # The instrument is in it too -- `nrtl_fit_target` exists only at k = 2,
    # which a legend harvested from a panel would silently drop.
    method_handles = [
        plt.Line2D([], [], marker=_style(m)[1], color=_color(m), lw=1.6,
                   ms=8, label=LABEL.get(m, m))
        for m in _present(bal, TRAJECTORY_INTRINSIC)
    ] + ([] if not _present(bal, TRAJECTORY_FLAT) else [
        plt.Line2D([], [], marker="x", color="#9aa0a6", mew=2.0, ls="none",
                   ms=9,
                   label=", ".join(LABEL.get(m, m)
                                   for m in _present(bal, TRAJECTORY_FLAT))),
    ])
    fig.legend(handles=method_handles, frameon=False, ncol=len(method_handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.165))

    # Counted over what is on the page. A caption that counts cells the
    # figure does not draw sends a reader looking for rings that are not
    # there.
    own = drawn[drawn["uncertainty_source"] == "intrinsic"]
    cells, inband = len(own), int(own["in_band"].sum())
    mv = movement(bal)
    mv = mv[mv["uncertainty_source"] == "intrinsic"]
    frozen = mv[mv["method"].isin(FROZEN)]
    stuck = mv[mv["method"].isin(TRAJECTORY_INTRINSIC)
               & ~mv["method"].isin(FROZEN)]
    absent = [m for m in _in_data(bal["method"], (*INTRINSIC, *FLAT))
              if m not in (*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT)]
    mae_gain = frozen["mae_gain"].median()
    width_gain = frozen["width_gain"].median()
    even = abs(mae_gain - width_gain) <= 0.05
    # As parts, because several of these sentences are readings and a
    # dataset where nothing leaves the band would be described wrongly by
    # D1's wording.
    parts = [
        f"{DATASETS[ds][1]} held-out pairs, three seeds. One path per "
        "method, one point per context size drawn, and the marker grows "
        "with the context.",
        f"The hollow marker is the smallest context ({TRAJECTORY_SIZES[0]} "
        "rows), each step along the path is the next size drawn, and the "
        f"arrow ends on {TRAJECTORY_SIZES[-1]} rows. Shape and colour are "
        "the method, as in the legend below.",
        f"{len(TRAJECTORY_SIZES)} of the {len(SIZES)} measured sizes are "
        "drawn -- " + ", ".join(str(n) for n in TRAJECTORY_SIZES) + " -- "
        + ("and " + " and ".join(LABEL.get(m, m) for m in absent)
           + (" is" if len(absent) == 1 else " are")
           + " measured but left out of this panel, which shows the methods "
             "whose paths the context actually moves. " if absent else "")
        + "The ladder figure draws every size and every method, and so does "
          "the sidecar CSV, flagged `drawn_in_figure`.",
        "This is F6's plot with the path reading context size instead of "
        "measurements of the mixture.",
        f"The released models travel down and to the left by "
        + ("almost the same factor on both axes, so the interval narrows "
           "with the error rather than in place of it."
           if even else
           f"{mae_gain:.0%} in error against {width_gain:.0%} in width, so "
           "the two axes do not move together on this dataset."),
    ]
    slow = stuck[stuck["mae_gain"] < 0.2]
    if len(slow):
        parts.append(
            ("The one other learned method drawn does not travel: "
             if slow["method"].nunique() == 1 else
             "The other learned methods drawn do not travel: ")
            + "; ".join(
                LABEL.get(m, m) + " "
                + " and ".join(
                    f"{r.mae_at_min:.3f} -> {r.mae_at_max:.3f} at k = {int(r.k)}"
                    for r in slow[slow["method"] == m].sort_values("k").itertuples()
                )
                for m in sorted(set(slow["method"]))
            )
            + " (MAE)."
        )
    rings = own[~own["in_band"]]
    parts.append(
        f"{inband} of {cells} cells where the method supplies its own "
        "interval are inside the nominal 0.80-0.95 band. A red ring is a "
        "point below it, which is overconfidence and misleads; a grey ring "
        "is a point above it, which is conservative."
        + ("" if rings.empty else
           " The rings sit at " + ", ".join(
               str(int(n)) for n in sorted(rings["n_requested"].unique())
           ) + " rows, which is the point of drawing the axis.")
    )
    parts.append(
        (", ".join(LABEL.get(m, m) for m in _present(bal, TRAJECTORY_FLAT))
         + (" reads" if len(_present(bal, TRAJECTORY_FLAT)) == 1 else " read")
         + " no cross-system context, so each is one point; their intervals "
           "were attached by this project, not produced by the method "
           "(`stage1_calibration_band.csv`), and none is counted above."
         if _present(bal, TRAJECTORY_FLAT) else
         "No method drawn here reads zero cross-system context, so the "
         "panels have no fixed point to read the paths against.")
        + " Every value: balance/"
        + balance_name("trajectory", DATASETS[ds][0], rule)
        + f"_data.csv, end-to-end movement in balance_movement_{ds}_{rule}.csv."
    )
    fig.tight_layout(rect=(0, 0.26, 1, 0.94))
    return _save(fig, "trajectory", bal, ds, rule)


def _drawn_in(bal: pd.DataFrame, col: str) -> tuple[str, ...]:
    """Methods this column may draw: all of them, or intrinsic intervals only."""
    names = _present(bal, (*INTRINSIC, *FLAT))
    if col not in INTERVAL_COLUMNS:
        return names
    own = set(bal.loc[bal["uncertainty_source"] == "intrinsic", "method"])
    return tuple(m for m in names if m in own)


def ladder_limits(bals: list[pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """One y range per column, over every dataset and rule (user, 2026-11-20).

    Each ladder used to scale itself, which made the same panel on D1 and on
    D3 two different axes -- a curve could look flatter on one only because
    its neighbours were further away. Sharing the range makes the panels
    directly comparable, and it costs the dynamic range of the narrowest
    dataset. That cost is real and is named in the caption.

    Computed from every sweep **on disk**, not from the ones being drawn, so
    redrawing one dataset cannot silently move the axis under the others.
    Only the rows the figure draws are counted: an undrawn method sets no
    range (`constant` alone would roughly double the MAE axis).
    """
    out: dict[str, tuple[float, float]] = {}
    for col, _err, _label, logy in LADDER_METRICS:
        vals = [
            pd.to_numeric(
                bal[bal["method"].isin(_drawn_in(bal, col))][col],
                errors="coerce",
            ).dropna()
            for bal in bals
        ]
        v = pd.concat(vals) if vals else pd.Series(dtype=float)
        v = v[np.isfinite(v)]
        if v.empty:
            continue
        lo, hi = float(v.min()), float(v.max())
        if logy:
            # Multiplicative margin, because the axis is multiplicative.
            out[col] = (lo / 1.12, hi * 1.12)
        else:
            # The band is drawn whether or not a point reaches it, so it is
            # part of the range rather than something the data may clip.
            lo, hi = min(lo, BAND[0]), max(hi, BAND[1])
            pad = 0.04 * (hi - lo)
            out[col] = (lo - pad, hi + pad)
    return out


def ladder_figure(bal: pd.DataFrame, ds: str, rule: str = DEFAULT_RULE,
                  limits: dict[str, tuple[float, float]] | None = None):
    """The three axes separately, so coverage has its own panel and its band."""
    metrics = LADDER_METRICS
    limits = limits or {}
    # Shared y per column, so the two rungs are read against each other
    # rather than against two different axes.
    rungs = RULES[rule]
    fig, axes = plt.subplots(len(rungs), len(metrics),
                             figsize=(14.0, 4.3 * len(rungs) + 1.6),
                             squeeze=False, sharey="col", sharex=True)
    for r, k in enumerate(rungs):
        sub = bal[bal["k"] == k]
        for c, (col, err, label, logy) in enumerate(metrics):
            ax = axes[r][c]
            if col.startswith("coverage"):
                ax.axhspan(*BAND, color="#2e7d32", alpha=0.08, zorder=0)
                ax.axhline(0.90, color="#2e7d32", lw=1.0, ls=(0, (3, 3)),
                           alpha=0.6, zorder=1)
            for method in _drawn_in(bal, col):
                g = sub[sub["method"] == method].sort_values("n_requested")
                if g.empty:
                    continue
                flat = method in FLAT
                colour, (_ls, marker) = _color(method), _style(method)
                ax.plot(g["n_requested"], g[col], marker=marker, ms=4.5,
                        color=colour, lw=2.0 if not flat else 1.3,
                        ls="-" if not flat else (0, (4, 2)),
                        alpha=1.0 if not flat else 0.7,
                        label=LABEL.get(method, method)
                        if (r == 0 and c == 0) else None, zorder=3)
            _panel_axis(ax, bottom=(r == len(rungs) - 1))
            if logy:
                ax.set_yscale("log")
            if col in limits:
                ax.set_ylim(*limits[col])
            ax.set_ylabel(label)
            if c == 0:
                # The rung used to be the y-axis label; the metric now has
                # that slot, so k becomes a row header outside it. Anchored
                # to the y-axis label rather than to the axes, so it sits
                # clear of tick labels whatever width they take.
                ax.annotate(f"k = {k}", xy=(0.0, 0.5), xytext=(-38.0, 0.0),
                            xycoords=ax.yaxis.label, textcoords="offset points",
                            rotation=90, ha="center", va="center",
                            fontsize=17.0, color=INK)
    # Built by hand rather than from one panel: `nrtl_fit_target` exists
    # Only at k = 2, so a legend harvested from the top row would omit it.
    handles = [
        plt.Line2D([], [], color=_color(m), lw=2.0 if m in INTRINSIC else 1.3,
                   ls="-" if m in INTRINSIC else (0, (4, 2)),
                   marker=_style(m)[1], ms=4.5, label=LABEL.get(m, m))
        for m in _present(bal, (*INTRINSIC, *FLAT))
    ]
    fig.legend(handles=handles, frameon=False, ncol=9,
               loc="lower center", bbox_to_anchor=(0.5, 0.175))

    own = _drawn(bal)
    own = own[own["uncertainty_source"] == "intrinsic"]
    under = own[own["coverage_90_mean"] < BAND[0]]
    over = own[own["coverage_90_mean"] > BAND[1]]
    small = under[under["n_requested"] <= 200]
    # Written as parts rather than one expression: half of what this caption
    # says is a reading of the numbers, and on a dataset where no cell leaves
    # The band the D1 sentences would be false.
    parts = [
        f"{DATASETS[ds][1]} held-out pairs, three seeds. Dashed lines are "
        "the instruments. " + _instrument_note(bal).replace("{ds}", ds),
        "The band is the nominal 0.80-0.95, the dashed line the 0.90 the "
        f"interval claims. Of {len(own)} cells with an interval of the "
        f"method's own, {len(under)} "
        + ("falls" if len(under) == 1 else "fall")
        + f" below the band and {len(over)} above it.",
    ]
    if len(under):
        names = sorted({LABEL.get(m, m) for m in under["method"]})
        parts.append(
            (f"The one below the band sits at "
             f"{int(under['n_requested'].iloc[0])} rows and belongs to "
             if len(under) == 1 else
             f"{len(small)} of the {len(under)} below sit at {SIZES[0]}-200 "
             "rows, and they belong to ")
            + (names[0] if len(names) == 1 else
               " and ".join([", ".join(names[:-1]), names[-1]]))
            + "."
        )
    if len(over):
        parts.append(
            ("The one above the band covers " if len(over) == 1 else
             f"The {len(over)} above the band cover ")
            + f"{over['coverage_90_mean'].min():.2f}-"
            f"{over['coverage_90_mean'].max():.2f}, which is conservative, "
            "not misleading."
        )
    parts.append(
        "So F6's reading -- every method is in band, coverage ranks nothing "
        "-- is itself conditional on the context it was measured at: at "
        f"{SIZES[0]} rows coverage does separate the methods here, and it "
        "separates them the same way error does."
        if len(small) else
        "F6's reading holds at every context size measured here -- no method "
        "with an interval of its own leaves the band at any of them, so on "
        "this dataset coverage ranks nothing however little context it is "
        "given."
    )
    parts.append(
        _undrawn_note(bal, ds))
    parts.append(
        "The left column is `s36n_curve.csv` redrawn; the other two are the "
        "half of those runs that was never read."
        if ds == "d1" else
        "the context-size sweep measured this axis on D1 only; this dataset was swept "
        "afterwards, so all three columns are new."
    )
    parts.append("Every value: balance/"
                 + balance_name("ladder", DATASETS[ds][0], rule) + "_data.csv.")
    fig.tight_layout(rect=(0, 0.23, 1, 0.94))
    return _save(fig, "ladder", bal, ds, rule)


def _save(fig, kind: str, bal: pd.DataFrame, ds: str,
          rule: str = DEFAULT_RULE):
    """Write the figure and the sidecar of exactly what it was drawn from.

    The sidecar keeps every measured size whatever the figure draws, with
    `drawn_in_figure` saying which ones reached the page. A figure that
    shows four of six sizes without saying so reads as a sweep of four.
    """
    name = balance_name(kind, DATASETS[ds][0], rule)
    BALANCE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    shown = (
        bal["n_requested"].isin(TRAJECTORY_SIZES)
        & bal["method"].isin((*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT))
        if kind == "trajectory" else pd.Series(True, index=bal.index)
    )
    bal.assign(figure=name, drawn_in_figure=shown).to_csv(
        BALANCE_TABLE_DIR / f"{name}_data.csv", index=False
    )
    path = BALANCE_FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


#: The k axis as the k-ladder study measured it, read from its committed
#: table rather than recomputed.
S36_CURVE = REPO_ROOT / "reports" / "tables" / "s36_learning_curve.csv"

#: The rung the context panel holds fixed. k = 2 is where the k-ladder study puts D1's
#: crossover, so it is the rung at which "how much context does this need"
#: Is a live question rather than a hypothetical.
PRACTICE_K = 2

#: Drawn on both axes, in F4's order. `tabicl_general` and `tabicl_thermo`
#: Are **absent from the lower row**: the context-size sweep configs carry no
#: `--model-path`, so the two the continued-pretraining run checkpoints were never run on this axis.
#: The caption says so rather than letting two lines disappear between rows.
PRACTICE_METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost")

#: The two halves of current practice, drawn individually beside the models
#: rather than collapsed into one envelope.
PRACTICE_BASELINES = ("unifac", "nrtl_fit_target")

#: Row headers, naming what each row holds fixed. The top row sweeps k with
#: the context at `DEFAULT_N_CONTEXT`, which is what the k-ladder study ran;
#: the bottom sweeps the context at k = `PRACTICE_K`. Neither row is a rung,
#: so neither header is a rung.
PRACTICE_ROWS = (f"{DEFAULT_N_CONTEXT:,} context rows", f"k = {PRACTICE_K}")


def _median_per_system(predictions: pd.DataFrame) -> pd.DataFrame:
    """F4's statistic: per-system MAE, median over systems, mean over seeds.

    `tables.accuracy_table` pools rows instead, which weights a system by how
    many measurements it happens to have. Two figures drawn side by side have
    to use one statistic, and F4's is the one with a published meaning.
    """
    per_sys = (predictions.assign(ae=lambda d: (d["pred_mean"] - d["y_true"]).abs())
               .groupby(["method", "seed", "n_requested", "task", "system_id"],
                        as_index=False)["ae"].mean())
    per_seed = (per_sys.groupby(["method", "seed", "n_requested", "task"],
                                as_index=False)["ae"].median())
    out = (per_seed.groupby(["method", "n_requested", "task"], as_index=False)
           .agg(median_mae_mean=("ae", "mean"), median_mae_std=("ae", "std"),
                n_seeds=("seed", "nunique")))
    out["k"] = [rung_from_task(t) for t in out["task"]]
    return out


def practice_two_axes_figure(contexts: dict[str, pd.DataFrame],
                             rule: str = DEFAULT_RULE):
    """F4's learning curves beside the same curves against context size.

    F4 asks what a measurement of the target mixture buys. The sweep in this
    file asks what a row of *another* mixture buys. They are the two things a
    practitioner can actually supply, and until now they were in different
    figures with different statistics, so the exchange rate between them
    could not be read.

    **The two rows are not paired and must not be read as one experiment.**
    The upper row is the k-ladder study's ladder -- its own runs, its own held-out
    partition, 50 query systems per seed at a fixed 1,000-row context. The
    lower row is the context-size sweep's sweep, a different partition and a different
    eligibility floor. What carries across is the statistic (median
    per-system MAE, mean over seeds) and the practice baseline's definition,
    not the sample.
    """
    if not S36_CURVE.exists():
        return None
    lc = pd.read_csv(S36_CURVE)
    order = [ds for ds in ("d1", "d2", "d3") if ds in contexts]
    if not order:
        return None

    fig, axes = plt.subplots(2, len(order), figsize=(4.9 * len(order), 8.6),
                             squeeze=False)
    rows_k, rows_n = [], []
    for c, ds in enumerate(order):
        # -- upper: the k axis, the k-ladder study's own numbers ------------------------- #
        ax = axes[0][c]
        g = lc[lc["dataset"] == ds]
        ks = sorted(g["k"].unique())
        xs = {k: i for i, k in enumerate(ks)} # evenly spaced, as F4 draws it
        for method in _present_names(g["method"], PRACTICE_METHODS):
            m = g[g["method"] == method].sort_values("k")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            x = [xs[k] for k in m["k"]]
            ax.plot(x, m["median_mae_mean"], marker=marker, ms=5, lw=1.9,
                    ls=ls, color=colour, zorder=3,
                    label=LABEL.get(method, method) if c == 0 else None)
        # Practice is the better of the two at each rung; drawn apart rather
        # than as one envelope, so which of them is binding stays visible.
        # UNIFAC is absent on the ionic liquids -- it declines every system --
        # and the k-point fit has nothing to fit at k = 0.
        for method in _present_names(g["method"], PRACTICE_BASELINES,
                                     excluded=NOT_DRAWN):
            m = g[g["method"] == method].sort_values("k")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            ax.plot([xs[k] for k in m["k"]], m["median_mae_mean"],
                    marker=marker, ms=5, lw=2.2, ls=ls, color=colour, zorder=4,
                    label=LABEL.get(method, method) if c == 0 else None)
        ax.set_xticks(list(xs.values())); ax.set_xticklabels([str(k) for k in ks])
        # One label for the row, under the middle panel. At the width three
        # datasets leave each panel, three copies of this label run into one
        # another -- the same collision `paper_context_figure` solves the same
        # way in `report_learning_curves.py`. The shorter label on the lower
        # row still fits three times, so it is left alone.
        if c == len(order) // 2:
            ax.set_xlabel("Number of measurements, $k$")
        # The dataset is a column header, so it is written once on the top
        # row rather than on both panels of the column.
        ax.set_title(dataset_label(ds))
        rows_k.append(g.assign(dataset=ds))

        # -- lower: the context axis, this file's sweep --------------------- #
        ax = axes[1][c]
        cur = _median_per_system(contexts[ds])
        cur = cur[cur["k"] == PRACTICE_K]
        for method in _present_names(cur["method"], PRACTICE_METHODS,
                                     excluded=NOT_DRAWN):
            m = cur[cur["method"] == method].sort_values("n_requested")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            ax.plot(m["n_requested"], m["median_mae_mean"], marker=marker,
                    ms=5, lw=1.9, ls=ls, color=colour, zorder=3)
        # Both read no cross-system context, so both are flat by construction.
        for method in _present_names(cur["method"], PRACTICE_BASELINES,
                                     excluded=NOT_DRAWN):
            m = cur[cur["method"] == method].sort_values("n_requested")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            ax.plot(m["n_requested"], m["median_mae_mean"], marker=marker,
                    ms=5, lw=2.2, ls=ls, color=colour, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(SIZES); ax.set_xticklabels([str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("Number of context rows")
        rows_n.append(cur.assign(dataset=ds))

        for r, ax in enumerate((axes[0][c], axes[1][c])):
            ax.set_yscale("log")
            ax.grid(alpha=0.25, lw=0.5, which="both")
            if c == 0:
                ax.set_ylabel("Median per-system\n"
                              + r"MAE of $\ln\gamma$")
                # Row headers, in the ladder's form. **Not `k = 0` / `k = 2`**:
                # the two rows of this figure are not two rungs, they are two
                # axes -- the top sweeps k at a fixed context and the bottom
                # sweeps the context at a fixed k. So each header names what
                # its row holds *fixed*, which is the thing its own x axis
                # does not say.
                ax.annotate(PRACTICE_ROWS[r], xy=(0.0, 0.5), xytext=(-46.0, 0.0),
                            xycoords=ax.yaxis.label, textcoords="offset points",
                            rotation=90, ha="center", va="center",
                            fontsize=17.0, color=INK)

    handles, labels = axes[0][0].get_legend_handles_labels()
    # One row, like the ladder's: the count follows the entries so adding or
    # dropping a method cannot silently wrap it.
    fig.legend(handles, labels, frameon=False, ncol=len(labels),
               loc="lower center", bbox_to_anchor=(0.5, 0.115))
    fig.tight_layout(rect=(0, 0.2, 1, 0.95))
    k_frame = pd.concat(rows_k, ignore_index=True)
    n_frame = pd.concat(rows_n, ignore_index=True)
    # In the table, not on the page. `s36_learning_curve.csv` carries this
    # project's own three proposals as well as the released models; this
    # figure is about what a practitioner can buy with measurements, and the
    # proposals have their own figures in the continued-pretraining run and the k-ladder study.

    # The shot rule belongs in the name, as it is for every other figure
    # here: what k measurements are worth depends on where they are taken.
    name = balance_name("practice", "d123", f"kcontext_{rule}")
    BALANCE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    k_frame.assign(figure=name).to_csv(
        BALANCE_TABLE_DIR / f"{name}_k.csv", index=False)
    n_frame.assign(figure=name).to_csv(
        BALANCE_TABLE_DIR / f"{name}_context.csv", index=False)
    path = BALANCE_FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def report(ds: str, pred: pd.DataFrame | None = None,
           rule: str = DEFAULT_RULE,
           limits: dict[str, tuple[float, float]] | None = None) -> int:
    """Tables and three figures for one dataset. Returns figures written.

    The sweep is checked before it is drawn. A context curve whose points
    are different *systems* measures its own sampling noise -- the Gaussian-process
    comparison put that
    at 0.045 in MAE, larger than most of what this figure reads -- so an
    unpaired sweep is refused rather than captioned.
    """
    pred = load(ds, rule) if pred is None else pred
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    s36n = _s36n()

    pair = s36n.pairing(pred)
    pair.to_csv(BALANCE_TABLE_DIR / f"balance_pairing_{ds}_{rule}.csv", index=False)
    if not bool(pair["identical"].all()):
        raise SystemExit(
            f"{ds}: the sweep is not paired -- the context sizes scored "
            "different systems, so the curve would be sampling noise. See "
            f"balance_pairing_{ds}_{rule}.csv"
        )
    real = s36n.realised(pred)
    real.to_csv(BALANCE_TABLE_DIR / f"balance_realised_{ds}_{rule}.csv", index=False)

    bal = balance(pred)
    bal.to_csv(BALANCE_TABLE_DIR / f"balance_cells_{ds}_{rule}.csv", index=False)

    flat = _flat_check(bal)
    flat.to_csv(BALANCE_TABLE_DIR / f"balance_flatness_{ds}_{rule}.csv", index=False)
    print(f"\n== {DATASETS[ds][1]} ==")
    print("-- the instruments on the uncertainty axes (must be flat)")
    print(flat.round(5).to_string(index=False) if len(flat)
          else f" none: {DATASETS[ds][1]} has no method that reads no context")

    cross = crossover(bal)
    cross.to_csv(BALANCE_TABLE_DIR / f"balance_crossover_{ds}_{rule}.csv", index=False)
    print("\n-- smallest context that beats current practice")
    print(cross.round(4).to_string(index=False))

    mv = movement(bal)
    mv.to_csv(BALANCE_TABLE_DIR / f"balance_movement_{ds}_{rule}.csv", index=False)
    for k in RULES[rule]:
        print(f"\n-- k = {k}: what {SIZES[0]} -> {SIZES[-1]} context rows bought")
        print(mv[mv["k"] == k][
            ["method", "mae_at_min", "mae_at_max", "mae_gain",
             "width_at_min", "width_at_max", "width_gain",
             "coverage_min", "coverage_max", "n_sizes_in_band",
             "nll_at_min", "nll_at_max"]
        ].round(4).to_string(index=False))

    written = 0
    print(f"wrote figure {trajectory_figure(bal, ds, rule)}")
    written += 1
    print(f"wrote figure {ladder_figure(bal, ds, rule, limits)}")
    written += 1
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset", nargs="+", default=list(DATASETS), choices=list(DATASETS),
        help="which sweeps to draw; default is every one that has runs",
    )
    ap.add_argument(
        "--require", action="store_true",
        help="fail if a requested dataset has no sweep on disk, instead of "
             "skipping it. Use this once D2 and D3 have been run, so a "
             "missing directory is an error rather than a quiet omission.",
    )
    ap.add_argument(
        "--rule", nargs="+", default=[DEFAULT_RULE], choices=list(RULES),
        help="shot rule(s) to draw. `spread` places the k measurements evenly "
             "across the target system's range, `random` draws them. The "
             "random sweep has no k = 0 rung and is not given one.",
    )
    args = ap.parse_args(argv)

    # Every sweep on disk is loaded before anything is drawn, because the
    # ladder's y range spans all of them: scaling it to the subset the
    # arguments happen to request would make `--dataset d1` and a full run
    # produce different axes for the same figure.
    loaded: dict[tuple[str, str], pd.DataFrame] = {}
    skipped: list[str] = []
    for rule in RULES:
        for ds in DATASETS:
            try:
                loaded[(ds, rule)] = load(ds, rule)
            except FileNotFoundError as exc:
                if args.require and rule in args.rule and ds in args.dataset:
                    raise SystemExit(str(exc)) from exc
                if rule in args.rule and ds in args.dataset:
                    skipped.append(f"{ds} ({rule}): {str(exc).splitlines()[0]}")
    limits = ladder_limits([balance(p) for p in loaded.values()])
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"metric": col, "y_lo": lo, "y_hi": hi,
          "sweeps_spanned": len(loaded),
          "datasets": ",".join(sorted({d for d, _ in loaded})),
          "rules": ",".join(sorted({r for _, r in loaded}))}
         for col, (lo, hi) in limits.items()]
    ).to_csv(BALANCE_TABLE_DIR / "balance_ladder_limits.csv", index=False)

    drawn = 0
    contexts: dict[str, pd.DataFrame] = {}
    for rule in args.rule:
        for ds in args.dataset:
            pred = loaded.get((ds, rule))
            if pred is None:
                continue
            drawn += report(ds, pred, rule, limits)
            if rule == DEFAULT_RULE:
                contexts[ds] = pred
    # The two-axis figure reads the k ladder, which exists under the spread
    # rule only; pairing it with a random context row would put two rules in
    # one figure.
    two = practice_two_axes_figure(contexts) if contexts else None
    if two is not None:
        print(f"\nwrote figure {two}")
        drawn += 1
    elif contexts:
        print("\n(no two-axis figure: s36_learning_curve.csv is absent -- "
              "run experiments/report_learning_curves.py where the k-ladder study's results are)")

    for line in skipped:
        print(f"\nskipped {line}")
    if not drawn:
        raise SystemExit("no dataset had a complete sweep; nothing drawn")
    print(f"\nwrote {drawn} figures to {BALANCE_FIGURE_DIR}")
    print(f"and their tables to {BALANCE_TABLE_DIR}")


if __name__ == "__main__":
    main()
