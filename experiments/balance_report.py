"""The F6 question asked along the context axis: what does more context buy,
and is the interval still honest after it.

    python experiments/balance_report.py

F6 plots accuracy against interval width at two points, no measurement of the
mixture and five, and its content is that **coverage ranks nothing** -- every
method including the mean-predictor sits inside the nominal 0.80-0.95 band, so
width is the axis that separates them. It says nothing about the other thing a
model is given: the rows of *other mixtures* in its context.

S3.6n measured that axis for accuracy alone (`s36n_curve.csv`) and found the
curve still descending at 2,000 rows. The uncertainty half of the same runs was
never read. It is the half F6 says matters, because a model can always buy MAE
with a wider interval, and a context sweep is exactly where that trade would
hide: more context, lower error, and an interval that quietly stops covering.

Three figures, all from the S3.6n predictions, nothing re-run:

``trajectory``  MAE against width with the six context sizes joined into one
                path per method -- F6's own plot, with the arrow reading
                50 -> 2,000 rows instead of 0 -> 5 measurements.
``ladder``      MAE, width and coverage against context size, with the band
                drawn, so the question "does coverage hold" has an answer and
                not an impression.
``tradeoff``    NLL, which prices accuracy and sharpness together, and
                width-per-MAE, which says whether the interval shrank in step
                with the error or faster than it.

UNIFAC, `nrtl_fit_target` and `constant` read no cross-system context, so
their paths must be points; they are drawn because they are the instrument. Of
the three, only `constant` has an interval at all worth looking at and none of
the three produced its own -- the classification is
`stage1_calibration_band.csv`'s (`uncertainty_source`), and the same rule F6
applies holds here: a calibration comparison is between methods whose
uncertainty is intrinsic to their formulation.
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
from thermotfm.reports import tables
from thermotfm.reports.figures import (BALANCE_FIGURE_DIR, BALANCE_TABLE_DIR,
                                       _color, _style, balance_name)

EVAL_DIR = REPO_ROOT / "results" / "eval"
EXPERIMENTS = pathlib.Path(__file__).resolve().parent

#: The S3.6n sweep: held-out pairs, three seeds, k = 0 and k = 2.
SIZES = (50, 100, 200, 500, 1000, 2000)
RULE = "spread"
RUNGS = (0, 2)

#: The datasets the sweep can run on, as `key -> (split, label, run prefix)`.
#: D2 is the one S3.6n measured; D1 and D3 were added afterwards (user,
#: 2026-11-16). Nothing here is D2-specific the way F1 is: these figures need
#: only a prediction, an interval and a log density, all of which D1 and D3
#: have. What they do *not* have is an instrument apiece -- see
#: :func:`_instrument_note`.
DATASETS = {
    "d1": ("d1_brouwer", "D1"),
    "d2": ("d2_thermoml", "D2"),
    "d3": ("d3_ilthermo", "D3"),
}

#: The four released models, which are what the sweep is a statement about.
FROZEN = ("tabpfn", "tabicl", "causilo", "tabdpt")

#: Methods whose predictive interval is their own. The order is the drawing
#: order and the legend order.
INTRINSIC = ("tabpfn", "tabicl", "causilo", "tabdpt", "fb_three", "xgboost")

#: No cross-system context is read, so these are flat by construction, and
#: their intervals were attached by this project rather than produced by the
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
#: own figures in S3.3 and S3.4, and on these axes it travels the wrong way
#: and stretches the range the released models are read in. It is in every
#: table here, and the trajectory caption still names it as measured but
#: undrawn -- what is dropped is the line.
NOT_DRAWN = ("constant", "fb_three")

#: The nominal band, as everywhere else in this project.
BAND = (0.80, 0.95)

#: What `width_per_mae` would be for a Gaussian predictive distribution
#: whose error is exactly its own sigma: the 90% interval spans 2*1.645
#: sigma and the MAE of a Gaussian is sqrt(2/pi) sigma. A reference line,
#: not a target -- ln gamma errors are not Gaussian.
GAUSSIAN_WIDTH_PER_MAE = 2 * 1.6449 / np.sqrt(2 / np.pi)

LABEL = {
    "tabpfn": "TabPFN", "tabicl": "TabICL", "causilo": "Causilo",
    "tabdpt": "TabDPT", "fb_three": "toy TFM (thermo prior)",
    "xgboost": "XGBoost", "unifac": "UNIFAC",
    "tabicl_general": "TabICL (control prior)",
    "tabicl_thermo": "TabICL (thermo prior)",
    "nrtl_fit_target": "NRTL fit (k points)", "constant": "constant",
}
INK = "#333333"

#: Methods drawn in the trajectory figure (user, 2026-11-15). The toy TFM
#: and `constant` are measured and kept everywhere else; here they are the
#: two paths that go nowhere, and both sit in the corner the released models
#: travel to, so dropping them is what makes the travel readable. The ladder
#: and trade-off figures still draw them, and the sidecar CSV carries every
#: method with a `drawn_in_figure` column.
TRAJECTORY_INTRINSIC = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost")
TRAJECTORY_FLAT = ("unifac", "nrtl_fit_target")

#: Sizes drawn in the trajectory figure. Six points per path crowd the
#: corner the paths converge on, so this one draws four of the six and says
#: so in its caption; the ladder and trade-off figures, whose x axis *is*
#: the context size, draw all of SIZES. The sidecar CSV carries every size
#: with a `drawn_in_figure` column, so nothing is silently dropped.
TRAJECTORY_SIZES = (50, 200, 1000, 2000)

#: Marker size carries the context size, smallest to largest. Shape is
#: already taken by the method and colour by the same, so size is the only
#: channel left -- and it is the one that survives a legend drawn with a
#: different shape.
_MARKER_SIZES = (6.5, 8.5, 11.0, 13.5)


def run_name(ds: str, n: int) -> str:
    return f"s36n_{ds}_n{n}"


def load(ds: str) -> pd.DataFrame:
    """Every size of one dataset's sweep, or none of it.

    A partial sweep is refused rather than drawn: a path missing its middle
    points still looks like a path, and the saturation reading would be of a
    curve nobody measured.
    """
    frames, missing = [], []
    for n in SIZES:
        path = EVAL_DIR / run_name(ds, n) / "predictions.parquet"
        if not path.exists():
            missing.append(path.parent.name)
            continue
        d = pd.read_parquet(path)
        d["n_requested"] = n
        frames.append(d)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(SIZES)} sizes absent for {ds}, so every "
            "figure would be drawn from a partial sweep:\n  "
            + "\n  ".join(missing)
        )
    return pd.concat(frames, ignore_index=True)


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
            + f" measured and in balance_cells_{ds}.csv, but not drawn: "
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
    """S3.6n's own sweep checks, imported rather than copied.

    `pairing` and `realised` take a DataFrame and are not D2-specific, and
    there must be exactly one definition of "this sweep is paired" -- a
    second copy is a second thing to keep true.
    """
    spec = importlib.util.spec_from_file_location(
        "s36n_report", EXPERIMENTS / "s36n_report.py"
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
                 + " in `balance_cells_{ds}.csv`, but "
                 + ("is" if len(undrawn) == 1 else "are") + " not drawn")
    if absent:
        tail += ("; " + " and ".join(LABEL.get(m, m) for m in absent)
                 + (" is" if len(absent) == 1 else " are")
                 + " absent on this dataset, so the control is weaker than "
                   "on D2")
    if not present:
        return ("No flat line is drawn here: nothing that reads zero "
                "cross-system context survives on this dataset" + tail + ".")
    return (", ".join(LABEL.get(m, m) for m in present)
            + (" reads" if len(present) == 1 else " read")
            + " no cross-system context, so a tilt in "
            + ("it" if len(present) == 1 else "any of them")
            + " would mean this sweep measures something other than context "
              "size (`balance_flatness_{ds}.csv`)" + tail + ".")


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
    m["k"] = [int(t.rsplit("_k", 1)[-1]) for t in m["task"]]
    m["width_per_mae"] = m["interval_width_90_mean"] / m["mae_mean"]
    m["in_band"] = (m["coverage_90_mean"] >= BAND[0]) & (
        m["coverage_90_mean"] <= BAND[1]
    )
    m["uncertainty_source"] = np.where(
        m["method"].isin(FLAT), "attached", "intrinsic"
    )
    # `nll_median` is carried because the mean NLL is dominated by its worst
    # points -- `calibration.median_nll_from_log_prob` exists for exactly
    # this reason -- and on D1 and D3 the two differ by nine orders of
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

    S3.6 reported the crossover against practice as a property of ``k``.
    S3.6n showed on D2 that it is also a property of how much cross-system
    context the model was given, and this is that table for any dataset.

    Practice is `min(unifac, nrtl_fit_target)` at each rung, the same
    definition S3.6 used, so the baseline keeps its strongest form. Neither
    reads a cross-system context, so the reference is one number per rung --
    and where neither can answer at all, as UNIFAC cannot on D3's ionic
    liquids at k = 0, the cell is recorded with `practice_method` empty
    rather than silently dropped.
    """
    rows = []
    for k in RUNGS:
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
        ax.set_xlabel("rows of cross-system context (log)", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)


def trajectory_figure(bal: pd.DataFrame, ds: str):
    """F6's plot with the context axis: MAE against width, 50 -> 2,000 rows."""
    fig, axes = plt.subplots(1, len(RUNGS), figsize=(13.0, 6.6), squeeze=False)
    drawn = bal[
        bal["n_requested"].isin(TRAJECTORY_SIZES)
        & bal["method"].isin((*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT))
    ]
    for ax, k in zip(axes[0], RUNGS, strict=True):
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
            # the same whatever the shape, and the size ramp is spelled out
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
            ax.annotate(LABEL.get(method, method), (xx, yy), fontsize=8,
                        color="#777777", xytext=(9, 0),
                        textcoords="offset points", va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        xlo, xhi = ax.get_xlim(); ax.set_xlim(xlo * 0.9, xhi * 1.45)
        ylo, yhi = ax.get_ylim(); ax.set_ylim(ylo * 0.85, yhi * 1.2)
        ax.set_title("no measurement of the mixture" if k == 0
                     else f"{k} measurements of the mixture", fontsize=11)
        ax.set_xlabel(r"MAE of $\ln\gamma$   (log, lower is better)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5, which="both")
    axes[0][0].set_ylabel(
        "width of the 90% interval   (log, lower is sharper)", fontsize=9
    )
    size_handles = [
        plt.Line2D([], [], marker="o", mfc="white" if i == 0 else "#555555",
                   mec="#555555", mew=1.7 if i == 0 else 1.0, ls="none",
                   ms=_MARKER_SIZES[i],
                   label=f"{n} rows" + (
                       " (start)" if i == 0
                       else " (end of arrow)"
                       if i == len(TRAJECTORY_SIZES) - 1 else ""))
        for i, n in enumerate(TRAJECTORY_SIZES)
    ]
    first = axes[0][0].legend(
        handles=size_handles, loc="upper left", frameon=False, fontsize=8.0,
        labelspacing=0.75, handletextpad=1.0, borderpad=0.2,
        title="one point per context size", title_fontsize=8.5,
    )
    first._legend_box.align = "left"
    axes[0][0].add_artist(first)
    mark_handles = [
        plt.Line2D([], [], marker="o", mfc="none", mec="#c0392b", mew=1.6,
                   ls="none", ms=11, label="coverage below 0.80"),
        plt.Line2D([], [], marker="o", mfc="none", mec="#8e8e8e", mew=1.2,
                   ls="none", ms=11, label="coverage above 0.95"),
    ]
    axes[0][1].legend(handles=mark_handles, loc="lower right", frameon=False,
                      fontsize=8.0)
    # One legend for the methods, in the marker and colour each path is drawn
    # in, so a reader identifies a path without hunting for a label on it.
    # The three instruments are in it too, marked as the single points they
    # are -- `nrtl_fit_target` exists only at k = 2, which a legend harvested
    # from a panel would silently drop.
    method_handles = [
        plt.Line2D([], [], marker=_style(m)[1], color=_color(m), lw=1.6,
                   ms=8, label=LABEL.get(m, m))
        for m in _present(bal, TRAJECTORY_INTRINSIC)
    ] + ([] if not _present(bal, TRAJECTORY_FLAT) else [
        # One entry for both instruments: two identical grey crosses would
        # read as two different things. They are named on the plot, where
        # each is a single point.
        plt.Line2D([], [], marker="x", color="#9aa0a6", mew=2.0, ls="none",
                   ms=9,
                   label=", ".join(LABEL.get(m, m)
                                   for m in _present(bal, TRAJECTORY_FLAT))
                   + " -- read no context, one point each, named on the plot"),
    ])
    fig.legend(handles=method_handles, frameon=False, fontsize=8.5, ncol=4,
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
    fig.suptitle(
        ("Context buys accuracy and sharpness in equal measure -- "
         if even else "Context buys accuracy and sharpness -- ")
        + f"{mae_gain:.0%} off the error and {width_gain:.0%} off the "
        "interval, for the released models only",
        fontsize=12.5,
    )
    # As parts, because several of these sentences are readings and a
    # dataset where nothing leaves the band would be described wrongly by
    # D2's wording.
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
        + balance_name("trajectory", DATASETS[ds][0], RULE)
        + f"_data.csv, end-to-end movement in balance_movement_{ds}.csv."
    )
    fig.tight_layout(rect=(0, 0.26, 1, 0.94))
    fig.text(0.5, 0.015, "\n".join(parts), ha="center", fontsize=7.6,
             color=INK, linespacing=1.5)
    return _save(fig, "trajectory", bal, ds)


def ladder_figure(bal: pd.DataFrame, ds: str):
    """The three axes separately, so coverage has its own panel and its band."""
    metrics = (
        ("mae_mean", "mae_std", r"pooled MAE of $\ln\gamma$", True),
        ("interval_width_90_mean", "interval_width_90_std",
         "width of the 90% interval", True),
        ("coverage_90_mean", "coverage_90_std",
         "coverage of the 90% interval", False),
    )
    # Shared y per column, so the two rungs are read against each other
    # rather than against two different axes.
    fig, axes = plt.subplots(len(RUNGS), len(metrics), figsize=(14.0, 8.2),
                             squeeze=False, sharey="col", sharex=True)
    for r, k in enumerate(RUNGS):
        sub = bal[bal["k"] == k]
        for c, (col, err, label, logy) in enumerate(metrics):
            ax = axes[r][c]
            if col.startswith("coverage"):
                ax.axhspan(*BAND, color="#2e7d32", alpha=0.08, zorder=0)
                ax.axhline(0.90, color="#2e7d32", lw=1.0, ls=(0, (3, 3)),
                           alpha=0.6, zorder=1)
            for method in _present(bal, (*INTRINSIC, *FLAT)):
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
            _panel_axis(ax, bottom=(r == len(RUNGS) - 1))
            if logy:
                ax.set_yscale("log")
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            if r == 0:
                ax.set_title(label, fontsize=10.5)
        axes[r][0].annotate(
            "no measurement of the mixture" if k == 0
            else f"{k} measurements of the mixture",
            xy=(0, 0.5), xycoords="axes fraction", xytext=(-78, 0),
            textcoords="offset points", rotation=90, va="center", ha="center",
            fontsize=10.5, color=INK,
        )
    # Built by hand rather than from one panel: `nrtl_fit_target` exists
    # only at k = 2, so a legend harvested from the top row would omit it.
    handles = [
        plt.Line2D([], [], color=_color(m), lw=2.0 if m in INTRINSIC else 1.3,
                   ls="-" if m in INTRINSIC else (0, (4, 2)),
                   marker=_style(m)[1], ms=4.5, label=LABEL.get(m, m))
        for m in _present(bal, (*INTRINSIC, *FLAT))
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=9,
               loc="lower center", bbox_to_anchor=(0.5, 0.175))

    own = _drawn(bal)
    own = own[own["uncertainty_source"] == "intrinsic"]
    under = own[own["coverage_90_mean"] < BAND[0]]
    over = own[own["coverage_90_mean"] > BAND[1]]
    small = under[under["n_requested"] <= 200]
    # Written as parts rather than one expression: half of what this caption
    # says is a reading of the numbers, and on a dataset where no cell leaves
    # the band the D2 sentences would be false.
    mv = movement(bal)
    frozen_here = mv[mv["method"].isin(_present(bal, FROZEN))]
    halves = (frozen_here["mae_gain"].median(), frozen_here["width_gain"].median())
    fig.suptitle(
        f"Error and width both fall with context -- {halves[0]:.0%} and "
        f"{halves[1]:.0%} for the released models -- "
        + ("and coverage stays in band at every size measured"
           if under.empty and over.empty else
           "and coverage " + ("holds except at the smallest contexts"
                              if len(small) else "misses the band in places")),
        fontsize=12.5,
    )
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
        if ds == "d2" else
        "S3.6n measured this axis on D2 only; this dataset was swept "
        "afterwards, so all three columns are new."
    )
    parts.append("Every value: balance/"
                 + balance_name("ladder", DATASETS[ds][0], RULE) + "_data.csv.")
    fig.tight_layout(rect=(0, 0.23, 1, 0.94))
    fig.text(0.5, 0.012, "\n".join(parts), ha="center", fontsize=7.6,
             color=INK, linespacing=1.5)
    return _save(fig, "ladder", bal, ds)


def tradeoff_figure(bal: pd.DataFrame, ds: str):
    """Is the sharpening earned? NLL prices it; width-per-MAE times it.

    **One rung per row, as the ladder figure does.** The first version drew
    both rungs in one panel and separated them by line style, which put two
    lines of the same colour on every method and made the instruments --
    already thin -- indistinguishable from a k = 2 line. A reader could not
    answer "which of these is k = 0" by looking, which is the only question
    the encoding existed to answer.
    """
    panels = (
        ("nll_mean", "negative log-likelihood", 
         "accuracy and sharpness priced together  (lower is better)"),
        ("width_per_mae", "width of the 90% interval, in MAEs",
         "how many of its own errors wide the interval is"),
    )
    fig, axes = plt.subplots(len(RUNGS), len(panels), figsize=(13.0, 8.4),
                             squeeze=False, sharex=True, sharey="col")
    for r, k in enumerate(RUNGS):
        sub = bal[bal["k"] == k]
        for c, (col, ylabel, title) in enumerate(panels):
            ax = axes[r][c]
            for method in _present(bal, (*INTRINSIC, *FLAT)):
                g = sub[sub["method"] == method].sort_values("n_requested")
                if g.empty:
                    continue
                flat = method in FLAT
                colour, (ls, marker) = _color(method), _style(method)
                ax.plot(g["n_requested"], g[col], marker=marker, ms=4.5,
                        color=colour, lw=2.0 if not flat else 1.3,
                        ls="-" if not flat else (0, (4, 2)),
                        alpha=1.0 if not flat else 0.7, zorder=3,
                        label=LABEL.get(method, method)
                        if (r == 0 and c == 0) else None)
            if col == "width_per_mae":
                ax.axhline(GAUSSIAN_WIDTH_PER_MAE, color="#9aa0a6", lw=1.0,
                           ls=(0, (3, 3)), zorder=1)
                if r == 0:
                    ax.annotate(f"Gaussian: {GAUSSIAN_WIDTH_PER_MAE:.2f}",
                                xy=(SIZES[-1], GAUSSIAN_WIDTH_PER_MAE),
                                xytext=(-6, 5), textcoords="offset points",
                                ha="right", fontsize=7.5, color="#777777")
            else:
                # One cell is NLL 20.5 on D2 and 1e10 on D1, and the rest
                # live inside a couple of units. A linear axis renders that
                # as flat lines and one spike; symlog keeps the outlier on
                # the page and the body legible, and NLL goes negative so a
                # plain log axis is not available.
                ax.set_yscale("symlog", linthresh=1.0)
                ax.axhline(0.0, color="#cccccc", lw=0.8, zorder=1)
            _panel_axis(ax, bottom=(r == len(RUNGS) - 1))
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            else:
                ax.set_ylabel(ylabel, fontsize=9)
            if r == 0:
                ax.set_title(title, fontsize=10.5)
        axes[r][0].annotate(
            "no measurement of the mixture" if k == 0
            else f"{k} measurements of the mixture",
            xy=(0, 0.5), xycoords="axes fraction", xytext=(-84, 0),
            textcoords="offset points", rotation=90, va="center", ha="center",
            fontsize=10.5, color=INK,
        )

    handles = [
        plt.Line2D([], [], color=_color(m), lw=2.0 if m in INTRINSIC else 1.3,
                   ls="-" if m in INTRINSIC else (0, (4, 2)),
                   marker=_style(m)[1], ms=4.5, label=LABEL.get(m, m))
        for m in _present(bal, (*INTRINSIC, *FLAT))
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=8,
               loc="lower center", bbox_to_anchor=(0.5, 0.185))

    own = _drawn(bal)
    own = own[own["uncertainty_source"] == "intrinsic"]
    worst = own.sort_values("nll_mean").iloc[-1]
    ratio = own["width_per_mae"]
    mv = movement(bal)
    mv = mv[mv["uncertainty_source"] == "intrinsic"]
    frozen = mv[mv["method"].isin(FROZEN)]
    nll_lo, nll_hi = float(own["nll_mean"].min()), float(own["nll_mean"].max())
    fig.suptitle(
        "NLL sees what coverage cannot: the worst cell of the sweep is "
        + ("inside the band and still wrong in the tails by orders of "
           "magnitude" if bool(worst.in_band) else
           "both outside the band and far worse in NLL than coverage shows"),
        fontsize=12.5,
    )
    parts = [
        f"{DATASETS[ds][1]} held-out pairs, three seeds. One row per rung: "
        "the upper panels have no measurement of the target mixture, the "
        f"lower have {RUNGS[1]}. "
        + (f"The {len(_present(bal, FLAT))} instruments, which read no "
           "context, are the thin dashed lines in both rows. "
           if _present(bal, FLAT) else
           "This dataset has no no-context method to draw as an instrument. ")
        + "The left axis is symlog, linear inside +/-1: the cells span "
        f"{nll_lo:.3g} to {nll_hi:.3g}.",
        "Left: NLL cannot be bought with width -- a model that widens to "
        "cover pays for it here. The worst cell is "
        f"{LABEL.get(worst.method, worst.method)} at {int(worst.n_requested)} "
        f"rows and k = {int(worst.k)}: NLL {worst.nll_mean:.3g} while its 90% "
        f"interval covers {worst.coverage_90_mean:.3f}, which is "
        + ("inside" if bool(worst.in_band) else "outside")
        + " the band. Coverage counts how often it is wrong, NLL counts how "
          "badly, and only the second notices a confident outlier.",
        "Right: width divided by the method's own MAE. It stays between "
        f"{ratio.min():.1f} and {ratio.max():.1f} across a "
        f"{SIZES[-1] // SIZES[0]}x change in context -- the interval tracks "
        "the error rather than racing ahead of it. Over the sweep the "
        f"released models shed {frozen['mae_gain'].median():.1%} of their "
        f"error and {frozen['width_gain'].median():.1%} of their width. The "
        f"grey reference is {GAUSSIAN_WIDTH_PER_MAE:.2f}, the ratio a "
        "Gaussian gives: its 90% interval spans 3.29 sigma and its MAE is "
        "0.80 sigma.",
        _undrawn_note(bal, ds),
        "Every value: balance/"
        + balance_name("tradeoff", DATASETS[ds][0], RULE)
        + f"_data.csv; end-to-end movement: balance_movement_{ds}.csv.",
    ]
    fig.tight_layout(rect=(0, 0.25, 1, 0.94))
    fig.text(0.5, 0.013, "\n".join(parts), ha="center", fontsize=7.6,
             color=INK, linespacing=1.5)
    return _save(fig, "tradeoff", bal, ds)


def _save(fig, kind: str, bal: pd.DataFrame, ds: str):
    """Write the figure and the sidecar of exactly what it was drawn from.

    The sidecar keeps every measured size whatever the figure draws, with
    `drawn_in_figure` saying which ones reached the page. A figure that
    shows four of six sizes without saying so reads as a sweep of four.
    """
    name = balance_name(kind, DATASETS[ds][0], RULE)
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


#: The k axis, as S3.6 measured it, read from its committed tables rather
#: than recomputed: `s36_learning_curve.csv` is the curve F4 draws and
#: `s36_vs_practice.csv` carries the envelope it is drawn against.
S36_CURVE = REPO_ROOT / "reports" / "tables" / "s36_learning_curve.csv"
S36_PRACTICE = REPO_ROOT / "reports" / "tables" / "s36_vs_practice.csv"

#: The rung the context panel holds fixed. k = 2 is where S3.6 puts D2's
#: crossover, so it is the rung at which "how much context does this need"
#: is a live question rather than a hypothetical.
PRACTICE_K = 2

#: Drawn on both axes, in F4's order. `tabicl_general` and `tabicl_thermo`
#: are **absent from the lower row**: the S3.6n configs carry no
#: `--model-path`, so the two S3.4 checkpoints were never run on this axis.
#: The caption says so rather than letting two lines disappear between rows.
PRACTICE_METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost")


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
    out["k"] = [int(t.rsplit("_k", 1)[-1]) for t in out["task"]]
    return out


def practice_two_axes_figure(contexts: dict[str, pd.DataFrame]):
    """F4's learning curves beside the same curves against context size.

    F4 asks what a measurement of the target mixture buys. The sweep in this
    file asks what a row of *another* mixture buys. They are the two things a
    practitioner can actually supply, and until now they were in different
    figures with different statistics, so the exchange rate between them
    could not be read.

    **The two rows are not paired and must not be read as one experiment.**
    The upper row is S3.6's ladder -- its own runs, its own held-out
    partition, 50 query systems per seed at a fixed 1,000-row context. The
    lower row is S3.6n's sweep, a different partition and a different
    eligibility floor. What carries across is the statistic (median
    per-system MAE, mean over seeds) and the practice baseline's definition,
    not the sample.
    """
    if not S36_CURVE.exists() or not S36_PRACTICE.exists():
        return None
    lc = pd.read_csv(S36_CURVE)
    vp = pd.read_csv(S36_PRACTICE)
    order = [ds for ds in ("d1", "d2", "d3") if ds in contexts]
    if not order:
        return None

    fig, axes = plt.subplots(2, len(order), figsize=(4.9 * len(order), 8.6),
                             squeeze=False)
    rows_k, rows_n = [], []
    for c, ds in enumerate(order):
        # -- upper: the k axis, S3.6's own numbers ------------------------- #
        ax = axes[0][c]
        g = lc[lc["dataset"] == ds]
        ks = sorted(g["k"].unique())
        xs = {k: i for i, k in enumerate(ks)}   # evenly spaced, as F4 draws it
        for method in _present_names(g["method"], PRACTICE_METHODS):
            m = g[g["method"] == method].sort_values("k")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            x = [xs[k] for k in m["k"]]
            ax.plot(x, m["median_mae_mean"], marker=marker, ms=5, lw=1.9,
                    ls=ls, color=colour, zorder=3,
                    label=LABEL.get(method, method) if c == 0 else None)
        prac = (vp[vp["dataset"] == ds]
                .groupby("k", as_index=False)["practice_median_mae"].min())
        ax.plot([xs[k] for k in prac["k"]], prac["practice_median_mae"], "-",
                color="#1a1a1a", lw=2.4, zorder=4,
                label="practice = min(UNIFAC, k-point NRTL)" if c == 0 else None)
        ax.set_xticks(list(xs.values())); ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("k measurements on the target system", fontsize=9)
        ax.set_title(f"{DATASETS[ds][1]} - what a measurement buys", fontsize=10.5)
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
        # Practice reads no context, so its line here is flat by construction.
        prac_n = cur[cur["method"].isin(("unifac", "nrtl_fit_target"))]
        if len(prac_n):
            best = (prac_n.groupby("n_requested", as_index=False)
                    ["median_mae_mean"].min())
            ax.plot(best["n_requested"], best["median_mae_mean"], "-",
                    color="#1a1a1a", lw=2.4, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(SIZES); ax.set_xticklabels([str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("rows of cross-system context (log)", fontsize=9)
        ax.set_title(f"{DATASETS[ds][1]} - what another mixture buys "
                     f"(k = {PRACTICE_K})", fontsize=10.5)
        rows_n.append(cur.assign(dataset=ds))

        for ax in (axes[0][c], axes[1][c]):
            ax.set_yscale("log")
            ax.grid(alpha=0.25, lw=0.5, which="both")
            if c == 0:
                ax.set_ylabel(r"median per-system MAE of $\ln\gamma$  (log)",
                              fontsize=9)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.2, ncol=6,
               loc="lower center", bbox_to_anchor=(0.5, 0.115))
    fig.suptitle(
        "The two things a practitioner can supply: measurements of the "
        "mixture, and measurements of other mixtures", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.2, 1, 0.95))
    k_frame = pd.concat(rows_k, ignore_index=True)
    n_frame = pd.concat(rows_n, ignore_index=True)
    # In the table, not on the page. `s36_learning_curve.csv` carries this
    # project's own three proposals as well as the released models; this
    # figure is about what a practitioner can buy with measurements, and the
    # proposals have their own figures in S3.4 and S3.6.
    undrawn = sorted(set(k_frame["method"]) - set(PRACTICE_METHODS)
                     - {"unifac", "nrtl_fit_target"})
    fig.text(
        0.5, 0.015,
        "Upper row: S3.6's ladder, redrawn from `s36_learning_curve.csv` "
        "against the envelope in `s36_vs_practice.csv`. Lower row: S3.6n's "
        f"context sweep at k = {PRACTICE_K}, from this file's runs. Both use "
        "the same statistic -- per-system MAE, median over systems, mean over "
        "seeds -- so the two axes can be read against each other.\n"
        "They are not one experiment. The rows come from different runs "
        "with different held-out partitions and different eligibility floors, "
        "and the upper row holds the context at 1,000 rows while the lower "
        "holds k fixed. What transfers is the statistic and the baseline's "
        "definition, not the sample.\n"
        + (", ".join(LABEL.get(m, m) for m in undrawn)
           + (" is" if len(undrawn) == 1 else " are")
           + " in `s36_learning_curve.csv` and not drawn here: this panel "
             "carries the released models against the practice they have to "
             "beat. The `constant` floor and this project's own proposals "
             "have their own figures.\n" if undrawn else "")
        + "The black line is practice at each rung, `min(UNIFAC, k-point "
        "NRTL)`; in the lower row it is flat by construction, because "
        "neither half of practice reads a cross-system context. Values: "
        "balance/" + balance_name("practice", "d123", "kcontext")
        + "_{k,context}.csv.",
        ha="center", fontsize=7.6, color=INK, linespacing=1.5)

    name = balance_name("practice", "d123", "kcontext")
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


def report(ds: str, pred: pd.DataFrame | None = None) -> int:
    """Tables and three figures for one dataset. Returns figures written.

    The sweep is checked before it is drawn. A context curve whose points
    are different *systems* measures its own sampling noise -- S2.6 put that
    at 0.045 in MAE, larger than most of what this figure reads -- so an
    unpaired sweep is refused rather than captioned.
    """
    pred = load(ds) if pred is None else pred
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    s36n = _s36n()

    pair = s36n.pairing(pred)
    pair.to_csv(BALANCE_TABLE_DIR / f"balance_pairing_{ds}.csv", index=False)
    if not bool(pair["identical"].all()):
        raise SystemExit(
            f"{ds}: the sweep is not paired -- the context sizes scored "
            "different systems, so the curve would be sampling noise. See "
            f"balance_pairing_{ds}.csv"
        )
    real = s36n.realised(pred)
    real.to_csv(BALANCE_TABLE_DIR / f"balance_realised_{ds}.csv", index=False)

    bal = balance(pred)
    bal.to_csv(BALANCE_TABLE_DIR / f"balance_cells_{ds}.csv", index=False)

    flat = _flat_check(bal)
    flat.to_csv(BALANCE_TABLE_DIR / f"balance_flatness_{ds}.csv", index=False)
    print(f"\n== {DATASETS[ds][1]} ==")
    print("-- the instruments on the uncertainty axes (must be flat)")
    print(flat.round(5).to_string(index=False) if len(flat)
          else f"   none: {DATASETS[ds][1]} has no method that reads no context")

    cross = crossover(bal)
    cross.to_csv(BALANCE_TABLE_DIR / f"balance_crossover_{ds}.csv", index=False)
    print("\n-- smallest context that beats current practice")
    print(cross.round(4).to_string(index=False))

    mv = movement(bal)
    mv.to_csv(BALANCE_TABLE_DIR / f"balance_movement_{ds}.csv", index=False)
    for k in RUNGS:
        print(f"\n-- k = {k}: what {SIZES[0]} -> {SIZES[-1]} context rows bought")
        print(mv[mv["k"] == k][
            ["method", "mae_at_min", "mae_at_max", "mae_gain",
             "width_at_min", "width_at_max", "width_gain",
             "coverage_min", "coverage_max", "n_sizes_in_band",
             "nll_at_min", "nll_at_max"]
        ].round(4).to_string(index=False))

    written = 0
    for fn in (trajectory_figure, ladder_figure, tradeoff_figure):
        print(f"wrote figure {fn(bal, ds)}")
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
             "skipping it. Use this once D1 and D3 have been run, so a "
             "missing directory is an error rather than a quiet omission.",
    )
    args = ap.parse_args(argv)

    drawn, skipped = 0, []
    contexts: dict[str, pd.DataFrame] = {}
    for ds in args.dataset:
        try:
            contexts[ds] = load(ds)
            drawn += report(ds, contexts[ds])
        except FileNotFoundError as exc:
            if args.require:
                raise SystemExit(str(exc)) from exc
            skipped.append(f"{ds}: {str(exc).splitlines()[0]}")
    two = practice_two_axes_figure(contexts) if contexts else None
    if two is not None:
        print(f"\nwrote figure {two}")
        drawn += 1
    elif contexts:
        print("\n(no two-axis figure: s36_learning_curve.csv is absent -- "
              "run experiments/s36_report.py where S3.6's results are)")

    for line in skipped:
        print(f"\nskipped {line}")
    if not drawn:
        raise SystemExit("no dataset had a complete sweep; nothing drawn")
    print(f"\nwrote {drawn} figures to {BALANCE_FIGURE_DIR}")
    print(f"and their tables to {BALANCE_TABLE_DIR}")


if __name__ == "__main__":
    main()
