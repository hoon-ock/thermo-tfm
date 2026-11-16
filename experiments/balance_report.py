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

#: The S3.6n sweep: D2, held-out pairs, three seeds, k = 0 and k = 2.
SIZES = (50, 100, 200, 500, 1000, 2000)
SPLIT = "d2_thermoml"
RULE = "spread"
RUNGS = (0, 2)

#: The four released models, which are what the sweep is a statement about.
FROZEN = ("tabpfn", "tabicl", "causilo", "tabdpt")

#: Methods whose predictive interval is their own. The order is the drawing
#: order and the legend order.
INTRINSIC = ("tabpfn", "tabicl", "causilo", "tabdpt", "fb_three", "xgboost")

#: No cross-system context is read, so these are flat by construction, and
#: their intervals were attached by this project rather than produced by the
#: method (`stage1_calibration_band.csv`). Instruments, not contestants.
FLAT = ("unifac", "nrtl_fit_target", "constant")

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


def load() -> pd.DataFrame:
    """Every size of the sweep, or none of it."""
    frames, missing = [], []
    for n in SIZES:
        path = EVAL_DIR / f"s36n_d2_n{n}" / "predictions.parquet"
        if not path.exists():
            missing.append(path.parent.name)
            continue
        d = pd.read_parquet(path)
        d["n_requested"] = n
        frames.append(d)
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(SIZES)} sizes absent, so every figure "
            "would be drawn from a partial sweep:\n  " + "\n  ".join(missing)
        )
    return pd.concat(frames, ignore_index=True)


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
    cols = ["split", "k", "task", "method", "uncertainty_source", "n_requested",
            "mae_mean", "mae_std", "interval_width_90_mean",
            "interval_width_90_std", "coverage_90_mean", "coverage_90_std",
            "nll_mean", "nll_std", "width_per_mae", "in_band", "n_seeds"]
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


def trajectory_figure(bal: pd.DataFrame):
    """F6's plot with the context axis: MAE against width, 50 -> 2,000 rows."""
    fig, axes = plt.subplots(1, len(RUNGS), figsize=(13.0, 6.6), squeeze=False)
    drawn = bal[
        bal["n_requested"].isin(TRAJECTORY_SIZES)
        & bal["method"].isin((*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT))
    ]
    for ax, k in zip(axes[0], RUNGS, strict=True):
        sub = drawn[drawn["k"] == k]
        for method in TRAJECTORY_INTRINSIC:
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
        for method in TRAJECTORY_FLAT:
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
        for m in TRAJECTORY_INTRINSIC
    ] + [
        # One entry for both instruments: two identical grey crosses would
        # read as two different things. They are named on the plot, where
        # each is a single point.
        plt.Line2D([], [], marker="x", color="#9aa0a6", mew=2.0, ls="none",
                   ms=9,
                   label=", ".join(LABEL.get(m, m) for m in TRAJECTORY_FLAT)
                   + " -- read no context, one point each, named on the plot"),
    ]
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
    absent = [m for m in (*INTRINSIC, *FLAT)
              if m not in (*TRAJECTORY_INTRINSIC, *TRAJECTORY_FLAT)]
    fig.suptitle(
        f"Context buys accuracy and sharpness in equal measure -- "
        f"{frozen['mae_gain'].median():.0%} off the error and "
        f"{frozen['width_gain'].median():.0%} off the interval, for the "
        "released models only",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0.26, 1, 0.94))
    fig.text(
        0.5, 0.015,
        "D2 held-out pairs, three seeds. One path per method, one point per "
        "context size drawn, and the marker grows with the context.\n"
        f"The hollow marker is the smallest context "
        f"({TRAJECTORY_SIZES[0]} rows), each step along the path is the next "
        f"size drawn, and the arrow ends on {TRAJECTORY_SIZES[-1]} rows. "
        "Shape and colour are the method, as in the legend below.\n"
        f"{len(TRAJECTORY_SIZES)} of the {len(SIZES)} measured sizes are "
        "drawn -- "
        + ", ".join(str(n) for n in TRAJECTORY_SIZES)
        + " -- and "
        + " and ".join(LABEL.get(m, m) for m in absent)
        + " are measured but not drawn, both being paths that go nowhere in "
        "the corner the released models travel to. The ladder figure draws "
        "every size and every method, and so does the sidecar CSV, flagged "
        "`drawn_in_figure`.\n"
        "This is F6's plot with the path reading context size instead of "
        "measurements of the mixture.\n"
        "The four released models travel down and to the left by almost the "
        "same factor on both axes, so the interval narrows with the error "
        "rather than in place of it. The one other learned method drawn does "
        "not travel: "
        + "; ".join(
            LABEL.get(m, m) + " "
            + " and ".join(
                f"{r.mae_at_min:.3f} -> {r.mae_at_max:.3f} at k = {int(r.k)}"
                for r in stuck[stuck["method"] == m].sort_values("k").itertuples()
            )
            for m in sorted(set(stuck["method"]))
        )
        + " (MAE).\n"
        f"{inband} of {cells} cells where the method supplies its own "
        "interval are inside the nominal 0.80-0.95 band. A red ring is a "
        "point below it, which is overconfidence and misleads; a grey ring "
        "is a point above it, which is conservative. The rings are not "
        "spread evenly over the axis, and that is the point of drawing "
        "it -- the red ones sit at the small-context end.\n"
        "UNIFAC and the k-point NRTL fit read no cross-system context, so "
        "each is one point; their intervals were attached by this project, "
        "not produced by the method (`stage1_calibration_band.csv`), and "
        "neither is counted above. Every value: "
        "balance/balance_trajectory_d2_spread_data.csv, end-to-end movement "
        "in balance_movement.csv.",
        ha="center", fontsize=7.6, color=INK, linespacing=1.5,
    )
    return _save(fig, "trajectory", bal)


def ladder_figure(bal: pd.DataFrame):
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
            for method in (*INTRINSIC, *FLAT):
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
        for m in (*INTRINSIC, *FLAT)
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=9,
               loc="lower center", bbox_to_anchor=(0.5, 0.135))

    own = bal[bal["uncertainty_source"] == "intrinsic"]
    under = own[own["coverage_90_mean"] < BAND[0]]
    over = own[own["coverage_90_mean"] > BAND[1]]
    small = under[under["n_requested"] <= 200]
    fig.suptitle(
        "Error and width both halve with context, and coverage survives it "
        "-- except at the smallest contexts, and there only for the two "
        "methods the context does not help",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0.18, 1, 0.94))
    fig.text(
        0.5, 0.012,
        "D2 held-out pairs, three seeds. Dashed lines are the instruments: "
        "UNIFAC, the k-point NRTL fit and `constant` read no cross-system "
        "context, so a tilt in any of them would mean this sweep measures "
        "something other than context size (`balance_flatness.csv`, and "
        "`s36n_flatness.csv` for the left column).\n"
        "The band is the nominal 0.80-0.95, the dashed line the 0.90 the "
        f"interval claims. Of {len(own)} cells with an interval of the "
        f"method's own, {len(under)} fall below the band and {len(over)} "
        f"above it. {len(small)} of the {len(under)} below are at "
        f"{SIZES[0]}-200 rows, and they belong to "
        + " and ".join(
            sorted({LABEL.get(m, m) for m in under["method"]})
        )
        + " -- the two methods whose error barely moves across the sweep. "
        "The misses above the band are released models at k = 2 covering "
        "0.95-0.97, which is conservative, not misleading.\n"
        "So F6's reading -- every method is in band, coverage ranks nothing "
        "-- is itself conditional on the context it was measured at. At "
        f"{SIZES[0]} rows coverage does separate the methods, and it "
        "separates them the same way error does.\n"
        "The left column is `s36n_curve.csv` redrawn; the other two are the "
        "half of those runs that was never read. Every value: "
        "balance/balance_ladder_d2_spread_data.csv.",
        ha="center", fontsize=7.6, color=INK, linespacing=1.5,
    )
    return _save(fig, "ladder", bal)


def tradeoff_figure(bal: pd.DataFrame):
    """Is the sharpening earned? NLL prices it; width-per-MAE times it."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0), squeeze=False)
    panels = (
        ("nll_mean", "negative log-likelihood   (lower is better)",
         "accuracy and sharpness priced together"),
        ("width_per_mae", "width of the 90% interval, in MAEs",
         "how many of its own errors wide the interval is"),
    )
    for ax, (col, ylabel, title) in zip(axes[0], panels, strict=True):
        for method in (*INTRINSIC, *FLAT):
            for k in RUNGS:
                g = bal[(bal["method"] == method) & (bal["k"] == k)]
                g = g.sort_values("n_requested")
                if g.empty:
                    continue
                flat = method in FLAT
                colour, (_ls, marker) = _color(method), _style(method)
                ax.plot(g["n_requested"], g[col], marker=marker, ms=4.5,
                        color=colour, lw=2.0 if not flat else 1.3,
                        ls="-" if k == 0 else (0, (5, 2)),
                        alpha=(1.0 if not flat else 0.6) * (1.0 if k == 0 else 0.8),
                        zorder=3)
        if col == "width_per_mae":
            ax.axhline(GAUSSIAN_WIDTH_PER_MAE, color="#9aa0a6", lw=1.0,
                       ls=(0, (3, 3)), zorder=1)
            ax.annotate(f"Gaussian: {GAUSSIAN_WIDTH_PER_MAE:.2f}",
                        xy=(SIZES[-1], GAUSSIAN_WIDTH_PER_MAE),
                        xytext=(-6, 5), textcoords="offset points", ha="right",
                        fontsize=7.5, color="#777777")
        else:
            # One cell is NLL 20.5 and the rest live in [-1.6, 4.5]. A linear
            # axis renders that as five flat lines and one spike, which hides
            # the thing the panel is for; symlog keeps the outlier on the
            # page and the body legible, and NLL goes negative so a plain
            # log axis is not available.
            ax.set_yscale("symlog", linthresh=1.0)
            ax.axhline(0.0, color="#cccccc", lw=0.8, zorder=1)
        _panel_axis(ax)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10.5)
    handles = [
        plt.Line2D([], [], color=_color(m), lw=2.0 if m in INTRINSIC else 1.3,
                   ls="-" if m in INTRINSIC else (0, (4, 2)),
                   marker=_style(m)[1], ms=4.5, label=LABEL.get(m, m))
        for m in (*INTRINSIC, *FLAT)
    ] + [
        plt.Line2D([], [], color="#555555", lw=1.6, ls="-",
                   label="no measurement of the mixture"),
        plt.Line2D([], [], color="#555555", lw=1.6, ls=(0, (5, 2)),
                   label=f"{RUNGS[1]} measurements of the mixture"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.0, ncol=6,
               loc="lower center", bbox_to_anchor=(0.5, 0.185))

    own = bal[bal["uncertainty_source"] == "intrinsic"]
    worst = own.sort_values("nll_mean").iloc[-1]
    ratio = own["width_per_mae"]
    mv = movement(bal)
    mv = mv[mv["uncertainty_source"] == "intrinsic"]
    frozen = mv[mv["method"].isin(FROZEN)]
    fig.suptitle(
        "NLL sees what coverage cannot: the small-context intervals are in "
        "band and still catastrophically wrong in the tails",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0.26, 1, 0.93))
    fig.text(
        0.5, 0.013,
        "D2 held-out pairs, three seeds. Solid is no measurement of the "
        "mixture, dashed is two. The three instruments, which read no "
        "context, are drawn dashed-thin in both rungs. The left axis is "
        "symlog, linear inside +/-1: one cell is NLL 20.5 and the rest sit "
        "in [-1.6, 4.5].\n"
        "Left: NLL cannot be bought with width -- a model that widens to "
        "cover pays for it here. The worst cell of the sweep is "
        f"{LABEL.get(worst.method, worst.method)} at {int(worst.n_requested)} "
        f"rows and k = {int(worst.k)}: NLL {worst.nll_mean:.1f} while its "
        f"90% interval covers {worst.coverage_90_mean:.3f}, which is inside "
        "the band. Coverage counts how often it is wrong, NLL counts how "
        "badly, and only the second notices a confident outlier.\n"
        "Right: width divided by the method's own MAE. It stays between "
        f"{ratio.min():.1f} and {ratio.max():.1f} across a 40x change in "
        "context -- the interval tracks the error rather than racing ahead "
        f"of it. Over the sweep the released models shed "
        f"{frozen['mae_gain'].median():.1%} of their error and "
        f"{frozen['width_gain'].median():.1%} of their width, which is the "
        f"same number twice. The grey reference is "
        f"{GAUSSIAN_WIDTH_PER_MAE:.2f}, the ratio a Gaussian gives: its 90% "
        "interval spans 3.29 sigma and its MAE is 0.80 sigma.\n"
        "Every value: balance/balance_tradeoff_d2_spread_data.csv; "
        "end-to-end movement: balance_movement.csv.",
        ha="center", fontsize=7.6, color=INK, linespacing=1.5,
    )
    return _save(fig, "tradeoff", bal)


def _save(fig, kind: str, bal: pd.DataFrame):
    """Write the figure and the sidecar of exactly what it was drawn from.

    The sidecar keeps every measured size whatever the figure draws, with
    `drawn_in_figure` saying which ones reached the page. A figure that
    shows four of six sizes without saying so reads as a sweep of four.
    """
    name = balance_name(kind, SPLIT, RULE)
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


def main() -> None:
    bal = balance(load())
    BALANCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    bal.to_csv(BALANCE_TABLE_DIR / "balance_cells.csv", index=False)

    flat = _flat_check(bal)
    flat.to_csv(BALANCE_TABLE_DIR / "balance_flatness.csv", index=False)
    print("-- the instruments on the uncertainty axes (must be flat)")
    print(flat.round(5).to_string(index=False))

    mv = movement(bal)
    mv.to_csv(BALANCE_TABLE_DIR / "balance_movement.csv", index=False)
    for k in RUNGS:
        print(f"\n-- k = {k}: what {SIZES[0]} -> {SIZES[-1]} context rows bought")
        print(mv[mv["k"] == k][
            ["method", "mae_at_min", "mae_at_max", "mae_gain",
             "width_at_min", "width_at_max", "width_gain",
             "coverage_min", "coverage_max", "n_sizes_in_band",
             "nll_at_min", "nll_at_max"]
        ].round(4).to_string(index=False))

    for fn in (trajectory_figure, ladder_figure, tradeoff_figure):
        print(f"\nwrote figure {fn(bal)}")
    print(f"wrote 3 tables to {BALANCE_TABLE_DIR}")


if __name__ == "__main__":
    main()
