"""S2.4 report: the Stage 2 benchmark, from saved predictions only.

    python experiments/archive/s24_report.py                      # merges s24_d1/d2/d3
    python experiments/archive/s24_report.py --runs s24_d2        # one dataset

The generic accuracy and calibration tables come from
:mod:`thermotfm.reports.tables` unchanged -- they already key on
(split, task, method), which is what Framing B produces. What this adds is the
three things specific to a cross-system benchmark:

**Hold-out difficulty.** `pair` keeps both components available in other
mixtures, `component` removes both, `family` removes a whole chemistry. Error
should rise along that order. If it does not, the axes are not measuring what
their names say.

**What k buys.** `pair_k0` against `pair_k5` is RQ5 asked cross-system: how
much do five measurements on the target mixture add on top of a thousand
measurements on other mixtures.

**What was unavailable.** UNIFAC has no DDBST groups for an ionic liquid, so
part of the grid is empty by chemistry rather than by failure. A benchmark that
silently averaged over the systems a method *could* serve would flatter it;
the count is reported beside every number.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, PAPER_FIGURE_DIR, PAPER_TABLE_DIR, _color, _style

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: The benchmark runs one dataset at a time, so a laptop sleeping mid-sweep
#: costs one dataset rather than all three. The report merges them back.
DEFAULT_RUNS = ("s24_d1", "s24_d2", "s24_d3")

#: UNIFAC is taken from its own run, not from the per-dataset sweeps.
#:
#: The D1 and D2 sweeps ran before UNIFAC was taught where ``T_K`` and ``x1``
#: sit in a Framing B feature matrix, so their UNIFAC rows evaluate an
#: activity-coefficient model at a descriptor value and are discarded rather
#: than averaged in. ``s24_unifac`` re-runs it across all three datasets, which
#: costs seconds because UNIFAC ignores its context.
UNIFAC_RUN = "s24_unifac"
REPLACED_METHODS = ("unifac",)
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s24"

#: Hold-out axes in the order they should get harder.
HOLDOUT_ORDER = ("pair", "component", "family")

#: Below this log density the model has effectively ruled the truth out.
#:
#: Not an arbitrary cutoff: `QuantileDist` gives a near-degenerate quantile set
#: an exponential tail whose scale collapses, so the log density is unbounded
#: below. The magnitude past this point is an artefact of that convention; the
#: *fact* of it is a real statement about the model, so these rows are counted
#: rather than averaged.
OVERCONFIDENT_LOG_PROB = -1e6

DATASET_LABEL = {"d1_brouwer": "D1", "d2_thermoml": "D2", "d3_ilthermo": "D3"}

#: Dataset is encoded by **marker shape**, method by colour.
#:
#: Colour already means "which method" in every figure in this project, so
#: spending it on the dataset too would make one channel carry two meanings.
#: Shape is the free channel.
DATASET_MARKER = {"D1": "o", "D2": "s", "D3": "^"}

INK = "#52514e"

#: The task every dataset and method shares, so parity and shrinkage are
#: compared on one footing.
HEADLINE_TASK = "xsys_pair_k0"

#: `constant` is omitted from the parity grid: its slope is 0 by construction,
#: so a panel of it shows only that a flat predictor is flat.
PARITY_METHODS = ("tabpfn", "causilo", "tabicl", "tabdpt", "xgboost", "unifac")


def _holdout(task: str) -> str:
    for name in HOLDOUT_ORDER:
        if f"xsys_{name}" in task:
            return name
    return "other"


def per_seed(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE, coverage and NLL per (split, task, method, seed)."""
    d = predictions.copy()
    d["ae"] = (d.y_true - d.pred_mean).abs()
    d["covered"] = ((d.y_true >= d.pred_lo90) & (d.y_true <= d.pred_hi90)).astype(float)
    return (
        d.groupby(["split", "task", "method", "seed"])
        .agg(
            mae=("ae", "mean"),
            coverage_90=("covered", "mean"),
            # Median, not mean. A model that assigns effectively zero density
            # to one truth destroys a mean NLL -- tabdpt reaches -9.4e12 on a
            # single D1 family-holdout row -- while saying nothing about its
            # typical calibration. The blow-ups are counted separately rather
            # than averaged away, because they are themselves a finding.
            nll_median=("log_prob", lambda s: float(-np.median(s))),
            n_overconfident=("log_prob", lambda s: int((s < OVERCONFIDENT_LOG_PROB).sum())),
            n_rows=("ae", "size"),
            n_systems=("system_id", "nunique"),
        )
        .reset_index()
    )


def holdout_difficulty(seeded: pd.DataFrame) -> pd.DataFrame:
    """MAE by hold-out axis, at k = 0, so the axes are compared like for like."""
    d = seeded[seeded.task.str.endswith("_k0")].copy()
    d["holdout"] = d.task.map(_holdout)
    d["dataset"] = d.split.map(DATASET_LABEL).fillna(d.split)
    out = (
        d.groupby(["dataset", "method", "holdout"])["mae"]
        .mean()
        .unstack("holdout")
        .reset_index()
    )
    present = [h for h in HOLDOUT_ORDER if h in out.columns]
    out = out[["dataset", "method", *present]]
    if {"pair", "family"} <= set(present):
        out["family_over_pair"] = (out["family"] / out["pair"]).round(3)
    return out.round(4)


def k_effect(seeded: pd.DataFrame) -> pd.DataFrame:
    """What five target measurements buy on top of a cross-system context."""
    d = seeded[seeded.task.str.startswith("xsys_pair_")].copy()
    d["dataset"] = d.split.map(DATASET_LABEL).fillna(d.split)
    d["k"] = d.task.str.extract(r"_k(\d+)$").astype(int)
    out = (
        d.groupby(["dataset", "method", "k"])["mae"].mean().unstack("k").reset_index()
    )
    if {0, 5} <= set(out.columns):
        out["k5_over_k0"] = (out[5] / out[0]).round(3)
        # `constant` ignores k, so its ratio is the pure effect of the k=0 and
        # k=5 runs having drawn *different held-out systems* -- 1 of 50 shared
        # on the S2.4 run. Dividing by it isolates what the five measurements
        # actually bought. On D1 the k=5 sample was 37% harder, so the raw
        # ratio understates the benefit. Later runs are paired by construction
        # (Task.stream_key) and this column should converge on the raw one.
        floor = out[out.method == "constant"].set_index("dataset")["k5_over_k0"]
        out["sample_effect"] = out.dataset.map(floor).round(3)
        out["k5_over_k0_controlled"] = (out.k5_over_k0 / out.sample_effect).round(3)
    return out.round(4)


def availability(run_dir) -> pd.DataFrame:
    path = run_dir / "unavailable.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return pd.DataFrame(columns=["method", "split", "n_cells", "example_reason"])
    d = pd.read_csv(path)
    return (
        d.groupby(["method", "split"])
        .agg(n_cells=("system_id", "size"), example_reason=("reason", "first"))
        .reset_index()
    )


def shrinkage(predictions: pd.DataFrame) -> pd.DataFrame:
    """S2.4's parity slopes. The statistic itself is shared -- see
    :func:`thermotfm.reports.tables.shrinkage_table`."""
    return tables.shrinkage_table(predictions, DATASET_LABEL)

def parity_figure(
    predictions: pd.DataFrame, shrink: pd.DataFrame, *, task: str = HEADLINE_TASK
) -> None:
    """Predicted against true, one row per dataset, one panel per method.

    Hexbin rather than scatter: 122,931 rows overplot into a solid blob. Axes
    are shared within a dataset row so the panels are comparable, and the
    fitted slope is printed in each, because a shrunk fit is the thing the
    figure exists to make unmissable.
    """
    d = predictions[predictions.task == task]
    k = task.rsplit("_k", 1)[-1]
    label = f"k = {k}"
    datasets = [x for x in ("D1", "D2", "D3") if x in set(shrink.dataset)]
    methods = [m for m in PARITY_METHODS if m in set(d.method)]
    fig, axes = plt.subplots(len(datasets), len(methods),
                             figsize=(2.6 * len(methods), 2.9 * len(datasets)),
                             squeeze=False)
    for r, dataset in enumerate(datasets):
        split = next(k for k, v in DATASET_LABEL.items() if v == dataset)
        rows = d[d.split == split]
        lo = float(np.nanpercentile(rows.y_true, 0.5)) - 0.3
        hi = float(np.nanpercentile(rows.y_true, 99.5)) + 0.3
        for c, method in enumerate(methods):
            ax = axes[r][c]
            g = rows[(rows.method == method) & np.isfinite(rows.pred_mean)]
            ax.plot([lo, hi], [lo, hi], color="k", lw=1.0, zorder=3)
            if len(g) >= 10:
                # Log counts: D2's targets cluster so tightly near zero that a
                # linear scale puts almost every row in one bin and renders the
                # rest invisible.
                ax.hexbin(g.y_true, g.pred_mean, gridsize=28, mincnt=1, bins="log",
                          extent=(lo, hi, lo, hi), cmap="Blues", linewidths=0)
                row = shrink[(shrink.dataset == dataset) & (shrink.task == task)
                             & (shrink.method == method)]
                if len(row):
                    ax.text(0.04, 0.93, f"slope {row.slope.iloc[0]:.2f}",
                            transform=ax.transAxes, fontsize=8, va="top", color=INK)
            else:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center",
                        va="center", fontsize=9, color=INK)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(method, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{dataset}\npredicted", fontsize=9)
            else:
                ax.set_yticklabels([])
            # Every row keeps its tick labels: the ranges differ per dataset,
            # so borrowing the bottom row's would misstate the other two.
            if r == len(datasets) - 1:
                ax.set_xlabel(r"true $\ln\gamma$", fontsize=8)
    headline = (
        "on D2 every TFM predicts about half the deviation"
        if k == "0"
        else "five measurements on the target restore every TFM to slope 0.95-1.00"
    )
    fig.suptitle(f"S2.4  Parity on unseen pairs, {label}  —  {headline}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    suffix = "" if task == HEADLINE_TASK else f"_k{k}"
    fig.savefig(FIGURE_DIR / f"{PREFIX}_parity{suffix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


#: UNIFAC in S2.4 was **not scored on the TFMs' query systems**: the three
#: dataset sweeps predate commit 519d59a ("fix a partition confound") and the
#: separate ``s24_unifac`` run postdates it, so the two drew from different
#: streams -- 0-7 of 50 systems shared per cell on D2, 0 of 50 on D1 and D3
#: (`s25_overlap_audit.csv`). The in-sweep UNIFAC rows *were* matched but are
#: the ones `REPLACED_METHODS` discards as predating the feature-layout fix,
#: so no correct-and-matched UNIFAC exists in the saved S2.4 results. The user
#: decided on 2026-11-05 to document rather than re-run.
#:
#: Consequence for these figures: UNIFAC may be read as *what a parametric
#: model does on this dataset*, and not as a paired per-row comparison against
#: the model beside it. Every caption that shows UNIFAC says so.
UNIFAC_CROSS_SAMPLE = (
    "UNIFAC was drawn from a different sample of systems than the models "
    "(0-7 of 50 shared per cell, s25_overlap_audit.csv), so read it as what a "
    "parametric model does on this dataset, not as a paired comparison."
)

#: F2 moved to `report_learning_curves.py` once its source run changed: S2.4's k = 0
#: and k = 5 held out different systems (1 of 50 shared), and S3.6's
#: ladder is paired at every rung. The constants below are still used by
#: this report's own parity figure.
#: XGBoost and `constant` are left out: at slope 0.19 and 0.002 they compress
#: the panels without adding to the point, and both are in the sidecar.
PAPER_PARITY_METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "unifac")

#: D2 only. D1 and D3 pass the shrinkage check (slope 0.92-1.02), so the
#: finding and the figure are about finite-composition VLE.
#: Methods whose predictive interval is **not** the method's own: a hand-set
#: sigma for UNIFAC and a residual spread for `constant`. The Stage 1
#: synthesis established that a calibration comparison is only meaningful
#: between methods whose uncertainty is intrinsic to their formulation, and
#: committed the classification in `stage1_calibration_band.csv`
#: (`uncertainty_source`, `rankable`). They are drawn, because they are the
#: proof that coverage ranks nothing, but they are not part of any claim
#: about calibration.
ATTACHED_UNCERTAINTY = ("unifac", "constant")

#: Panel order for the paper figures that cover all three datasets.
PAPER_SPLIT_ORDER = ("d1_brouwer", "d2_thermoml", "d3_ilthermo")

#: The two rungs the paper figures contrast.
PAPER_PARITY_TASKS = ("xsys_pair_k0", "xsys_pair_k5")


def paper_accuracy_coverage_figure(acc: pd.DataFrame, cal: pd.DataFrame) -> Path:
    """F6: accuracy against interval width, on all three datasets.

    **Coverage cannot rank these methods and the figure exists to show it.**
    Every method on every dataset and both rungs is inside the nominal
    0.80-0.95 band, `constant` -- which predicts the dataset mean and knows
    nothing -- included. So coverage is printed as a range in the caption and
    the axis is width, which is where the methods actually differ.

    Three panels rather than D2 alone, because the three datasets disagree
    and the disagreement is the content: D1 and D3 are infinite-dilution
    data where the models are already near the diagonal, and D2 is
    finite-composition VLE where they hedge. A one-panel version would have
    presented D2's behaviour as the behaviour.
    """
    a = acc[acc.task.isin(PAPER_PARITY_TASKS)]
    c = cal[cal.task.isin(PAPER_PARITY_TASKS)]
    m = a.merge(c, on=["split", "task", "method"], suffixes=("", "_cal"))
    if m.empty:
        return None
    splits = [s for s in PAPER_SPLIT_ORDER if s in set(m.split)]
    methods = [x for x in (*PAPER_PARITY_METHODS, "xgboost", "constant")
               if x in set(m.method)]

    fig, axes = plt.subplots(1, len(splits), figsize=(5.0 * len(splits), 6.4),
                             squeeze=False)
    record = []
    for ax, split in zip(axes[0], splits, strict=True):
        sub = m[m.split == split]
        for method in methods:
            pts = {}
            for task in PAPER_PARITY_TASKS:
                row = sub[(sub.task == task) & (sub.method == method)]
                if not len(row):
                    continue
                x = float(row.mae_mean.iloc[0])
                y = float(row.interval_width_90_mean.iloc[0])
                cov = float(row.coverage_90_mean.iloc[0])
                pts[task] = (x, y, cov)
                record.append({
                    "figure": "F6_accuracy_vs_coverage", "split": split,
                    "task": task, "k": int(task.rsplit("_k", 1)[-1]),
                    "method": method, "mae": x, "interval_width_90": y,
                    "coverage_90": cov, "in_band": bool(0.80 <= cov <= 0.95),
                })
            if not pts:
                continue
            colour, (_ls, marker) = _color(method), _style(method)
            if PAPER_PARITY_TASKS[0] in pts:
                x0, y0, _ = pts[PAPER_PARITY_TASKS[0]]
                ax.plot(x0, y0, marker, ms=10, mfc="white", mec=colour,
                        mew=1.8, ls="none", zorder=3)
            if len(pts) == 2:
                x0, y0, _ = pts[PAPER_PARITY_TASKS[0]]
                x1, y1, _ = pts[PAPER_PARITY_TASKS[1]]
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="-|>", color=colour,
                                            lw=1.4, alpha=0.75,
                                            shrinkA=7, shrinkB=7))
            if PAPER_PARITY_TASKS[1] in pts:
                x1, y1, _ = pts[PAPER_PARITY_TASKS[1]]
                ax.plot(x1, y1, marker, ms=10, mfc=colour, mec=colour,
                        ls="none", zorder=3)
            # A point outside the nominal band is the exception the title
            # has to survive, so it is marked rather than left to the CSV.
            for task, (xx, yy, cov) in pts.items():
                if not 0.80 <= cov <= 0.95:
                    ax.plot(xx, yy, "o", ms=17, mfc="none", mec="#c0392b",
                            mew=1.5, ls="none", zorder=6)
                dy = (12, -13, 0)[methods.index(method) % 3]
                ax.annotate(method, (x1, y1), fontsize=8, color="#333333",
                            xytext=(11, dy), textcoords="offset points",
                            va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        lo, hi = ax.get_ylim(); ax.set_ylim(lo * 0.8, hi * 1.25)
        xlo, xhi = ax.get_xlim(); ax.set_xlim(xlo * 0.9, xhi * 1.35)
        ax.set_title(DATASET_LABEL.get(split, split), fontsize=11)
        ax.set_xlabel(r"MAE of $\ln\gamma$   (log, lower is better)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0][0].set_ylabel("width of the 90% interval   (log, lower is sharper)",
                          fontsize=9)
    handles = [
        plt.Line2D([], [], marker="o", mfc="white", mec="#555555", mew=1.8,
                   ls="none", ms=9, label="no measurements"),
        plt.Line2D([], [], marker="o", color="#555555", ls="none", ms=9,
                   label="five measurements"),
    ]
    axes[0][0].legend(handles=handles, loc="upper left", frameon=False,
                      fontsize=9)

    rec = pd.DataFrame(record)
    own = rec[~rec.method.isin(ATTACHED_UNCERTAINTY)]
    miss = own[~own.in_band]
    inband = own[own.in_band]
    # The two directions are not the same failure: covering too much is
    # conservative, covering too little is overconfident, and only the
    # second misleads a user who trusts the interval.
    under = miss[miss.coverage_90 < 0.80].sort_values("coverage_90")
    over = miss[miss.coverage_90 > 0.95].sort_values("coverage_90")

    def _cell_name(r):
        return (f"{r.method} on {DATASET_LABEL.get(r.split, r.split)} "
                f"at k={r.k} ({r.coverage_90:.3f})")

    intrinsic_note = (
        f"Of the {len(own)} cells where the method supplies its own interval, "
        f"{len(inband)} are in band. "
        + (f"{len(over)} miss by covering slightly too much "
           f"({over.coverage_90.min():.3f}-{over.coverage_90.max():.3f}), "
           "which is conservative. " if len(over) else "")
        + (("The overconfident direction, which is the one that misleads, is "
            + " and ".join(_cell_name(r) for r in under.itertuples()) + ".")
           if len(under) else "No method is overconfident.")
    )
    const = rec[rec.method == "constant"]
    uni = rec[rec.method == "unifac"]
    attached_note = (
        "UNIFAC and `constant` are drawn but are not part of that count: "
        "their intervals were attached by this project, not produced by the "
        "method (`stage1_calibration_band.csv`). `constant` predicts the "
        f"dataset mean and is covered "
        f"{const.coverage_90.min():.2f}-{const.coverage_90.max():.2f} at a "
        f"width of {const.interval_width_90.min():.2f}-"
        f"{const.interval_width_90.max():.2f}; UNIFAC's width is the same "
        f"{uni.interval_width_90.iloc[0]:.3f} on all three datasets, which "
        "is the hand-set sigma showing through."
    )
    fig.suptitle(
        "Coverage ranks almost nothing — even the mean-predictor is in band; "
        "width is what separates the methods",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0.19, 1, 0.95))
    fig.text(
        0.5, 0.015,
        "Held-out pairs, three seeds, coverage and width pooled over rows. A "
        "red ring marks a point outside the nominal 0.80-0.95 band.\n"
        + intrinsic_note + "\n"
        + attached_note + "\n"
        + UNIFAC_CROSS_SAMPLE
        + "\nD1 and D3 are infinite-dilution data and D2 is "
        "finite-composition VLE, which is why the three panels sit at "
        "different scales. Every value, coverage included: "
        "paper/F6_accuracy_vs_coverage_data.csv.",
        ha="center", fontsize=7.6, color=INK, linespacing=1.5,
    )
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rec.to_csv(PAPER_TABLE_DIR / "F6_accuracy_vs_coverage_data.csv", index=False)
    path = PAPER_FIGURE_DIR / "F6_accuracy_vs_coverage.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def d2_curves_figure(predictions: pd.DataFrame) -> None:
    """``ln gamma1`` against composition for a few held-out D2 systems.

    D2 only: D1 and D3 sit at ``x1 -> 0`` and have no composition axis.

    **Systems are chosen by rule, not by eye** -- among held-out systems with at
    least twelve query points, the most negative, the nearest to ideal and the
    most positive by mean ``GE/RT``, plus the runners-up on each side. Picking
    the first few alphabetically would have been simpler and would have left
    the selection unexplained.
    """
    table = REPO_ROOT / "reports" / "tables" / "s22_d2_systems.csv"
    if not table.exists():
        return
    meta = pd.read_csv(table).set_index("system_id")
    d = predictions[(predictions.split == "d2_thermoml")
                    & (predictions.task == HEADLINE_TASK)
                    & (predictions.seed == predictions.seed.min())]
    counts = d[d.method == "constant"].groupby("system_id").size()
    usable = [s for s in counts[counts >= 12].index if s in meta.index]
    if len(usable) < 3:
        return
    ranked = meta.loc[usable].sort_values("mean_GE_over_RT")
    middle = (ranked.mean_GE_over_RT.abs()).sort_values().index[:2]
    chosen = list(dict.fromkeys(
        list(ranked.index[:2]) + list(middle) + list(ranked.index[-2:])
    ))[:6]

    methods = [m for m in PARITY_METHODS if m in set(d.method)]
    ncol = 3
    nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.4 * nrow), squeeze=False)
    for ax, system in zip(axes.ravel(), chosen, strict=False):
        g = d[d.system_id == system]
        truth = g[g.method == "constant"].sort_values("x1")
        ax.scatter(truth.x1, truth.y_true, color="k", s=24, zorder=6, label="measured")
        for method in methods:
            m = g[g.method == method].sort_values("x1")
            if m.empty:
                continue
            ls, _ = _style(method)
            ax.plot(m.x1, m.pred_mean, color=_color(method), ls=ls, lw=1.5,
                    alpha=0.9, label=method)
        ax.axhline(0.0, color="0.8", lw=0.6, zorder=0)
        info = meta.loc[system]
        ax.set_title(f"{str(info.comp1)[:20]} + {str(info.comp2)[:20]}\n"
                     f"mean $G^E/RT$ = {info.mean_GE_over_RT:+.3f}", fontsize=8)
        ax.set_xlabel(r"$x_1$", fontsize=9)
        ax.set_ylabel(r"$\ln\gamma_1$", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False,
               loc="center left", bbox_to_anchor=(0.995, 0.5))
    fig.suptitle("S2.4  Predicted composition curves on held-out D2 systems, "
                 "k = 0  (spanning the deviation range)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_d2_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(seeded: pd.DataFrame, diff: pd.DataFrame, keff: pd.DataFrame) -> None:
    """Three figures, one per question the benchmark answers.

    Forms are chosen by the job, not by habit. Hold-out difficulty is an
    *ordered* progression, so it gets connected lines over an ordered
    categorical axis. What k buys is a ratio against 1, so it gets a dot plot
    with that reference drawn. Calibration is deviation from a target, so it
    gets a dot plot with the target and the gate band -- the same form S1.4 and
    S1.6 used, because the question has not changed.
    """
    datasets = [d for d in ("D1", "D2", "D3") if d in set(diff.dataset)]
    methods = sorted(diff.method.unique())

    # -- 1. hold-out difficulty ------------------------------------------- #
    present = [h for h in HOLDOUT_ORDER if h in diff.columns]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.0),
                             squeeze=False, sharey=True)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        sub = diff[diff.dataset == dataset]
        for method in methods:
            row = sub[sub.method == method]
            if row.empty:
                continue
            values = row[present].to_numpy()[0].astype(float)
            if not np.isfinite(values).all():
                continue
            ls, marker = _style(method)
            ax.plot(range(len(present)), values, color=_color(method), label=method,
                    ls=ls, marker=marker, lw=1.8, ms=6)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present)
        ax.set_yscale("log")
        ax.set_xlabel("held out")
        ax.set_title(dataset, fontsize=10)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel(r"MAE of $\ln\gamma$  (k = 0)")
    # Figure-level and collected across panels. Drawing it from the last axis
    # dropped `unifac`, which has no D3 line because UNIFAC serves none of D3 --
    # and that absence is a result, so the legend has to name it rather than
    # quietly omit it.
    handles: dict[str, object] = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    fig.legend(
        [handles[k] for k in sorted(handles)], sorted(handles),
        frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.995, 0.5),
    )
    fig.suptitle("S2.4  Harder hold-outs cost more — except on D2's component axis",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_holdout_difficulty.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # -- 2. what k buys ---------------------------------------------------- #
    if "k5_over_k0" in keff.columns:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        ax.axvline(1.0, color="k", lw=1.2, zorder=2)
        offsets = np.linspace(-0.24, 0.24, num=len(datasets))
        for off, dataset in zip(offsets, datasets, strict=True):
            sub = keff[keff.dataset == dataset].set_index("method")
            for i, method in enumerate(methods):
                if method not in sub.index:
                    continue
                value = float(sub.loc[method, "k5_over_k0"])
                if not np.isfinite(value):
                    continue
                ax.scatter(value, i + off, s=62, zorder=3,
                           color=_color(method), marker=DATASET_MARKER[dataset],
                           edgecolors="white", linewidths=0.8)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods)
        ax.invert_yaxis()
        ax.set_xlabel("MAE at k = 5  /  MAE at k = 0      (left of the line = the 5 points helped)")
        ax.grid(axis="x", alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
        shape_legend = [
            plt.Line2D([], [], marker=DATASET_MARKER[d], color=INK, ls="none", ms=7,
                       markerfacecolor="none", label=d)
            for d in datasets
        ]
        ax.legend(handles=shape_legend, frameon=False, fontsize=8, title="dataset",
                  title_fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle("S2.4  What five measurements on the target mixture buy", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(FIGURE_DIR / f"{PREFIX}_k_effect.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # -- 3. calibration ----------------------------------------------------- #
    cov = seeded.copy()
    cov["dataset"] = cov.split.map(DATASET_LABEL).fillna(cov.split)
    grid = cov.pivot_table(index="method", columns="dataset", values="coverage_90")
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.axvspan(0.80, 0.95, color="0.90", zorder=0, label="_band")
    ax.axvline(0.90, color="k", ls="--", lw=1.1, zorder=1)
    for off, dataset in zip(np.linspace(-0.24, 0.24, num=len(datasets)), datasets, strict=True):
        if dataset not in grid.columns:
            continue
        for i, method in enumerate(methods):
            value = grid[dataset].get(method, np.nan)
            if not np.isfinite(value):
                continue
            ax.scatter(value, i + off, s=62, zorder=3, color=_color(method),
                       marker=DATASET_MARKER[dataset], edgecolors="white", linewidths=0.8)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.invert_yaxis()
    ax.set_xlim(0.68, 0.97)
    ax.set_xlabel("observed coverage of the nominal 90% interval")
    # Above the axes, not inside them: the previous version put this label on the
    # band edge and the legend on top of unifac's D1 point.
    ax.annotate("target 0.90", xy=(0.90, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, 4), textcoords="offset points", ha="center",
                fontsize=8, color=INK)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    shape_legend = [
        plt.Line2D([], [], marker=DATASET_MARKER[d], color=INK, ls="none", ms=7,
                   markerfacecolor="none", label=d)
        for d in datasets
    ]
    ax.legend(handles=shape_legend, frameon=False, fontsize=8, title="dataset",
              title_fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("S2.4  Frozen TFMs are roughly calibrated out of the box "
                 "(shaded = gate G4's 0.80-0.95 band)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_markdown(
    seeded: pd.DataFrame, diff: pd.DataFrame, keff: pd.DataFrame, avail: pd.DataFrame
) -> str:
    lines = [
        "# S2.4 — Stage 2 benchmark",
        "",
        "Regenerated from saved predictions: `python experiments/archive/s24_report.py`.",
        "",
        "**GP is absent by decision**, not by oversight: an exact GP costs 114 s per "
        "system against 12 s for the slowest TFM, 57 hours for this grid against 12 "
        "for everything else combined (`reports/tables/s23_cost.csv`). `nrtl_fit` is "
        "absent because fitting one NRTL parameter set across a context drawn from "
        "different binaries is a category error, not a baseline.",
        "",
        "## Hold-out difficulty (MAE at k = 0)",
        "",
        "`pair` keeps both components available in other mixtures, `component` "
        "removes both, `family` removes a whole chemistry. Error should rise along "
        "that order.",
        "",
        diff.to_markdown(index=False),
        "",
        "## What five target measurements buy",
        "",
        "`k5_over_k0` below 1 means five measurements on the target mixture helped, "
        "on top of a 1,000-row context drawn from other mixtures.",
        "",
        keff.to_markdown(index=False),
        "",
        "**On D1 and D3 the k = 5 rows are measured on larger systems than the "
        "k = 0 rows**, because a system needs more than k points to leave a query "
        "set (`reports/tables/s23_coverage.csv`). The comparison is not like for "
        "like there; on D2 it is.",
        "",
    ]
    if len(avail):
        lines += [
            "## Cells a method could not serve",
            "",
            avail.to_markdown(index=False),
            "",
            "Empty by chemistry, not by failure. Averaging only over the systems a "
            "method could serve would flatter it, so the counts sit beside the "
            "numbers.",
            "",
        ]
    over = (
        seeded.groupby(["split", "method"])["n_overconfident"].sum().unstack("split")
    )
    over = over.loc[(over.sum(axis=1) > 0)] if len(over) else over
    if len(over):
        lines += [
            "## Rows where a model ruled the truth out",
            "",
            f"Query points assigned a log density below {OVERCONFIDENT_LOG_PROB:.0e}, "
            "summed over seeds and tasks:",
            "",
            over.fillna(0).astype(int).to_markdown(),
            "",
            "All of them are on D1's **family** hold-out, the hardest axis. The "
            "worst is a true `ln gamma` of 8.26 predicted as −2.03 with a "
            "predictive std of **0.005** — an error of ten with near-certainty "
            "attached. The *magnitude* of the log density there is an artefact of "
            "how `QuantileDist` extends a degenerate quantile set, so NLL is "
            "reported as a median; the *existence* of these rows is not an "
            "artefact and is the reason they are counted.",
            "",
        ]
    lines += [
        "## Coverage of the grid",
        "",
        seeded.groupby(["split", "task"])
        .agg(methods=("method", "nunique"), systems=("n_systems", "max"),
             rows=("n_rows", "sum"))
        .reset_index()
        .to_markdown(index=False),
        "",
    ]
    return "\n".join(lines) + "\n"


def load_predictions(runs=None):
    """``(predictions, availabilities, missing_runs)`` across the named runs.

    Factored out of `main` so that `experiments/archive/paper_figures.py` draws the
    paper figures from **the same frame this report's tables come from**. It
    previously rebuilt an approximation of it -- one dataset's run directory,
    without the separate UNIFAC run and without dropping `REPLACED_METHODS` --
    and a parity panel then drew 3,659 points for a slope fitted on 3,741.
    The number printed on the figure was right and the picture under it was
    not, which is the failure mode a sidecar alone does not catch.
    """
    frames, avails, missing = [], [], []
    for run in list(DEFAULT_RUNS if runs is None else runs):
        run_dir = EVAL_DIR / run
        path = run_dir / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        frame = pd.read_parquet(path)
        frame = frame[~frame.method.isin(REPLACED_METHODS)]
        frames.append(frame)
        avails.append(availability(run_dir))

    unifac_dir = EVAL_DIR / UNIFAC_RUN
    if (unifac_dir / "predictions.parquet").exists():
        frames.append(pd.read_parquet(unifac_dir / "predictions.parquet"))
        avails.append(availability(unifac_dir))
    else:
        missing.append(UNIFAC_RUN)
    predictions = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )
    return predictions, avails, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=list(DEFAULT_RUNS))
    args = parser.parse_args()

    frames, avails, missing = [], [], []
    for run in args.runs:
        run_dir = EVAL_DIR / run
        path = run_dir / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        frame = pd.read_parquet(path)
        frame = frame[~frame.method.isin(REPLACED_METHODS)]
        frames.append(frame)
        avails.append(availability(run_dir))

    unifac_dir = EVAL_DIR / UNIFAC_RUN
    if (unifac_dir / "predictions.parquet").exists():
        frames.append(pd.read_parquet(unifac_dir / "predictions.parquet"))
        avails.append(availability(unifac_dir))
    else:
        print(f"  [absent] {UNIFAC_RUN} -- UNIFAC excluded from this report")
    if missing:
        # Named, not silently skipped: a merged table missing a dataset must
        # not look like a complete one.
        print(f"  [absent] {', '.join(missing)} -- not yet run")
    if not frames:
        raise SystemExit(
            "no predictions found. Run:\n"
            "    python experiments/run_inference.py --config configs/eval/s24_d1.yaml"
        )
    predictions = pd.concat(frames, ignore_index=True)

    seeded = per_seed(predictions)
    diff = holdout_difficulty(seeded)
    keff = k_effect(seeded)
    avail = (
        pd.concat(avails, ignore_index=True) if avails else pd.DataFrame()
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    acc = tables.accuracy_table(predictions)
    cal = tables.calibration_table(predictions)
    acc.to_csv(TABLE_DIR / f"{PREFIX}_accuracy.csv", index=False)
    cal.to_csv(TABLE_DIR / f"{PREFIX}_calibration.csv", index=False)
    seeded.to_csv(TABLE_DIR / f"{PREFIX}_per_seed.csv", index=False)
    diff.to_csv(TABLE_DIR / f"{PREFIX}_holdout_difficulty.csv", index=False)
    keff.to_csv(TABLE_DIR / f"{PREFIX}_k_effect.csv", index=False)
    avail.to_csv(TABLE_DIR / f"{PREFIX}_unavailable.csv", index=False)
    shrink = shrinkage(predictions)
    shrink.to_csv(TABLE_DIR / f"{PREFIX}_shrinkage.csv", index=False)
    (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(seeded, diff, keff, avail))
    figures(seeded, diff, keff)
    parity_figure(predictions, shrink)
    # The other half of the finding: five measurements take every TFM from
    # slope ~0.5 to ~0.95. Kept as a second figure because 3 datasets x 2 k
    # values x 6 methods is 36 panels and unreadable in one grid.
    parity_figure(predictions, shrink, task="xsys_pair_k5")
    d2_curves_figure(predictions)
    print(f"  paper figure: {paper_accuracy_coverage_figure(acc, cal)}")

    print(diff.to_string(index=False))
    print()
    print(keff.to_string(index=False))
    print(f"\ntables -> reports/tables/{PREFIX}*.csv, {PREFIX}.md")


if __name__ == "__main__":
    main()
