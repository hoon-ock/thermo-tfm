"""S2.5a report: is the deviation-class failure the context, or the model?

    python experiments/archive/s25a_report.py

S2.5 measured a +0.20 bias on D2's negative-deviation systems for every frozen
TFM, with a within-band slope near zero and the sign wrong on 39-58% of rows.
S2.4b blamed the positive-deviation prevalence of the data; S2.5 refuted that
as *sufficient*, because D1 and D3 are equally positive-dominated and do not
fail. This reads the three-arm run that tests whether prevalence is
**necessary**.

**Balancing is itself a confound and the report is built around that.**
Rebalancing moves the context mean `y` from about +0.22 to -0.12, and a model
that merely shrinks toward the context mean would look less biased without
having learned anything. Two signatures have to be separated:

    genuine fix   negative bias -> 0, positive bias stays ~0, slope rises
    mean shift    negative bias falls, positive bias goes negative, slope flat

So nothing here reports a raw delta on its own. Every delta is also reported
net of `constant`, which predicts the context mean and therefore *is* the pure
mean-shift effect, and `unifac`'s delta is carried beside it as an invariance
check -- it ignores the context, so a non-zero delta means the arms are not
paired and the run is void.

The band statistic itself is imported from `s25_report.py` rather than
rewritten, so the S2.5 and S2.5a numbers are the same statistic.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import deviation
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, _color
from thermotfm.tasks.registry import build_task
from thermotfm.utils.seeding import rng_for

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s25a"

#: One run per seed, as the S2.4b consistency sweep did. The three arms take
#: ~35 min per seed; splitting them means a sweep that dies partway costs one
#: seed rather than all three, which is not hypothetical -- the first attempt
#: at this run was killed at the 10-minute mark.
RUNS = ("s25a_s0", "s25a_s1", "s25a_s2")

#: Arm task names, in increasing negative-class fraction. The order is the
#: dose-response axis, so it is declared once here rather than sorted on later.
ARMS = (
    ("xsys_pair_k0", "natural"),
    ("xsys_pair_bal_k0", "balanced"),
    ("xsys_pair_negrich_k0", "neg_enriched"),
)
BASELINE_ARM = "natural"

BANDS = deviation.BANDS
#: The control that measures pure mean-shift, and the one that must not move.
MEAN_SHIFT_CONTROL = "constant"
INVARIANT_CONTROL = "unifac"


def _s25_module():
    """Import `s25_report.py` for its band statistic; scripts are not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "s25_report.py"
    spec = importlib.util.spec_from_file_location("s25_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s25_report"] = module
    spec.loader.exec_module(module)
    return module


S25 = _s25_module()


def load() -> pd.DataFrame:
    """Merge the per-seed runs, warning rather than failing on a missing one."""
    frames = []
    for run in RUNS:
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            print(f"WARNING: {path} missing, skipping {run}")
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        raise SystemExit(
            "no S2.5a predictions found; run configs/eval/s25a_s{0,1,2}.yaml first"
        )
    preds = pd.concat(frames, ignore_index=True)
    preds["base_id"] = preds["system_id"].str.removesuffix("_swapped")
    arm = dict(ARMS)
    preds["arm"] = preds["task"].map(arm)
    unknown = preds.loc[preds["arm"].isna(), "task"].unique()
    if len(unknown):
        raise AssertionError(f"unexpected tasks in the run: {sorted(unknown)}")
    return preds


def query_pairing(preds: pd.DataFrame) -> pd.DataFrame:
    """Do the arms score the same systems? If not, nothing else is readable.

    This is checked rather than assumed because the whole design rests on it:
    the arms differ by context composition *only* if the sample is held fixed.
    """
    rows = []
    for seed in sorted(preds["seed"].unique()):
        ref = set(
            preds.loc[
                (preds["seed"] == seed)
                & (preds["arm"] == BASELINE_ARM)
                & (preds["method"] == "tabpfn"),
                "base_id",
            ]
        )
        for _, arm in ARMS:
            own = set(
                preds.loc[
                    (preds["seed"] == seed)
                    & (preds["arm"] == arm)
                    & (preds["method"] == "tabpfn"),
                    "base_id",
                ]
            )
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "n_systems": len(own),
                    "n_shared_with_natural": len(own & ref),
                    "identical_to_natural": own == ref,
                }
            )
    out = pd.DataFrame(rows)
    missing = out[out["n_systems"] == 0]
    if not missing.empty:
        raise AssertionError(
            "an arm produced no predictions, so the run is incomplete:\n"
            f"{missing[['seed', 'arm']]}"
        )
    if not out["identical_to_natural"].all():
        raise AssertionError(
            "arms do not share their query systems; the comparison is not "
            f"paired and the run is void:\n{out}"
        )
    return out


def context_composition() -> pd.DataFrame:
    """The manipulation check: what each arm's context actually contained.

    Read before anything else. The quotas are what was *asked for*; a short
    class is topped up from elsewhere, so only this says what was delivered.

    Rebuilt by replaying the sampler rather than read from the predictions
    file, because ``runner._predict_rows`` writes a fixed schema and does not
    pass task meta through. The replay runs the **real** code path --
    ``task.instances`` on the same split with the same seeded stream -- so it
    cannot drift from what the sweep did; ``s24b_report.sample_coverage``
    re-derives its partition the same way. No model is called.
    """
    arm_of = dict(ARMS)
    rows = []
    for run in RUNS:
        cfg_path = EVAL_DIR / run / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        for split_name in cfg["splits"]:
            df = pd.read_parquet(
                REPO_ROOT / "data" / "splits" / f"{split_name}.parquet"
            )
            for spec in cfg["tasks"]:
                task = build_task(dict(spec))
                for seed in cfg["seeds_run"]:
                    rng = rng_for(seed, f"task/{task.stream_key}/{split_name}")
                    # Consuming one instance is what builds the shared pool.
                    next(iter(task.instances(df, rng)))
                    rows.append(
                        {"arm": arm_of[task.name], "seed": int(seed)}
                        | task.pool_composition()
                    )
    if not rows:
        raise SystemExit("no S2.5a configs found to replay")
    grouped = pd.DataFrame(rows)
    grouped["negative_fraction"] = (
        grouped["context_rows_negative"] / grouped["context_rows"]
    )
    order = pd.CategoricalDtype([a for _, a in ARMS], ordered=True)
    grouped["arm"] = grouped["arm"].astype(order)
    return grouped.sort_values(["arm", "seed"]).reset_index(drop=True)


def _per_seed(preds: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    """Band statistics per (arm, band, method, seed), via S2.5's own function."""
    joined = preds.merge(bands[["base_id", "band"]], on="base_id", how="left")
    if joined["band"].isna().any():
        raise AssertionError("prediction rows with no deviation band")
    keys = ["arm", "band", "method", "seed"]
    rows = []
    for key, g in joined.groupby(keys, sort=True):
        stats = S25._band_statistics(g)
        if stats:
            rows.append(dict(zip(keys, key)) | stats)
    return pd.DataFrame(rows)


METRICS = ["bias", "mae", "slope", "sign_error_rate", "coverage_90"]


def deviation_bias(per_seed: pd.DataFrame) -> pd.DataFrame:
    group = ["arm", "band", "method"]
    out = tables._summarise(per_seed, METRICS, group)
    counts = (
        per_seed.groupby(group, sort=True)
        .agg(
            n_systems_mean=("n_systems", "mean"),
            n_systems_min=("n_systems", "min"),
            n_rows_mean=("n_rows", "mean"),
            y_true_mean_mean=("y_true_mean", "mean"),
        )
        .reset_index()
    )
    out = out.merge(counts, on=group, how="left")
    arm_order = pd.CategoricalDtype([a for _, a in ARMS], ordered=True)
    band_order = pd.CategoricalDtype(BANDS, ordered=True)
    out["arm"] = out["arm"].astype(arm_order)
    out["band"] = out["band"].astype(band_order)
    return out.sort_values(["band", "method", "arm"]).reset_index(drop=True)


def overall_accuracy(preds: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    """MAE over *all* query rows per arm, not split by band.

    The band tables can both improve and worsen at once -- that is exactly
    what happens here -- and a reader looking only at the negative band would
    conclude the intervention helped. D2's held-out set is roughly 37 positive
    to 6 negative systems, so the pooled number is what says whether
    rebalancing the context was worth doing at all.

    Per seed first, then across seeds, like every other table here.
    """
    joined = preds.merge(bands[["base_id", "band"]], on="base_id", how="left")
    rows = []
    for (arm, method, seed), g in joined.groupby(["arm", "method", "seed"], sort=True):
        resid = g["pred_mean"].to_numpy(dtype=float) - g["y_true"].to_numpy(dtype=float)
        resid = resid[np.isfinite(resid)]
        if resid.size == 0:
            continue
        rows.append(
            {
                "arm": arm,
                "method": method,
                "seed": seed,
                "mae": float(np.mean(np.abs(resid))),
                "bias": float(np.mean(resid)),
                "n_rows": int(resid.size),
            }
        )
    per_seed = pd.DataFrame(rows)
    out = tables._summarise(per_seed, ["mae", "bias"], ["arm", "method"])
    base = (
        out[out["arm"] == BASELINE_ARM][["method", "mae_mean"]]
        .rename(columns={"mae_mean": "mae_natural"})
    )
    out = out.merge(base, on="method", how="left")
    out["mae_vs_natural"] = out["mae_mean"] - out["mae_natural"]
    order = pd.CategoricalDtype([a for _, a in ARMS], ordered=True)
    out["arm"] = out["arm"].astype(order)
    return out.sort_values(["method", "arm"]).reset_index(drop=True)


def paired_delta(per_seed: pd.DataFrame, comp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Change from the natural arm, per seed, net of the mean-shift control.

    The deltas are formed **within a seed** before being summarised across
    seeds, which is the invariant the rest of this project's tables use and
    the one three recorded bugs came from breaking. Because every arm scores
    the same systems, the within-seed delta is a paired difference.
    """
    base = per_seed[per_seed["arm"] == BASELINE_ARM]
    keys = ["band", "method", "seed"]
    merged = per_seed.merge(
        base[keys + METRICS].rename(columns={m: f"{m}_base" for m in METRICS}),
        on=keys,
        how="left",
    )
    for metric in METRICS:
        merged[f"d_{metric}"] = merged[metric] - merged[f"{metric}_base"]

    # `constant` predicts the context mean, so its delta is the pure
    # mean-shift effect; subtracting it leaves what in-context learning did.
    control = (
        merged[merged["method"] == MEAN_SHIFT_CONTROL][
            ["arm", "band", "seed", "d_bias"]
        ]
        .rename(columns={"d_bias": "d_bias_constant"})
    )
    merged = merged.merge(control, on=["arm", "band", "seed"], how="left")
    merged["d_bias_net"] = merged["d_bias"] - merged["d_bias_constant"]

    # How much of the prediction is just the context mean.
    #
    # `d_bias_net` alone is the wrong headline and it would have misled: a
    # model that was *already* unbiased has d_bias ~ 0 and so scores the
    # worst net value, which inverts the ranking. Shrinkage gives the right
    # statistic instead. If a model predicts a weighted blend of the context
    # mean and the signal, bias ~ w * (context mean - truth mean), so moving
    # the context mean by a known amount and watching the bias follow
    # measures w directly: w = 1 means the output *is* the context mean,
    # w = 0 means the context mean is ignored.
    #
    # This is a causal measurement of the shrinkage S2.4 could only infer
    # from a parity slope, and the two agree -- see `s25a.md`.
    if comp is not None:
        mu = (
            comp.groupby(["arm", "seed"], observed=True)["context_mean_y"]
            .mean()
            .rename("context_mean")
            .reset_index()
        )
        base_mu = mu[mu["arm"] == BASELINE_ARM][["seed", "context_mean"]].rename(
            columns={"context_mean": "context_mean_base"}
        )
        mu = mu.merge(base_mu, on="seed", how="left")
        mu["d_context_mean"] = mu["context_mean"] - mu["context_mean_base"]
        merged = merged.merge(
            mu[["arm", "seed", "d_context_mean"]], on=["arm", "seed"], how="left"
        )
        # Undefined on the baseline arm, where the denominator is zero.
        merged["context_mean_sensitivity"] = np.where(
            merged["d_context_mean"].abs() > 1e-9,
            merged["d_bias"] / merged["d_context_mean"],
            np.nan,
        )
    else:
        merged["context_mean_sensitivity"] = np.nan

    group = ["arm", "band", "method"]
    metrics = [f"d_{m}" for m in METRICS] + [
        "d_bias_net",
        "d_bias_constant",
        "context_mean_sensitivity",
    ]
    out = tables._summarise(merged, metrics, group)
    arm_order = pd.CategoricalDtype([a for _, a in ARMS], ordered=True)
    band_order = pd.CategoricalDtype(BANDS, ordered=True)
    out["arm"] = out["arm"].astype(arm_order)
    out["band"] = out["band"].astype(band_order)
    return out.sort_values(["band", "method", "arm"]).reset_index(drop=True)


def invariance_check(delta: pd.DataFrame) -> pd.DataFrame:
    """`unifac` ignores the context, so every delta of its must be ~0.

    A second, independent route to the same alarm as `query_pairing`: if this
    moves, the arms differ by something other than their context.
    """
    sub = delta[delta["method"] == INVARIANT_CONTROL][
        ["arm", "band", "d_bias_mean", "d_bias_std", "d_mae_mean"]
    ].copy()
    sub["within_tolerance"] = sub["d_bias_mean"].abs() < 1e-6
    return sub.reset_index(drop=True)


# -- figure ---------------------------------------------------------------- #

BAND_MARKER = {"negative": "v", "near_ideal": "o", "positive": "^"}


def dose_response_figure(bias: pd.DataFrame, comp: pd.DataFrame) -> None:
    """Bias against the realised negative fraction, one panel per band.

    A dose-response is the reason there are three arms rather than two: a
    single before/after cannot distinguish a partial mechanism from noise,
    and a monotone trend across three points can.

    `constant` is drawn as the mean-shift floor and `unifac` as the flat
    invariance check, so the two controls that decide the reading are visible
    in the figure that states the result.
    """
    x = (
        comp.groupby("arm", observed=True)["negative_fraction"]
        .mean()
        .reindex([a for _, a in ARMS])
    )
    methods = sorted(
        bias["method"].unique(),
        key=lambda m: (m == MEAN_SHIFT_CONTROL, m == INVARIANT_CONTROL, m),
    )
    # Two rows on purpose. The top shares one y-axis across bands, which is
    # honest about the TFMs moving far less than the mean-trackers -- that
    # comparison is part of the result. But it also squeezes the TFM
    # positive-band regression into about 6% of the axis, and that regression
    # is what makes the negative-band gain a relocation rather than a fix. So
    # the bottom row rescales to the TFMs alone, labelled so the scale change
    # cannot be mistaken for a bigger effect.
    # sharey="row": the top row keeps one scale across bands, so the TFMs
    # visibly move less than the mean-trackers; the bottom row gets its own.
    fig, grid = plt.subplots(
        2, len(BANDS), figsize=(13, 7.0), sharex="col", sharey="row"
    )
    for row, keep in enumerate((methods, list(TFMS))):
        axes = grid[row]
        for ax, band in zip(axes, BANDS):
            _dose_panel(ax, bias, x, band, keep)
            if row == 0:
                ax.set_title(f"{band} deviation", fontsize=10)
            else:
                ax.set_xlabel("negative rows in context (fraction)", fontsize=9)
        axes[0].set_ylabel(
            "mean signed residual\n(all methods, shared scale)"
            if row == 0
            else "mean signed residual\n(TFMs only, rescaled)",
            fontsize=9,
        )
    handles = [
        plt.Line2D([], [], color=_color(m), linestyle="--" if m in
                   (MEAN_SHIFT_CONTROL, INVARIANT_CONTROL) else "-",
                   marker="o", markersize=5, label=m)
        for m in methods
    ]
    grid[0][-1].legend(handles=handles, fontsize=8, loc="upper left",
                       bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle(
        "S2.5a — does balancing the context remove the negative-deviation bias? "
        "(dashed: controls)",
        fontsize=10,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{PREFIX}_dose_response.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def _dose_panel(ax, bias, x, band, methods) -> None:
    """One band's dose-response for the named methods."""
    if True:
        for method in methods:
            sub = (
                bias[(bias["band"] == band) & (bias["method"] == method)]
                .set_index("arm")
                .reindex([a for _, a in ARMS])
            )
            style = "--" if method in (MEAN_SHIFT_CONTROL, INVARIANT_CONTROL) else "-"
            ax.errorbar(
                x.to_numpy(),
                sub["bias_mean"].to_numpy(),
                yerr=sub["bias_std"].to_numpy(),
                marker=BAND_MARKER[band],
                linestyle=style,
                color=_color(method),
                markersize=6,
                linewidth=1.6,
                capsize=2,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=method,
            )
        ax.axhline(0.0, color="#52514e", linewidth=1.2, zorder=1)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)


#: Offsets so three markers share one method row, as `s25_report` does.
_ROW_OFFSET = {"negative": 0.24, "overall": 0.0, "positive": -0.24}
_ROW_MARKER = {"negative": "v", "overall": "o", "positive": "^"}
HEADLINE_ARM = "balanced"


def relocation_figure(
    bias: pd.DataFrame, delta: pd.DataFrame, overall: pd.DataFrame
) -> None:
    """The three things the dose-response plot cannot show.

    ``s25a_dose_response.png`` plots signed bias and only that. It shows the
    negative band improving, which read alone says the intervention worked --
    the opposite of the conclusion. What it cannot show is that the gain is
    paid for: the positive-band regression occupies about 6% of a y-axis that
    `constant` and `xgboost` stretch to +-0.4, and the weighting that makes
    the two cancel (8 negative systems against 35 positive) is not a bias
    quantity at all.

    So these are the panels the conclusion actually rests on, and they map
    onto the discriminator written down before the run:

    A  Is the error removed, or moved? Delta-MAE per band *and* overall.
    B  What is the mechanism? `w`, between its two controls.
    C  Did anything get learned? Delta within-band slope, which a mean shift
       cannot move.

    The balanced arm only; the enriched arm's dose-response is the other
    figure's job.
    """
    methods = sorted(
        bias["method"].unique(),
        key=lambda m: (m == MEAN_SHIFT_CONTROL, m == INVARIANT_CONTROL, m),
    )
    y = {m: i for i, m in enumerate(methods)}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), sharey=True)

    def _band_delta(frame, column, band):
        sub = frame[frame["band"] == band].set_index("method")
        base = sub[sub["arm"] == BASELINE_ARM][column]
        arm = sub[sub["arm"] == HEADLINE_ARM][column]
        return (arm - base).dropna()

    # -- A: relocated or removed -------------------------------------- #
    ax = axes[0]
    series = {
        "negative": _band_delta(bias, "mae_mean", "negative"),
        "positive": _band_delta(bias, "mae_mean", "positive"),
        "overall": overall[overall["arm"] == HEADLINE_ARM].set_index("method")[
            "mae_vs_natural"
        ],
    }
    for label, values in series.items():
        for method, value in values.items():
            if method not in y or not np.isfinite(value):
                continue
            ax.scatter(
                value, y[method] + _ROW_OFFSET[label], s=66,
                marker=_ROW_MARKER[label], color=_color(method),
                edgecolor="white", linewidth=0.7, zorder=3,
            )
    ax.axvline(0.0, color="#52514e", linewidth=1.2, zorder=1)
    ax.set_title("A  error moved, not removed\n(ΔMAE vs natural)", fontsize=9)
    ax.set_xlabel("ΔMAE   ← better        worse →", fontsize=8)

    # -- B: the mechanism ---------------------------------------------- #
    ax = axes[1]
    w = delta[(delta["arm"] == HEADLINE_ARM) & (delta["band"] == "negative")]
    for r in w.itertuples():
        if r.method not in y or not np.isfinite(r.context_mean_sensitivity_mean):
            continue
        ax.errorbar(
            r.context_mean_sensitivity_mean, y[r.method],
            xerr=0 if not np.isfinite(r.context_mean_sensitivity_std)
            else r.context_mean_sensitivity_std,
            fmt="o", markersize=7, color=_color(r.method), capsize=3,
            elinewidth=1.1, markeredgecolor="white", markeredgewidth=0.7, zorder=3,
        )
    for xpos, note in ((0.0, "ignores\ncontext mean"), (1.0, "output IS the\ncontext mean")):
        ax.axvline(xpos, color="#52514e", linestyle=":", linewidth=1.2, zorder=1)
        ax.annotate(note, (xpos, len(methods) - 0.35), fontsize=7, ha="center",
                    color="#52514e")
    ax.set_title("B  mechanism: shrinkage toward\nthe context mean (w)", fontsize=9)
    ax.set_xlabel("w = Δbias / Δcontext mean   (bars: 3 seeds)", fontsize=8)

    # -- C: did it learn ------------------------------------------------ #
    ax = axes[2]
    for band in ("negative", "positive"):
        for method, value in _band_delta(bias, "slope_mean", band).items():
            if method not in y or not np.isfinite(value):
                continue
            ax.scatter(
                value, y[method] + _ROW_OFFSET[band], s=66,
                marker=_ROW_MARKER[band], color=_color(method),
                edgecolor="white", linewidth=0.7, zorder=3,
            )
    ax.axvline(0.0, color="#52514e", linewidth=1.2, zorder=1)
    ax.set_title("C  did it learn?\n(Δwithin-band slope)", fontsize=9)
    ax.set_xlabel("Δslope   ← worse        better →", fontsize=8)

    for ax in axes:
        ax.grid(axis="x", alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels(methods, fontsize=9)
    axes[0].set_ylim(-0.7, len(methods) - 0.1)
    handles = [
        plt.Line2D([], [], marker=_ROW_MARKER[k], color="#52514e", linestyle="",
                   markersize=6, label=k)
        for k in ("negative", "overall", "positive")
    ]
    axes[2].legend(handles=handles, fontsize=8, loc="upper left",
                   bbox_to_anchor=(1.02, 1.0), frameon=False, title="band",
                   title_fontsize=8)
    fig.suptitle(
        "S2.5a — balancing the context relocates the error and does not remove it "
        "(balanced arm vs natural)",
        fontsize=10,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{PREFIX}_relocation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# -- markdown -------------------------------------------------------------- #

TFMS = ("tabpfn", "tabicl", "causilo", "tabdpt")


def to_markdown(pairing, comp, bias, delta, invariance) -> str:
    out = ["# S2.5a — context balance and the deviation-class failure", ""]
    out += [
        "Read in this order: the pairing guarantee, then the invariance check, "
        "then what the context actually contained, and only then the deltas.",
        "",
        "## 1. Pairing guarantee",
        "",
        f"All arms query identical systems at every seed: "
        f"**{bool(pairing['identical_to_natural'].all())}** "
        f"({int(pairing['n_systems'].min())}–{int(pairing['n_systems'].max())} systems per seed).",
        "",
        "## 2. Invariance check — `unifac` ignores the context, so it must not move",
        "",
        "| arm | band | Δbias | Δmae |",
        "|---|---|---|---|",
    ]
    for r in invariance.itertuples():
        out.append(f"| {r.arm} | {r.band} | {r.d_bias_mean:+.2e} | {r.d_mae_mean:+.2e} |")
    out += ["", "## 3. Manipulation check — what the context actually contained", ""]
    out.append("| arm | neg fraction | rows neg/near/pos | systems neg/near/pos | context mean y |")
    out.append("|---|---|---|---|---|")
    for arm in [a for _, a in ARMS]:
        g = comp[comp["arm"] == arm]
        out.append(
            f"| {arm} | {g['negative_fraction'].mean():.3f} "
            f"| {g['context_rows_negative'].mean():.0f} / {g['context_rows_near_ideal'].mean():.0f} "
            f"/ {g['context_rows_positive'].mean():.0f} "
            f"| {g['context_systems_negative'].mean():.0f} / {g['context_systems_near_ideal'].mean():.0f} "
            f"/ {g['context_systems_positive'].mean():.0f} "
            f"| {g['context_mean_y'].mean():+.4f} |"
        )
    out += ["", "## 4. Bias by arm and band", "",
            "| band | method | arm | bias | slope | sign err | mae | cov90 | n_min |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in bias.itertuples():
        out.append(
            f"| {r.band} | `{r.method}` | {r.arm} | {r.bias_mean:+.3f} ± {r.bias_std:.3f} "
            f"| {r.slope_mean:.2f} "
            f"| {'' if not np.isfinite(r.sign_error_rate_mean) else f'{r.sign_error_rate_mean:.2f}'} "
            f"| {r.mae_mean:.3f} | {r.coverage_90_mean:.2f} | {int(r.n_systems_min)} |"
        )
    out += ["", "## 5. Change from the natural arm, net of the mean-shift control", "",
            "`d_bias_net` is the method's change minus `constant`'s change on the "
            "same band and seed. `constant` predicts the context mean, so its "
            "change is the pure mean-shift effect; what is left is what the "
            "in-context learning did.",
            "",
            "`w` is the context-mean sensitivity: the bias change divided by "
            "the change in the context's own mean. **w = 1 means the output is "
            "the context mean; w = 0 means the context mean is ignored.** It is "
            "the statistic a mean shift cannot hide behind, and `constant` "
            "sitting at 1.00 is what validates it.",
            "",
            "| band | method | arm | Δbias | w | Δslope | Δsign err |",
            "|---|---|---|---|---|---|---|"]
    for r in delta[delta["arm"] != BASELINE_ARM].itertuples():
        if r.method not in TFMS + (MEAN_SHIFT_CONTROL,):
            continue
        out.append(
            f"| {r.band} | `{r.method}` | {r.arm} | {r.d_bias_mean:+.3f} ± {r.d_bias_std:.3f} "
            f"| {'' if not np.isfinite(r.context_mean_sensitivity_mean) else f'{r.context_mean_sensitivity_mean:.2f}'} "
            f"| {r.d_slope_mean:+.2f} "
            f"| {'' if not np.isfinite(r.d_sign_error_rate_mean) else f'{r.d_sign_error_rate_mean:+.2f}'} |"
        )
    out += ["", "### How to read this", "",
            "| | negative-band bias | positive-band bias | within-band slope |",
            "|---|---|---|---|",
            "| **genuine fix** | → 0 | stays ≈ 0 | rises |",
            "| **mean shift only** | falls | goes negative | flat |",
            ""]
    return "\n".join(out)


def main() -> None:
    preds = load()
    pairing = query_pairing(preds)
    comp = context_composition()
    bands, _ = S25.system_bands()
    per_seed = _per_seed(preds, bands)
    bias = deviation_bias(per_seed)
    delta = paired_delta(per_seed, comp)
    overall = overall_accuracy(preds, bands)
    invariance = invariance_check(delta)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "query_pairing": pairing,
        "context_composition": comp,
        "deviation_bias": bias,
        "paired_delta": delta,
        "invariance_check": invariance,
        "overall_accuracy": overall,
    }.items():
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    md = TABLE_DIR / f"{PREFIX}.md"
    md.write_text(to_markdown(pairing, comp, bias, delta, invariance))
    print(f"wrote {md.relative_to(REPO_ROOT)}")

    dose_response_figure(bias, comp)
    print(f"wrote reports/figures/{PREFIX}_dose_response.png")
    relocation_figure(bias, delta, overall)
    print(f"wrote reports/figures/{PREFIX}_relocation.png")


if __name__ == "__main__":
    main()
