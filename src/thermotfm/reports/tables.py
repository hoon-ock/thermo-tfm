"""Summary tables, built from the raw prediction files and nothing else.

Aggregation order matters and is the same everywhere: metrics are computed
**per seed** first (pooling over systems and query points), then summarised as
mean +/- std **across seeds**. Pooling across seeds first would understate the
spread, and the spread is the thing that says whether a difference between two
priors is real (CLAUDE.md: report mean +/- std over multiple seeds).

For the toy TFM a seed indexes a pretraining checkpoint as well as the task
split, so the reported std covers both sources of variation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.eval import accuracy, calibration

GROUP = ["split", "task", "method"]


def _per_seed_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and calibration per (split, task, method, seed)."""
    rows = []
    for (split, task, method, seed), g in predictions.groupby(
        ["split", "task", "method", "seed"], sort=True
    ):
        y = g["y_true"].to_numpy()
        rows.append(
            {
                "split": split,
                "task": task,
                "method": method,
                "seed": seed,
                "n_query": len(g),
                "n_systems": g["system_id"].nunique(),
                **accuracy.accuracy_metrics(y, g["pred_mean"].to_numpy()),
                **calibration.calibration_metrics(
                    y,
                    mean=g["pred_mean"].to_numpy(),
                    std=g["pred_std"].to_numpy(),
                    lower=g["pred_lo90"].to_numpy(),
                    upper=g["pred_hi90"].to_numpy(),
                    log_prob=g["log_prob"].to_numpy(),
                ),
            }
        )
    return pd.DataFrame(rows)


def _summarise(per_seed: pd.DataFrame, metrics: list[str], group: list[str]) -> pd.DataFrame:
    """Mean, std and seed count per group, for the named metrics."""
    agg = {m: ["mean", "std"] for m in metrics}
    out = per_seed.groupby(group, sort=True).agg(agg)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = per_seed.groupby(group, sort=True).size()
    return out.reset_index()


def accuracy_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE of ``ln gamma``, mean +/- std over seeds."""
    return _summarise(_per_seed_metrics(predictions), ["mae", "rmse"], GROUP)


def calibration_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Coverage of the nominal 90% interval, its width, and NLL (gate G4)."""
    return _summarise(
        _per_seed_metrics(predictions),
        ["coverage_90", "interval_width_90", "nll", "nll_median"],
        GROUP,
    )


def kshot_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """k-shot learning curve: MAE against the number of context measurements."""
    kshot = predictions[predictions["task"].str.startswith("kshot")].copy()
    if kshot.empty:
        return pd.DataFrame()
    kshot["k"] = kshot["n_context"].astype(int)
    per_seed = _per_seed_metrics(kshot)
    per_seed["k"] = (
        per_seed["task"].str.extract(r"kshot_(\d+)", expand=False).astype(int)
    )
    return _summarise(per_seed, ["mae", "rmse", "coverage_90"], ["split", "k", "method"])


CONSISTENCY_METRICS = [
    "pure_limit_max",
    "gd_residual_norm",
    "gd_integral_mismatch_norm",
    "roughness_norm",
    "slope_oscillation",
]


def shrinkage_table(
    predictions: pd.DataFrame, label_map: dict[str, str] | None = None
) -> pd.DataFrame:
    """Regress ``predicted = a + b * true`` per (split, task, method).

    The diagnostic MAE cannot give. ``b`` is how far the prediction moves when
    the truth moves: ``b < 1`` means the model under-reacts, and on a target
    clustered near zero that is an excellent way to minimise MAE while
    tracking little of the real variation. S2.4's D2 numbers are exactly that
    case: the lowest MAE of the three datasets and the worst skill against a
    predict-the-mean floor.

    **The slope is two things at once**, which is why ``r2`` and
    ``dispersion_ratio`` are reported beside it::

        slope = corr(pred, true) * ( sd(pred) / sd(true) )

    A slope below 1 can mean narrow predictions, noisy ones, or both, and the
    two readings are not interchangeable. UNIFAC on D2 scores 0.927 with a
    dispersion ratio of 1.003 -- its predictions span exactly the right range
    and the deficit is pure scatter, so calling that "hedging" would be
    false. The same method on D1 scores 0.616 at a ratio of 0.800, where the
    compression is real. ``dispersion_ratio`` is computed directly rather
    than as ``slope / sqrt(r2)``, which loses the sign on a negative slope.

    Shared rather than per-report because two steps now draw the same figure
    from it -- S2.4's own run and S3.6's paired k ladder -- and a parity slope
    computed two ways is a parity slope nobody can check.

    ``label_map`` renames ``split`` into the short dataset label a report
    prefers; unmapped splits keep their own name.
    """
    label_map = label_map or {}
    rows = []
    for (split, task, method), g in predictions.groupby(["split", "task", "method"]):
        g = g[np.isfinite(g.pred_mean) & np.isfinite(g.y_true)]
        if len(g) < 10 or g.y_true.std() == 0:
            continue
        slope, intercept = np.polyfit(g.y_true, g.pred_mean, 1)
        resid = g.pred_mean - (intercept + slope * g.y_true)
        ss_tot = float(((g.pred_mean - g.pred_mean.mean()) ** 2).sum())
        rows.append(
            {
                "split": split,
                "dataset": label_map.get(split, split),
                "task": task,
                "method": method,
                "slope": round(float(slope), 4),
                "intercept": round(float(intercept), 4),
                "r2": round(1 - float((resid**2).sum()) / ss_tot, 4) if ss_tot else np.nan,
                "dispersion_ratio": round(
                    float(g.pred_mean.std() / g.y_true.std()), 4
                ),
                "n_rows": len(g),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "task", "method"])


def consistency_table(consistency: pd.DataFrame) -> pd.DataFrame:
    """Thermodynamic-consistency scores of the predicted curves.

    Reported as the **median over systems** within each seed, then mean +/- std
    across seeds. The median is used inside a seed because these metrics are
    ratios with heavy right tails -- a handful of near-ideal systems would
    otherwise dominate a mean.

    The ``ground_truth`` row is the generator's exact curve on the same grid.
    It is the reference that makes the other rows readable, not a competitor.

    A caveat worth carrying into the write-up: a flat prediction satisfies
    Gibbs-Duhem and smoothness *trivially*, so the ``constant`` baseline scores
    ~0 on those columns. Consistency columns are only meaningful read
    alongside accuracy and ``pure_limit_max``.
    """
    if consistency.empty:
        return pd.DataFrame()
    per_seed = (
        consistency.groupby(["split", "method", "seed"], sort=True)[CONSISTENCY_METRICS]
        .median()
        .reset_index()
    )
    return _summarise(per_seed, CONSISTENCY_METRICS, ["split", "method"])


def ordering_gap_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Does a method do equally well on both component orderings?

    The Framing A stand-in for the plan's component-order symmetry metric (see
    :mod:`thermotfm.eval.consistency`). A model that has learned an
    ordering-dependent shortcut -- for instance treating ``x1`` as the dilute
    component -- shows a large gap.
    """
    df = predictions.copy()
    df["ordering"] = np.where(
        df["system_id"].str.endswith("_swapped"), "swapped", "base"
    )
    rows = []
    for (split, task, method, seed, ordering), g in df.groupby(
        ["split", "task", "method", "seed", "ordering"], sort=True
    ):
        rows.append(
            {
                "split": split,
                "task": task,
                "method": method,
                "seed": seed,
                "ordering": ordering,
                "mae": accuracy.mae(g["y_true"].to_numpy(), g["pred_mean"].to_numpy()),
            }
        )
    wide = (
        pd.DataFrame(rows)
        .pivot_table(index=["split", "task", "method", "seed"], columns="ordering", values="mae")
        .reset_index()
    )
    if "base" not in wide or "swapped" not in wide:
        return pd.DataFrame()
    wide["ordering_gap"] = (wide["base"] - wide["swapped"]).abs()
    return _summarise(wide, ["ordering_gap", "base", "swapped"], GROUP)


def format_mean_std(
    table: pd.DataFrame, metric: str, *, decimals: int = 4, lower_is_better: bool = True
) -> pd.DataFrame:
    """Pivot one metric into a method x task grid of ``mean +/- std`` strings.

    The best value in each column is marked with ``*``.
    """
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    if mean_col not in table.columns:
        raise KeyError(f"{metric!r} not in table; have {sorted(table.columns)}")

    index_cols = [c for c in ("split", "k", "task") if c in table.columns]
    pivot_mean = table.pivot_table(
        index="method", columns=index_cols, values=mean_col, dropna=False
    )
    # With a single seed every std is NaN, and pivot_table would drop those
    # columns entirely. Reindex onto the mean's axes so the two always align.
    pivot_std = table.pivot_table(
        index="method", columns=index_cols, values=std_col, dropna=False
    ).reindex(index=pivot_mean.index, columns=pivot_mean.columns)

    out = pd.DataFrame(index=pivot_mean.index, columns=pivot_mean.columns, dtype=object)
    for col in pivot_mean.columns:
        column = pivot_mean[col]
        # `ground_truth` is a reference row, not a competitor for "best".
        competitors = column.drop(labels=["ground_truth"], errors="ignore").dropna()
        if len(competitors):
            best = competitors.min() if lower_is_better else competitors.max()
        else:
            best = np.nan
        for method in pivot_mean.index:
            m, s = pivot_mean.loc[method, col], pivot_std.loc[method, col]
            if pd.isna(m):
                out.loc[method, col] = ""
                continue
            star = "*" if (method != "ground_truth" and np.isclose(m, best)) else " "
            spread = 0.0 if pd.isna(s) else s
            out.loc[method, col] = f"{m:.{decimals}f} +/- {spread:.{decimals}f}{star}"
    return out


def to_markdown(table: pd.DataFrame, title: str = "") -> str:
    """Render a formatted table as markdown with an optional heading."""
    header = f"### {title}\n\n" if title else ""
    return header + table.to_markdown() + "\n"
