"""Summary tables, built from the raw prediction files and nothing else."""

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
    """Regress ``predicted = a + b * true`` per (split, task, method)."""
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
                # Pooled over exactly the rows the regression was fitted on,
                # so the parity panels can print an error beside the fit
                # without a second population. **Not** the project's headline
                # MAE, which is the median over systems (`s36_learning_curve`)
                # -- a pooled mean lets the largest systems decide, which is
                # why the ladder does not use it.
                "mae": round(float(np.mean(np.abs(g.pred_mean - g.y_true))), 4),
                "r2": round(1 - float((resid**2).sum()) / ss_tot, 4) if ss_tot else np.nan,
                "dispersion_ratio": round(
                    float(g.pred_mean.std() / g.y_true.std()), 4
                ),
                "n_rows": len(g),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "task", "method"])


def consistency_table(consistency: pd.DataFrame) -> pd.DataFrame:
    """Thermodynamic-consistency scores of the predicted curves."""
    if consistency.empty:
        return pd.DataFrame()
    per_seed = (
        consistency.groupby(["split", "method", "seed"], sort=True)[CONSISTENCY_METRICS]
        .median()
        .reset_index()
    )
    return _summarise(per_seed, CONSISTENCY_METRICS, ["split", "method"])


def ordering_gap_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Does a method do equally well on both component orderings?"""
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
    """Pivot one metric into a method x task grid of ``mean +/- std`` strings."""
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
