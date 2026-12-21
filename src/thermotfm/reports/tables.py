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


def to_markdown(table: pd.DataFrame, title: str = "") -> str:
    """Render a formatted table as markdown with an optional heading."""
    header = f"### {title}\n\n" if title else ""
    return header + table.to_markdown() + "\n"
