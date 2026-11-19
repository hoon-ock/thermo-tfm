"""Does model scale move the small-k crossover?"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.models.heads import build_head
from thermotfm.models.toy_tfm import NanoTabPFNRegressor, ToyTFMArch

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: The regimes the gate criterion is about.
SMALL_K_TASKS = ("kshot_1_spread", "kshot_2_spread", "kshot_3_spread")


def parameter_count(arch: dict, head: dict) -> int:
    """Parameters of a toy model with this architecture."""
    model = NanoTabPFNRegressor.build(ToyTFMArch.from_mapping(arch), build_head(dict(head)))
    return int(sum(p.numel() for p in model.model.parameters()))


def _pooled_errors(predictions: pd.DataFrame, task: str) -> pd.Series:
    """MAE over **all query points**, per method -- matching the within-system evaluation table."""
    d = predictions[predictions.task == task]
    return (
        d.assign(ae=(d.y_true - d.pred_mean).abs()).groupby("method")["ae"].mean()
    )


def _per_system_errors(predictions: pd.DataFrame, task: str) -> pd.DataFrame:
    """MAE per (system, method) for one task, base orderings only."""
    d = predictions[
        (predictions.task == task) & (~predictions.system_id.str.endswith("_swapped"))
    ]
    return (
        d.assign(ae=(d.y_true - d.pred_mean).abs())
        .groupby(["system_id", "method"])["ae"]
        .mean()
        .unstack("method")
    )


def ratios_for_run(
    predictions: pd.DataFrame, thermo: str, general: str, nrtl: str = "nrtl_fit"
) -> pd.DataFrame:
    """Both headline ratios per task, pooled and normalised per system."""
    rows = []
    for task in sorted(predictions.task.unique()):
        err = _per_system_errors(predictions, task)
        pooled = _pooled_errors(predictions, task)
        if not {thermo, general, nrtl} <= set(err.columns):
            continue
        # Per-system normalisation uses each system's own thermo error as the
        # scale, so a system with a large signal cannot dominate the mean.
        rows.append(
            {
                "task": task,
                "pooled_thermo": pooled[thermo],
                "pooled_general": pooled[general],
                "pooled_nrtl": pooled[nrtl],
                "pooled_thermo_over_nrtl": pooled[thermo] / pooled[nrtl],
                "pooled_general_over_thermo": pooled[general] / pooled[thermo],
                "persystem_thermo_over_nrtl": float(np.median(err[thermo] / err[nrtl])),
                "persystem_general_over_thermo": float(np.median(err[general] / err[thermo])),
                "n_systems": int(len(err)),
            }
        )
    return pd.DataFrame(rows)


def collect(runs: dict[str, dict]) -> pd.DataFrame:
    """Assemble the scaling table.

    Args:
        runs: scale label -> ``{"eval_run": str, "params": int,
            "thermo": method name, "general": method name}``.
    """
    frames = []
    for label, spec in runs.items():
        path = EVAL_DIR / spec["eval_run"] / "predictions.parquet"
        if not Path(path).exists():
            continue
        predictions = pd.read_parquet(
            path, columns=["method", "task", "system_id", "y_true", "pred_mean"]
        )
        t = ratios_for_run(predictions, spec["thermo"], spec["general"])
        t.insert(0, "scale", label)
        t.insert(1, "params", spec["params"])
        frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def small_k_summary(t: pd.DataFrame) -> pd.DataFrame:
    """One row per scale: the two ratios averaged over k = 1, 2, 3."""
    small = t[t.task.isin(SMALL_K_TASKS)]
    return (
        small.groupby(["scale", "params"], sort=False)[
            [
                "pooled_thermo_over_nrtl",
                "persystem_thermo_over_nrtl",
                "pooled_general_over_thermo",
                "persystem_general_over_thermo",
            ]
        ]
        .mean()
        .reset_index()
        .sort_values("params")
    )


def crossover_k(t: pd.DataFrame, scale: str, column: str = "pooled_thermo_over_nrtl"):
    """Smallest k from which the thermo arm beats ``nrtl_fit`` **and keeps doing so**."""
    sub = t[t.scale == scale]
    ratios = {}
    for _, row in sub.iterrows():
        m = re.fullmatch(r"kshot_(\d+)_spread", str(row.task))
        if m:
            ratios[int(m.group(1))] = float(row[column])
    if not ratios:
        return None
    ks = sorted(ratios)
    for i, k in enumerate(ks):
        if all(ratios[j] <= 1.0 for j in ks[i:]):
            return float(k)
    return None
