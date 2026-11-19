"""The zero-parameter physical answer, run *before* any model inference."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from thermotfm import schema

__all__ = [
    "NEIGHBOUR_X_WINDOW",
    "MIN_NEIGHBOUR_PAIRS",
    "MIN_SIGNAL_RATIO",
    "measurement_scatter",
    "null_predictions",
    "null_gate",
    "null_gate_by_group",
]

#: Two compositions closer than this, at the same temperature, are treated as a
#: repeat measurement for the purpose of estimating scatter.
NEIGHBOUR_X_WINDOW = 0.02

#: Below this many pairs the scatter estimate is not reported at all.
MIN_NEIGHBOUR_PAIRS = 5

#: A null error below this multiple of the measurement scatter means the property
#: is not separable from its own noise by any method.
MIN_SIGNAL_RATIO = 2.0


def measurement_scatter(
    table: pd.DataFrame,
    *,
    target: str = schema.LN_GAMMA1,
    x_window: float = NEIGHBOUR_X_WINDOW,
    min_pairs: int = MIN_NEIGHBOUR_PAIRS,
) -> float:
    """The data's own scatter in ``target``, from near-duplicate compositions."""
    diffs: list[float] = []
    for _, h in table.groupby(table[schema.T_K].round(0)):
        h = h.sort_values(schema.X1)
        x = h[schema.X1].to_numpy()
        y = h[target].to_numpy()
        for i in range(len(x) - 1):
            if x[i + 1] - x[i] < x_window:
                diffs.append(y[i + 1] - y[i])
    if len(diffs) < min_pairs:
        return float("nan")
    # Each difference is of two noisy values, hence the sqrt(2).
    return float(np.std(diffs) / np.sqrt(2))


def null_predictions(
    y_true: np.ndarray, *, ideal_value: float = 0.0
) -> dict[str, np.ndarray]:
    """The two nulls, as prediction arrays aligned with ``y_true``."""
    y_true = np.asarray(y_true, float)
    return {
        "zero_excess": np.full_like(y_true, float(ideal_value)),
        "dataset_mean": np.full_like(y_true, float(np.nanmean(y_true))),
    }


def null_gate(
    y_true: np.ndarray,
    *,
    scatter: float,
    ideal_value: float = 0.0,
    extra_nulls: dict[str, np.ndarray] | None = None,
    min_signal_ratio: float = MIN_SIGNAL_RATIO,
    label: str = "",
) -> pd.DataFrame:
    """One row per null: its error, the data's scatter, and the verdict."""
    y_true = np.asarray(y_true, float)
    nulls = null_predictions(y_true, ideal_value=ideal_value)
    if extra_nulls:
        nulls.update({k: np.asarray(v, float) for k, v in extra_nulls.items()})
    rows = []
    for name, pred in nulls.items():
        ok = np.isfinite(y_true) & np.isfinite(pred)
        mae = float(np.mean(np.abs(pred[ok] - y_true[ok]))) if ok.any() else np.nan
        ratio = mae / scatter if np.isfinite(scatter) and scatter > 0 else np.nan
        rows.append(
            {
                "target": label,
                "null": name,
                "n_rows": int(ok.sum()),
                "null_mae": mae,
                "measurement_scatter": float(scatter),
                "signal_ratio": ratio,
                "verdict": (
                    "unknown"
                    if not np.isfinite(ratio)
                    else ("signal" if ratio >= min_signal_ratio else "no signal")
                ),
            }
        )
    return pd.DataFrame(rows)


def null_gate_by_group(
    table: pd.DataFrame,
    *,
    target: str = schema.LN_GAMMA1,
    group: Sequence[str] = (schema.SYSTEM_ID,),
    ideal_value: float = 0.0,
) -> pd.DataFrame:
    """:func:`null_gate` per system, with the scatter estimated per system too."""
    out = []
    for keys, g in table.groupby(list(group), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        frame = null_gate(
            g[target].to_numpy(),
            scatter=measurement_scatter(g, target=target),
            ideal_value=ideal_value,
            label=target,
        )
        for col, val in zip(group, keys, strict=True):
            frame[col] = val
        out.append(frame)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
