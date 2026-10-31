"""Uncertainty metrics: NLL, interval coverage, interval width.

Gate G4 asks whether nominal 90% intervals cover roughly 80-95% of
observations. These functions take plain arrays so they work for any model
whose wrapper can produce quantiles, not just the toy TFM.
"""

from __future__ import annotations

import numpy as np


def nll_from_log_prob(log_prob: np.ndarray) -> float:
    """Mean negative log-likelihood from per-point log densities."""
    log_prob = np.asarray(log_prob, dtype=float)
    mask = np.isfinite(log_prob)
    if not mask.any():
        return float("nan")
    return float(-np.mean(log_prob[mask]))


def median_nll_from_log_prob(log_prob: np.ndarray) -> float:
    """Median negative log-likelihood -- robust to a few catastrophic points.

    An overconfident method can put a single query point 100 sigma into its
    tail, which dominates the mean NLL entirely. Reporting both says whether a
    method is uniformly miscalibrated or merely has a bad tail.
    """
    log_prob = np.asarray(log_prob, dtype=float)
    mask = np.isfinite(log_prob)
    if not mask.any():
        return float("nan")
    return float(-np.median(log_prob[mask]))


def gaussian_nll(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Mean NLL under a Gaussian with the given mean and std.

    Reported alongside the model's own NLL so that models without a density
    (e.g. a least-squares NRTL fit) are still comparable.
    """
    y_true = np.asarray(y_true, dtype=float)
    mean = np.asarray(mean, dtype=float)
    std = np.maximum(np.asarray(std, dtype=float), 1e-12)
    log_prob = -0.5 * np.log(2.0 * np.pi) - np.log(std) - 0.5 * ((y_true - mean) / std) ** 2
    return nll_from_log_prob(log_prob)


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of observations falling inside ``[lower, upper]``."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    if not mask.any():
        return float("nan")
    inside = (y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])
    return float(np.mean(inside))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean width of the predicted intervals (in ``ln gamma`` units)."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(lower) & np.isfinite(upper)
    if not mask.any():
        return float("nan")
    return float(np.mean(upper[mask] - lower[mask]))


def calibration_metrics(
    y_true: np.ndarray,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    log_prob: np.ndarray | None = None,
    level: float = 0.90,
) -> dict[str, float]:
    """Bundle the calibration metrics for one set of predictions.

    Args:
        y_true: observed targets.
        mean, std: predictive mean and std.
        lower, upper: the ``level`` central-interval bounds.
        log_prob: the model's own log density at ``y_true``, if it has one.
        level: nominal coverage, used only to name the output keys.

    Returns:
        Metric name -> value. ``coverage_90`` is the gate G4 number.
    """
    pct = int(round(level * 100))
    out = {
        f"coverage_{pct}": interval_coverage(y_true, lower, upper),
        f"interval_width_{pct}": mean_interval_width(lower, upper),
        "gaussian_nll": gaussian_nll(y_true, mean, std),
    }
    if log_prob is not None:
        out["nll"] = nll_from_log_prob(log_prob)
        out["nll_median"] = median_nll_from_log_prob(log_prob)
    else:
        out["nll"] = out["gaussian_nll"]
        out["nll_median"] = out["gaussian_nll"]
    return out
