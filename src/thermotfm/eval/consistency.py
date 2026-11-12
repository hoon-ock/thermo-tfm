"""Thermodynamic-consistency metrics.

Every function here takes dense arrays on a composition grid, so the *same*
code grades a generator's analytic curve and a model's predicted curve. That is
what makes the consistency columns of the S1.4 tables comparable across
methods.

A note on component-order symmetry in Framing A
-----------------------------------------------
The research plan lists "component-order symmetry violation" as a metric. In
Framing A the model maps ``(T, x1) -> ln gamma1`` for one component ordering,
and the two orderings of a system are *different tables with different
targets*: ordering 1 gives ``ln gamma_A(x_A)``, ordering 2 gives
``ln gamma_B(x_B)``. There is therefore no pure relabeling for the model to be
invariant to, and a naive "predict both orderings and difference them" metric
would compare two different physical quantities.

Two well-defined checks replace it, and together they cover what the plan
intends:

* :func:`gibbs_duhem_residual` and :func:`gibbs_duhem_integral_mismatch` take
  ``ln gamma1`` from ordering 1 and ``ln gamma2`` from ordering 2 and ask
  whether the pair describes one coherent system.
* :func:`ordering_error_gap` asks whether the model is equally accurate on both
  orderings. A model that implicitly assumes ``x1`` is the dilute component
  shows a large gap.

Row-permutation invariance of the context is a property of the architecture
rather than a research metric, so it is asserted in the tests instead.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

EPS = 1e-12


def _sorted_unique(x: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Sort by ``x`` and average duplicate ``x`` values, for finite differences."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    x = x[order]
    arrays = tuple(np.asarray(a, dtype=float)[order] for a in arrays)
    uniq, inverse = np.unique(x, return_inverse=True)
    if uniq.size == x.size:
        return (x, *arrays)
    counts = np.bincount(inverse, minlength=uniq.size)
    averaged = tuple(np.bincount(inverse, weights=a, minlength=uniq.size) / counts for a in arrays)
    return (uniq, *averaged)


def _scale(*arrays: np.ndarray) -> float:
    """A common normalisation scale: the largest peak-to-peak span, floored."""
    spans = [float(np.ptp(np.asarray(a, dtype=float))) for a in arrays]
    return max(max(spans), 0.05)


def pure_limit_violation(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray | None = None,
    *,
    n_extrap: int = 4,
) -> dict[str, float]:
    """How far the curves miss the pure-component limits.

    Thermodynamics requires ``ln gamma1 -> 0`` as ``x1 -> 1`` and
    ``ln gamma2 -> 0`` as ``x1 -> 0``. A grid rarely contains the exact
    endpoint, so a straight line is fitted through the ``n_extrap`` points
    nearest each limit and extrapolated to it.

    Args:
        x1: composition grid.
        ln_gamma1: ``ln gamma1`` on that grid.
        ln_gamma2: ``ln gamma2`` on that grid; optional.
        n_extrap: points used for the local linear extrapolation.

    Returns:
        ``{"pure_limit_1": |ln gamma1(x1=1)|, "pure_limit_2": |ln gamma2(x1=0)|,
        "pure_limit_max": max of the two}``. Missing entries are NaN.
    """
    x, g1 = _sorted_unique(x1, ln_gamma1)
    k = max(2, min(n_extrap, x.size))

    def extrapolate(xs: np.ndarray, ys: np.ndarray, target: float) -> float:
        if xs.size < 2 or np.ptp(xs) < EPS:
            return float(abs(ys[-1]))
        slope, intercept = np.polyfit(xs, ys, 1)
        return float(abs(slope * target + intercept))

    out = {"pure_limit_1": extrapolate(x[-k:], g1[-k:], 1.0), "pure_limit_2": float("nan")}
    if ln_gamma2 is not None:
        _, g2 = _sorted_unique(x1, ln_gamma2)
        out["pure_limit_2"] = extrapolate(x[:k], g2[:k], 0.0)
    out["pure_limit_max"] = float(np.nanmax([out["pure_limit_1"], out["pure_limit_2"]]))
    return out


def gibbs_duhem_residual(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    x_range: tuple[float, float] = (0.05, 0.95),
) -> dict[str, float]:
    """Finite-difference Gibbs-Duhem residual at constant temperature.

    At constant ``T`` (and ``P``), ``x1 dln(gamma1)/dx1 + x2 dln(gamma2)/dx1 = 0``
    for any model derived from an excess-Gibbs-energy function. Derivatives are
    central differences via :func:`numpy.gradient`.

    Args:
        x1: composition grid, at a single temperature.
        ln_gamma1, ln_gamma2: the two curves on that grid.
        x_range: the residual is evaluated inside this window; the ``x1`` and
            ``x2`` weights make the ends numerically delicate.

    Returns:
        ``gd_residual`` (RMS, in ``ln gamma`` per unit mole fraction),
        ``gd_residual_norm`` (divided by the curves' span, so it is comparable
        across systems of different non-ideality), and ``gd_max``.
    """
    x, g1, g2 = _sorted_unique(x1, ln_gamma1, ln_gamma2)
    nan = {"gd_residual": float("nan"), "gd_residual_norm": float("nan"), "gd_max": float("nan")}
    if x.size < 3:
        return nan

    d1 = np.gradient(g1, x)
    d2 = np.gradient(g2, x)
    residual = x * d1 + (1.0 - x) * d2

    mask = (x >= x_range[0]) & (x <= x_range[1])
    if mask.sum() < 3:
        return nan
    residual = residual[mask]
    rms = float(np.sqrt(np.mean(residual**2)))
    return {
        "gd_residual": rms,
        "gd_residual_norm": rms / _scale(g1, g2),
        "gd_max": float(np.max(np.abs(residual))),
    }


def gibbs_duhem_implied_ln_gamma2(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    *,
    x_max: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """``ln gamma2`` as Gibbs-Duhem implies it from the ``ln gamma1`` curve alone.

    Integrating ``dln(gamma2) = -(x1 / x2) dln(gamma1)`` outward from the
    dilute end determines one coefficient from the other. The result is
    anchored at zero on the first grid point, because the integration begins
    at the grid's lowest ``x1`` rather than at exactly 0 — so it is a *shape*,
    to be compared against ``ln gamma2 - ln gamma2[0]``.

    **This exists so that a figure can draw the curve behind the number.**
    :func:`gibbs_duhem_integral_mismatch` used to compute this array and
    discard it, which left a plot with two bad options: re-derive the three
    lines and risk the anchoring convention or the ``x_max`` truncation
    drifting, or plot something that is not quite what the published residual
    measures. Both callers now share one implementation, so the curve in a
    figure is by construction the curve the metric scored.

    Returns:
        ``(x, implied)`` on the truncated grid. The integrand diverges as
        ``x1 -> 1``, which is what ``x_max`` is for.
    """
    x = np.asarray(x1, dtype=float)
    g1 = np.asarray(ln_gamma1, dtype=float)
    mask = x <= x_max
    x, g1 = x[mask], g1[mask]
    integrand = -(x / np.maximum(1.0 - x, EPS)) * np.gradient(g1, x)
    implied = cumulative_trapezoid(integrand, x, initial=0.0)
    return x, implied - implied[0]


def gibbs_duhem_integral_mismatch(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    x_max: float = 0.9,
) -> dict[str, float]:
    """Integral form of Gibbs-Duhem, reported directly in ``ln gamma`` units.

    Integrating ``dln(gamma2) = -(x1 / x2) dln(gamma1)`` from ``x1 = 0``, where
    ``ln gamma2 = 0``, predicts ``ln gamma2`` from the ``ln gamma1`` curve
    alone. Comparing that prediction with the supplied ``ln gamma2`` gives a
    mismatch in the same units as MAE, which makes it easier to read than the
    derivative residual.

    The integrand diverges as ``x1 -> 1``, so the comparison stops at ``x_max``.

    Returns:
        ``gd_integral_mismatch`` (RMS) and ``gd_integral_mismatch_norm``.
    """
    x, g1, g2 = _sorted_unique(x1, ln_gamma1, ln_gamma2)
    nan = {"gd_integral_mismatch": float("nan"), "gd_integral_mismatch_norm": float("nan")}
    mask = x <= x_max
    if mask.sum() < 3:
        return nan
    x, g1, g2 = x[mask], g1[mask], g2[mask]

    _, implied = gibbs_duhem_implied_ln_gamma2(x, g1, x_max=x_max)
    # Both curves are anchored at the grid's lowest x1 before comparing, since
    # the integration starts there rather than at exactly 0.
    diff = implied - (g2 - g2[0])
    rms = float(np.sqrt(np.mean(diff**2)))
    return {
        "gd_integral_mismatch": rms,
        "gd_integral_mismatch_norm": rms / _scale(g1, g2),
    }


def smoothness(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    *,
    x_range: tuple[float, float] = (0.05, 0.95),
) -> dict[str, float]:
    """Curve roughness of ``ln gamma1``.

    Physical ``ln gamma`` curves are smooth. Two complementary statistics:

    * ``roughness_norm`` -- RMS second derivative divided by the curve's span.
      Across 150 random systems per model the median is 2.1-2.8 for all three
      of NRTL, Wilson and UNIQUAC, but the upper tail reaches 14-34 because
      near-ideal systems have a small span in the denominator. So this is a
      *comparative* statistic, not one with a universal pass band: corrupting a
      given curve raises it by >=1.9x for piecewise-linear interpolation and
      >=3.4x for a visible wiggle. The ``x_range`` window excludes the
      pure-component ends, where real curvature is genuinely large and would
      otherwise dominate the statistic.
    * ``slope_oscillation`` -- total variation of the first derivative divided
      by its range. Exactly 1 when the slope changes monotonically; values
      above 1 come from genuinely S-shaped curves. Over ~8900 random analytic
      systems (3000 draws per model) the 99th percentile was 1.5-1.9 and the
      maximum 2.66, with none above 3.0, so this statistic *does* have a
      universal pass band for thermodynamically valid curves -- while a jagged
      curve scores 5-10. Unlike ``roughness_norm`` it does not depend on grid
      density. It is blind to kinks in an otherwise convex curve, which is why
      both statistics are reported.

    Args:
        x1: composition grid.
        ln_gamma1: curve on that grid.
        x_range: interior window the statistics are computed over.
    """
    x, g1 = _sorted_unique(x1, ln_gamma1)
    nan = {
        "roughness": float("nan"),
        "roughness_norm": float("nan"),
        "slope_oscillation": float("nan"),
    }
    if x.size < 5:
        return nan

    first = np.gradient(g1, x)
    second = np.gradient(first, x)
    mask = (x >= x_range[0]) & (x <= x_range[1])
    if mask.sum() < 5:
        return nan

    rms = float(np.sqrt(np.mean(second[mask] ** 2)))
    d1 = first[mask]
    span_d1 = float(np.ptp(d1))
    oscillation = float(np.sum(np.abs(np.diff(d1))) / span_d1) if span_d1 > EPS else float("nan")
    return {
        "roughness": rms,
        "roughness_norm": rms / _scale(g1),
        "slope_oscillation": oscillation,
    }


def ordering_error_gap(error_ordering1: float, error_ordering2: float) -> float:
    """Absolute difference in error between the two component orderings.

    See the module docstring: this is the Framing A stand-in for the plan's
    component-order symmetry metric. 0 means the model treats ``x1`` and
    ``x2`` as interchangeable roles; a large value means it has learned an
    ordering-dependent shortcut.
    """
    if not (np.isfinite(error_ordering1) and np.isfinite(error_ordering2)):
        return float("nan")
    return float(abs(error_ordering1 - error_ordering2))


def consistency_metrics(
    x1: np.ndarray, ln_gamma1: np.ndarray, ln_gamma2: np.ndarray | None = None
) -> dict[str, float]:
    """Run every single-temperature consistency metric on one curve pair."""
    out = pure_limit_violation(x1, ln_gamma1, ln_gamma2)
    out.update(smoothness(x1, ln_gamma1))
    if ln_gamma2 is not None:
        out.update(gibbs_duhem_residual(x1, ln_gamma1, ln_gamma2))
        out.update(gibbs_duhem_integral_mismatch(x1, ln_gamma1, ln_gamma2))
    return out
