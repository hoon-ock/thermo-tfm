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


#: The area test's own pass band, from the applied-thermodynamics literature
#: rather than from this project: an isothermal binary set is accepted as
#: consistent when ``D <= 2`` per cent. Reported as a constant because it is
#: the **second** metric here with a universal threshold -- the first is
#: :data:`smoothness`'s 2.66 oscillation ceiling -- and a threshold nobody can
#: tune is worth more than a ratio against a reference method.
AREA_TEST_D_LIMIT = 2.0

#: Herington's companion criterion for data taken at varying temperature:
#: accept when ``|D - J| < 10``. Both halves are percentages.
HERINGTON_DJ_LIMIT = 10.0


def area_test(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    x_range: tuple[float, float] = (0.0, 1.0),
    n_extrap: int = 4,
) -> dict[str, float]:
    """Redlich-Kister area test, the form applied thermodynamics actually uses.

    For an isothermal binary,

        int_0^1 ln(gamma1 / gamma2) dx1 = 0

    because ``G^E/RT = x1 ln gamma1 + x2 ln gamma2`` vanishes at both pure ends
    and ``d(G^E/RT)/dx1 = ln(gamma1/gamma2)`` by Gibbs-Duhem. So this one
    scalar bundles **both** constraints the project measures separately: a
    curve pair passes only if it is coupled *and* lands its pure limits.

    Why it is here when two Gibbs-Duhem metrics already are: those report a
    residual whose size can only be read against another method's residual,
    which is how a discretisation floor came to be quoted as a 12,000-fold
    ratio. The area test is reported as ``D``, a **percentage of the curve's
    own area**, and the literature accepts ``D <= 2``
    (:data:`AREA_TEST_D_LIMIT`). That makes a model's answer pass or fail on
    its own, with no reference method in the denominator.

    **The integral is closed onto [0, 1] rather than taken as the grid lies.**
    The integrand is finite at both ends -- it tends to ``ln gamma1^inf`` as
    ``x1 -> 0`` and to ``-ln gamma2^inf`` as ``x1 -> 1`` -- so the uncovered
    slivers can be estimated by extending it linearly through its
    ``n_extrap`` nearest points, exactly as :func:`pure_limit_violation`
    extrapolates to the limits. This is not cosmetic. Over 300 exact analytic
    NRTL, Wilson and UNIQUAC systems on the project's own 0.005-0.995 grid the
    *truncated* ``D`` has median 0.399% and reaches **5.21%** -- past the
    literature's own limit, from arithmetic alone, because a near-ideal pair
    has little area in the denominator. Closed, the same curves have median
    0.0008% and reach **0.019%**, which is a hundredfold below the limit.
    Measured in `reports/tables/coupling/coupling_area_floor.csv`, which
    regenerates from `experiments/s36d_coupling.py`. The
    truncated value is kept as ``area_test_D_pct_grid`` so the size of the
    correction stays visible, and ``area_tail_bound`` bounds what was added.

    **What it is blind to.** A wiggle symmetric about the true curve integrates
    away: perturbing an exact ``ln gamma2`` by ``0.05 sin(8 pi x)`` *lowers*
    ``D``. The area test grades the coupling, not the shape, which is why
    :func:`smoothness` is reported beside it.

    Args:
        x1: composition grid, at a single temperature.
        ln_gamma1, ln_gamma2: the two curves on that grid.
        x_range: restrict the integration window; the default uses the whole
            grid.
        n_extrap: points used for each end extension.

    Returns:
        ``area_net`` (signed integral, zero when consistent), ``area_gross``
        (integral of the absolute integrand, the denominator),
        ``area_test_D_pct`` (``100 |net| / gross``), the same two on the grid
        as given (``area_net_grid``, ``area_test_D_pct_grid``),
        ``area_tail_bound`` (worst case the closure could have been worth) and
        ``area_x_lo`` / ``area_x_hi`` (what the grid actually covered).
    """
    x, g1, g2 = _sorted_unique(x1, ln_gamma1, ln_gamma2)
    keys = (
        "area_net", "area_gross", "area_test_D_pct", "area_net_grid",
        "area_test_D_pct_grid", "area_tail_bound", "area_x_lo", "area_x_hi",
    )
    nan = dict.fromkeys(keys, float("nan"))
    mask = (x >= x_range[0]) & (x <= x_range[1])
    if mask.sum() < max(3, n_extrap):
        return nan
    x, g1, g2 = x[mask], g1[mask], g2[mask]
    integrand = g1 - g2

    def ratio(net: float, gross: float) -> float:
        # A near-ideal pair has almost no area either way, so the ratio is
        # meaningless rather than excellent. NaN for the caller to drop.
        return 100.0 * abs(net) / gross if gross > EPS else float("nan")

    net_grid = float(np.trapezoid(integrand, x))
    gross_grid = float(np.trapezoid(np.abs(integrand), x))

    xs, ys = list(map(float, x)), list(map(float, integrand))
    k = max(2, min(n_extrap, x.size))
    if x[0] > 0.0:
        slope, intercept = np.polyfit(x[:k], integrand[:k], 1)
        xs.insert(0, 0.0)
        ys.insert(0, float(intercept))
    if x[-1] < 1.0:
        slope, intercept = np.polyfit(x[-k:], integrand[-k:], 1)
        xs.append(1.0)
        ys.append(float(slope + intercept))
    xc, yc = np.asarray(xs), np.asarray(ys)
    net = float(np.trapezoid(yc, xc))
    gross = float(np.trapezoid(np.abs(yc), xc))

    tail = float(
        abs(integrand[0]) * max(float(x[0]), 0.0)
        + abs(integrand[-1]) * max(1.0 - float(x[-1]), 0.0)
    )
    return {
        "area_net": net,
        "area_gross": gross,
        "area_test_D_pct": ratio(net, gross),
        "area_net_grid": net_grid,
        "area_test_D_pct_grid": ratio(net_grid, gross_grid),
        "area_tail_bound": tail,
        "area_x_lo": float(x[0]),
        "area_x_hi": float(x[-1]),
    }


def herington_J_pct(T_K: np.ndarray) -> float:
    """Herington's temperature term, ``150 |Tmax - Tmin| / Tmin``, in per cent.

    The area test above assumes one temperature. Most ThermoML VLE is
    isobaric, so a set spans a temperature range and ``D`` picks up a term
    that is not an inconsistency. Herington's thermal correction is the
    standard answer: accept when ``|D - J| < 10``
    (:data:`HERINGTON_DJ_LIMIT`).

    Returns 0.0 for a single temperature, which is the isothermal case and
    makes ``|D - J|`` reduce to ``D``.
    """
    T = np.asarray(T_K, dtype=float)
    T = T[np.isfinite(T)]
    if T.size == 0:
        return float("nan")
    lo = float(np.min(T))
    if lo <= EPS:
        return float("nan")
    return float(150.0 * (float(np.max(T)) - lo) / lo)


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
        out.update(area_test(x1, ln_gamma1, ln_gamma2))
    return out
