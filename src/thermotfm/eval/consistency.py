"""Thermodynamic-consistency metrics."""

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
    """Herington's temperature term, ``150 |Tmax - Tmin| / Tmin``, in per cent."""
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
    """Absolute difference in error between the two component orderings."""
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
