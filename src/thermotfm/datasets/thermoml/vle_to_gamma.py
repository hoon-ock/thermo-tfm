"""Convert binary VLE measurements to activity coefficients.

Modified Raoult's law::

    gamma_i = y_i * P / (x_i * Psat_i(T))

Saturation pressures come from :class:`thermo.VaporPressure`, which carries
several fitted correlations per compound (Wagner, DIPPR, Antoine, ...). We take
its default and **also evaluate a second correlation** to measure the spread:
``Psat`` enters ``ln gamma`` logarithmically, so a 2% disagreement between
correlations is a 0.02 systematic error in ``ln gamma`` -- comparable to the
measurement noise we put in the synthetic prior, and the dominant systematic
error in this conversion. It is recorded per system in the data card rather
than hidden.

What this assumes, and when it breaks
-------------------------------------
Modified Raoult's law treats the vapour as an ideal gas and drops the Poynting
correction and the fugacity-coefficient ratio. That is sound at low pressure
and degrades as pressure rises, so :data:`MAX_PRESSURE_PA` excludes points
above 200 kPa. Every exclusion is counted and reported -- a silently shortened
dataset would look like clean data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from thermo import VaporPressure

#: Above this, the ideal-vapour assumption is no longer safe enough for a
#: reference dataset. Classic low-pressure VLE sits at or below 101.3 kPa.
MAX_PRESSURE_PA = 200_000.0

#: Compositions this close to pure are dropped: ``gamma`` divides by ``x``, so
#: the relative error explodes, and the measurement itself is least reliable there.
MIN_MOLE_FRACTION = 1e-3

#: ``|ln gamma|`` beyond this means the conversion has gone wrong (usually a
#: mismatched component index or a bad ``Psat``), not a real measurement.
MAX_ABS_LN_GAMMA = 6.0


@dataclass
class ConversionStats:
    """Why points were dropped. Reported, never silent."""

    n_input: int = 0
    n_kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    #: CAS -> max relative disagreement between two Psat correlations.
    psat_spread: dict[str, float] = field(default_factory=dict)

    def drop(self, reason: str, count: int = 1) -> None:
        if count:
            self.dropped[reason] = self.dropped.get(reason, 0) + count

    def as_dict(self) -> dict:
        return {
            "n_input": self.n_input,
            "n_kept": self.n_kept,
            "n_dropped": self.n_input - self.n_kept,
            "dropped_by_reason": dict(self.dropped),
            "psat_relative_spread_between_correlations": {
                k: round(v, 5) for k, v in self.psat_spread.items()
            },
        }


@lru_cache(maxsize=64)
def _vapor_pressure(cas: str) -> VaporPressure:
    return VaporPressure(CASRN=cas)


def psat_pa(cas: str, T_K: np.ndarray) -> np.ndarray:
    """Saturation pressure in Pa at each temperature."""
    vp = _vapor_pressure(cas)
    return np.array([vp.T_dependent_property(float(t)) for t in np.atleast_1d(T_K)], dtype=float)


def psat_spread(cas: str, T_K: np.ndarray) -> float:
    """Max relative disagreement across correlations **valid at these temperatures**.

    Honouring each correlation's own ``T_limits`` is not a detail. Water at
    351.5 K is inside the range of seven correlations, which agree to 0.2%, and
    outside ``ANTOINE_WEBBOOK``'s stated 379-573 K band, where it extrapolates
    to 23 kPa against a true 44 kPa. Including that extrapolation reports a 48%
    spread and makes sound data look unusable.

    Returns 0.0 when fewer than two correlations are valid over the range.
    """
    vp = _vapor_pressure(cas)
    T = np.atleast_1d(np.asarray(T_K, dtype=float))
    limits = getattr(vp, "T_limits", {}) or {}

    curves = []
    for method in sorted(m for m in getattr(vp, "all_methods", set()) if m):
        bounds = limits.get(method)
        if bounds is not None and not (bounds[0] <= T.min() and T.max() <= bounds[1]):
            continue
        try:
            values = np.array([vp.calculate(float(t), method) for t in T], dtype=float)
        except Exception:
            continue
        if np.all(np.isfinite(values)) and np.all(values > 0):
            curves.append(values)
    if len(curves) < 2:
        return 0.0
    stack = np.vstack(curves)
    return float(np.max((stack.max(axis=0) - stack.min(axis=0)) / stack.max(axis=0)))


def vle_to_ln_gamma(
    T_K: np.ndarray,
    P_Pa: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    cas1: str,
    cas2: str,
    stats: ConversionStats | None = None,
) -> dict[str, np.ndarray]:
    """Convert one VLE series to ``ln gamma`` for both components.

    Args:
        T_K, P_Pa, x1, y1: row-aligned measurements, SI units.
        cas1, cas2: CAS numbers, used to look up saturation pressures.
        stats: accumulates exclusion counts and the ``Psat`` spread.

    Returns:
        Row-aligned ``T_K``, ``P_Pa``, ``x1``, ``y1``, ``ln_gamma1``,
        ``ln_gamma2``, containing only the points that survived filtering.
    """
    T_K, P_Pa = np.asarray(T_K, float), np.asarray(P_Pa, float)
    x1, y1 = np.asarray(x1, float), np.asarray(y1, float)
    stats = stats or ConversionStats()
    stats.n_input += x1.size

    keep = np.ones(x1.shape, dtype=bool)

    def reject(mask: np.ndarray, reason: str) -> None:
        nonlocal keep
        newly = mask & keep
        stats.drop(reason, int(newly.sum()))
        keep &= ~mask

    finite = np.isfinite(T_K) & np.isfinite(P_Pa) & np.isfinite(x1) & np.isfinite(y1)
    reject(~finite, "non_finite")
    reject(P_Pa > MAX_PRESSURE_PA, "pressure_above_200kPa")
    reject((x1 < MIN_MOLE_FRACTION) | (x1 > 1 - MIN_MOLE_FRACTION), "x1_at_pure_limit")
    reject((y1 < MIN_MOLE_FRACTION) | (y1 > 1 - MIN_MOLE_FRACTION), "y1_at_pure_limit")
    reject(T_K <= 0, "non_physical_temperature")

    if not keep.any():
        empty = np.array([], dtype=float)
        return {k: empty for k in ("T_K", "P_Pa", "x1", "y1", "ln_gamma1", "ln_gamma2")}

    T, P, x, y = T_K[keep], P_Pa[keep], x1[keep], y1[keep]
    ps1, ps2 = psat_pa(cas1, T), psat_pa(cas2, T)
    stats.psat_spread.setdefault(cas1, psat_spread(cas1, T))
    stats.psat_spread.setdefault(cas2, psat_spread(cas2, T))

    with np.errstate(divide="ignore", invalid="ignore"):
        ln_g1 = np.log(y * P / (x * ps1))
        ln_g2 = np.log((1 - y) * P / ((1 - x) * ps2))

    good = np.isfinite(ln_g1) & np.isfinite(ln_g2)
    stats.drop("non_finite_ln_gamma", int((~good).sum()))
    extreme = good & ((np.abs(ln_g1) > MAX_ABS_LN_GAMMA) | (np.abs(ln_g2) > MAX_ABS_LN_GAMMA))
    stats.drop("ln_gamma_out_of_range", int(extreme.sum()))
    good &= ~extreme

    stats.n_kept += int(good.sum())
    return {
        "T_K": T[good], "P_Pa": P[good], "x1": x[good], "y1": y[good],
        "ln_gamma1": ln_g1[good], "ln_gamma2": ln_g2[good],
    }
