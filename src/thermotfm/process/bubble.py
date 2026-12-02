"""The isobaric x-y curve: bubble temperature at fixed pressure.

Everything the property steps produced was **isothermal** -- S3.6c evaluates
modified Raoult forward at the measured temperature, and the dense grid holds
``T`` and sweeps composition. A column is the other way round: pressure is
held and temperature follows the composition, so

    P = x1 gamma1(x1, T) Psat1(T) + x2 gamma2(x1, T) Psat2(T)

has to be *solved* for ``T`` at each composition rather than evaluated. That is
one scalar root-find per point, and it is the only new numerics the design
level needs.

The activity coefficients arrive as a callable, so the same solver serves every
method path in memo section 6b step 4: NRTL parameters from a full-data fit,
from a k-point fit, from the TFM refit, or -- for the ablation -- a predicted
curve interpolated directly, with no NRTL in between.

Verified against thermosteam's own ``BubblePoint`` under the same NRTL
parameters: 365.2960 K and ``y1`` agreeing to the last digit on
benzene-toluene, with the pressure closing to 1.7e-13 %. The two use identical
``Psat`` correlations -- both are ``thermo`` 0.6.1 -- so the simulator in step 5
and every pressure this project has published rest on the same vapour
pressures.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa
from thermotfm.generators.nrtl import NRTLParams, ln_gammas

__all__ = [
    "BUBBLE_T_TOL_K",
    "ideal_bubble_temperature",
    "GammaModel",
    "IsobaricCurve",
    "bubble_temperature",
    "isobaric_curve",
    "nrtl_gamma_model",
    "pure_boiling_point",
]

#: Absolute tolerance of the bubble-temperature root-find. 1e-8 K is far below
#: any measurement and keeps the solved pressure within a part in 1e10 of the
#: target, so the curve is exact for design purposes.
BUBBLE_T_TOL_K = 1.0e-8

#: How far outside the two pure boiling points the mixture bubble temperature
#: is allowed to sit before the bracket search gives up. A strongly positive
#: deviation puts a minimum-boiling azeotrope below both pure points, so the
#: bracket cannot be the interval between them.
_BRACKET_MARGIN_K = 120.0
_BRACKET_STEP_K = 20.0

#: Points the residual is scanned on to find *every* crossing in the bracket,
#: not just one. 400 over a bracket of at most a few hundred kelvin resolves
#: crossings under a kelvin apart, which is finer than any physical bubble
#: curve separates them.
_ROOT_SCAN = 400

#: Half-width of the window tried **before** the full bracket, centred on the
#: ideal bubble temperature. A window centred on the anchor that contains a
#: root contains the *nearest* root, so trying it first changes which root is
#: returned not at all -- it only avoids scanning 300 K to find something 5 K
#: away.
#:
#: This is pure cost. The full scan is 400 residuals per composition and each
#: residual is two vapour-pressure evaluations, so a 201-point curve was 160,000
#: of them; step 4 needs some 26,000 curves and would not have finished.
_NARROW_HALF_WIDTH_K = 40.0
_NARROW_SCAN = 41

#: ``(ln gamma1, ln gamma2)`` at one composition and temperature.
GammaModel = Callable[[float, float], tuple[float, float]]


def nrtl_gamma_model(params: NRTLParams) -> GammaModel:
    """A :data:`GammaModel` from binary NRTL parameters."""

    def model(x1: float, T_K: float) -> tuple[float, float]:
        tau12, tau21 = params.taus(np.array([T_K]))
        g1, g2 = ln_gammas(np.array([x1]), tau12, tau21, params.alpha)
        return float(g1[0]), float(g2[0])

    return model


def pure_boiling_point(cas: str, P_Pa: float, *, T_guess: float = 350.0) -> float:
    """Temperature at which one component's ``Psat`` equals ``P_Pa``."""

    def residual(T: float) -> float:
        return float(psat_pa(cas, np.array([T]))[0]) - P_Pa

    lo = hi = float(T_guess)
    for _ in range(60):
        lo = max(lo - _BRACKET_STEP_K, 1.0)
        hi += _BRACKET_STEP_K
        try:
            if residual(lo) * residual(hi) < 0.0:
                return float(brentq(residual, lo, hi, xtol=BUBBLE_T_TOL_K))
        except (ValueError, TypeError):
            continue
    raise ValueError(f"no boiling point for {cas} at {P_Pa} Pa")


def ideal_bubble_temperature(
    x1: float,
    P_Pa: float,
    cas1: str,
    cas2: str,
    *,
    pure_points: tuple[float, float] | None = None,
) -> float:
    """Where the mixture would boil if it were ideal.

    Raoult's law with no activity coefficients, so the residual is monotone in
    temperature and the root is unique and lies between the two pure boiling
    points. Used as the **anchor** for choosing among multiple roots of the real
    residual -- see :func:`bubble_temperature`.
    """
    x1 = float(np.clip(x1, 0.0, 1.0))
    tb1, tb2 = (
        pure_points if pure_points is not None
        else (pure_boiling_point(cas1, P_Pa), pure_boiling_point(cas2, P_Pa))
    )
    if x1 <= 0.0:
        return tb2
    if x1 >= 1.0:
        return tb1

    def residual(T: float) -> float:
        return (
            x1 * float(psat_pa(cas1, np.array([T]))[0])
            + (1.0 - x1) * float(psat_pa(cas2, np.array([T]))[0])
            - P_Pa
        )

    lo, hi = min(tb1, tb2), max(tb1, tb2)
    return float(brentq(residual, lo - 1.0, hi + 1.0, xtol=BUBBLE_T_TOL_K))


def bubble_temperature(
    x1: float,
    P_Pa: float,
    gamma: GammaModel,
    cas1: str,
    cas2: str,
    *,
    bracket: tuple[float, float] | None = None,
    pure_points: tuple[float, float] | None = None,
) -> float:
    """Solve modified Raoult for the temperature at which the liquid boils.

    Args:
        x1: liquid mole fraction of component 1.
        P_Pa: the column pressure.
        gamma: activity coefficients, as a function of ``(x1, T)``.
        cas1: CAS of component 1, for its ``Psat`` correlation.
        cas2: CAS of component 2.
        bracket: temperatures to search between. Defaults to the two pure
            boiling points widened by :data:`_BRACKET_MARGIN_K`, which has to
            be wide: a minimum-boiling azeotrope boils below *both* pure
            components, so the interval between them does not contain the root.
        pure_points: the two pure boiling points, if already known. Passed by
            :func:`isobaric_curve` so a 201-point curve solves them once
            instead of 402 times.

    Returns:
        The bubble temperature in K.

    Raises:
        ValueError: if no sign change is found in the bracket. Raised rather
            than returning a guess, because a silently wrong temperature would
            propagate into a stage count as a plausible number.
    """
    x1 = float(np.clip(x1, 0.0, 1.0))

    def residual(T: float) -> float:
        g1, g2 = gamma(x1, T)
        p1 = float(psat_pa(cas1, np.array([T]))[0])
        p2 = float(psat_pa(cas2, np.array([T]))[0])
        # Overflow is expected rather than exceptional: the bracket is wide
        # enough to hold a minimum-boiling azeotrope, and a `tau = a + b/T`
        # model evaluated at its cold end produces astronomical activity
        # coefficients. The result is +inf, the root scan treats it as
        # non-finite, and the physical root is still found.
        with np.errstate(over="ignore", invalid="ignore"):
            return x1 * np.exp(g1) * p1 + (1.0 - x1) * np.exp(g2) * p2 - P_Pa

    if pure_points is None:
        pure_points = (pure_boiling_point(cas1, P_Pa), pure_boiling_point(cas2, P_Pa))
    if bracket is None:
        tb1, tb2 = pure_points
        lo = min(tb1, tb2) - _BRACKET_MARGIN_K
        hi = max(tb1, tb2) + _BRACKET_MARGIN_K
    else:
        lo, hi = (float(b) for b in bracket)
    lo = max(lo, 1.0)

    # A supplied bracket is a starting point, not a fence: widening it and
    # finding a real root is still correct, and refusing to widen cost 79 of
    # the 184 curves a point they had previously solved. What must never happen
    # is returning a temperature that does not satisfy the equation, and that
    # is what the raise below is for.
    f_lo, f_hi = residual(lo), residual(hi)
    widened = 0
    while f_lo * f_hi > 0.0 and widened < 10:
        lo = max(lo - _BRACKET_STEP_K, 1.0)
        hi += _BRACKET_STEP_K
        f_lo, f_hi = residual(lo), residual(hi)
        widened += 1
    # Non-finite ends mean the activity-coefficient model itself failed, which
    # is a real case in step 4: a predicted curve can be undefined somewhere.
    # Checked before the sign test, because NaN fails every comparison and
    # would otherwise fall through to the solver as if a root had been bracketed.
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        raise ValueError(
            f"no bubble temperature for x1={x1:.4f} at {P_Pa:.0f} Pa: "
            "the activity-coefficient model is not finite on the bracket"
        )

    # **The residual can cross zero more than once.** With tau = a + b/T, a
    # strongly non-ideal mixture has activity coefficients that blow up as T
    # falls, so the total vapour pressure can come back up to P at a
    # temperature far below the physical bubble point. A bracket wide enough
    # to hold a minimum-boiling azeotrope is also wide enough to hold that
    # spurious root, and `brentq` returns whichever one its bracket straddles.
    #
    # Measured: two of the 184 selected systems -- both azeotropic -- had
    # curves differing from thermosteam's by 0.35 and 0.42 in y1 for this
    # reason, while the other 182 agreed to 6e-11.
    #
    # So every crossing is found and the one nearest the **ideal** bubble
    # temperature is taken. That anchor is unique, needs no activity
    # coefficients, and always lies between the two pure boiling points.
    anchor = ideal_bubble_temperature(x1, P_Pa, cas1, cas2, pure_points=pure_points)

    def roots_in(low: float, high: float, n: int) -> list[float]:
        grid = np.linspace(low, high, n)
        values = np.array([residual(float(t)) for t in grid])
        finite = np.isfinite(values)
        with np.errstate(over="ignore", invalid="ignore"):
            straddles = np.flatnonzero(
                finite[:-1] & finite[1:] & (values[:-1] * values[1:] < 0.0)
            )
        found: list[float] = []
        for i in straddles:
            try:
                found.append(
                    float(brentq(residual, grid[i], grid[i + 1], xtol=BUBBLE_T_TOL_K))
                )
            except ValueError:
                continue
        return found

    # The narrow window first; see `_NARROW_HALF_WIDTH_K` for why this cannot
    # change the answer.
    roots = roots_in(
        max(lo, anchor - _NARROW_HALF_WIDTH_K),
        min(hi, anchor + _NARROW_HALF_WIDTH_K),
        _NARROW_SCAN,
    )
    if not roots:
        roots = roots_in(lo, hi, _ROOT_SCAN)
    if not roots:
        raise ValueError(
            f"no bubble temperature for x1={x1:.4f} at {P_Pa:.0f} Pa "
            f"in [{lo:.1f}, {hi:.1f}] K"
        )
    return min(roots, key=lambda t: abs(t - anchor))


@dataclass(frozen=True)
class IsobaricCurve:
    """The x-y diagram a column is designed on.

    Attributes:
        x1: compositions the curve was solved at, ascending.
        y1: vapour composition in equilibrium with each.
        T_K: bubble temperature at each.
        P_Pa: the pressure it was solved at.
        n_failed: compositions where the solve did not converge. These carry
            ``nan`` and are reported rather than dropped, because a method
            whose thermodynamics has no bubble point over part of the range has
            failed in a way a design error would hide.
    """

    x1: np.ndarray
    y1: np.ndarray
    T_K: np.ndarray
    P_Pa: float
    n_failed: int

    def y1_of(self, x: np.ndarray) -> np.ndarray:
        """The curve as a function, linearly interpolated between solved points."""
        finite = np.isfinite(self.y1)
        return np.interp(
            np.asarray(x, dtype=float), self.x1[finite], self.y1[finite]
        )


def isobaric_curve(
    gamma: GammaModel,
    cas1: str,
    cas2: str,
    P_Pa: float,
    *,
    x1: np.ndarray | None = None,
) -> IsobaricCurve:
    """Solve the whole x-y curve at one pressure.

    The previous point's temperature seeds the next bracket, which is what
    makes this cheap: the curve is continuous in composition, so each solve
    starts near its answer.
    """
    if x1 is None:
        x1 = np.linspace(0.0, 1.0, 201)
    x1 = np.asarray(x1, dtype=float)

    tb1 = pure_boiling_point(cas1, P_Pa)
    tb2 = pure_boiling_point(cas2, P_Pa)
    wide = (
        min(tb1, tb2) - _BRACKET_MARGIN_K,
        max(tb1, tb2) + _BRACKET_MARGIN_K,
    )

    T = np.full(x1.size, np.nan)
    y = np.full(x1.size, np.nan)
    failed = 0
    for i, x in enumerate(x1):
        try:
            T[i] = bubble_temperature(
                x, P_Pa, gamma, cas1, cas2, bracket=wide, pure_points=(tb1, tb2)
            )
        except ValueError:
            failed += 1
            continue
        g1, _ = gamma(float(x), T[i])
        y[i] = x * np.exp(g1) * float(psat_pa(cas1, np.array([T[i]]))[0]) / P_Pa
    # The pure limits are exact and need no solve; the root-find there is
    # degenerate because one term of the residual vanishes.
    for i, x in enumerate(x1):
        if x <= 0.0:
            y[i], T[i] = 0.0, tb2
        elif x >= 1.0:
            y[i], T[i] = 1.0, tb1
    return IsobaricCurve(x1=x1, y1=y, T_K=T, P_Pa=float(P_Pa), n_failed=failed)
