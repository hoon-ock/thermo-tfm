"""The reference design: what the measured data says the true column is.

Memo section 6b step 3, option A of section 2. For a binary at fixed pressure
the design quantities are set by the isobaric x-y curve and the separation
spec, so the true design can be read off the **measurements** -- no
thermodynamic model, no simulator, and therefore no functional form for any
method to share and be flattered by.

Three things live here.

**The design itself**, from the smoothed measured curve
(:mod:`thermotfm.process.reference`) through the construction in
:mod:`thermotfm.process.mccabe`. Note what it does *not* touch: ``Psat``. The
curve is measured ``(x1, y1)`` and McCabe-Thiele consumes only that, so the
reference is independent of the vapour-pressure correlations that every
model-based path depends on.

**Its uncertainty**, by resampling the fit residuals and redesigning. This is
the number that decides what counts as a difference at all: memo section 2 asks
for a difference smaller than the reference's own uncertainty to be reported as
indistinguishable, and that cannot be done without a distribution.

**Two independent curves for the same system**, from a full-data NRTL fit and a
full-data Redlich-Kister ``G^E``, designed the same way. Memo section 2 asks for
the model-free reference to be cross-checked against both and for the systems
where all three agree to be the ones used. These two *do* go through ``Psat``
and a bubble-temperature solve, so where the three agree, the reference is not
an artefact of the smoothing, of the correlations, or of either functional form.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import bubble, mccabe, reference, spec

__all__ = [
    "RK_ORDERS",
    "DesignSpread",
    "RKFit",
    "bootstrap_design",
    "design_from_curve",
    "fit_rk_gamma",
    "light_key_curve",
    "nrtl_curve",
    "rk_gamma_model",
]


def rk_coupled_design(x: np.ndarray, order: int) -> np.ndarray:
    """Design matrix for a Redlich-Kister ``G^E``, stacked ``[ln g1; ln g2]``.

    Both coefficients are derivatives of one ``G^E``, so a fit through this
    matrix is thermodynamically consistent at any coefficients.
    """
    x = np.asarray(x, float)
    u = 2.0 * x - 1.0
    basis, deriv = [], []
    for i in range(order + 1):
        basis.append(x * (1.0 - x) * u**i)
        deriv.append(
            -(u ** (i + 1)) + (2 * i * x * (1 - x) * u ** (i - 1) if i else 0.0)
        )
    b = np.asarray(basis).T
    db = np.asarray(deriv).T
    return np.vstack([b + (1.0 - x)[:, None] * db, b - x[:, None] * db])

#: Redlich-Kister orders the fit chooses among, by BIC. Capped at 4 because
#: each order costs **two** parameters here, not one -- every coefficient
#: carries its own ``a + b/T`` -- and order 4 already means 10 parameters
#: against the 40 residuals a 20-point series provides.
RK_ORDERS = (1, 2, 3, 4)

#: Resamples for the design bootstrap. Fewer than the 200 the reference curve
#: itself uses, because each one is a full stage-stepping rather than a
#: polynomial fit, and the quantity read off it is a spread rather than a tail.
DEFAULT_N_BOOTSTRAP = 100


#: Re-exported from :mod:`thermotfm.process.spec`, which owns the light-key
#: convention. Kept importable from here because the reference is where it is
#: most used.
light_key_curve = spec.light_key_curve


def design_from_curve(
    y1_of: Callable[[np.ndarray], np.ndarray],
    problem: spec.SeparationSpec,
) -> mccabe.ColumnDesign:
    """Design a column on one light-key x-y curve under one spec."""
    return mccabe.design_column(
        y1_of,
        z_feed=problem.z_feed,
        x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms,
        reflux_factor=problem.reflux_factor,
    )


@dataclass(frozen=True)
class DesignSpread:
    """How far the reference design moves under the measurement scatter.

    Attributes:
        n_feasible: resamples that produced a design at all.
        n_total: resamples attempted. The ratio is itself a result: a system
            whose reference is only sometimes designable cannot adjudicate a
            method's design.
        n_stages_p05, n_stages_p50, n_stages_p95: stage-count percentiles.
        r_min_p05, r_min_p50, r_min_p95: minimum-reflux percentiles.
        r_min_sd: std of the minimum reflux -- the continuous quantity, and the
            one a method's error is compared against.
        x_azeotrope_sd: std of the azeotrope location, or ``nan``.
    """

    n_feasible: int
    n_total: int
    n_stages_p05: float
    n_stages_p50: float
    n_stages_p95: float
    r_min_p05: float
    r_min_p50: float
    r_min_p95: float
    r_min_sd: float
    x_azeotrope_sd: float


def bootstrap_design(
    ref: reference.XYReference,
    problem: spec.SeparationSpec,
    *,
    system_id: str,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
) -> DesignSpread:
    """Resample the curve's residuals, redesign, and report the spread.

    The spec is held fixed across resamples **on purpose**, including the
    distillate target that an azeotropic system derives from its own azeotrope.
    The spec defines the separation problem; letting it move with the resample
    would measure the problem's uncertainty and the design's at once, and the
    comparison in step 4 needs a single problem per system.
    """
    rng = np.random.default_rng(reference.stable_seed(system_id, base=seed + 1))
    fitted = ref.ln_alpha(ref.x1)

    stages: list[float] = []
    refluxes: list[float] = []
    locations: list[float] = []
    for _ in range(int(n_bootstrap)):
        drawn = rng.choice(ref.residuals, size=ref.x1.size, replace=True)
        coeffs = np.polyfit(ref.x1, fitted + drawn, ref.order)

        def resampled(x: np.ndarray, _c: np.ndarray = coeffs) -> np.ndarray:
            return reference.y1_from_ln_alpha(x, np.polyval(_c, np.asarray(x, float)))

        curve = light_key_curve(resampled, problem.light_key)
        design = design_from_curve(curve, problem)
        if not design.feasible:
            continue
        stages.append(float(design.n_stages_fractional))
        refluxes.append(float(design.r_min))
        if len(design.x_azeotrope) == 1:
            locations.append(float(design.x_azeotrope[0]))

    if not stages:
        nan = float("nan")
        return DesignSpread(0, int(n_bootstrap), nan, nan, nan, nan, nan, nan, nan, nan)

    s = np.asarray(stages)
    r = np.asarray(refluxes)
    return DesignSpread(
        n_feasible=len(stages),
        n_total=int(n_bootstrap),
        n_stages_p05=float(np.percentile(s, 5)),
        n_stages_p50=float(np.percentile(s, 50)),
        n_stages_p95=float(np.percentile(s, 95)),
        r_min_p05=float(np.percentile(r, 5)),
        r_min_p50=float(np.percentile(r, 50)),
        r_min_p95=float(np.percentile(r, 95)),
        r_min_sd=float(np.std(r, ddof=0)),
        x_azeotrope_sd=(
            float(np.std(locations, ddof=0)) if len(locations) > 1 else float("nan")
        ),
    )


@dataclass(frozen=True)
class RKFit:
    """A temperature-dependent Redlich-Kister ``G^E`` fitted to both coefficients.

    Attributes:
        coeffs: ``[a_0..a_n, b_0..b_n]``, where coefficient ``i`` of the
            Redlich-Kister expansion is ``a_i + b_i / T``.
        order: the expansion order chosen.
        rmse: pooled ``ln gamma`` residual over both components.
    """

    coeffs: np.ndarray
    order: int
    rmse: float


def _rk_design(x1: np.ndarray, T_K: np.ndarray, order: int) -> np.ndarray:
    """Design matrix for a temperature-dependent Redlich-Kister ``G^E``.

    ``ln gamma`` is linear in the expansion coefficients, and each coefficient
    is ``a_i + b_i / T``, so the whole thing stays linear in ``(a, b)`` and
    needs no iteration: ``[M(x) | M(x)/T]``.
    """
    m = rk_coupled_design(np.asarray(x1, dtype=float), order)
    stacked_T = np.concatenate([np.asarray(T_K, float), np.asarray(T_K, float)])[:, None]
    return np.hstack([m, m / stacked_T])


def fit_rk_gamma(
    x1: np.ndarray,
    T_K: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    orders: tuple[int, ...] = RK_ORDERS,
) -> RKFit:
    """Fit a Redlich-Kister ``G^E`` to both coefficients at once, order by BIC.

    The spatial part is :func:`rk_coupled_design`, so this curve is
    thermodynamically consistent by construction, which is what makes it a
    useful second opinion on the measured one.

    **The temperature dependence is not optional, and that was measured.** A
    ``T``-independent Redlich-Kister fitted to an isobar -- where temperature
    moves with composition by 2 to 87 K -- disagreed with the model-free
    reference by a median **12%** in ``R_min`` and did not improve past about
    11% at any order up to 8. Giving each coefficient an ``a + b/T`` term
    brings it to **1.0%** at order 3, against NRTL's 3.7%. The earlier
    disagreement was this cross-check being mis-specified, not the reference
    being wrong, and without the fix the memo's "keep the systems where all
    three agree" rule would have discarded good systems for the wrong reason.
    """
    x = np.asarray(x1, dtype=float)
    target = np.concatenate(
        [np.asarray(ln_gamma1, dtype=float), np.asarray(ln_gamma2, dtype=float)]
    )
    best: RKFit | None = None
    best_bic = np.inf
    for order in orders:
        design = _rk_design(x, T_K, order)
        if design.shape[1] > target.size - 2:
            continue
        coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = design @ coeffs - target
        rss = float(np.sum(residual**2))
        bic = target.size * np.log(max(rss / target.size, 1e-300)) + design.shape[
            1
        ] * np.log(target.size)
        if bic < best_bic:
            best_bic = bic
            best = RKFit(
                coeffs=coeffs,
                order=int(order),
                rmse=float(np.sqrt(rss / target.size)),
            )
    if best is None:
        raise ValueError(
            f"series of {x.size} points cannot carry a Redlich-Kister fit"
        )
    return best


def rk_gamma_model(fit: RKFit) -> bubble.GammaModel:
    """A :data:`thermotfm.process.bubble.GammaModel` from a :class:`RKFit`."""
    half = fit.order + 1
    a = np.asarray(fit.coeffs[:half], dtype=float)
    b = np.asarray(fit.coeffs[half:], dtype=float)

    def model(x1: float, T_K: float) -> tuple[float, float]:
        design = rk_coupled_design(np.array([float(x1)]), fit.order)
        values = design @ (a + b / float(T_K))
        return float(values[0]), float(values[1])

    return model


def nrtl_curve(
    params: NRTLParams,
    *,
    cas_light: str,
    cas_heavy: str,
    P_Pa: float,
    n_grid: int = 201,
) -> bubble.IsobaricCurve:
    """The isobaric curve a full-data NRTL fit implies, in light-key terms."""
    return bubble.isobaric_curve(
        bubble.nrtl_gamma_model(params), cas_light, cas_heavy, P_Pa,
        x1=np.linspace(0.0, 1.0, int(n_grid)),
    )
