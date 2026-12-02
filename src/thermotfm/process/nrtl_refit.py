"""NRTL parameters from a table of activity coefficients.

This is a **parameter estimator**, not a predictor, which is why it is not
:class:`thermotfm.models.baselines.nrtl_fit.NRTLFitRegressor`. That class is a
``TFMRegressor``: it fits ``ln gamma1`` alone, because the wrapper interface
carries one target, and it returns a predictive distribution. A process
simulator takes neither -- it takes one pair of binary parameters that produces
*both* coefficients, so both have to be fitted together.

It is used twice, on purpose. In step 1 it answers "does NRTL describe this
mixture at all", fitted to the measured series; in step 4 it is the interface
between a TFM and the column, fitted to the predicted curve. Writing it once
means the selection criterion and the method path cannot drift apart.

The refit is also what keeps the Gibbs-Duhem weakness measured in S3.6b and
S3.6d out of the design: NRTL is consistent by construction at any parameters,
so whatever inconsistency the prediction carries is projected out here. The
memo's ablation -- feeding the predicted curve to the column directly -- is
what prices that projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from thermotfm.generators.nrtl import NRTLParams, ln_gammas

__all__ = ["ALPHA", "FORMS", "TAU_BOUND", "TAU_B_BOUND_K", "NRTLFit", "fit_nrtl"]

#: Non-randomness parameter, held fixed. Matches
#: ``models.baselines.nrtl_fit.DEFAULT_ALPHA`` so the practice baseline and
#: this estimator describe the same model family; ``tests/test_process.py``
#: fails if the two drift apart.
ALPHA = 0.3

#: Bounds, matching the same baseline for the same reason.
TAU_BOUND = 25.0
TAU_B_BOUND_K = 1.0e4

#: Parameter forms, widest first. ``symmetric`` ties ``tau_12 = tau_21`` into
#: one parameter, which is what a single measurement can support -- the memo's
#: step 4 goes down to k = 1, and each measurement supplies two residuals
#: (both coefficients), so one parameter leaves one degree of freedom there
#: while two would leave none.
FORMS = ("temperature", "constant", "symmetric")

#: Starting points for the search. NRTL's residual surface has more than one
#: basin -- a symmetric one near the origin, and asymmetric ones reached only
#: from a large ``tau_b`` -- and a single start lands in whichever is nearest,
#: which for strongly non-ideal mixtures is often the wrong one. Three starts
#: cost milliseconds and change the fitted residual by up to an order of
#: magnitude on associating systems.
_STARTS = (
    (0.5, 0.5, 0.0, 0.0),
    (0.0, 0.0, 100.0, 100.0),
    (-1.0, 1.0, 300.0, -300.0),
)


@dataclass(frozen=True)
class NRTLFit:
    """Fitted parameters and how well they describe the table.

    Attributes:
        params: the fitted binary parameters, ready for a simulator.
        rmse: root-mean-square residual in ``ln gamma``, over **both**
            components pooled. Comparable to the accuracy numbers the property
            steps report, and to S3.6d's 0.013-0.016 consistent-fit floor.
        max_abs_resid: the worst single residual, which catches a fit that is
            good on average and wrong at one end.
        form: ``"temperature"`` for ``tau = a + b / T``, ``"constant"`` for a
            ``T``-independent pair, ``"symmetric"`` for a single tied ``tau``.
        n_params: how many parameters the form carries.
        dof: residuals minus parameters. **Zero or negative is reported, not
            refused**: current practice at small k genuinely has no degrees of
            freedom, and that pathology is a result rather than an error -- S3.6
            found a two-parameter NRTL on two points reaching the accuracy of
            predicting a constant.
        n_points: rows fitted.
        success: whether the optimiser converged.
    """

    params: NRTLParams
    rmse: float
    max_abs_resid: float
    form: str
    n_params: int
    dof: int
    n_points: int
    success: bool


def fit_nrtl(
    x1: np.ndarray,
    T_K: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    alpha: float = ALPHA,
    form: str | None = None,
) -> NRTLFit:
    """Least squares on both components at once.

    Args:
        x1: liquid mole fraction of component 1.
        T_K: temperature, K.
        ln_gamma1: activity coefficient of component 1, log scale.
        ln_gamma2: the same for component 2.
        alpha: fixed non-randomness parameter.
        form: one of :data:`FORMS`, or ``None`` to choose from what the data
            can identify. A ``b / T`` term fitted to rows that share a
            temperature is unidentifiable, and four parameters fitted to one
            measurement are meaningless, so the choice is made from the data
            rather than left to the caller to get wrong.

    Returns:
        The fit. ``rmse`` pools both components, so it is the residual a
        simulator would inherit, not the better-looking of the two.
    """
    x1 = np.asarray(x1, dtype=float)
    T_K = np.asarray(T_K, dtype=float)
    target = np.concatenate(
        [np.asarray(ln_gamma1, dtype=float), np.asarray(ln_gamma2, dtype=float)]
    )
    finite = np.isfinite(target.reshape(2, -1)).all(axis=0)
    if finite.sum() < 1:
        raise ValueError("need at least 1 row with both coefficients finite")
    x1, T_K = x1[finite], T_K[finite]
    target = target.reshape(2, -1)[:, finite].reshape(-1)

    if form is None:
        # Chosen from what the data can identify, not by the caller, because a
        # caller passing `temperature` at k = 1 would get four parameters from
        # two residuals and a curve that means nothing. The thresholds mirror
        # `models.baselines.nrtl_fit._choose_form`, which is the practice
        # baseline the k-point path has to be comparable with.
        if x1.size < 2:
            form = "symmetric"
        elif np.ptp(T_K) > 1.0 and x1.size >= 8:
            form = "temperature"
        else:
            form = "constant"
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, got {form!r}")

    def residual(p: np.ndarray) -> np.ndarray:
        if form == "symmetric":
            tau12 = tau21 = np.full_like(T_K, p[0])
        elif form == "constant":
            tau12 = np.full_like(T_K, p[0])
            tau21 = np.full_like(T_K, p[1])
        else:  # temperature
            tau12 = p[0] + p[2] / T_K
            tau21 = p[1] + p[3] / T_K
        with np.errstate(over="ignore", invalid="ignore"):
            g1, g2 = ln_gammas(x1, tau12, tau21, alpha)
        predicted = np.concatenate([g1, g2])
        return np.nan_to_num(predicted, nan=0.0, posinf=1e6, neginf=-1e6) - target

    if form == "symmetric":
        lo = np.full(1, -TAU_BOUND)
        hi = np.full(1, TAU_BOUND)
        starts = [np.array(s[:1]) for s in _STARTS]
    elif form == "constant":
        lo = np.full(2, -TAU_BOUND)
        hi = np.full(2, TAU_BOUND)
        starts = [np.array(s[:2]) for s in _STARTS]
    else:
        lo = np.array([-TAU_BOUND, -TAU_BOUND, -TAU_B_BOUND_K, -TAU_B_BOUND_K])
        hi = np.array([TAU_BOUND, TAU_BOUND, TAU_B_BOUND_K, TAU_B_BOUND_K])
        starts = [np.array(s) for s in _STARTS]

    best = None
    for start in starts:
        attempt = least_squares(
            residual, np.clip(start, lo, hi), bounds=(lo, hi), max_nfev=4000
        )
        if best is None or attempt.cost < best.cost:
            best = attempt

    assert best is not None
    final = residual(best.x)
    if form == "symmetric":
        params = NRTLParams(a12=best.x[0], a21=best.x[0], b12_K=0.0, b21_K=0.0,
                            alpha=alpha)
    elif form == "constant":
        params = NRTLParams(a12=best.x[0], a21=best.x[1], b12_K=0.0, b21_K=0.0,
                            alpha=alpha)
    else:
        params = NRTLParams(
            a12=best.x[0], a21=best.x[1], b12_K=best.x[2], b21_K=best.x[3], alpha=alpha
        )
    n_params = int(best.x.size)
    return NRTLFit(
        params=params,
        rmse=float(np.sqrt(np.mean(final**2))),
        max_abs_resid=float(np.max(np.abs(final))),
        form=form,
        n_params=n_params,
        dof=int(final.size - n_params),
        n_points=int(x1.size),
        success=bool(best.success),
    )
