"""NRTL fitted to the context points: current practice.

This is the baseline the proposal has to beat at small k (gate G3). It is a
domain model, so unlike the GP it knows the feature columns mean ``(T_K, x1)``
and that the target is ``ln gamma1``.

Parameterisation and the under-determined regime
------------------------------------------------
Binary NRTL has ``tau12``, ``tau21`` and ``alpha12``. With a handful of points
``alpha`` is never identifiable, so it is fixed at 0.3 -- what a practitioner
does when data are scarce. How many of the remaining parameters are fitted
adapts to what the context can actually support, and the choice is recorded on
every prediction rather than hidden:

================  ==========================================================
form              when
================  ==========================================================
``symmetric``     1 context point. One equation cannot determine two
                  parameters, so ``tau12 = tau21`` is imposed. Without this
                  the result would be whatever the optimiser drifted to from
                  its initial guess, which is not a baseline, it is noise.
``constant``      2 or more points: ``tau12``, ``tau21``, independent of T.
``temperature``   at least 2 distinct temperatures and at least 8 points:
                  ``tau_ij = a_ij + b_ij / T``, 4 parameters.
================  ==========================================================

The uncertainty is a plug-in residual estimate, ``sigma^2 = SSR / (n - p)``,
with ``default_sigma`` when there are no degrees of freedom, and floored at
:data:`~thermotfm.models.base.MEASUREMENT_SIGMA_FLOOR`. It takes no account of
parameter uncertainty, so this baseline is expected to look overconfident when
extrapolating and at small k, where a nearly saturated fit leaves almost no
residual -- a result worth reporting, not a bug to paper over. The floor keeps
that overconfidence readable instead of letting the NLL underflow.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from thermotfm.generators.nrtl import ln_gammas
from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist

DEFAULT_ALPHA = 0.3
TAU_BOUND = 25.0
TAU_B_BOUND = 1.0e4
MIN_SIGMA = MEASUREMENT_SIGMA_FLOOR


class NRTLFitRegressor(TFMRegressor):
    """Least-squares NRTL fit to the context points.

    Args:
        alpha: fixed non-randomness parameter.
        t_index: column of ``X`` holding temperature in K.
        x_index: column of ``X`` holding ``x1``.
        default_sigma: predictive std when the fit has no degrees of freedom.
        min_points_temperature: context size needed before the temperature
            dependent 4-parameter form is attempted.
    """

    name = "nrtl_fit"

    def __init__(
        self,
        *,
        alpha: float = DEFAULT_ALPHA,
        t_index: int = 0,
        x_index: int = 1,
        default_sigma: float = 0.5,
        min_points_temperature: int = 8,
    ) -> None:
        self.alpha = float(alpha)
        self.t_index = int(t_index)
        self.x_index = int(x_index)
        self.default_sigma = float(default_sigma)
        self.min_points_temperature = int(min_points_temperature)
        self.form = "constant"
        self.params_: np.ndarray | None = None
        self._sigma = default_sigma

    # -- model ------------------------------------------------------------- #

    def _taus(self, params: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.form == "symmetric":
            tau = np.full_like(T, params[0])
            return tau, tau
        if self.form == "constant":
            return np.full_like(T, params[0]), np.full_like(T, params[1])
        a12, a21, b12, b21 = params
        return a12 + b12 / T, a21 + b21 / T

    def _predict_raw(self, params: np.ndarray, T: np.ndarray, x1: np.ndarray) -> np.ndarray:
        tau12, tau21 = self._taus(params, T)
        with np.errstate(over="ignore", invalid="ignore"):
            ln_g1, _ = ln_gammas(x1, tau12, tau21, self.alpha)
        return np.nan_to_num(ln_g1, nan=0.0, posinf=1e6, neginf=-1e6)

    def _choose_form(self, T: np.ndarray, n: int) -> str:
        if n < 2:
            return "symmetric"
        if np.unique(T).size >= 2 and n >= self.min_points_temperature:
            return "temperature"
        return "constant"

    def _initial_and_bounds(self) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        if self.form == "symmetric":
            return np.array([0.5]), (np.array([-TAU_BOUND]), np.array([TAU_BOUND]))
        if self.form == "constant":
            return (
                np.array([0.5, 0.5]),
                (np.full(2, -TAU_BOUND), np.full(2, TAU_BOUND)),
            )
        return (
            np.array([0.0, 0.0, 150.0, 150.0]),
            (
                np.array([-TAU_BOUND, -TAU_BOUND, -TAU_B_BOUND, -TAU_B_BOUND]),
                np.array([TAU_BOUND, TAU_BOUND, TAU_B_BOUND, TAU_B_BOUND]),
            ),
        )

    # -- TFMRegressor interface -------------------------------------------- #

    def set_feature_layout(self, t_index: int, x_index: int) -> NRTLFitRegressor:
        """Honour the task's layout: this model reads T and x1 by position."""
        self.t_index = int(t_index)
        self.x_index = int(x_index)
        return self

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> NRTLFitRegressor:
        X_ctx, y_ctx = check_context(X_ctx, y_ctx)
        T = X_ctx[:, self.t_index]
        x1 = X_ctx[:, self.x_index]
        n = X_ctx.shape[0]
        self.form = self._choose_form(T, n)
        p0, bounds = self._initial_and_bounds()

        result = least_squares(
            lambda p: self._predict_raw(p, T, x1) - y_ctx,
            p0,
            bounds=bounds,
            method="trf",
            max_nfev=2000,
        )
        self.params_ = result.x

        n_params = p0.size
        residuals = self._predict_raw(result.x, T, x1) - y_ctx
        dof = n - n_params
        if dof > 0:
            sigma = float(np.sqrt(np.sum(residuals**2) / dof))
            self._sigma = max(sigma, MIN_SIGMA)
        else:
            # Saturated or under-determined fit: residuals are ~0 and carry no
            # information about predictive error. Say so rather than claiming
            # perfect certainty.
            self._sigma = self.default_sigma
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        if self.params_ is None:
            raise RuntimeError("call fit() before predict_dist()")
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        mean = self._predict_raw(
            self.params_, X_qry[:, self.t_index], X_qry[:, self.x_index]
        )
        return GaussianDist(mean, np.full(mean.shape[0], self._sigma))

    def describe(self) -> dict:
        return {
            "model": self.name,
            "form": self.form,
            "alpha": self.alpha,
            "params": None if self.params_ is None else self.params_.tolist(),
            "sigma": self._sigma,
        }
