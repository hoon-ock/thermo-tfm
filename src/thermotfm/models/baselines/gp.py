"""Gaussian-process baseline: a strong, naturally calibrated reference.

Not a thermodynamic model -- it knows nothing about pure-component limits or
Gibbs-Duhem -- but it is the right opponent for the accuracy and calibration
columns, because it is what a careful practitioner would reach for when
interpolating a handful of measurements.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist

MIN_SIGMA = 1e-6


class GPRegressor(TFMRegressor):
    """RBF + white-noise GP on standardised features and targets.

    Args:
        noise_level: initial white-noise variance.
        normalize_features: z-score the features with context statistics.
            Needed because ``T_K`` and ``x1`` differ by two orders of
            magnitude, which a single isotropic length scale cannot straddle.
        default_sigma: predictive std when the context has one row, so that
            every method reports a usable interval at k = 1.
    """

    name = "gp"

    def __init__(
        self,
        *,
        noise_level: float = 1e-3,
        normalize_features: bool = True,
        default_sigma: float = 0.5,
        random_state: int = 0,
    ) -> None:
        self.noise_level = float(noise_level)
        self.normalize_features = bool(normalize_features)
        self.default_sigma = float(default_sigma)
        self.random_state = int(random_state)
        self._gp: GaussianProcessRegressor | None = None
        self._x_mu = self._x_sigma = None
        self._y_mu = 0.0
        self._y_sigma = 1.0

    def _scale_x(self, X: np.ndarray) -> np.ndarray:
        if not self.normalize_features:
            return X
        return (X - self._x_mu) / self._x_sigma

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> GPRegressor:
        X_ctx, y_ctx = check_context(X_ctx, y_ctx)
        self._x_mu = X_ctx.mean(axis=0, keepdims=True)
        x_sigma = X_ctx.std(axis=0, keepdims=True)
        self._x_sigma = np.where(x_sigma < MIN_SIGMA, 1.0, x_sigma)

        self._y_mu = float(np.mean(y_ctx))
        y_sigma = float(np.std(y_ctx))
        self._y_sigma = y_sigma if y_sigma > MIN_SIGMA else self.default_sigma

        if X_ctx.shape[0] < 2:
            # Nothing to learn a length scale from; fall back to a constant.
            self._gp = None
            return self

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=np.ones(X_ctx.shape[1]), length_scale_bounds=(1e-2, 1e3)
        ) + WhiteKernel(self.noise_level, (1e-8, 1e1))
        self._gp = GaussianProcessRegressor(
            kernel=kernel, normalize_y=False, random_state=self.random_state, n_restarts_optimizer=1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self._gp.fit(self._scale_x(X_ctx), (y_ctx - self._y_mu) / self._y_sigma)
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        if self._gp is None:
            n = X_qry.shape[0]
            return GaussianDist(np.full(n, self._y_mu), np.full(n, self._y_sigma))
        mean, std = self._gp.predict(self._scale_x(X_qry), return_std=True)
        return GaussianDist(
            self._y_mu + self._y_sigma * mean,
            # Floored at the measurement-noise level: the fitted WhiteKernel can
            # otherwise drive the predictive sigma to its optimiser bound.
            np.maximum(self._y_sigma * std, MEASUREMENT_SIGMA_FLOOR),
        )
