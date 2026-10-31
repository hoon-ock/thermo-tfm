"""Constant baseline: the context mean, with the context std as uncertainty.

The sanity floor for every table. Any method that fails to beat it on the
interpolation task has a pipeline problem, not a modelling one.
"""

from __future__ import annotations

import numpy as np

from thermotfm.models.base import TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist


class ConstantRegressor(TFMRegressor):
    """Predicts ``mean(y_ctx)`` everywhere, with std ``std(y_ctx)``."""

    name = "constant"

    def __init__(self, default_sigma: float = 0.5) -> None:
        self.default_sigma = float(default_sigma)
        self._mean = 0.0
        self._std = 1.0

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> ConstantRegressor:
        _, y_ctx = check_context(X_ctx, y_ctx)
        self._mean = float(np.mean(y_ctx))
        std = float(np.std(y_ctx, ddof=1)) if y_ctx.size > 1 else 0.0
        self._std = std if std > 1e-9 else self.default_sigma
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        n = np.atleast_2d(np.asarray(X_qry, dtype=float)).shape[0]
        return GaussianDist(np.full(n, self._mean), np.full(n, self._std))
