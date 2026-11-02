"""Gradient-boosting baseline with a real predictive distribution.

XGBoost is in the plan's baseline list (Section 8) as the representative
"strong general-purpose tabular model that knows no physics". Plain regression
would give only a point prediction, which cannot be scored on the calibration
and NLL columns that the reframed claim is built around, so it is fitted with
the multi-quantile objective instead and reconstructed through the same
:class:`~thermotfm.models.distributions.QuantileDist` the frozen TFMs use --
making the comparison between them about the model, not about how the
distribution was recovered.

Expect it to be weak here, and for an informative reason: boosting fits
piecewise-constant functions, and ``ln gamma`` is a smooth curve in ``x1``.
That contrast is the point of including it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist, QuantileDist
from thermotfm.models.frozen.base import (
    MIN_CONTEXT_ROWS,
    MIN_SIGMA,
    QUANTILE_GRID,
    as_rows_by_levels,
    widened_to_floor,
)
from thermotfm.train.priors import DEGENERATE_CONTEXT_SIGMA


class XGBoostQuantileRegressor(TFMRegressor):
    """XGBoost with ``reg:quantileerror`` over the shared quantile grid.

    Args:
        n_estimators: boosting rounds. Small by default -- the contexts here
            are a handful to a few hundred rows, and the default 100 overfits
            them outright.
        max_depth: tree depth; 3 for the same reason.
        learning_rate: shrinkage.
        default_sigma: predictive std on a degenerate context, shared with
            every other method via
            :data:`~thermotfm.train.priors.DEGENERATE_CONTEXT_SIGMA`.
    """

    name = "xgboost"

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        default_sigma: float = DEGENERATE_CONTEXT_SIGMA,
        random_state: int = 0,
        **kwargs: Any,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.default_sigma = float(default_sigma)
        self.random_state = int(random_state)
        self.kwargs = kwargs
        self._model: Any = None
        self._y_mean = 0.0

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> XGBoostQuantileRegressor:
        from xgboost import XGBRegressor

        X_ctx, y_ctx = check_context(X_ctx, y_ctx)
        self._y_mean = float(np.mean(y_ctx))
        if X_ctx.shape[0] < MIN_CONTEXT_ROWS or float(np.std(y_ctx)) < MIN_SIGMA:
            self._model = None
            return self

        self._model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=np.asarray(QUANTILE_GRID, dtype=float),
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            **self.kwargs,
        )
        self._model.fit(X_ctx, y_ctx)
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        n = X_qry.shape[0]
        if self._model is None:
            return GaussianDist(np.full(n, self._y_mean), np.full(n, self.default_sigma))

        q = as_rows_by_levels(
            np.asarray(self._model.predict(X_qry), dtype=float), n, QUANTILE_GRID.size
        )
        dist = QuantileDist(QUANTILE_GRID, q)
        if np.any(dist.std < MEASUREMENT_SIGMA_FLOOR):
            return widened_to_floor(dist, MEASUREMENT_SIGMA_FLOOR)
        return dist
