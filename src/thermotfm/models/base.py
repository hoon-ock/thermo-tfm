"""The one model interface the whole project runs on."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np

from thermotfm.models.distributions import GaussianDist, PredictiveDist

__all__ = ["TFMRegressor", "PredictiveDist", "GaussianDist", "MEASUREMENT_SIGMA_FLOOR"]

#: Smallest predictive standard deviation any method may claim, in ``ln gamma``
#: units. The generators add measurement noise with sigma in 0.005-0.05
#: (``GeneratorConfig.noise_sigma_range``, chosen to bracket real low-pressure
MEASUREMENT_SIGMA_FLOOR = 5e-3


class TFMRegressor(ABC):
    """In-context regressor: ``fit`` stores a context, ``predict_dist`` queries it."""

    #: Short name used as the method column in result tables.
    name: str = "unnamed"

    @abstractmethod
    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> TFMRegressor:
        """Condition on the context rows.

        Args:
            X_ctx: ``(n_context, n_features)`` context features.
            y_ctx: ``(n_context,)`` context targets, in physical ``ln gamma`` units.

        Returns:
            ``self``, so calls can be chained.
        """

    @abstractmethod
    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        """Predictive distribution at the query rows.

        Args:
            X_qry: ``(n_query, n_features)`` query features.

        Returns:
            A :class:`PredictiveDist` in physical ``ln gamma`` units.
        """

    def predict(self, X_qry: np.ndarray) -> np.ndarray:
        """Point prediction: the predictive mean."""
        return self.predict_dist(X_qry).mean

    def set_system(self, comp1: str, comp2: str) -> TFMRegressor:
        """Tell the model which two components the next ``fit`` concerns."""
        return self

    def set_feature_layout(self, t_index: int, x_index: int) -> TFMRegressor:
        """Tell the model where ``T_K`` and ``x1`` sit in the feature matrix."""
        return self

    def set_target_shots(self, n_shots: int) -> TFMRegressor:
        """Tell the model how many trailing context rows are target-system shots."""
        return self

    def pretrain(self, prior: Iterable[dict[str, Any]], **kwargs: Any) -> TFMRegressor:
        """Optional: pretrain on a prior. Models that cannot are left untouched."""
        raise NotImplementedError(f"{type(self).__name__} does not support pretraining")

    def __repr__(self) -> str: # pragma: no cover - debugging aid
        return f"{type(self).__name__}(name={self.name!r})"


def check_context(X_ctx: np.ndarray, y_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalise the shapes a wrapper receives in ``fit``."""
    X_ctx = np.atleast_2d(np.asarray(X_ctx, dtype=float))
    y_ctx = np.asarray(y_ctx, dtype=float).reshape(-1)
    if X_ctx.shape[0] != y_ctx.shape[0]:
        raise ValueError(f"X_ctx has {X_ctx.shape[0]} rows but y_ctx has {y_ctx.shape[0]}")
    if X_ctx.shape[0] == 0:
        raise ValueError("context must contain at least one row")
    return X_ctx, y_ctx
