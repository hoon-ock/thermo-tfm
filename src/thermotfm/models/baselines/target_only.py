"""Restrict any method to the k measurements on the target system."""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.base import TFMRegressor
from thermotfm.models.distributions import PredictiveDist


class TargetOnlyRegressor(TFMRegressor):
    """Fit ``inner`` to the trailing target-system rows of the context only.

    Args:
        inner: the wrapped regressor. Receives only the target rows.
    """

    name = "target_only"

    def __init__(self, inner: TFMRegressor) -> None:
        self.inner = inner
        self._n_shots = 0

    # -- hooks: the slice is ours, everything else is the inner model's ---- #

    def set_target_shots(self, n_shots: int) -> TargetOnlyRegressor:
        self._n_shots = int(n_shots)
        self.inner.set_target_shots(n_shots)
        return self

    def set_feature_layout(self, t_index: int, x_index: int) -> TargetOnlyRegressor:
        self.inner.set_feature_layout(t_index, x_index)
        return self

    def set_system(self, comp1: str, comp2: str) -> TargetOnlyRegressor:
        self.inner.set_system(comp1, comp2)
        return self

    # -- TFMRegressor interface -------------------------------------------- #

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> TargetOnlyRegressor:
        X_ctx = np.atleast_2d(np.asarray(X_ctx, dtype=float))
        y_ctx = np.asarray(y_ctx, dtype=float).reshape(-1)
        if self._n_shots <= 0:
            raise ValueError(
                f"{self.name}: no measurements on the target system (k = 0), so "
                "there is nothing to fit. This method is undefined at k = 0 by "
                "construction; UNIFAC is the k = 0 half of current practice."
            )
        if self._n_shots > X_ctx.shape[0]:
            raise ValueError(
                f"{self.name}: asked for {self._n_shots} target rows but the "
                f"context has {X_ctx.shape[0]}"
            )
        self.inner.fit(X_ctx[-self._n_shots :], y_ctx[-self._n_shots :])
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        return self.inner.predict_dist(X_qry)

    def describe(self) -> dict[str, Any]:
        inner = self.inner.describe() if hasattr(self.inner, "describe") else {}
        return {
            "model": self.name,
            "n_target_shots": self._n_shots,
            "inner": inner or {"model": getattr(self.inner, "name", "?")},
        }
