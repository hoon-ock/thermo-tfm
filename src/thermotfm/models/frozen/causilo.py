"""Causilo (Nums AI), used frozen."""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.frozen.base import FrozenTFMRegressor


class CausiloFrozenRegressor(FrozenTFMRegressor):
    """Causilo regressor behind :class:`~thermotfm.models.base.TFMRegressor`."""

    package = "causilo"
    name = "causilo"

    def _build_estimator(self) -> Any:
        from causilo import CausiloRegressor

        return CausiloRegressor(device=self.device, **self.estimator_kwargs)

    def _predict_quantiles(self, estimator, X_qry: np.ndarray, levels: np.ndarray):
        return estimator.predict(
            X_qry, output_type="quantiles", quantiles=list(levels)
        )
