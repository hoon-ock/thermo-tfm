"""Causilo (Nums AI), used frozen.

Apache-2.0 code with weights under a separate Causilo License v1.0. The
cheapest of the four on this hardware, and the only one that advertises
quantile regression as a headline feature rather than an extra output type.
"""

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
