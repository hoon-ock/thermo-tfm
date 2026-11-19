"""TabPFN (Prior Labs), used frozen."""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.frozen.base import FrozenTFMRegressor


class TabPFNFrozenRegressor(FrozenTFMRegressor):
    """TabPFN v9 regressor behind :class:`~thermotfm.models.base.TFMRegressor`."""

    package = "tabpfn"
    name = "tabpfn"

    def _build_estimator(self) -> Any:
        from tabpfn import TabPFNRegressor

        return TabPFNRegressor(device=self.device, **self.estimator_kwargs)

    def _predict_quantiles(self, estimator, X_qry: np.ndarray, levels: np.ndarray):
        return estimator.predict(
            X_qry, output_type="quantiles", quantiles=list(levels)
        )
