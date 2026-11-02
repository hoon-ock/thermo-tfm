"""TabICL v2 (Inria), used frozen.

The one API difference among the four: TabICL names its quantile-level
argument ``alphas`` where the others use ``quantiles``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.frozen.base import FrozenTFMRegressor


class TabICLFrozenRegressor(FrozenTFMRegressor):
    """TabICLv2 regressor behind :class:`~thermotfm.models.base.TFMRegressor`."""

    package = "tabicl"
    name = "tabicl"

    def _build_estimator(self) -> Any:
        from tabicl import TabICLRegressor

        return TabICLRegressor(device=self.device, **self.estimator_kwargs)

    def _predict_quantiles(self, estimator, X_qry: np.ndarray, levels: np.ndarray):
        out = estimator.predict(X_qry, output_type="quantiles", alphas=list(levels))
        # Documented to return either an array or a dict keyed by output type.
        return out["quantiles"] if isinstance(out, dict) else out
