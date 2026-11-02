"""TabDPT (Layer 6), used frozen.

The informative contrast in the Tier 1 set: TabDPT is pretrained on **real**
tabular data rather than on a synthetic prior, so it separates "the synthetic
prior is wrong for thermodynamics" from "the TFM architecture is" (RQ1).

Its distribution arrives as a ``FullPrediction`` rather than through a
quantiles output type, so the quantiles are taken with the package's own
helper.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.frozen.base import FrozenTFMRegressor


class TabDPTFrozenRegressor(FrozenTFMRegressor):
    """TabDPT regressor behind :class:`~thermotfm.models.base.TFMRegressor`."""

    package = "tabdpt"
    name = "tabdpt"

    def __init__(self, *, seed: int = 0, **kwargs: Any) -> None:
        # TabDPT takes its seed at predict time, not at construction.
        super().__init__(**kwargs)
        self.seed = int(seed)

    def _build_estimator(self) -> Any:
        from tabdpt import TabDPTRegressor

        return TabDPTRegressor(device=self.device, **self.estimator_kwargs)

    def _predict_quantiles(self, estimator, X_qry: np.ndarray, levels: np.ndarray):
        import tabdpt

        full = estimator.predict(X_qry, seed=self.seed, output_type="full")
        return np.asarray(tabdpt.distribution_quantiles(full, quantiles=list(levels)))
