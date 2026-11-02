"""TabPFN (Prior Labs), used frozen.

Note that ``import tabpfn`` below reaches the installed package, not this
module: Python 3 resolves imports absolutely, so a submodule sharing a name
with a top-level package is unambiguous. ``tests/test_frozen.py`` asserts it.

TabPFN 9.x refuses to download weights without a one-time licence acceptance
and a ``TABPFN_TOKEN``; see ``docs/log/2026-11-01-s20-env-smoke.md``.
"""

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
