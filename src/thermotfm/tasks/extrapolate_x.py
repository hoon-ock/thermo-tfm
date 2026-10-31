"""Composition extrapolation: context on one half of the composition range."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class CompositionExtrapolationTask(Task):
    """Context ``x1 <= threshold``, query ``x1 > threshold``.

    The model must predict a region it has no measurement in. A method that
    only interpolates its context points has nothing to go on here, whereas a
    model carrying a thermodynamic prior knows the shape ``ln gamma(x1)`` has
    to take -- including that it must return to zero at the pure-component
    limit. This is the task gate G3 names alongside small k.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        *,
        min_side: int = 4,
        featurizer: Featurizer = DEFAULT_FEATURIZER,
    ) -> None:
        super().__init__(featurizer)
        self.threshold = float(threshold)
        self.min_side = int(min_side)
        self.name = f"extrap_x_{int(round(threshold * 100))}"

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        x1 = table[schema.X1].to_numpy()
        ctx = np.flatnonzero(x1 <= self.threshold)
        qry = np.flatnonzero(x1 > self.threshold)
        if ctx.size < self.min_side or qry.size < self.min_side:
            raise InsufficientRows(
                f"{self.name}: need >= {self.min_side} rows per side, "
                f"got {ctx.size} and {qry.size}"
            )
        return ctx, qry

    def describe(self) -> dict:
        return {"task": self.name, "threshold": self.threshold}
