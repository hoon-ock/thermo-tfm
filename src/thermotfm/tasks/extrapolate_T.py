"""Temperature extrapolation: context at the low temperatures only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class TemperatureExtrapolationTask(Task):
    """Context at the lowest temperature levels, query at the highest.

    Splitting on discrete *levels* rather than on a numeric median matters:
    Framing A tables hold a handful of distinct temperatures, so a median split
    would usually cut through the middle of a level and leave the model
    interpolating within a temperature it has already seen.

    Args:
        context_levels: how many of the lowest levels form the context. The
            default keeps all but the highest, which is the hardest honest
            split a 3-level system can support.
        min_levels: systems with fewer distinct temperatures are skipped.
    """

    name = "extrap_T"

    def __init__(
        self,
        *,
        context_levels: int | None = None,
        min_levels: int = 2,
        featurizer: Featurizer = DEFAULT_FEATURIZER,
    ) -> None:
        super().__init__(featurizer)
        self.context_levels = context_levels
        self.min_levels = int(min_levels)

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        T = table[schema.T_K].to_numpy()
        levels = np.unique(T)
        if levels.size < self.min_levels:
            raise InsufficientRows(
                f"extrap_T needs >= {self.min_levels} temperature levels, got {levels.size}"
            )
        n_ctx_levels = self.context_levels if self.context_levels is not None else levels.size - 1
        n_ctx_levels = max(1, min(n_ctx_levels, levels.size - 1))
        cutoff = levels[n_ctx_levels - 1]

        ctx = np.flatnonzero(T <= cutoff)
        qry = np.flatnonzero(T > cutoff)
        if ctx.size == 0 or qry.size == 0:
            raise InsufficientRows("extrap_T produced an empty side")
        return ctx, qry

    def meta(self, table: pd.DataFrame) -> dict:
        return {"n_temperature_levels": int(np.unique(table[schema.T_K].to_numpy()).size)}

    def describe(self) -> dict:
        return {"task": self.name, "context_levels": self.context_levels}
