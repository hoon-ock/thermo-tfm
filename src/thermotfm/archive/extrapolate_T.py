"""Temperature extrapolation: context at the low temperatures only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class TemperatureExtrapolationTask(Task):
    """Context at the lowest temperature levels, query at the highest.

    Args:
        context_levels: how many of the lowest levels form the context. The
            default keeps all but the highest, which is the hardest honest
            split a 3-level system can support. Ignored in the continuous
            regime.
        min_levels: systems with fewer distinct temperatures are skipped.
        max_levels_for_level_split: at or below this many distinct
            temperatures the split is by level; above it, by quantile.
            Synthetic tables have 1-5 levels and real systems have 35-200, so
            12 separates them with room on both sides.
        context_quantile: fraction of points kept as context in the continuous
            regime. 0.7 leaves a query set large enough to measure on while
            still asking the model to reach meaningfully beyond its context.
    """

    name = "extrap_T"

    def __init__(
        self,
        *,
        context_levels: int | None = None,
        min_levels: int = 2,
        max_levels_for_level_split: int = 12,
        context_quantile: float = 0.7,
        featurizer: Featurizer = DEFAULT_FEATURIZER,
    ) -> None:
        super().__init__(featurizer)
        self.context_levels = context_levels
        self.min_levels = int(min_levels)
        self.max_levels_for_level_split = int(max_levels_for_level_split)
        self.context_quantile = float(context_quantile)

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        T = table[schema.T_K].to_numpy()
        levels = np.unique(T)
        if levels.size < self.min_levels:
            raise InsufficientRows(
                f"extrap_T needs >= {self.min_levels} temperature levels, got {levels.size}"
            )

        if levels.size > self.max_levels_for_level_split:
            # Continuous regime: split at a quantile of the temperatures.
            cutoff = float(np.quantile(T, self.context_quantile))
            ctx = np.flatnonzero(T <= cutoff)
            qry = np.flatnonzero(T > cutoff)
            if ctx.size == 0 or qry.size == 0:
                raise InsufficientRows("extrap_T produced an empty side")
            return ctx, qry

        n_ctx_levels = self.context_levels if self.context_levels is not None else levels.size - 1
        n_ctx_levels = max(1, min(n_ctx_levels, levels.size - 1))
        cutoff = levels[n_ctx_levels - 1]

        ctx = np.flatnonzero(T <= cutoff)
        qry = np.flatnonzero(T > cutoff)
        if ctx.size == 0 or qry.size == 0:
            raise InsufficientRows("extrap_T produced an empty side")
        return ctx, qry

    def meta(self, table: pd.DataFrame) -> dict:
        n_levels = int(np.unique(table[schema.T_K].to_numpy()).size)
        return {
            "n_temperature_levels": n_levels,
            "split_regime": (
                "quantile" if n_levels > self.max_levels_for_level_split else "level"
            ),
        }

    def describe(self) -> dict:
        return {
            "task": self.name,
            "context_levels": self.context_levels,
            "max_levels_for_level_split": self.max_levels_for_level_split,
            "context_quantile": self.context_quantile,
        }
