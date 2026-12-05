"""Predict outside the range the context covers, on composition or temperature.

The context pool itself is cut at the cutoff, so the model has seen nothing
beyond it -- not even from other systems.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.cross_system import CrossSystemTask

AXES = ("x", "T")

#: Query rows a held-out system needs beyond the cutoff to be worth asking.
DEFAULT_MIN_QUERY = 4
#: In-region rows it needs for the k shots to come from inside.
DEFAULT_MIN_SHOT = 2


class ConditionExtrapolationTask(CrossSystemTask):
    """Cross-system context restricted to one side of a condition cutoff."""

    def __init__(
        self,
        holdout: str = "pair",
        *,
        axis: str = "x",
        threshold: float = 0.5,
        quantile: float = 0.5,
        min_query: int = DEFAULT_MIN_QUERY,
        min_shot: int = DEFAULT_MIN_SHOT,
        **kwargs: Any,
    ) -> None:
        if axis not in AXES:
            raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
        # The featurizer is not configurable here: this task only means
        # anything in the cross-system setting, and `build_task` passes config keys straight
        # through, so accepting one would let a YAML silently request the
        kwargs.pop("featurizer", None)
        super().__init__(holdout, **kwargs)
        if self.k > int(min_shot):
            raise ValueError(
                f"k={self.k} exceeds min_shot={min_shot}: every eligible system "
                "must hold at least k in-region rows, and the floor has to be "
                "the same for every k or the k values query different systems. "
                f"Set min_shot >= {self.k} on *all* of this run's tasks."
            )
        self.axis = axis
        self.threshold = float(threshold)
        self.quantile = float(quantile)
        self.min_query = int(min_query)
        self.min_shot = int(min_shot)
        self._cutoff: float | None = None

        suffix = f"_{self.family}" if self.family else ""
        self.name = f"cond_{axis}_{holdout}{suffix}_k{self.k}"

    @property
    def stream_key(self) -> str:
        """Drops k, inheriting the pairing discipline the base class enforces."""
        suffix = f"_{self.family}" if self.family else ""
        return f"cond_{self.axis}_{self.holdout}{suffix}"

    # -- the cutoff -------------------------------------------------------- #

    @property
    def column(self) -> str:
        return schema.X1 if self.axis == "x" else schema.T_K

    def _resolve_cutoff(self, train: pd.DataFrame) -> float:
        """Fixed for composition, data-dependent for temperature."""
        if self.axis == "x":
            return self.threshold
        values = train[schema.T_K].to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"{self.name}: no training rows to take a quantile of")
        return float(np.quantile(values, self.quantile))

    def _in_region(self, frame: pd.DataFrame) -> pd.Series:
        return frame[self.column].to_numpy(dtype=float) <= self._cutoff_or_raise()

    def _cutoff_or_raise(self) -> float:
        if self._cutoff is None:
            raise RuntimeError(
                f"{self.name}: cutoff not resolved; _context_pool must run first"
            )
        return self._cutoff

    # -- the three overridden hooks ---------------------------------------- #

    def _context_pool(self, train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Resolve the cutoff, then draw the pool from inside the region only."""
        spread = float(np.ptp(train[self.column].to_numpy(dtype=float)))
        if spread <= 0.0:
            # D2 and most of D3 have no composition axis at all. Refusing is
            # the honest answer; silently returning an empty pool would make
            # the task look like it ran.
            raise ValueError(
                f"{self.name}: {self.column} has no spread in this split, so "
                "there is no region to extrapolate out of"
            )
        self._cutoff = self._resolve_cutoff(train)
        inside = train[self._in_region(train)]
        if inside.empty:
            raise ValueError(f"{self.name}: no training rows at or below the cutoff")
        return super()._context_pool(inside, rng)

    def _eligible_systems(self, base: pd.DataFrame, held_out: set[str]) -> list[str]:
        """Needs rows on both sides: enough to query, and enough to shoot from."""
        candidates = super()._eligible_systems(base, held_out)
        rows = base[base[schema.SYSTEM_ID].isin(candidates)]
        keep = []
        for system_id, table in rows.groupby(schema.SYSTEM_ID, sort=True):
            inside = self._in_region(table)
            # Fixed floors, never `self.k`: see the module docstring.
            if (~inside).sum() >= self.min_query and inside.sum() >= self.min_shot:
                keep.append(str(system_id))
        return keep

    def _shot_and_query(
        self, table: pd.DataFrame, n_rows: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query beyond the cutoff; shots chosen among the in-region rows."""
        inside = self._in_region(table)
        query = np.flatnonzero(~inside)
        if self.k == 0:
            return np.array([], dtype=int), query
        in_positions = np.flatnonzero(inside)
        local = self._pick_shots(
            table.iloc[in_positions].reset_index(drop=True), self.k, rng
        )
        return in_positions[local], query

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out.update(
            {
                "task": self.name,
                "axis": self.axis,
                "column": self.column,
                "threshold": self.threshold,
                "quantile": self.quantile,
                "cutoff": self._cutoff,
                "min_query": self.min_query,
                "min_shot": self.min_shot,
            }
        )
        return out
