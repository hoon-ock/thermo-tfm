"""Framing B condition extrapolation: predict outside the context's range (RQ3).

RQ3 asks whether a model can reach *"the unseen half of the composition range"*
and *"temperatures outside the context range"*. Two tasks already in the
registry sound like this and are not it: `extrap_x` and `extrap_T` draw their
context and their query from the **same system**, with the 2-column Framing A
featurizer. They answer "given part of this curve, can you finish it".

The Framing B question is different and harder: the context is a thousand rows
from *other* mixtures, and the model has never seen the target system at all.
Restricting that pool is the whole point. Stratifying saved predictions by
`x1` or `T_K` -- which S3.5a does, for free -- cannot answer it, because in
those runs the pool spanned the entire range; that measures where a model is
weak, not whether it can leave what it was shown.

Two axes:

* ``axis="x"`` -- pool at ``x1 <= threshold``, query above it. Defined only
  where a split has a composition axis, which in practice means D2: D1 is
  infinite dilution and 25 of D3's 8,881 systems have composition spread.
* ``axis="T"`` -- pool at or below a **global** quantile of the training
  frame's temperatures, query above. Global rather than per-system, because
  "outside the context range" is a statement about what the model was shown,
  not about one curve's own span.

The temperature cutoff defaults to the **median**, mirroring the composition
split's ``x1 <= 0.5``: both say "you were shown one half, predict the other".
Framing A's ``extrap_T`` uses 0.7, but that is a per-system split where the
upper tail is one curve's own end; a global 0.7 is a far harsher ask, and
measured on the frozen splits it leaves only 9 eligible systems on D1 and 9 on
D3 against 14 and 39 at the median. The median was chosen as a landmark that
matches the other axis, not by reading which value scored best.

The k shots come from *inside* the region. Handing the model shots from the
region it is being asked to extrapolate into would quietly turn the task back
into interpolation, and the failure would look like success.

**Eligibility is deliberately independent of k.** A system qualifies on fixed
floors -- ``min_query`` rows beyond the cutoff and ``min_shot`` rows inside it
-- and ``k`` may not exceed ``min_shot``. If eligibility moved with k, the
candidate list would shrink at larger k and `rng.choice` would draw *different
query systems*, so the k effect would be confounded with the sample. That is
the same confound `CrossSystemTask.stream_key` exists to prevent, and dropping
k from the stream key alone does not prevent it: the key fixes the partition
and the pool, not which eligible systems get picked. Caught by
`tests/test_condition_extrapolate.py::test_k0_and_k5_hold_out_the_same_systems`,
which failed on the first version of this class.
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
        # anything in Framing B, and `build_task` passes config keys straight
        # through, so accepting one would let a YAML silently request the
        # 2-column featurizer and get a task that cannot read descriptors.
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
        """Fixed for composition, data-dependent for temperature.

        Computed from the **training** frame, so the cutoff is a property of
        what the context could contain rather than of the systems being asked.
        """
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
        """Resolve the cutoff, then draw the pool from inside the region only.

        `instances` calls this before it decides eligibility, which is what
        lets the cutoff be computed once here and reused by the other two
        hooks.
        """
        spread = float(np.ptp(train[self.column].to_numpy(dtype=float)))
        if spread <= 0.0:
            # D1 and most of D3 have no composition axis at all. Refusing is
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
