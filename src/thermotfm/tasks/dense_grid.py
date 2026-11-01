"""Dense-grid task: feeds the thermodynamic-consistency metrics.

Unlike the other tasks this one has no ground truth. The query is a dense,
evenly spaced composition grid at a single temperature, and what is measured is
whether the *predicted curve* obeys thermodynamics: the pure-component limits,
Gibbs-Duhem, and smoothness.

Pairing the two orderings
-------------------------
Gibbs-Duhem needs ``ln gamma1`` and ``ln gamma2`` at the same composition. In
Framing A a model predicts only ``ln gamma1`` for whichever ordering its
context came from, so ``ln gamma2(x1)`` is obtained by querying the
component-swapped twin of the system at ``1 - x1``.
:func:`paired_dense_grid` builds both halves on a shared grid so the curves
line up index by index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task, TaskInstance
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer

#: Composition grid used for every consistency measurement. The margin keeps
#: the endpoints off the exact pure-component limits, which the metrics
#: extrapolate to rather than evaluate at.
DEFAULT_N_GRID = 201
DEFAULT_MARGIN = 0.005


def composition_grid(n: int = DEFAULT_N_GRID, margin: float = DEFAULT_MARGIN) -> np.ndarray:
    return np.linspace(margin, 1.0 - margin, n)


class DenseGridTask(Task):
    """Context = measured rows at one temperature; query = a dense ``x1`` grid.

    Args:
        n_context: context rows drawn from the chosen temperature level.
        n_grid: points in the query grid.
        temperature_level: which distinct temperature to use, by index into the
            sorted levels. ``None`` picks the middle one.
        max_window_K: how far either side of the chosen temperature rows may be
            gathered from, when an exact match yields too few.

            Synthetic tables hold 1-5 discrete temperature levels with dozens of
            rows each, so the exact match always succeeds and this never
            applies. Real VLE is continuous -- an isobaric series has a
            different boiling temperature at nearly every composition -- so an
            exact match finds one row and the task would fail for every system.
            The window is widened only as far as needed, and the width actually
            used is recorded in the instance metadata, because a wide window
            mixes isotherms and that weakens the constant-``T`` premise the
            Gibbs-Duhem metrics rest on.
    """

    name = "dense_grid"

    def __init__(
        self,
        *,
        n_context: int = 10,
        n_grid: int = DEFAULT_N_GRID,
        temperature_level: int | None = None,
        max_window_K: float = 8.0,
        featurizer: Featurizer = DEFAULT_FEATURIZER,
    ) -> None:
        super().__init__(featurizer)
        self.n_context = int(n_context)
        self.n_grid = int(n_grid)
        self.temperature_level = temperature_level
        self.max_window_K = float(max_window_K)

    def pick_temperature(self, table: pd.DataFrame) -> float:
        levels = np.unique(table[schema.T_K].to_numpy())
        index = self.temperature_level if self.temperature_level is not None else levels.size // 2
        return float(levels[int(np.clip(index, 0, levels.size - 1))])

    def select_rows(self, table: pd.DataFrame, T: float) -> tuple[np.ndarray, float]:
        """Rows at (or near) ``T``, widening only until enough are found.

        Returns ``(positional indices, window half-width in K)``. A zero window
        means an exact match sufficed, which is always the case for the
        discrete-level synthetic tables.
        """
        temperatures = table[schema.T_K].to_numpy()
        exact = np.flatnonzero(np.isclose(temperatures, T))
        if exact.size >= 2:
            return exact, 0.0
        # Widen in small steps so the narrowest usable window is chosen.
        for window in np.arange(0.5, self.max_window_K + 1e-9, 0.5):
            near = np.flatnonzero(np.abs(temperatures - T) <= window)
            if near.size >= max(2, self.n_context):
                return near, float(window)
        near = np.flatnonzero(np.abs(temperatures - T) <= self.max_window_K)
        return near, float(self.max_window_K)

    def split_indices(self, table: pd.DataFrame, rng: np.random.Generator):  # pragma: no cover
        raise NotImplementedError("DenseGridTask overrides build(); it has no index split")

    def build(
        self,
        system_id: str,
        table: pd.DataFrame,
        rng: np.random.Generator,
        *,
        temperature: float | None = None,
        grid: np.ndarray | None = None,
        mirror_grid: bool = False,
    ) -> TaskInstance:
        """Build the dense-grid instance for one system.

        Args:
            system_id: the system's id.
            table: its rows.
            rng: seeded generator for choosing the context rows.
            temperature: force a temperature instead of picking one. Used to
                put a system and its swapped twin on the same isotherm.
            grid: force the query grid. Used to mirror the twin's grid.
            mirror_grid: if True, query at ``1 - grid`` (what the swapped twin
                needs so its predictions align with the base system's grid).
        """
        table = table.reset_index(drop=True)
        T = temperature if temperature is not None else self.pick_temperature(table)
        at_T, window_K = self.select_rows(table, T)
        if at_T.size < 2:
            raise InsufficientRows(
                f"dense_grid: fewer than 2 rows within {self.max_window_K:.1f} K of "
                f"T = {T:.2f} K"
            )

        ctx_idx = (
            at_T
            if at_T.size <= self.n_context
            else np.sort(rng.choice(at_T, size=self.n_context, replace=False))
        )
        X, y = self.featurizer.transform(table)

        base_grid = composition_grid(self.n_grid) if grid is None else np.asarray(grid, float)
        query_x = 1.0 - base_grid if mirror_grid else base_grid
        X_qry = np.column_stack([np.full(query_x.size, T), query_x])

        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X[ctx_idx],
            y_ctx=y[ctx_idx],
            X_qry=X_qry,
            y_qry=None,  # the grid has no measurements; consistency only
            meta={
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                "T_K": T,
                "temperature_window_K": window_K,
                "n_context": int(ctx_idx.size),
                "n_query": int(query_x.size),
                "grid": base_grid,
                "mirrored": mirror_grid,
            },
        )

    def describe(self) -> dict:
        return {
            "task": self.name,
            "n_context": self.n_context,
            "n_grid": self.n_grid,
            "max_window_K": self.max_window_K,
        }


@dataclass
class PairedDenseGrid:
    """A system and its swapped twin on one shared composition grid.

    ``base`` predicts ``ln gamma1(x1)``; ``swapped``, queried at ``1 - x1``,
    predicts ``ln gamma2(x1)`` once its predictions are read back in the same
    index order. Both share ``grid`` and ``T_K``.
    """

    system_id: str
    swapped_id: str
    grid: np.ndarray
    T_K: float
    base: TaskInstance
    swapped: TaskInstance


def paired_dense_grid(
    task: DenseGridTask,
    system_id: str,
    base_table: pd.DataFrame,
    swapped_table: pd.DataFrame,
    rng: np.random.Generator,
) -> PairedDenseGrid:
    """Build the aligned dense-grid pair needed by the Gibbs-Duhem metrics."""
    T = task.pick_temperature(base_table)
    grid = composition_grid(task.n_grid)
    base = task.build(system_id, base_table, rng, temperature=T, grid=grid)
    swapped = task.build(
        f"{system_id}_swapped", swapped_table, rng, temperature=T, grid=grid, mirror_grid=True
    )
    return PairedDenseGrid(
        system_id=system_id,
        swapped_id=f"{system_id}_swapped",
        grid=grid,
        T_K=T,
        base=base,
        swapped=swapped,
    )
