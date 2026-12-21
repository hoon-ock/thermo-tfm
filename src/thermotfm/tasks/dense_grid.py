"""Dense-grid task: both activity coefficients of a mixture on one composition grid.

The curves this produces are what the vapor-liquid equilibrium errors
(bubble-point pressure, vapor composition, relative volatility) are read from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task, TaskInstance
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer

#: Composition grid every curve is predicted on. The margin keeps the
#: endpoints off the exact pure-component limits.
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
            sorted levels. ``None`` takes the middle level.
        max_window_K: how far either side of the chosen temperature rows may be
            gathered from, when an exact match yields too few.

            Synthetic tables hold 1-5 discrete temperature levels with dozens of
            rows each, so the exact match always succeeds and this never
            applies. Real VLE is continuous -- an isobaric series has a
            different boiling temperature at nearly every composition -- so an
            exact match finds one row and the task would fail for every system.
            The window is widened only as far as needed, and the width actually
            used is recorded in the instance metadata, because a wide window
            mixes isotherms.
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
        temperatures = table[schema.T_K].to_numpy()
        levels = np.unique(temperatures)
        index = (self.temperature_level if self.temperature_level is not None
                 else levels.size // 2)
        return float(levels[int(np.clip(index, 0, levels.size - 1))])

    def select_rows(self, table: pd.DataFrame, T: float) -> tuple[np.ndarray, float]:
        """Rows at (or near) ``T``, widening only until enough are found."""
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

    def split_indices(self, table: pd.DataFrame, rng: np.random.Generator): # pragma: no cover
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
        context: tuple[np.ndarray, np.ndarray] | None = None,
        k: int = 0,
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
            context: replace the within-system context with a supplied
                ``(X, y)`` drawn from other mixtures.
            k: measurements of **this** system to append to a supplied
                ``context``. They are spread over the system's own condition
                range by :meth:`CrossSystemTask._spread_positions`, the same
                rule the accuracy ladder uses, and drawn from the rows already
                selected near the chosen isotherm, so they do not widen the
                temperature window. Each half of a pair draws from its **own**
                ordering, which is what someone holding k measurements of the
                mixture has: both activity coefficients at those compositions.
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

        base_grid = (composition_grid(self.n_grid) if grid is None
                     else np.asarray(grid, float))
        query_x = 1.0 - base_grid if mirror_grid else base_grid

        # Built through the featurizer rather than as two hardcoded columns.
        query_frame = table.iloc[[0]].copy()
        query_frame = query_frame.loc[query_frame.index.repeat(query_x.size)].reset_index(drop=True)
        query_frame[schema.T_K] = T
        query_frame[schema.X1] = query_x
        X_qry = self.featurizer.transform_features(query_frame)

        n_target_shots = 0
        if context is None:
            X_ctx, y_ctx = X[ctx_idx], y[ctx_idx]
        else:
            X_ctx, y_ctx = context
            # A context built by one featurizer and a query built by another
            # is not a hard-to-spot mismatch: at k = 0 nothing is
            # concatenated, so nothing raises, and a method that ignores its
            # features returns a curve drawn from a fit it could not have
            # made. Refuse instead of returning that curve.
            if X_ctx.shape[1] != X_qry.shape[1]:
                raise ValueError(
                    f"{system_id}: the context has {X_ctx.shape[1]} features "
                    f"and this task builds queries with {X_qry.shape[1]} "
                    f"({type(self.featurizer).__name__}). They must be built "
                    "by the same featurizer."
                )
            if int(k) > 0:
                from thermotfm.tasks.cross_system import CrossSystemTask

                # Spread over the rows on this isotherm, not over the whole
                # table: a shot from 40 K away would be a different curve.
                usable = at_T
                near = table.iloc[usable]
                picks = CrossSystemTask._spread_positions(near, int(k))
                shot_idx = usable[picks]
                X_ctx = np.concatenate([X_ctx, X[shot_idx]], axis=0)
                y_ctx = np.concatenate([y_ctx, y[shot_idx]], axis=0)
                # The *realised* count: `_spread_positions` deduplicates, so
                # two picks can collapse onto one row.
                n_target_shots = int(shot_idx.size)

        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X_ctx,
            y_ctx=y_ctx,
            X_qry=X_qry,
            y_qry=None,  # the grid has no measurements
            meta={
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                **self.featurizer.condition_indices(),
                "T_K": T,
                "temperature_window_K": window_K,
                "n_context": int(X_ctx.shape[0]),
                # The trailing rows of X_ctx, by construction above. The runner
                # hands this to `set_target_shots`, which is how a k-point
                # baseline finds its own measurements in a cross-system context.
                "n_target_shots": n_target_shots,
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
    """A system and its swapped twin on one shared composition grid."""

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
    context: tuple[np.ndarray, np.ndarray] | None = None,
    k: int = 0,
) -> PairedDenseGrid:
    """Build a system and its swapped twin on one isotherm and one grid."""
    T = task.pick_temperature(base_table)
    grid = composition_grid(task.n_grid)
    base = task.build(
        system_id, base_table, rng, temperature=T, grid=grid, context=context,
        k=k,
    )
    swapped = task.build(
        f"{system_id}_swapped", swapped_table, rng, temperature=T, grid=grid,
        mirror_grid=True, context=context, k=k,
    )
    return PairedDenseGrid(
        system_id=system_id,
        swapped_id=f"{system_id}_swapped",
        grid=grid,
        T_K=T,
        base=base,
        swapped=swapped,
    )
