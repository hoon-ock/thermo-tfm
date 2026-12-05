"""Dense-grid task: feeds the thermodynamic-consistency metrics."""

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


def temperature_grid(lo: float, hi: float, n: int = DEFAULT_N_GRID) -> np.ndarray:
    """``n`` temperatures spanning the system's own measured range."""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise InsufficientRows(
            f"temperature_grid: need a positive span, got [{lo}, {hi}]"
        )
    return np.linspace(float(lo), float(hi), int(n))


#: How close a row's composition must be to the grid's held composition to
#: serve as a shot on the temperature axis. D2 sits at x1 = 0 exactly and D3's
#: drawn systems are fixed-composition, so this only ever excludes rows from a
X1_SHOT_TOL = 1e-6

#: How :meth:`DenseGridTask.pick_temperature` chooses an isotherm.
TEMPERATURE_RULES = ("median", "best_covered")


class DenseGridTask(Task):
    """Context = measured rows at one temperature; query = a dense ``x1`` grid.

    Args:
        n_context: context rows drawn from the chosen temperature level.
        n_grid: points in the query grid.
        temperature_level: which distinct temperature to use, by index into the
            sorted levels. ``None`` defers to ``temperature_rule``.
        temperature_rule: how to choose when ``temperature_level`` is ``None``.
            ``"median"`` (the default, and what every committed dense-grid
            result was produced with) takes the middle level. ``"best_covered"``
            takes the level carrying the most rows, which is what a
            demonstration figure wants: on D3 the median level often holds two
            points, and ranking systems on it leaves 12 eligible where the
            best-covered level leaves 27. It changes which isotherm is drawn
            and nothing about how any method is scored on it, so it is opt-in
            and disclosed in the figure rather than made the default.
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
        temperature_rule: str = "median",
        max_window_K: float = 8.0,
        featurizer: Featurizer = DEFAULT_FEATURIZER,
    ) -> None:
        super().__init__(featurizer)
        self.n_context = int(n_context)
        self.n_grid = int(n_grid)
        self.temperature_level = temperature_level
        if temperature_rule not in TEMPERATURE_RULES:
            raise ValueError(
                f"temperature_rule must be one of {TEMPERATURE_RULES}, "
                f"got {temperature_rule!r}"
            )
        self.temperature_rule = temperature_rule
        self.max_window_K = float(max_window_K)

    def pick_temperature(self, table: pd.DataFrame) -> float:
        temperatures = table[schema.T_K].to_numpy()
        levels, counts = np.unique(temperatures, return_counts=True)
        if self.temperature_level is not None:
            index = self.temperature_level
        elif self.temperature_rule == "best_covered":
            # Ties go to the level nearest the middle, so the choice stays
            # deterministic and does not drift to an extreme of the range.
            best = counts.max()
            tied = np.flatnonzero(counts == best)
            index = int(tied[np.argmin(np.abs(tied - (levels.size - 1) / 2))])
        else:
            index = levels.size // 2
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
        shot_x_range: tuple[float, float] | None = None,
        shot_fraction: float | None = None,
        axis: str = "x",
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
                ``(X, y)``. This is what makes a **cross-system** consistency
                measurement possible: the wrapper audit found the frozen TFMs violating every
                consistency column, but on a within-system context of 1-10 rows from
                the system itself, which is their worst case. Handing them a
                thousand rows from other mixtures removes that excuse and asks
                whether the violations survive it.
            shot_fraction: confine the k shots to the lower fraction of the
                system's own range on the axis being swept, leaving
                everything above it extrapolation. The axis-independent form
                of ``shot_x_range``: a composition window can be stated
                absolutely because every system shares [0, 1], a temperature
                window cannot. Mutually exclusive with ``shot_x_range`` in
                practice; both would compose, but nothing asks for that.
            k: measurements of **this** system to append to a supplied
                ``context``. Zero reproduces the cross-system-only setting
                exactly, which is what the dense-grid consistency run, the Gaussian-
                process comparison and the continued-pretraining run measured.

                It exists because every consistency number in this project came
                from k = 0 while the k-ladder study's accuracy win happens at k >= 2, and
                nothing says whether target points repair the Gibbs-Duhem
                coupling or bend the curve locally and make the derivative
                worse. Without this the `cross_system_context.k` knob reached
                the partition and nothing else, and the ladder returned
                **bit-identical** metrics at every rung -- which reads as "k
                has no effect" and is really "k was never applied".

                The shots are spread over the system's own condition range by
                :meth:`CrossSystemTask._spread_positions`, the same rule the
                accuracy ladder uses, so the two ladders mean the same thing by
                k. They are drawn from the rows already selected near the
                chosen isotherm, so they do not widen the temperature window.
                Each half of a pair draws from its **own** ordering, which is
                what a practitioner holding k measurements of the mixture
                actually has: both activity coefficients at those compositions.
        """
        table = table.reset_index(drop=True)
        T = temperature if temperature is not None else self.pick_temperature(table)
        at_T, window_K = self.select_rows(table, T)
        # On the temperature axis with a supplied context, `at_T` is used for
        # nothing: the grid spans the system's whole range, the shots come
        # from the composition pool below, and the in-table context is not
        needs_isotherm = axis != "T" or context is None
        if needs_isotherm and at_T.size < 2:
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

        if axis == "T":
            # D2 sits at x1 = 0 and D3's systems barely move in composition,
            # so there the curve worth drawing is against temperature. One
            # curve, not two: neither split has a finite ln gamma2, which is
            if mirror_grid:
                raise ValueError("axis='T' has no mirrored twin to build")
            temps = table[schema.T_K].to_numpy(dtype=float)
            base_grid = (temperature_grid(temps.min(), temps.max(), self.n_grid)
                         if grid is None else np.asarray(grid, float))
            query_x = base_grid
        else:
            base_grid = (composition_grid(self.n_grid) if grid is None
                         else np.asarray(grid, float))
            query_x = 1.0 - base_grid if mirror_grid else base_grid

        # Built through the featurizer rather than as two hardcoded columns.
        query_frame = table.iloc[[0]].copy()
        query_frame = query_frame.loc[query_frame.index.repeat(query_x.size)].reset_index(drop=True)
        query_x1 = float(table[schema.X1].median())
        if axis == "T":
            # Composition held at the system's own value; the grid is T.
            query_frame[schema.T_K] = query_x
            query_frame[schema.X1] = query_x1
        else:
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

                if axis == "T":
                    # On this axis the drawn curve *is* the temperature
                    # sweep, so the shots have to spread along it. `at_T` is
                    # the right pool for a composition curve -- every shot
                    x1_all = table[schema.X1].to_numpy(dtype=float)
                    usable = np.flatnonzero(
                        np.abs(x1_all - query_x1) <= X1_SHOT_TOL)
                    if usable.size == 0:
                        raise InsufficientRows(
                            f"{system_id}: no row at x1 = {query_x1:.4f} to "
                            "draw a temperature shot from"
                        )
                else:
                    # Spread over the rows on this isotherm, not over the
                    # whole table: a shot from 40 K away would be a
                    # different curve.
                    usable = at_T
                if shot_x_range is not None:
                    # One-sided shots. The grid still spans x1 in [0, 1], so
                    # everything drawn outside the window is extrapolation --
                    # the only way this figure can show what k buys beyond
                    lo, hi = shot_x_range
                    x1 = table.iloc[usable][schema.X1].to_numpy()
                    usable = usable[(x1 >= lo) & (x1 <= hi)]
                    if usable.size == 0:
                        raise InsufficientRows(
                            f"{system_id}: no row with x1 in [{lo}, {hi}] on "
                            "this isotherm to draw a shot from"
                        )
                if shot_fraction is not None:
                    # The same idea as `shot_x_range`, expressed as a
                    # fraction of each system's *own* range on the axis being
                    # swept -- which is the only form that means the same
                    sweep = table.iloc[usable][
                        schema.T_K if axis == "T" else schema.X1
                    ].to_numpy(dtype=float)
                    # The swapped half's x1 is 1 - x1, so *its* lower half is
                    # the base's upper half. Taking the lower fraction of both
                    # would anchor ln gamma1 in one half of the mixture and
                    # ln gamma2 in the other, and the Gibbs-Duhem pair would no
                    # longer be two readings of one experiment. Reflect the
                    # side, as the caller reflects `shot_x_range`. Temperature
                    # is not mirrored, so only composition flips.
                    flip = mirror_grid and axis != "T"
                    frac = float(shot_fraction)
                    if flip:
                        cut = sweep.max() - frac * np.ptp(sweep)
                        narrowed = usable[sweep >= cut]
                    else:
                        cut = sweep.min() + frac * np.ptp(sweep)
                        narrowed = usable[sweep <= cut]
                    if narrowed.size == 0:
                        raise InsufficientRows(
                            f"{system_id}: no row in the "
                            f"{'upper' if flip else 'lower'} {frac:.0%} of its "
                            f"own {'temperature' if axis == 'T' else 'composition'} "
                            "range to draw a shot from"
                        )
                    usable = narrowed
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
            y_qry=None, # the grid has no measurements; consistency only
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
                "shot_x_range": shot_x_range,
                "shot_fraction": shot_fraction,
            "axis": axis,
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
    shot_x_range: tuple[float, float] | None = None,
    shot_fraction: float | None = None,
) -> PairedDenseGrid:
    """Build the aligned dense-grid pair needed by the Gibbs-Duhem metrics.

    Both one-sided forms are mirrored for the swapped half, so the two halves
    draw their shots from the **same physical measurements**: without that, one
    activity coefficient is anchored in the dilute end of the mixture and the
    other in the concentrated end, and their Gibbs-Duhem residual no longer
    describes one experiment. ``shot_x_range`` is reflected here, by the
    window; ``shot_fraction`` is reflected inside ``build``, which is where a
    fraction of the table's own range can be read.
    """
    T = task.pick_temperature(base_table)
    grid = composition_grid(task.n_grid)
    # The swapped half's x1 is 1 - x1, so the *same physical measurements*
    mirrored = (
        None if shot_x_range is None
        else (1.0 - shot_x_range[1], 1.0 - shot_x_range[0])
    )
    base = task.build(
        system_id, base_table, rng, temperature=T, grid=grid, context=context,
        k=k, shot_x_range=shot_x_range, shot_fraction=shot_fraction,
    )
    swapped = task.build(
        f"{system_id}_swapped", swapped_table, rng, temperature=T, grid=grid,
        mirror_grid=True, context=context, k=k, shot_x_range=mirrored,
        shot_fraction=shot_fraction,
    )
    return PairedDenseGrid(
        system_id=system_id,
        swapped_id=f"{system_id}_swapped",
        grid=grid,
        T_K=T,
        base=base,
        swapped=swapped,
    )
