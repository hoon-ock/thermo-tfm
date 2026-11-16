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


def temperature_grid(lo: float, hi: float, n: int = DEFAULT_N_GRID) -> np.ndarray:
    """``n`` temperatures spanning the system's own measured range.

    The composition grid is fixed in [0, 1] because composition is bounded;
    temperature is not, so the grid is the system's own span. Extrapolating
    past it would be a different question from "does the curve go through
    the points", which is what the demonstrations ask.
    """
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise InsufficientRows(
            f"temperature_grid: need a positive span, got [{lo}, {hi}]"
        )
    return np.linspace(float(lo), float(hi), int(n))


#: How close a row's composition must be to the grid's held composition to
#: serve as a shot on the temperature axis. D1 sits at x1 = 0 exactly and D3's
#: drawn systems are fixed-composition, so this only ever excludes rows from a
#: system that genuinely moves in x1 -- where a shot at another composition
#: would be a point off the drawn curve.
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
                measurement possible: S2.1 found the frozen TFMs violating every
                consistency column, but on a Framing A context of 1-10 rows from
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
                exactly, which is what S2.4b, S2.6 and S3.4 measured.

                It exists because every consistency number in this project came
                from k = 0 while S3.6's accuracy win happens at k >= 2, and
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
        # built. Requiring two rows near one level there rejected systems
        # whose measurements are spread out -- which is the opposite of what
        # a temperature curve wants, and is why the first D1/D3 runs drew
        # 2-3 systems per seed where 6 were asked for.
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
            # D1 sits at x1 = 0 and D3's systems barely move in composition,
            # so there the curve worth drawing is against temperature. One
            # curve, not two: neither split has a finite ln gamma2, which is
            # also why these systems have no swapped twin and no
            # Gibbs-Duhem pair.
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
        # Framing A's query really is ``[T, x1]``, but Framing B's is 40
        # descriptor columns and then the conditions, and a grid assembled by
        # hand would silently feed a 42-column model a 2-column query. The
        # descriptors are properties of the pair, so they are held at the
        # system's own values while T and x1 are swept.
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
            if int(k) > 0:
                from thermotfm.tasks.cross_system import CrossSystemTask

                if axis == "T":
                    # On this axis the drawn curve *is* the temperature
                    # sweep, so the shots have to spread along it. `at_T` is
                    # the right pool for a composition curve -- every shot
                    # must lie on the isotherm being drawn -- and exactly the
                    # wrong one here. Measured on the first D1/D3 runs: the
                    # two shots of a k = 2 run landed within 0-6.1 K of each
                    # other on curves spanning 80-257 K, and at the *same*
                    # temperature in 9 of 15 systems, so k = 2 behaved as
                    # k = 1 at the midpoint. The pool is instead every row at
                    # the composition the grid holds fixed, which on D1 and
                    # D3 is the whole system.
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
                    # the range it was handed. With shots spread over the
                    # whole isotherm the curve between them is filled in, and
                    # "two measurements fix the curve" is a statement about
                    # interpolation whether or not it says so.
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
                    # thing on both axes. A composition window can be stated
                    # absolutely because every system shares [0, 1]; a
                    # temperature window cannot, because one system spans
                    # 273-373 K and the next 293-556 K, and "T <= 350 K"
                    # would be the whole curve for one and a third of the
                    # other.
                    sweep = table.iloc[usable][
                        schema.T_K if axis == "T" else schema.X1
                    ].to_numpy(dtype=float)
                    cut = sweep.min() + float(shot_fraction) * np.ptp(sweep)
                    narrowed = usable[sweep <= cut]
                    if narrowed.size == 0:
                        raise InsufficientRows(
                            f"{system_id}: no row in the lower "
                            f"{shot_fraction:.0%} of its own "
                            f"{'temperature' if axis == 'T' else 'composition'} "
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
            y_qry=None,  # the grid has no measurements; consistency only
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
    context: tuple[np.ndarray, np.ndarray] | None = None,
    k: int = 0,
    shot_x_range: tuple[float, float] | None = None,
) -> PairedDenseGrid:
    """Build the aligned dense-grid pair needed by the Gibbs-Duhem metrics.

    ``context``, when given, replaces the within-system context on **both**
    halves -- the same cross-system pool conditions the base system and its
    swapped twin, so the two curves remain comparable.

    ``k`` appends that many measurements of the system to the context, each
    half drawing from its own ordering. The halves stay comparable because they
    get the same count at the same compositions, mirrored -- which is what
    holding k measurements of a mixture gives you.
    """
    T = task.pick_temperature(base_table)
    grid = composition_grid(task.n_grid)
    # The swapped half's x1 is 1 - x1, so the *same physical measurements*
    # live in the mirrored window. Passing the base window to both halves
    # would hand them different rows and the two curves would stop being
    # comparable, which is the one thing this helper exists to guarantee.
    mirrored = (
        None if shot_x_range is None
        else (1.0 - shot_x_range[1], 1.0 - shot_x_range[0])
    )
    base = task.build(
        system_id, base_table, rng, temperature=T, grid=grid, context=context,
        k=k, shot_x_range=shot_x_range,
    )
    swapped = task.build(
        f"{system_id}_swapped", swapped_table, rng, temperature=T, grid=grid,
        mirror_grid=True, context=context, k=k, shot_x_range=mirrored,
    )
    return PairedDenseGrid(
        system_id=system_id,
        swapped_id=f"{system_id}_swapped",
        grid=grid,
        T_K=T,
        base=base,
        swapped=swapped,
    )
