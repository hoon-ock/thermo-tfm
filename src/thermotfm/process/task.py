"""The query a TFM is asked for at the design level: a two-dimensional grid.

Every query this project has built holds one condition and sweeps the other --
``DenseGridTask`` fixes a temperature and sweeps composition, which is what the
consistency metrics need. A column is the other case: pressure is held and
**temperature moves with composition**, so the bubble-point relation has to be
solved rather than evaluated, and solving it needs ``gamma`` at temperatures
that are not known until the solve runs.

Hence a grid on both axes. The model is asked for ``gamma(T, x1)`` over a
rectangle wide enough to contain any physically sensible bubble curve at this
pressure, and :mod:`thermotfm.process.bubble` interpolates inside it while
solving. Predicting on a grid rather than calling the model inside the
root-find is deliberate: it keeps one saved artifact per configuration, so a
design can be regenerated from disk without a model, which is what every report
in this project is required to do.

The held-out set is **the frozen process systems and nothing else**, both
orderings. The swapped ordering carries identical physics, so leaving it in the
context would hand the model the answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.process import bubble, shots
from thermotfm.tasks.base import InsufficientRows, TaskInstance
from thermotfm.tasks.cross_system import CrossSystemTask

__all__ = [
    "DEFAULT_N_T",
    "DEFAULT_N_X",
    "DEFAULT_T_MARGIN_K",
    "ProcessHoldoutTask",
    "condition_grid",
    "temperature_bracket",
]

#: Grid shape. 51 compositions resolve a bubble curve to better than the
#: reference's own bootstrap spread; 11 temperatures span a range of at most a
#: few tens of kelvin, so linear interpolation between them is far finer than
#: the measurement scatter. 561 query rows per configuration is also a size a
#: TFM answers in one call.
DEFAULT_N_X = 51
DEFAULT_N_T = 11

#: How far outside the two pure boiling points the temperature grid reaches. A
#: minimum-boiling azeotrope boils below **both** pure components, so a grid
#: spanning only the interval between them would not contain its own answer.
DEFAULT_T_MARGIN_K = 30.0


def temperature_bracket(
    cas1: str, cas2: str, P_Pa: float, *, margin_K: float = DEFAULT_T_MARGIN_K
) -> tuple[float, float]:
    """The temperature range the grid covers, from the pure boiling points.

    Model-independent on purpose: it is set by the two vapour-pressure
    correlations and the pressure, so every method is asked on the same
    rectangle and none of them can be given a grid tailored to its own answer.
    """
    tb1 = bubble.pure_boiling_point(cas1, P_Pa)
    tb2 = bubble.pure_boiling_point(cas2, P_Pa)
    return (min(tb1, tb2) - float(margin_K), max(tb1, tb2) + float(margin_K))


def condition_grid(
    bracket: tuple[float, float], *, n_x: int = DEFAULT_N_X, n_t: int = DEFAULT_N_T
) -> tuple[np.ndarray, np.ndarray]:
    """``(x1, T_K)`` of every grid point, flattened, ``x1`` varying fastest."""
    x = np.linspace(0.0, 1.0, int(n_x))
    t = np.linspace(float(bracket[0]), float(bracket[1]), int(n_t))
    xx, tt = np.meshgrid(x, t, indexing="xy")
    return xx.reshape(-1), tt.reshape(-1)


@dataclass(frozen=True)
class ProcessQuery:
    """One configuration's query for one mixture, both orderings.

    Attributes:
        base: the instance predicting ``ln gamma1``.
        swapped: the instance predicting ``ln gamma1`` of the swapped
            ordering, which **is** ``ln gamma2`` of the base. The wrappers
            carry one target, so the second coefficient can only be had this
            way -- the same device the dense-grid consistency pair uses.
        x1: grid compositions, flattened.
        T_K: grid temperatures, flattened.
        shot_rows: positional indices of the measurements handed over.
    """

    base: TaskInstance
    swapped: TaskInstance
    x1: np.ndarray
    T_K: np.ndarray
    shot_rows: np.ndarray


class ProcessHoldoutTask(CrossSystemTask):
    """Cross-system context, with an explicit held-out set and a 2-D query grid.

    Args:
        holdout_systems: the base system ids to withhold. Their swapped twins
            are withheld too, automatically -- that is not a convenience, it is
            the correctness condition.
        isobar_rows: ``system_id -> positional indices`` of the chosen isobar,
            from step 1's frozen selection. The shots come from these rows and
            nowhere else, so a method is never handed a measurement at a
            different pressure than the one it is designing for.
    """

    def __init__(
        self,
        *,
        holdout_systems: Sequence[str],
        isobar_rows: dict[str, np.ndarray],
        n_x: int = DEFAULT_N_X,
        n_t: int = DEFAULT_N_T,
        **kwargs: Any,
    ) -> None:
        super().__init__("pair", **kwargs)
        self.holdout_systems = tuple(sorted(set(str(s) for s in holdout_systems)))
        self.isobar_rows = {str(k): np.asarray(v, dtype=int) for k, v in isobar_rows.items()}
        self.n_x = int(n_x)
        self.n_t = int(n_t)
        self.name = f"process_k{self.k}"

    def _partition(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[set[str], set[str]]:
        """Withhold exactly the process systems, both orderings.

        Overrides the random ``pair`` partition: step 1 chose these systems and
        the choice must not move with the seed. The seed still changes which
        rows of the remaining systems form the context pool, which is the part
        that should vary.
        """
        systems = set(df[schema.SYSTEM_ID].unique())
        test = {s for s in self.holdout_systems if s in systems}
        if not test:
            raise InsufficientRows(
                f"{self.name}: none of the {len(self.holdout_systems)} process "
                "systems is present in this split"
            )
        withheld = test | {f"{s}_swapped" for s in test}
        return systems - withheld, test

    def build_query(
        self,
        system_id: str,
        base_table: pd.DataFrame,
        swapped_table: pd.DataFrame,
        context: tuple[np.ndarray, np.ndarray],
        *,
        cas1: str,
        cas2: str,
        P_Pa: float,
        k: int,
        placement: str,
        seed: int,
        draw: int,
    ) -> ProcessQuery:
        """The 2-D query for one mixture under one shot configuration."""
        base_table = base_table.reset_index(drop=True)
        swapped_table = swapped_table.reset_index(drop=True)
        rows = self.isobar_rows.get(system_id)
        if rows is None:
            raise InsufficientRows(f"{self.name}: no isobar recorded for {system_id}")

        isobar_x1 = base_table[schema.X1].to_numpy(dtype=float)[rows]
        picked = shots.shot_positions(
            isobar_x1, k, placement, system_id=system_id, seed=seed, draw=draw
        )
        shot_rows = rows[picked] if picked.size else np.empty(0, dtype=int)

        x1, T_K = condition_grid(
            temperature_bracket(cas1, cas2, P_Pa), n_x=self.n_x, n_t=self.n_t
        )
        return ProcessQuery(
            base=self._instance(system_id, base_table, context, x1, T_K, shot_rows,
                                k=k, placement=placement, seed=seed, draw=draw),
            swapped=self._instance(
                f"{system_id}_swapped", swapped_table, context, 1.0 - x1, T_K,
                # The swapped table stores the same measurements in reverse
                # composition order, so the same physical shots are the
                # mirrored rows. Mirroring here rather than redrawing is what
                # makes the two coefficients come from one experiment.
                self._mirror_rows(base_table, swapped_table, shot_rows),
                k=k, placement=placement, seed=seed, draw=draw,
            ),
            x1=x1,
            T_K=T_K,
            shot_rows=shot_rows,
        )

    @staticmethod
    def _mirror_rows(
        base_table: pd.DataFrame, swapped_table: pd.DataFrame, shot_rows: np.ndarray
    ) -> np.ndarray:
        """The swapped ordering's rows for the same physical measurements."""
        if shot_rows.size == 0:
            return shot_rows
        want = np.column_stack([
            1.0 - base_table[schema.X1].to_numpy(dtype=float)[shot_rows],
            base_table[schema.T_K].to_numpy(dtype=float)[shot_rows],
        ])
        have = np.column_stack([
            swapped_table[schema.X1].to_numpy(dtype=float),
            swapped_table[schema.T_K].to_numpy(dtype=float),
        ])
        out = []
        for target in want:
            distance = np.abs(have - target) / np.array([1.0, 100.0])
            out.append(int(np.argmin(distance.sum(axis=1))))
        return np.array(sorted(set(out)), dtype=int)

    def _instance(
        self,
        system_id: str,
        table: pd.DataFrame,
        context: tuple[np.ndarray, np.ndarray],
        x1: np.ndarray,
        T_K: np.ndarray,
        shot_rows: np.ndarray,
        *,
        k: int,
        placement: str,
        seed: int,
        draw: int,
    ) -> TaskInstance:
        X, y = self.featurizer.transform(table)
        X_pool, y_pool = context

        query = table.iloc[[0]].copy()
        query = query.loc[query.index.repeat(x1.size)].reset_index(drop=True)
        query[schema.X1] = x1
        query[schema.T_K] = T_K
        X_qry = self.featurizer.transform_features(query)
        if X_pool.shape[1] != X_qry.shape[1]:
            raise ValueError(
                f"{system_id}: context has {X_pool.shape[1]} features, query has "
                f"{X_qry.shape[1]}; both must come from {self.featurizer.name}"
            )

        X_ctx = np.vstack([X_pool, X[shot_rows]]) if shot_rows.size else X_pool
        y_ctx = np.concatenate([y_pool, y[shot_rows]]) if shot_rows.size else y_pool
        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X_ctx,
            y_ctx=y_ctx,
            X_qry=X_qry,
            y_qry=None,
            meta={
                # `comp1`/`comp2` are read from **this** table, so the swapped
                # instance carries the swapped pair. UNIFAC resolves them to
                # CAS and would otherwise predict the wrong molecule -- it
                # refuses rather than guessing, which is how the omission
                # surfaced.
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                "k": int(k),
                "placement": placement,
                "seed": int(seed),
                "draw": int(draw),
                "n_target_shots": int(shot_rows.size),
                "n_context": int(X_ctx.shape[0]),
                "n_context_from_other_systems": int(X_pool.shape[0]),
                "n_x": self.n_x,
                "n_t": self.n_t,
                **self.featurizer.condition_indices(),
            },
        )
