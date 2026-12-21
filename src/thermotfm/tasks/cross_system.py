"""Cross-system: context from other systems, query from a held-out one."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task, TaskInstance
from thermotfm.tasks.featurize import CrossSystemFeaturizer

#: The hold-out axis. A held-out *pair* is a mixture none of whose measurements
#: are in the context; its components may still appear there in other mixtures.
#: The name stays in the task name (``xsys_pair_k2``) because saved predictions
#: carry it.
HOLDOUTS = ("pair",)

#: Default cap on context rows drawn from the training systems.
DEFAULT_N_CONTEXT = 1000

#: Default cap on how many held-out systems are scored per seed.
DEFAULT_N_QUERY_SYSTEMS = 50

#: Default fraction of the mixtures withheld for scoring.
DEFAULT_HOLDOUT_FRAC = 0.1


def rung_from_task(task: str) -> int:
    """The rung of a task name: ``xsys_pair_k2`` means ``k = 2``."""
    m = re.search(r"_k(\d+)", task)
    if m is None:
        raise ValueError(f"no rung in task name {task!r}")
    return int(m.group(1))


class CrossSystemTask(Task):
    """Predict a held-out system from measurements on other systems.

    Args:
        holdout: the hold-out axis; only ``"pair"`` is defined.
        k: measurements on the target system added to the context. ``0`` is
            zero-shot.
        n_context: cap on context rows drawn from the training systems.
        n_query_systems: cap on held-out systems scored per seed.
        holdout_frac: fraction of the mixtures to withhold.
        min_rows: eligibility floor on rows per system, **independent of k**.
            Required for a ``k`` ladder -- see the module docstring. Defaults to
            ``None``, which falls back to "more rows than ``k``" and is correct
            for a single ``k``.
        featurizer: defaults to cross-system, which is the point of this task.
    """

    def __init__(
        self,
        holdout: str = "pair",
        *,
        k: int = 0,
        n_context: int = DEFAULT_N_CONTEXT,
        n_query_systems: int = DEFAULT_N_QUERY_SYSTEMS,
        holdout_frac: float | None = None,
        min_rows: int | None = None,
        featurizer: Any = None,
    ) -> None:
        if holdout not in HOLDOUTS:
            raise ValueError(f"holdout must be one of {HOLDOUTS}, got {holdout!r}")
        super().__init__(featurizer or CrossSystemFeaturizer())
        self.holdout = holdout
        self.k = int(k)
        self.n_context = int(n_context)
        self.n_query_systems = int(n_query_systems)
        self.holdout_frac = (
            DEFAULT_HOLDOUT_FRAC if holdout_frac is None else float(holdout_frac)
        )
        if min_rows is not None and int(min_rows) <= self.k:
            raise ValueError(
                f"min_rows={min_rows} must exceed k={self.k}: a system cannot "
                "supply k shots and still have a query row left"
            )
        self.min_rows = None if min_rows is None else int(min_rows)
        self.name = f"xsys_{holdout}_k{self.k}"

    @property
    def stream_key(self) -> str:
        """Shared across k, so the k effect is a **paired** comparison."""
        return f"xsys_{self.holdout}"

    # -- partitioning ------------------------------------------------------ #

    def _partition(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[set[str], set[str]]:
        """``(train ids, test ids)``: a random fraction of the mixtures is withheld."""
        systems = np.sort(df[schema.SYSTEM_ID].unique())
        n = max(1, int(round(self.holdout_frac * systems.size)))
        test = set(rng.choice(systems, size=min(n, systems.size), replace=False))
        return set(systems) - test, test

    @staticmethod
    def _spread_positions(table: pd.DataFrame, k: int) -> np.ndarray:
        """``k`` positions spread across the system's own condition range."""
        order = np.lexsort((table[schema.T_K].to_numpy(), table[schema.X1].to_numpy()))
        if k >= order.size:
            return order
        picks = np.linspace(0, order.size - 1, num=k).round().astype(int)
        return np.unique(order[picks])

    # -- the contract the runner uses -------------------------------------- #

    def instances(
        self, df: pd.DataFrame, rng: np.random.Generator, *, skip_unusable: bool = True
    ) -> Iterator[TaskInstance]:
        """One instance per held-out system, all sharing one training context."""
        # Both orderings of a VLE system describe the same mixture, so a
        # swapped twin in the context would leak the answer for its base.
        base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
        if base.empty:
            base = df

        train_ids, held_out = self._partition(base, rng)
        train = base[base[schema.SYSTEM_ID].isin(train_ids)]
        if train.empty or not held_out:
            if skip_unusable:
                return
            raise InsufficientRows(f"{self.name}: nothing left to train on")

        # One shared context pool per seed; see the module docstring.
        rng_pool = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
        pool = self._context_pool(train, rng_pool)
        X_pool, y_pool = self.featurizer.transform(pool)

        # Eligibility before the cap, not after. A system with k or fewer rows
        # cannot support this task, and D2's median system has 3 points -- so
        # sampling first and skipping later spent 50 slots to yield 2 usable
        eligible = self._eligible_systems(base, held_out)
        n_eligible = len(eligible)
        if not eligible:
            if skip_unusable:
                return
            raise InsufficientRows(
                f"{self.name}: no held-out system has more than k={self.k} rows"
            )
        targets = eligible
        if len(targets) > self.n_query_systems:
            targets = sorted(
                rng.choice(targets, size=self.n_query_systems, replace=False)
            )

        for system_id in targets:
            table = base[base[schema.SYSTEM_ID] == system_id].reset_index(drop=True)
            try:
                yield self._build_one(
                    system_id, table, X_pool, y_pool, len(train),
                    n_held_out=len(held_out), n_eligible=n_eligible,
                )
            except InsufficientRows:
                if not skip_unusable:
                    raise

    def _eligible_systems(self, base: pd.DataFrame, held_out: set[str]) -> list[str]:
        """Held-out systems this task can actually be asked of."""
        sizes = base[base[schema.SYSTEM_ID].isin(held_out)].groupby(schema.SYSTEM_ID).size()
        floor = self.k if self.min_rows is None else self.min_rows
        return sorted(sizes.index[sizes > floor])

    def _shot_and_query(
        self, table: pd.DataFrame, n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(shot positions, query positions)`` within one system's table."""
        if not self.k:
            return np.array([], dtype=int), np.arange(n_rows)
        shot = self._spread_positions(table, self.k)
        return shot, np.setdiff1d(np.arange(n_rows), shot)

    def _context_pool(
        self, train: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        """``n_context`` rows drawn uniformly at row level, in original order."""
        take = min(self.n_context, len(train))
        return train.iloc[np.sort(rng.choice(len(train), size=take, replace=False))]

    def _build_one(
        self,
        system_id: str,
        table: pd.DataFrame,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        n_train_rows: int,
        *,
        n_held_out: int,
        n_eligible: int,
    ) -> TaskInstance:
        X, y = self.featurizer.transform(table)
        if y.size <= self.k:
            raise InsufficientRows(
                f"{self.name}: {system_id} has {y.size} rows, needs more than k={self.k}"
            )

        shot, query = self._shot_and_query(table, y.size)
        if query.size == 0:
            raise InsufficientRows(f"{self.name}: no query rows left for {system_id}")

        X_ctx = np.vstack([X_pool, X[shot]]) if shot.size else X_pool
        y_ctx = np.concatenate([y_pool, y[shot]]) if shot.size else y_pool

        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X_ctx,
            y_ctx=y_ctx,
            X_qry=X[query],
            y_qry=y[query],
            meta={
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                "n_context": int(X_ctx.shape[0]),
                "n_query": int(query.size),
                "holdout": self.holdout,
                "k": self.k,
                # The *realised* shot count, which is not always `k`: shots are
                # `k` rounded positions on a sorted index passed through
                # `np.unique`, so two picks can collapse onto one row. A method
                "n_target_shots": int(shot.size),
                "n_context_from_other_systems": int(X_pool.shape[0]),
                "n_train_rows_available": int(n_train_rows),
                # How much of the held-out set this k could actually be asked
                # of -- the report must not read 50 systems as 50 of 50.
                "n_systems_held_out": int(n_held_out),
                "n_systems_eligible_for_k": int(n_eligible),
                **self.featurizer.condition_indices(),
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "holdout": self.holdout,
            "k": self.k,
            "n_context": self.n_context,
            "n_query_systems": self.n_query_systems,
            "holdout_frac": self.holdout_frac,
            "min_rows": self.min_rows,
            "featurizer": self.featurizer.name,
        }

