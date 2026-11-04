"""Context/query construction.

A :class:`Task` turns a split frame into ``(context, query)`` pairs. Models
never see a task -- they see arrays -- so adding a split type means adding a
``Task`` subclass and nothing else.

Two shapes. **Within-system** tasks (Stage 1) draw context and query from one
system and implement :meth:`Task.split_indices`. **Cross-system** tasks
(Framing B, Stage 2) draw the context from *other* systems and override
:meth:`Task.instances`. The runner calls only ``instances``, so it needs no
knowledge of which kind it has.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class InsufficientRows(ValueError):
    """Raised when a system cannot support a task (too few rows, levels, ...)."""


@dataclass
class TaskInstance:
    """One (context, query) pair drawn from a single system."""

    system_id: str
    task: str
    X_ctx: np.ndarray
    y_ctx: np.ndarray
    X_qry: np.ndarray
    #: ``None`` for query grids with no ground truth (the dense-grid task).
    y_qry: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_context(self) -> int:
        return int(self.X_ctx.shape[0])

    @property
    def n_query(self) -> int:
        return int(self.X_qry.shape[0])


class Task(ABC):
    """Splits one system's rows into context and query indices."""

    name: str

    def __init__(self, featurizer: Featurizer = DEFAULT_FEATURIZER) -> None:
        self.featurizer = featurizer

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(context_positions, query_positions)`` as positional indices.

        The extension point for **within-system** tasks, where context and query
        are drawn from the same table. Cross-system tasks (Framing B) take their
        context from *other* systems entirely, so they override
        :meth:`instances` instead and never implement this.

        The real contract a task owes the runner is :meth:`instances`; this is
        the convenience that covers the within-system case.

        Raises:
            InsufficientRows: if this system cannot support the task.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not split within a system; "
            "it should override instances() instead"
        )

    @property
    def stream_key(self) -> str:
        """Name of the random stream this task draws from.

        Defaults to the task's own name, so every task is independent. A task
        family that should be **compared** rather than merely run together
        overrides it to share one stream -- see
        :class:`~thermotfm.tasks.cross_system.CrossSystemTask`, where k = 0 and
        k = 5 must hold out the same systems or the k effect is confounded with
        which systems were drawn.
        """
        return self.name

    def meta(self, table: pd.DataFrame) -> dict[str, Any]:
        """Extra fields recorded with every prediction from this task."""
        return {}

    def build(
        self, system_id: str, table: pd.DataFrame, rng: np.random.Generator
    ) -> TaskInstance:
        """Build one :class:`TaskInstance` from a system's table."""
        table = table.reset_index(drop=True)
        ctx_idx, qry_idx = self.split_indices(table, rng)
        if ctx_idx.size == 0 or qry_idx.size == 0:
            raise InsufficientRows(f"{self.name}: empty context or query for {system_id}")
        X, y = self.featurizer.transform(table)
        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X[ctx_idx],
            y_ctx=y[ctx_idx],
            X_qry=X[qry_idx],
            y_qry=y[qry_idx],
            meta={
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                "n_context": int(ctx_idx.size),
                "n_query": int(qry_idx.size),
                **self.featurizer.condition_indices(),
                **self.meta(table),
            },
        )

    def instances(
        self, df: pd.DataFrame, rng: np.random.Generator, *, skip_unusable: bool = True
    ) -> Iterator[TaskInstance]:
        """Yield one instance per system in ``df``.

        Args:
            df: a split frame holding many systems.
            rng: seeded generator; each system draws from its own sub-stream so
                that adding or removing a system does not shift the others.
            skip_unusable: silently skip systems that raise
                :class:`InsufficientRows` (e.g. too few temperature levels).
        """
        for system_id, table in df.groupby(schema.SYSTEM_ID, sort=True):
            child = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
            try:
                yield self.build(str(system_id), table, child)
            except InsufficientRows:
                if not skip_unusable:
                    raise

    def describe(self) -> dict[str, Any]:
        return {"task": self.name}


def sample_without_replacement(
    rng: np.random.Generator, candidates: np.ndarray, k: int
) -> np.ndarray:
    """Draw ``k`` distinct positions from ``candidates`` (all of them if fewer)."""
    if candidates.size <= k:
        return candidates
    return np.sort(rng.choice(candidates, size=k, replace=False))
