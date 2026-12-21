"""Task name -> instance, so configs select tasks by string."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from thermotfm.tasks.base import Task
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask

BUILDERS: dict[str, Any] = {
    # The context holds rows from *other* systems plus k rows of the target;
    # the query is the rest of the held-out target.
    "cross_system": CrossSystemTask,
    # Dense composition grid with no targets: the curves the VLE errors are
    # read from.
    "dense_grid": DenseGridTask,
}


def build_task(spec: Mapping[str, Any]) -> Task:
    """Build one task from ``{"type": "cross_system", "k": 2}``-style config."""
    spec = dict(spec)
    kind = str(spec.pop("type"))
    try:
        builder = BUILDERS[kind]
    except KeyError:
        raise KeyError(f"unknown task type {kind!r}; available: {sorted(BUILDERS)}") from None
    return builder(**spec)


def build_tasks(specs: Sequence[Mapping[str, Any]]) -> list[Task]:
    return [build_task(s) for s in specs]
