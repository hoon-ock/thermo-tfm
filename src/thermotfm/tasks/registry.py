"""Task name -> instance, so configs select tasks by string."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from thermotfm.tasks.base import Task
from thermotfm.tasks.condition_extrapolate import ConditionExtrapolationTask
from thermotfm.tasks.cross_system import CrossSystemTask, StratifiedCrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask

#: Cross-system tasks: the context holds rows from *other* systems, the query
#: comes from a held-out one. These are the pipeline's tasks.
BUILDERS: dict[str, Any] = {
    "cross_system": CrossSystemTask,
    # Same partition and query set, context balanced by deviation class.
    "cross_system_balanced": StratifiedCrossSystemTask,
    # Dense composition grid with no targets: the surface the consistency and
    # VLE metrics are measured on.
    "dense_grid": DenseGridTask,
    # Condition extrapolation: the context pool is restricted to one side of a
    # cutoff and the query lies beyond it. Two entries rather than one `axis:`
    # key because a config reads better naming the axis than setting it.
    "cond_extrap_x": lambda **kw: ConditionExtrapolationTask(axis="x", **kw),
    "cond_extrap_T": lambda **kw: ConditionExtrapolationTask(axis="T", **kw),
}

#: Within-system tasks: one table = one system, so ``k`` *is* the whole context.
#: Resolved lazily from :mod:`thermotfm.archive` so the pipeline never imports
#: the archive unless a config actually asks for one of these.
ARCHIVE_BUILDERS: dict[str, tuple[str, str]] = {
    "interpolation": ("thermotfm.archive.interpolation", "InterpolationTask"),
    "kshot": ("thermotfm.archive.kshot", "KShotTask"),
    "extrap_x": ("thermotfm.archive.extrapolate_x", "CompositionExtrapolationTask"),
    "extrap_T": ("thermotfm.archive.extrapolate_T", "TemperatureExtrapolationTask"),
}


def _resolve(kind: str):
    if kind in BUILDERS:
        return BUILDERS[kind]
    if kind in ARCHIVE_BUILDERS:
        module, attr = ARCHIVE_BUILDERS[kind]
        return getattr(importlib.import_module(module), attr)
    available = sorted(BUILDERS) + sorted(ARCHIVE_BUILDERS)
    raise KeyError(f"unknown task type {kind!r}; available: {available}")


def build_task(spec: Mapping[str, Any]) -> Task:
    """Build one task from ``{"type": "cross_system", "k": 3}``-style config."""
    spec = dict(spec)
    kind = str(spec.pop("type"))
    return _resolve(kind)(**spec)


def build_tasks(specs: Sequence[Mapping[str, Any]]) -> list[Task]:
    return [build_task(s) for s in specs]
