"""Task name -> instance, so configs select tasks by string."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from thermotfm.tasks.base import Task
from thermotfm.tasks.condition_extrapolate import ConditionExtrapolationTask
from thermotfm.tasks.cross_system import CrossSystemTask, StratifiedCrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.tasks.extrapolate_T import TemperatureExtrapolationTask
from thermotfm.tasks.extrapolate_x import CompositionExtrapolationTask
from thermotfm.tasks.interpolation import InterpolationTask
from thermotfm.tasks.kshot import KShotTask

BUILDERS = {
    "interpolation": InterpolationTask,
    "kshot": KShotTask,
    "extrap_x": CompositionExtrapolationTask,
    "extrap_T": TemperatureExtrapolationTask,
    "dense_grid": DenseGridTask,
    # Framing B (Stage 2): context from other systems, query from a held-out one.
    "cross_system": CrossSystemTask,
    # Same partition and query set, context balanced by deviation class (S2.5a).
    "cross_system_balanced": StratifiedCrossSystemTask,
    # Framing B condition extrapolation (S3.5, RQ3): the context pool is
    # restricted to one side of a cutoff and the query lies beyond it. Two
    # entries rather than one `axis:` key because a config reads better naming
    # the axis than setting it.
    "cond_extrap_x": lambda **kw: ConditionExtrapolationTask(axis="x", **kw),
    "cond_extrap_T": lambda **kw: ConditionExtrapolationTask(axis="T", **kw),
}


def build_task(spec: Mapping[str, Any]) -> Task:
    """Build one task from ``{"type": "kshot", "k": 3}``-style config."""
    spec = dict(spec)
    kind = str(spec.pop("type"))
    try:
        cls = BUILDERS[kind]
    except KeyError:
        raise KeyError(f"unknown task type {kind!r}; available: {sorted(BUILDERS)}") from None
    return cls(**spec)


def build_tasks(specs: Sequence[Mapping[str, Any]]) -> list[Task]:
    return [build_task(s) for s in specs]
