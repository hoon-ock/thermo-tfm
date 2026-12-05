"""Tests for Framing B condition extrapolation (S3.5, RQ3).

The task's whole claim is that the model is asked for something it was not
shown. Three ways that claim can be false while the task still runs:

* the context pool contains rows from the region being extrapolated into;
* the k shots come from that region, which turns extrapolation into
  interpolation and makes the failure look like a success;
* k = 0 and k = 5 hold out different systems, so the k effect is confounded
  with the sample -- the bug `CrossSystemTask.stream_key` exists to prevent.

Run against a committed Framing B split rather than a hand-built frame,
because the task needs the 42 descriptor columns its featurizer selects.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm import schema
from thermotfm.datasets import synthetic_splits_cross as fb
from thermotfm.tasks.condition_extrapolate import ConditionExtrapolationTask
from thermotfm.tasks.registry import build_task
from thermotfm.utils.seeding import rng_for

SPLIT = "synth_fb_nrtl"
_HAVE = (fb.SPLIT_DIR / f"{SPLIT}.parquet").exists()
needs_split = pytest.mark.skipif(
    not _HAVE, reason="Framing B splits not built; run experiments/archive/s35_build_fb_splits.py"
)


def _frame():
    return fb.load_fb_split(SPLIT)


def _run(task, df, seed=0):
    return list(task.instances(df, rng_for(seed, f"task/{task.stream_key}/{SPLIT}")))


@needs_split
@pytest.mark.parametrize("axis", ["x", "T"])
def test_the_context_never_contains_the_region_being_extrapolated_into(axis) -> None:
    task = ConditionExtrapolationTask(axis=axis, n_context=200, n_query_systems=6)
    assert _run(task, _frame()), "no instances built"
    pool = task._last_pool
    cutoff = task._cutoff
    assert cutoff is not None
    assert (pool[task.column].to_numpy(dtype=float) <= cutoff).all()


@needs_split
@pytest.mark.parametrize("axis", ["x", "T"])
def test_every_query_row_lies_beyond_the_cutoff(axis) -> None:
    task = ConditionExtrapolationTask(axis=axis, n_context=200, n_query_systems=6)
    insts = _run(task, _frame())
    assert insts
    for inst in insts:
        column = inst.meta["x_index"] if axis == "x" else inst.meta["t_index"]
        assert (inst.X_qry[:, column] > task._cutoff).all(), inst.system_id


@needs_split
def test_the_k_shots_come_from_inside_the_region() -> None:
    """Otherwise k > 0 is interpolation wearing an extrapolation label."""
    task = ConditionExtrapolationTask(axis="x", k=5, min_shot=5,
                                      n_context=200, n_query_systems=6)
    insts = _run(task, _frame())
    assert insts
    for inst in insts:
        column = inst.meta["x_index"]
        shots = inst.X_ctx[inst.meta["n_context_from_other_systems"]:]
        assert shots.shape[0] == 5, inst.system_id
        assert (shots[:, column] <= task._cutoff).all(), inst.system_id
        # And they are not also being asked about.
        assert not np.isin(shots[:, column], inst.X_qry[:, column]).all()


@needs_split
def test_k0_and_k5_hold_out_the_same_systems() -> None:
    """The pairing the whole k comparison rests on.

    It survives only because eligibility uses fixed floors rather than k: with
    a k-dependent floor the candidate list shrinks at k=5 and `rng.choice`
    draws different query systems. The first version of this class did that.
    """
    df = _frame()

    def ids(k):
        task = ConditionExtrapolationTask(axis="x", k=k, min_shot=5,
                                          n_context=200, n_query_systems=6)
        return {i.system_id for i in _run(task, df)}

    assert ids(0) and ids(0) == ids(5)


def test_k_above_the_shot_floor_is_refused() -> None:
    """Loud, because the quiet version of this is unpaired k comparisons."""
    with pytest.raises(ValueError, match="min_shot"):
        ConditionExtrapolationTask(axis="x", k=9, min_shot=5)


@needs_split
def test_it_refuses_a_split_with_no_composition_spread() -> None:
    """D2 is infinite dilution; a task that 'ran' on it would be meaningless."""
    df = _frame().copy()
    df[schema.X1] = 0.0
    task = ConditionExtrapolationTask(axis="x", n_context=200)
    with pytest.raises(ValueError, match="no spread"):
        _run(task, df)


@needs_split
def test_temperature_cutoff_is_global_not_per_system() -> None:
    """RQ3 asks about the *context's* range, which is one number per run."""
    task = ConditionExtrapolationTask(axis="T", quantile=0.6, n_context=200,
                                      n_query_systems=6)
    assert _run(task, _frame())
    train = task._last_train
    expected = float(np.quantile(train[schema.T_K].to_numpy(dtype=float), 0.6))
    assert task._cutoff == pytest.approx(expected)


def test_the_registry_builds_both_axes() -> None:
    x = build_task({"type": "cond_extrap_x", "holdout": "pair", "k": 0})
    t = build_task({"type": "cond_extrap_T", "holdout": "pair", "k": 5, "min_shot": 5})
    assert x.axis == "x" and t.axis == "T"
    assert x.name == "cond_x_pair_k0"
    assert t.name == "cond_T_pair_k5"
    assert t.stream_key == "cond_T_pair", "k must not be in the stream key"


def test_a_yaml_cannot_downgrade_the_featurizer() -> None:
    """`build_task` passes config keys straight through; this task is Framing B."""
    task = build_task({"type": "cond_extrap_x", "featurizer": "framing_a"})
    assert task.featurizer.name != "framing_a"
    assert len(task.featurizer.feature_names) == 42
