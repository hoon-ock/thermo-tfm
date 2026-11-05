"""Tests for the deviation-stratified context (S2.5a).

The experiment compares three context compositions on the *same* held-out
systems. That pairing is the whole design: without it the arms differ by both
the context and the sample, and the comparison says nothing. So the first test
here is the pairing guarantee, and it is the one that must never be relaxed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.datasets import descriptors as desc
from thermotfm.datasets import deviation
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.cross_system import CrossSystemTask, StratifiedCrossSystemTask
from thermotfm.tasks.registry import build_task
from thermotfm.utils.seeding import rng_for

REPO_ROOT = Path(__file__).resolve().parents[1]
D2_SPLIT = REPO_ROOT / "data" / "splits" / "d2_thermoml.parquet"
D2_SYSTEMS = REPO_ROOT / "reports" / "tables" / "s22_d2_systems.csv"

BALANCED = {"positive": 0.334, "near_ideal": 0.333, "negative": 0.333}


def _frame(n_systems=30, n_points=8):
    """A Framing B split spanning all three deviation classes.

    The fixture in ``test_cross_system.py`` leaves ``ln_gamma2`` NaN, so GE/RT
    is undefined there and nothing could be stratified. This one sets both
    ln-gammas and assigns a class by system index: a third negative, a third
    near-ideal, a third positive.
    """
    rows = []
    for i in range(n_systems):
        kind = i % 3
        level = {0: -0.4, 1: 0.0, 2: 0.4}[kind]
        for j in range(n_points):
            x1 = (j + 1) / (n_points + 1)
            rows.append(
                {
                    schema.SYSTEM_ID: f"sys{i:03d}",
                    schema.COMP1: f"C{i}",
                    schema.COMP2: f"D{i}",
                    schema.T_K: 300.0 + j,
                    schema.P_PA: 1e5,
                    schema.X1: x1,
                    schema.LN_GAMMA1: level,
                    schema.LN_GAMMA2: level,
                    schema.MODEL_NAME: "experiment",
                    schema.SOURCE: "test",
                    schema.NOISE_SIGMA: 0.01,
                    "c1_family": "alkane",
                    "c2_family": "alcohol",
                }
            )
    df = pd.DataFrame(rows)
    for prefix in ("c1", "c2"):
        for name in desc.DESCRIPTOR_NAMES:
            df[f"{prefix}_{name}"] = float(abs(hash((prefix, name))) % 97)
    return df


def _tasks(n_context=60, quotas=BALANCED):
    plain = CrossSystemTask(holdout="pair", k=0, n_context=n_context)
    strat = StratifiedCrossSystemTask(
        holdout="pair", k=0, n_context=n_context, quotas=quotas, label="bal"
    )
    return plain, strat


# -- 1. the pairing guarantee --------------------------------------------- #


def test_stratified_and_plain_query_the_same_systems():
    """Without this the arms differ by sample as well as by context.

    The base class draws its pool from a spawned sub-stream precisely so that
    a sampler consuming a different number of RNG values cannot move the
    query-system draw. If that regresses, every S2.5a delta becomes a mix of
    the intervention and a different 50 systems -- the confound
    ``CrossSystemTask.stream_key`` exists to prevent for k.
    """
    df = _frame()
    plain, strat = _tasks()
    for seed in range(4):
        a = [
            i.system_id
            for i in plain.instances(df, rng_for(seed, f"task/{plain.stream_key}/t"))
        ]
        b = [
            i.system_id
            for i in strat.instances(df, rng_for(seed, f"task/{strat.stream_key}/t"))
        ]
        assert a == b, f"seed {seed}: arms queried different systems"
        assert a, "no instances produced"


def test_stratified_shares_the_partition_and_the_stream_key():
    df = _frame()
    plain, strat = _tasks()
    assert plain.stream_key == strat.stream_key
    assert plain.name != strat.name
    rng_a = rng_for(0, f"task/{plain.stream_key}/t")
    rng_b = rng_for(0, f"task/{strat.stream_key}/t")
    assert plain._partition(df, rng_a) == strat._partition(df, rng_b)


# -- 2-3. the quotas ------------------------------------------------------ #


def test_quotas_are_met_and_the_pool_is_full():
    df = _frame()
    _, strat = _tasks(n_context=60)
    inst = next(iter(strat.instances(df, rng_for(0, "task/xsys_pair/t"))))
    meta = inst.meta
    assert meta["context_rows"] == 60
    for band in deviation.BANDS:
        assert abs(meta[f"context_rows_{band}"] - 20) <= 1, meta


def test_a_short_class_is_topped_up_rather_than_silently_shrinking_the_pool():
    """A pool smaller than n_context would confound the arms by context size."""
    df = _frame(n_systems=12, n_points=8)  # 4 systems per class, 32 rows each
    _, strat = _tasks(n_context=60, quotas={"negative": 0.9, "positive": 0.1})
    inst = next(iter(strat.instances(df, rng_for(0, "task/xsys_pair/t"))))
    meta = inst.meta
    assert meta["context_rows"] == 60
    assert meta["context_quota_shortfall"] > 0
    # The shortfall came out of the class that could not fill its quota.
    assert meta["context_rows_negative"] < 54


def test_quota_counts_sum_exactly_and_reject_nonsense():
    assert sum(deviation.quota_counts(BALANCED, 1000).values()) == 1000
    assert sum(deviation.quota_counts({"negative": 0.7, "positive": 0.3}, 37).values()) == 37
    with pytest.raises(ValueError):
        deviation.quota_counts({"nonsense": 1.0}, 10)
    with pytest.raises(ValueError):
        deviation.quota_counts({}, 10)


# -- 4. leakage, inherited but re-asserted on the subclass ---------------- #


def test_the_stratified_context_never_contains_a_queried_system():
    df = _frame()
    _, strat = _tasks()
    rng = rng_for(1, "task/xsys_pair/t")
    insts = list(strat.instances(df, rng))
    queried = {i.system_id for i in insts}
    pool_ids = set(strat._last_pool[schema.SYSTEM_ID])
    assert not (queried & pool_ids)


def test_swapped_twins_never_enter_the_stratified_context():
    df = _frame()
    swapped = df.copy()
    swapped[schema.SYSTEM_ID] = swapped[schema.SYSTEM_ID] + "_swapped"
    both = pd.concat([df, swapped], ignore_index=True)
    _, strat = _tasks()
    list(strat.instances(both, rng_for(0, "task/xsys_pair/t")))
    assert not strat._last_pool[schema.SYSTEM_ID].str.endswith("_swapped").any()


def test_a_split_with_no_composition_axis_is_refused_not_silently_uniform():
    """D1 and 96.8% of D3 have no GE/RT, so the strata do not exist there."""
    df = _frame()
    df[schema.LN_GAMMA2] = np.nan
    _, strat = _tasks()
    with pytest.raises(InsufficientRows, match="deviation class"):
        list(strat.instances(df, rng_for(0, "task/xsys_pair/t"), skip_unusable=False))


# -- 5. the labels match the committed split ------------------------------ #


@pytest.mark.skipif(not D2_SPLIT.exists(), reason="D2 split absent")
@pytest.mark.skipif(not D2_SYSTEMS.exists(), reason="s22_d2_systems.csv absent")
def test_deviation_labels_reproduce_the_committed_d2_split():
    """684/152/120, and agreement system by system.

    A context stratified on recomputed labels and a report banded on the
    committed ones must describe the same systems, or the two halves of S2.5a
    are not talking about the same thing.
    """
    d2 = pd.read_parquet(D2_SPLIT)
    ours = deviation.deviation_labels(d2)
    theirs = pd.read_csv(D2_SYSTEMS).set_index("system_id")["deviation"]
    assert deviation.class_counts(d2) == {
        "negative": 120,
        "near_ideal": 152,
        "positive": 684,
    }
    common = ours.index.intersection(theirs.index)
    assert len(common) == 956
    assert (ours[common] == theirs[common]).all()


@pytest.mark.skipif(not D2_SPLIT.exists(), reason="D2 split absent")
def test_the_four_decimal_rounding_is_what_keeps_them_equal():
    """One D2 system sits at 0.02004 and flips without the rounding."""
    d2 = pd.read_parquet(D2_SPLIT)
    base = d2[~d2[schema.SYSTEM_ID].str.endswith("_swapped")]
    raw = deviation.ge_over_rt(base).groupby(base[schema.SYSTEM_ID]).mean()
    unrounded = int((raw > deviation.DEVIATION_THRESHOLD).sum())
    rounded = int(
        (raw.round(deviation.DEVIATION_DECIMALS) > deviation.DEVIATION_THRESHOLD).sum()
    )
    assert unrounded == 685
    assert rounded == 684


# -- 6-7. reproducibility and plumbing ------------------------------------ #


def test_the_pool_is_reproducible_for_a_seed():
    df = _frame()
    _, strat = _tasks()
    pools = []
    for _ in range(2):
        list(strat.instances(df, rng_for(3, "task/xsys_pair/t")))
        pools.append(strat._last_pool[schema.SYSTEM_ID].tolist())
    assert pools[0] == pools[1]


def test_registry_builds_the_balanced_task_and_describe_records_it():
    task = build_task(
        {
            "type": "cross_system_balanced",
            "holdout": "pair",
            "k": 0,
            "label": "negrich",
            "quotas": {"positive": 0.15, "near_ideal": 0.15, "negative": 0.70},
        }
    )
    assert isinstance(task, StratifiedCrossSystemTask)
    assert task.name == "xsys_pair_negrich_k0"
    assert task.stream_key == "xsys_pair"
    described = task.describe()
    assert described["quotas"]["negative"] == 0.70
    assert described["label"] == "negrich"
    assert described["task"] == "xsys_pair_negrich_k0"


def test_a_bad_quota_fails_at_build_time_not_three_hours_into_a_sweep():
    with pytest.raises(ValueError):
        build_task({"type": "cross_system_balanced", "quotas": {"bogus": 1.0}})


# -- 8. the refactor did not change the uniform sampler's shape ----------- #


def test_the_plain_pool_is_unchanged_in_shape_and_reports_its_composition():
    df = _frame()
    plain, _ = _tasks(n_context=60)
    inst = next(iter(plain.instances(df, rng_for(0, "task/xsys_pair/t"))))
    assert inst.meta["context_rows"] == 60
    assert inst.meta["n_context_from_other_systems"] == 60
    # The control arm must report its realised mix on the same footing as the
    # stratified arms, or the dose-response has no anchor point.
    total = sum(inst.meta[f"context_rows_{b}"] for b in deviation.BANDS)
    assert total == 60
