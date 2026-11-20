"""Tests for the Framing B cross-system tasks.

These guard the only property that makes the tasks worth running: that the
hold-out actually holds out. A split that leaks is worse than no split, because
it produces confident numbers that mean nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.datasets import descriptors as desc
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.registry import build_task
from thermotfm.utils.seeding import rng_for


def _frame(pairs, n_points=6):
    """A minimal Framing B split: `pairs` is a list of (comp1, comp2, fam1, fam2)."""
    rows = []
    for i, (c1, c2, f1, f2) in enumerate(pairs):
        for j in range(n_points):
            rows.append(
                {
                    schema.SYSTEM_ID: f"sys{i}",
                    schema.COMP1: c1,
                    schema.COMP2: c2,
                    schema.T_K: 300.0 + j,
                    schema.P_PA: 1e5,
                    schema.X1: j / n_points,
                    schema.LN_GAMMA1: 0.1 * j,
                    schema.LN_GAMMA2: np.nan,
                    schema.MODEL_NAME: "experiment",
                    schema.SOURCE: "test",
                    schema.NOISE_SIGMA: 0.01,
                    "c1_family": f1,
                    "c2_family": f2,
                }
            )
    df = pd.DataFrame(rows)
    for prefix in ("c1", "c2"):
        for name in desc.DESCRIPTOR_NAMES:
            df[f"{prefix}_{name}"] = float(abs(hash((prefix, name))) % 97)
    return df


PAIRS = [
    ("A", "B", "alkane", "alcohol"),
    ("A", "C", "alkane", "ester"),
    ("B", "C", "alcohol", "ester"),
    ("D", "E", "amine", "water"),
    ("D", "F", "amine", "ketone"),
    ("E", "F", "water", "ketone"),
    ("G", "H", "aromatic", "ether"),
    ("G", "A", "aromatic", "alkane"),
    ("H", "B", "ether", "alcohol"),
    ("C", "D", "ester", "amine"),
]


# --------------------------------------------------------------------------- #
# The hold-out must hold out
# --------------------------------------------------------------------------- #


def test_component_holdout_shares_no_molecule_with_the_context() -> None:
    """The defining property, and the one the first implementation got wrong.

    Withholding systems that contain *any* chosen molecule still leaves the
    partner molecule in the context. Query systems must have **both**
    components withheld, and the context **neither**; the one-sided middle is
    dropped.
    """
    df = _frame(PAIRS)
    task = CrossSystemTask("component", k=0, holdout_frac=0.5)
    for seed in range(5):
        train_ids, test_ids = task._partition(df, rng_for(seed, "test/component"))
        if not test_ids or not train_ids:
            continue
        tr = df[df[schema.SYSTEM_ID].isin(train_ids)]
        te = df[df[schema.SYSTEM_ID].isin(test_ids)]
        tr_mol = set(tr[schema.COMP1]) | set(tr[schema.COMP2])
        te_mol = set(te[schema.COMP1]) | set(te[schema.COMP2])
        assert not (tr_mol & te_mol), f"seed {seed} leaks {tr_mol & te_mol}"


def test_family_holdout_removes_the_family_from_the_context() -> None:
    df = _frame(PAIRS)
    task = CrossSystemTask("family", k=0, family="alcohol")
    train_ids, test_ids = task._partition(df, rng_for(0, "test/family"))
    tr = df[df[schema.SYSTEM_ID].isin(train_ids)]
    te = df[df[schema.SYSTEM_ID].isin(test_ids)]
    assert test_ids and train_ids
    assert "alcohol" not in (set(tr["c1_family"]) | set(tr["c2_family"]))
    assert "alcohol" in (set(te["c1_family"]) | set(te["c2_family"]))


def test_pair_holdout_keeps_the_components_available() -> None:
    """`pair` is the easy axis on purpose: the chemistry is seen, the mixture is not."""
    df = _frame(PAIRS)
    task = CrossSystemTask("pair", k=0, holdout_frac=0.2)
    train_ids, test_ids = task._partition(df, rng_for(0, "test/pair"))
    assert not (train_ids & test_ids)
    assert train_ids | test_ids == set(df[schema.SYSTEM_ID].unique())


def test_a_missing_family_is_refused_not_silently_empty() -> None:
    task = CrossSystemTask("family", k=0, family="ionic_liquid")
    with pytest.raises(InsufficientRows):
        task._partition(_frame(PAIRS), rng_for(0, "test/missing"))


# --------------------------------------------------------------------------- #
# Context construction
# --------------------------------------------------------------------------- #


def test_the_k_target_points_are_not_also_queried() -> None:
    """Scoring a model on rows it was just handed would flatter every method."""
    df = _frame(PAIRS, n_points=8)
    task = CrossSystemTask("pair", k=3, holdout_frac=0.3, n_query_systems=10)
    for inst in task.instances(df, rng_for(0, "test/k")):
        shot = inst.X_ctx[-3:]
        for row in shot:
            assert not np.any(np.all(np.isclose(inst.X_qry, row), axis=1)), (
                "a context point reappeared in the query set"
            )
        assert inst.meta["k"] == 3
        assert inst.n_context == inst.meta["n_context_from_other_systems"] + 3


def test_swapped_orderings_never_enter_the_context() -> None:
    """A swapped twin describes the same mixture and would leak its answer."""
    df = _frame(PAIRS)
    swapped = df.copy()
    swapped[schema.SYSTEM_ID] = swapped[schema.SYSTEM_ID] + "_swapped"
    both = pd.concat([df, swapped], ignore_index=True)
    task = CrossSystemTask("pair", k=0, holdout_frac=0.2, n_query_systems=10)
    for inst in task.instances(both, rng_for(0, "test/swap")):
        assert not inst.system_id.endswith("_swapped")


def test_eligibility_is_filtered_before_the_cap() -> None:
    """Otherwise the cap is spent on systems that cannot support k.

    D1's median system has 3 points, and sampling first then skipping yielded 2
    usable systems out of a 50-system cap.
    """
    df = _frame(PAIRS, n_points=4)
    task = CrossSystemTask("pair", k=10, holdout_frac=0.5, n_query_systems=5)
    assert list(task.instances(df, rng_for(0, "test/elig"))) == []

    task = CrossSystemTask("pair", k=2, holdout_frac=0.5, n_query_systems=5)
    produced = list(task.instances(df, rng_for(0, "test/elig")))
    assert produced
    for inst in produced:
        assert inst.meta["n_systems_eligible_for_k"] >= len(produced)


def test_every_query_system_shares_one_context_pool() -> None:
    """One partition per seed, so no system is scored against a luckier context."""
    df = _frame(PAIRS)
    task = CrossSystemTask("pair", k=0, holdout_frac=0.3, n_query_systems=10)
    pools = {
        inst.meta["n_context_from_other_systems"]
        for inst in task.instances(df, rng_for(0, "test/pool"))
    }
    assert len(pools) == 1


def test_instances_are_reproducible_for_a_seed() -> None:
    df = _frame(PAIRS)
    task = CrossSystemTask("component", k=1, holdout_frac=0.5)
    a = [i.system_id for i in task.instances(df, rng_for(3, "test/repro"))]
    b = [i.system_id for i in task.instances(df, rng_for(3, "test/repro"))]
    assert a == b


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #


def test_registry_builds_cross_system_tasks() -> None:
    task = build_task({"type": "cross_system", "holdout": "family", "k": 2})
    assert task.name == "xsys_family_k2"
    assert task.featurizer.name == "framing_b"
    assert task.describe()["holdout"] == "family"


def test_rejects_an_unknown_holdout() -> None:
    with pytest.raises(ValueError):
        CrossSystemTask("solvent")


def test_family_argument_is_rejected_on_other_axes() -> None:
    with pytest.raises(ValueError):
        CrossSystemTask("pair", family="alcohol")


def test_component_default_fraction_is_larger_than_pair() -> None:
    """Both-components-unseen is quadratic; 10% of molecules is ~1% of systems."""
    assert CrossSystemTask("component").holdout_frac > CrossSystemTask("pair").holdout_frac


def test_k_variants_hold_out_the_same_systems() -> None:
    """k = 0 and k = 5 must be a **paired** comparison.

    The runner seeds one stream per task. Keying it on the task name puts k in
    it, and the partition is drawn before anything k-dependent -- so the two
    tasks held out entirely different systems. On the S2.4 run they shared
    **1 of 50** query systems, and `constant`, which ignores k, moved 37% on D1
    from the sample change alone. Any k effect measured that way is confounded
    with which systems were drawn.
    """
    df = _frame(PAIRS, n_points=10)
    a, b = CrossSystemTask("pair", k=0), CrossSystemTask("pair", k=5)
    assert a.stream_key == b.stream_key, "k must not appear in the stream key"
    assert a.name != b.name, "but the tasks are still named apart in results"

    pa = a._partition(df, rng_for(0, f"task/{a.stream_key}/x"))
    pb = b._partition(df, rng_for(0, f"task/{b.stream_key}/x"))
    assert pa == pb


def test_different_holdouts_still_get_independent_streams() -> None:
    """Sharing a stream across k must not collapse the axes into each other."""
    assert CrossSystemTask("pair").stream_key != CrossSystemTask("family").stream_key
    assert (
        CrossSystemTask("family", family="water").stream_key
        != CrossSystemTask("family", family="alcohol").stream_key
    )


# --------------------------------------------------------------------------- #
# S3.6: a k ladder must score the same systems at every rung
# --------------------------------------------------------------------------- #


#: Row counts per system: mostly small, a few large. Real splits look like
#: this -- D1's median system has 3 rows and only 190 of 6,416 have more than
#: 10 -- and it is the unequal sizes that make a k-dependent eligibility floor
#: resample the query set.
RAGGED_SIZES = [3, 4, 5, 6, 7, 8, 9, 12, 14, 16, 18, 20, 22, 25, 28, 30]


def _ragged_frame(n_systems=48):
    """Many systems of unequal size, each on its own pair of molecules.

    Distinct molecules per system so that `component` withholds enough: with a
    shared pool of ten letters, "both components withheld" is satisfied by
    almost nothing.
    """
    frames = []
    for i in range(n_systems):
        n = RAGGED_SIZES[i % len(RAGGED_SIZES)]
        f = _frame([(f"M{2 * i}", f"M{2 * i + 1}", "alkane", "alcohol")], n_points=n)
        f[schema.SYSTEM_ID] = f"sys{i:02d}"
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _queried(task, df, seed=0):
    return sorted(
        inst.system_id for inst in task.instances(df, rng_for(seed, task.stream_key))
    )


@pytest.mark.parametrize("holdout", ["pair", "component"])
def test_min_rows_makes_the_k_ladder_paired(holdout):
    """Every rung scores the same systems -- the property S3.6 rests on.

    Without `min_rows` the floor is `k`, so a larger k admits fewer systems and
    the cap then samples a different set. On the real splits that cost 49 of 50
    query systems between k=0 and k=10, against an MAE effect of the same size
    as the k effect being measured (S2.6: 0.045 from the partition alone).
    """
    df = _ragged_frame()
    sets = {}
    for k in (0, 1, 2, 5, 10):
        # A cap below the eligible count, because that is where resampling
        # happens: `instances` draws `n_query_systems` from the eligible list,
        # so a list that shrinks with k yields a different draw.
        task = CrossSystemTask(
            holdout, k=k, min_rows=15, n_query_systems=4, holdout_frac=0.5
        )
        sets[k] = set(_queried(task, df))
    assert len(sets[0]) == 4, f"the cap did not bite: {sets[0]}"
    assert len({frozenset(v) for v in sets.values()}) == 1, (
        f"the ladder resampled: {({k: sorted(v) for k, v in sets.items()})}"
    )


def test_without_min_rows_the_ladder_does_resample():
    """The failure this guards against is real, not hypothetical."""
    df = _ragged_frame()
    kw = {"n_query_systems": 4, "holdout_frac": 0.5}
    at_0 = set(_queried(CrossSystemTask("pair", k=0, **kw), df))
    at_10 = set(_queried(CrossSystemTask("pair", k=10, **kw), df))
    assert at_0 != at_10, "the fixture no longer exhibits the failure being guarded"


def test_min_rows_must_exceed_k():
    """A floor at or below k leaves no query row: refuse at build time."""
    with pytest.raises(ValueError, match="must exceed k"):
        CrossSystemTask("pair", k=10, min_rows=10)


def test_n_target_shots_is_realised_not_requested():
    """Shots are the trailing context rows, and there are exactly that many.

    `_spread_positions` rounds k positions onto a sorted index and passes them
    through `np.unique`, so the realised count can fall below k. A method
    slicing by k would then reach back into another mixture's rows.
    """
    df = _ragged_frame()
    for k in (1, 2, 5, 10):
        task = CrossSystemTask("pair", k=k, min_rows=15, holdout_frac=0.5)
        n_seen = 0
        for inst in task.instances(df, rng_for(0, task.stream_key)):
            n_seen += 1
            n = inst.meta["n_target_shots"]
            assert 0 < n <= k
            n_other = inst.meta["n_context_from_other_systems"]
            assert inst.X_ctx.shape[0] == n_other + n
            # The trailing rows must belong to the target system: compare the
            # condition columns against the system's own table.
            ti, xi = inst.meta["t_index"], inst.meta["x_index"]
            own = df[df[schema.SYSTEM_ID] == inst.system_id]
            for row in inst.X_ctx[-n:]:
                match = own[
                    np.isclose(own[schema.T_K], row[ti])
                    & np.isclose(own[schema.X1], row[xi])
                ]
                assert len(match) >= 1, "a trailing context row is not a target row"
        assert n_seen, f"no instance at k={k}"


def test_stratified_inherits_min_rows():
    """The duplicate overrides are gone, so the subclass must follow the parent."""
    from thermotfm.tasks.cross_system import StratifiedCrossSystemTask

    task = StratifiedCrossSystemTask("pair", k=5, min_rows=15)
    assert task.min_rows == 15
    with pytest.raises(ValueError, match="must exceed k"):
        StratifiedCrossSystemTask("pair", k=10, min_rows=10)


# -- the one-sided shot rule ------------------------------------------------ #
#
# It confines the k measurements to one end of each system's own range while
# leaving the cross-system pool whole. That is what separates it from
# `ConditionExtrapolationTask`, which cuts the pool at the same boundary.


def _shot_x(task, df, system=None):
    """``x1`` of the k shots, which are the trailing rows of the context."""
    rng = rng_for(0, "onesided")
    xi = task.featurizer.condition_indices()["x_index"]
    out = {}
    for inst in task.instances(df, rng):
        if task.k:
            out[inst.system_id] = inst.X_ctx[-task.k :, xi]
    return out[system] if system else out


def test_onesided_confines_the_shots_to_the_lower_half():
    df = _frame(PAIRS, n_points=12)
    xs = _shot_x(CrossSystemTask(holdout="pair", k=3, shot_rule="onesided"), df)
    assert xs, "no instance produced shots"
    for system, v in xs.items():
        rows = df[df[schema.SYSTEM_ID] == system][schema.X1]
        lo, hi = float(rows.min()), float(rows.max())
        assert v.max() <= lo + 0.5 * (hi - lo) + 1e-9, system


def test_spread_reaches_both_ends_where_onesided_does_not():
    df = _frame(PAIRS, n_points=12)
    spread = _shot_x(CrossSystemTask(holdout="pair", k=3, shot_rule="spread"), df)
    one = _shot_x(CrossSystemTask(holdout="pair", k=3, shot_rule="onesided"), df)
    system = next(iter(spread))
    assert spread[system].max() > one[system].max()


def test_onesided_leaves_the_cross_system_pool_whole():
    """The pool is the axis the balance figures sweep; the rule must not touch it."""
    df = _frame(PAIRS, n_points=12)
    sizes = {}
    for rule in ("spread", "random", "onesided"):
        task = CrossSystemTask(holdout="pair", k=3, n_context=40, shot_rule=rule)
        inst = next(task.instances(df, rng_for(0, "onesided")))
        sizes[rule] = inst.X_ctx.shape[0]
    assert len(set(sizes.values())) == 1, sizes


def test_onesided_can_sweep_temperature_instead_of_composition():
    """The infinite-dilution data sits at one composition; temperature is its axis."""
    df = _frame(PAIRS, n_points=12)
    task = CrossSystemTask(holdout="pair", k=3, shot_rule="onesided", shot_axis="T")
    rng = rng_for(0, "onesided")
    ti = task.featurizer.condition_indices()["t_index"]
    for inst in task.instances(df, rng):
        v = inst.X_ctx[-3:, ti]
        rows = df[df[schema.SYSTEM_ID] == inst.system_id][schema.T_K]
        lo, hi = float(rows.min()), float(rows.max())
        assert v.max() <= lo + 0.5 * (hi - lo) + 1e-9


def test_a_system_that_does_not_move_still_contributes_shots():
    """Otherwise the rule would silently change which mixtures it is scored on."""
    df = _frame(PAIRS, n_points=8)
    df[schema.X1] = 0.25  # no composition range at all
    task = CrossSystemTask(holdout="pair", k=3, shot_rule="onesided")
    got = list(task.instances(df, rng_for(0, "onesided")))
    assert got and all(i.X_ctx.shape[0] > 0 for i in got)


def test_the_rule_is_in_the_task_name_but_not_the_stream_key():
    """Two rules must be scored side by side, on the same systems."""
    a = CrossSystemTask(holdout="pair", k=2, shot_rule="spread")
    b = CrossSystemTask(holdout="pair", k=2, shot_rule="onesided")
    assert a.name != b.name and b.name.endswith("_onesided")
    assert a.stream_key == b.stream_key


def test_an_unknown_axis_or_fraction_is_refused():
    with pytest.raises(ValueError, match="shot_axis"):
        CrossSystemTask(holdout="pair", k=2, shot_rule="onesided", shot_axis="P")
    with pytest.raises(ValueError, match="shot_fraction"):
        CrossSystemTask(holdout="pair", k=2, shot_fraction=0.0)
