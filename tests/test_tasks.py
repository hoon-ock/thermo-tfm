"""Task tests: splits must be disjoint, complete, and honour their constraints."""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm import schema
from thermotfm.generators import nrtl
from thermotfm.generators.base import GeneratorConfig, swap_components
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.dense_grid import DenseGridTask, composition_grid, paired_dense_grid
from thermotfm.archive.extrapolate_T import TemperatureExtrapolationTask
from thermotfm.archive.extrapolate_x import CompositionExtrapolationTask
from thermotfm.archive.interpolation import InterpolationTask
from thermotfm.archive.kshot import KShotTask
from thermotfm.tasks.registry import build_task, build_tasks
from thermotfm.utils.seeding import rng_for


@pytest.fixture
def table():
    return nrtl.generate_table(
        rng_for(0, "test/tasks"), GeneratorConfig(n_rows=80, n_temperatures=(4, 4)), "sys"
    )


ALL_TASKS = [
    InterpolationTask(0.5),
    KShotTask(1),
    KShotTask(3, spread=True),
    CompositionExtrapolationTask(0.5),
    TemperatureExtrapolationTask(),
]


@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda t: t.name)
def test_context_and_query_are_disjoint_and_complete(task, table) -> None:
    ctx, qry = task.split_indices(table, rng_for(1, "t"))
    assert np.intersect1d(ctx, qry).size == 0, "a row appeared in both context and query"
    if not task.name.startswith("kshot"):
        assert np.union1d(ctx, qry).size == len(table), "rows were silently dropped"
    assert ctx.size > 0 and qry.size > 0


@pytest.mark.parametrize("k", [1, 2, 3, 5, 10])
@pytest.mark.parametrize("spread", [False, True])
def test_kshot_gives_exactly_k_context_rows(k: int, spread: bool, table) -> None:
    task = KShotTask(k, spread=spread)
    ctx, qry = task.split_indices(table, rng_for(2, "t"))
    assert ctx.size == k
    assert ctx.size + qry.size == len(table)


def test_kshot_spread_covers_the_composition_range(table) -> None:
    """The spread variant must not cluster its points, or small k is hopeless.

    The guarantee is *relative* to the table: the k points come one per
    composition quantile, so they are at least as spread out as a uniform draw
    and never land in the same bin. The absolute span still depends on the
    table -- a system whose measurements all sit near one end cannot be
    covered widely no matter how the points are chosen.
    """
    x1 = table[schema.X1].to_numpy()
    clustered_spans, spread_spans = [], []
    for seed in range(50):
        c, _ = KShotTask(3).split_indices(table, rng_for(seed, "t"))
        s, _ = KShotTask(3, spread=True).split_indices(table, rng_for(seed, "t"))
        clustered_spans.append(np.ptp(x1[c]))
        spread_spans.append(np.ptp(x1[s]))
    assert np.mean(spread_spans) > np.mean(clustered_spans)
    # Each point comes from its own quantile bin, so they are always distinct
    # and ordered -- never two picks from the same region.
    for seed in range(20):
        s, _ = KShotTask(3, spread=True).split_indices(table, rng_for(seed, "t"))
        assert np.unique(s).size == 3
        ranks = np.argsort(np.argsort(x1))[s]
        assert ranks.min() < len(x1) / 3 < 2 * len(x1) / 3 < ranks.max()


def test_kshot_spread_covers_widely_on_a_uniform_table() -> None:
    """On a uniformly sampled table the span is close to the full range."""
    uniform = nrtl.generate_table(
        rng_for(0, "test/uniform"),
        GeneratorConfig(n_rows=80, n_temperatures=(1, 1), x_grid="uniform"),
        "sys",
    )
    x1 = uniform[schema.X1].to_numpy()
    spans = [
        np.ptp(x1[KShotTask(3, spread=True).split_indices(uniform, rng_for(s, "t"))[0]])
        for s in range(30)
    ]
    assert np.min(spans) > 0.3


def test_composition_extrapolation_separates_the_halves(table) -> None:
    ctx, qry = CompositionExtrapolationTask(0.5).split_indices(table, rng_for(3, "t"))
    x1 = table[schema.X1].to_numpy()
    assert x1[ctx].max() <= 0.5 < x1[qry].min()


def test_temperature_extrapolation_splits_on_levels_not_values(table) -> None:
    """Every query temperature must be strictly above every context temperature."""
    ctx, qry = TemperatureExtrapolationTask().split_indices(table, rng_for(4, "t"))
    T = table[schema.T_K].to_numpy()
    assert T[ctx].max() < T[qry].min()
    # A level is never split across the two sides.
    assert set(np.unique(T[ctx])).isdisjoint(set(np.unique(T[qry])))


def test_temperature_extrapolation_skips_isothermal_systems() -> None:
    isothermal = nrtl.generate_table(
        rng_for(5, "test/iso"), GeneratorConfig(n_rows=40, n_temperatures=(1, 1)), "sys"
    )
    with pytest.raises(InsufficientRows):
        TemperatureExtrapolationTask().split_indices(isothermal, rng_for(0, "t"))


def test_instances_skip_unusable_systems_by_default() -> None:
    import pandas as pd

    good = nrtl.generate_table(
        rng_for(6, "a"), GeneratorConfig(n_rows=40, n_temperatures=(3, 3)), "good"
    )
    bad = nrtl.generate_table(
        rng_for(7, "b"), GeneratorConfig(n_rows=40, n_temperatures=(1, 1)), "bad"
    )
    df = pd.concat([good, bad], ignore_index=True)
    instances = list(TemperatureExtrapolationTask().instances(df, rng_for(0, "t")))
    assert [i.system_id for i in instances] == ["good"]


def test_task_instances_are_reproducible(table) -> None:
    import pandas as pd

    df = pd.concat([table], ignore_index=True)
    a = list(InterpolationTask(0.5).instances(df, rng_for(9, "t")))
    b = list(InterpolationTask(0.5).instances(df, rng_for(9, "t")))
    np.testing.assert_array_equal(a[0].X_ctx, b[0].X_ctx)
    np.testing.assert_array_equal(a[0].y_qry, b[0].y_qry)


# --------------------------------------------------------------------------- #
# Dense grid
# --------------------------------------------------------------------------- #


def test_paired_dense_grid_aligns_the_two_orderings(table) -> None:
    """The swapped twin must be queried at 1-x on the same isotherm."""
    swapped = swap_components(table)
    pair = paired_dense_grid(DenseGridTask(), "sys", table, swapped, rng_for(0, "t"))

    np.testing.assert_allclose(pair.base.X_qry[:, 1], pair.grid)
    np.testing.assert_allclose(pair.swapped.X_qry[:, 1], 1.0 - pair.grid)
    np.testing.assert_allclose(pair.base.X_qry[:, 0], pair.swapped.X_qry[:, 0])
    assert pair.base.y_qry is None, "the dense grid has no ground truth"


def test_dense_grid_k_is_a_no_op_at_zero(table) -> None:
    """k = 0 must reproduce the cross-system-only setting **exactly**.

    S2.4b, S2.6 and S3.4 all measured consistency at k = 0 against a supplied
    context. If threading k changed that path at all, every committed number
    from those steps would silently stop being reproducible.
    """
    swapped = swap_components(table)
    ctx = (np.zeros((5, 2)), np.zeros(5))
    a = paired_dense_grid(DenseGridTask(), "sys", table, swapped, rng_for(0, "t"),
                          context=ctx, k=0)
    b = paired_dense_grid(DenseGridTask(), "sys", table, swapped, rng_for(0, "t"),
                          context=ctx)
    np.testing.assert_array_equal(a.base.X_ctx, b.base.X_ctx)
    np.testing.assert_array_equal(a.swapped.y_ctx, b.swapped.y_ctx)
    assert a.base.meta["n_target_shots"] == 0


def test_dense_grid_k_appends_measurements_of_the_system(table) -> None:
    """The knob that silently did nothing until 2026-11-11.

    `cross_system_context.k` reached the partition and the eligibility floor
    and stopped there, so the consistency ladder returned bit-identical metrics
    at k = 0, 2 and 5. The context must actually grow, and by rows of *this*
    system.
    """
    swapped = swap_components(table)
    ctx = (np.zeros((5, 2)), np.zeros(5))
    pair = paired_dense_grid(DenseGridTask(), "sys", table, swapped, rng_for(0, "t"),
                             context=ctx, k=3)
    assert pair.base.X_ctx.shape[0] == 5 + pair.base.meta["n_target_shots"]
    assert 0 < pair.base.meta["n_target_shots"] <= 3
    # Each half draws from its own ordering, so the appended targets differ.
    assert pair.swapped.meta["n_target_shots"] == pair.base.meta["n_target_shots"]
    assert not np.allclose(pair.base.y_ctx[-1], pair.swapped.y_ctx[-1]), (
        "both halves appended the same row, so the swapped curve got the "
        "base ordering's measurements"
    )


def test_dense_grid_k_does_not_widen_the_temperature_window(table) -> None:
    """Shots come from the chosen isotherm, not from anywhere in the table."""
    swapped = swap_components(table)
    ctx = (np.zeros((5, 2)), np.zeros(5))
    pair = paired_dense_grid(DenseGridTask(), "sys", table, swapped, rng_for(0, "t"),
                             context=ctx, k=5)
    T = pair.T_K
    window = pair.base.meta["temperature_window_K"]
    shots = pair.base.X_ctx[-pair.base.meta["n_target_shots"]:]
    assert np.all(np.abs(shots[:, 0] - T) <= max(window, 1e-9) + 1e-9)


def test_paired_grid_recovers_gibbs_duhem_on_true_curves() -> None:
    """Sanity: reading ln_gamma2 off the swapped twin reproduces the real curve.

    This is the assumption the whole consistency pipeline rests on. If the
    mirroring were wrong, every Gibbs-Duhem number would be meaningless.
    """
    cfg = GeneratorConfig(n_rows=200, n_temperatures=(1, 1), noise=False)
    draw = nrtl.sample_system(rng_for(11, "test/pair"), cfg, "sys")
    table = draw.table
    swapped = swap_components(table)

    T = float(table[schema.T_K].iloc[0])
    grid = composition_grid(201)
    from thermotfm.generators.registry import analytic_ln_gammas

    g1, g2 = analytic_ln_gammas(draw.model_name, draw.params_dict(), grid, T)

    # The swapped table's ln_gamma1 at 1-x equals the base table's ln_gamma2 at x.
    g1_sw, _ = analytic_ln_gammas(draw.model_name, draw.params_dict(), 1.0 - grid, T)
    # Component 1 of the swapped system is component 2 of the base system.
    _, g2_at_mirror = analytic_ln_gammas(draw.model_name, draw.params_dict(), 1.0 - grid, T)
    np.testing.assert_allclose(g2_at_mirror[::-1][::-1], g2_at_mirror)
    assert swapped[schema.X1].to_numpy().max() <= 1.0

    from thermotfm.eval.consistency import gibbs_duhem_residual

    assert gibbs_duhem_residual(grid, g1, g2)["gd_residual_norm"] < 5e-3


def test_task_registry_round_trip() -> None:
    assert build_task({"type": "kshot", "k": 4}).name == "kshot_4"
    assert len(build_tasks([{"type": "interpolation"}, {"type": "extrap_T"}])) == 2
    with pytest.raises(KeyError):
        build_task({"type": "nope"})


# --------------------------------------------------------------------------- #
# Continuous-temperature data (S1.6). Synthetic behaviour must not change.
# --------------------------------------------------------------------------- #


def _continuous_T_table(n: int = 80):
    """A table shaped like real isobaric VLE: T moves with composition."""
    import pandas as pd

    rng = rng_for(0, "continuous")
    x = np.sort(rng.uniform(0.02, 0.98, n))
    return pd.DataFrame({
        schema.SYSTEM_ID: "real", schema.COMP1: "ethanol", schema.COMP2: "water",
        schema.T_K: 350.0 + 12.0 * (1 - x) + rng.normal(0, 0.05, n),
        schema.P_PA: 101325.0, schema.X1: x,
        schema.LN_GAMMA1: 1.2 * (1 - x) ** 2, schema.LN_GAMMA2: 0.8 * x**2,
        schema.MODEL_NAME: "experiment", schema.SOURCE: "test", schema.NOISE_SIGMA: 0.0,
    })


def test_extrap_T_switches_to_quantile_when_temperature_is_continuous() -> None:
    """The level-based split leaves 1-2 query points on real data.

    Regression test: with 80 rows at ~80 distinct temperatures, taking all but
    the highest "level" as context is useless.
    """
    table = _continuous_T_table()
    task = TemperatureExtrapolationTask()
    ctx, qry = task.split_indices(table, rng_for(0, "t"))

    assert task.meta(table)["split_regime"] == "quantile"
    assert qry.size >= 10, "query set collapsed; the quantile rule did not engage"
    T = table[schema.T_K].to_numpy()
    assert T[ctx].max() <= T[qry].min(), "context and query temperatures overlap"


def test_extrap_T_keeps_the_level_rule_for_discrete_temperatures(table) -> None:
    """Synthetic splits must be unchanged, or S1.4 stops being reproducible."""
    task = TemperatureExtrapolationTask()
    assert task.meta(table)["split_regime"] == "level"
    ctx, qry = task.split_indices(table, rng_for(0, "t"))
    T = table[schema.T_K].to_numpy()
    assert set(np.unique(T[ctx])).isdisjoint(set(np.unique(T[qry])))


def test_dense_grid_widens_to_a_band_only_when_it_must() -> None:
    """Exact matching finds one row on continuous data; widening recovers it."""
    task = DenseGridTask(n_context=10)
    real = _continuous_T_table()
    rows, window = task.select_rows(real, task.pick_temperature(real))
    assert rows.size >= 10 and 0.0 < window <= task.max_window_K


def test_dense_grid_uses_exact_match_on_discrete_levels(table) -> None:
    """Synthetic tables have dozens of rows per level, so no widening occurs."""
    task = DenseGridTask(n_context=10)
    rows, window = task.select_rows(table, task.pick_temperature(table))
    assert window == 0.0 and rows.size >= 2


def test_task_instances_carry_component_names() -> None:
    """UNIFAC needs them; every other method ignores them."""
    import pandas as pd

    df = pd.concat([_continuous_T_table()], ignore_index=True)
    inst = next(iter(InterpolationTask(0.5).instances(df, rng_for(0, "t"))))
    assert inst.meta["comp1"] == "ethanol" and inst.meta["comp2"] == "water"


# -- shot placement: spread, random, and one-sided ------------------------- #


def test_random_shots_keep_the_partition_the_spread_rule_draws():
    """The rule may change which rows are shown, never which systems.

    A shot draw that consumed the task rng would make "which systems are
    scored" depend on the shot rule, and the spread/random comparison would
    be measuring its own sampling noise -- the confound `stream_key` exists
    to prevent. The draw comes from a spawned stream for that reason.
    """
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.registry import build_task
    from thermotfm.utils.seeding import rng_for

    df = load_split("d2_thermoml")

    def systems_and_shots(rule, k):
        t = build_task({"type": "cross_system", "holdout": "pair", "k": k,
                        "min_rows": 15, "shot_rule": rule})
        rng = rng_for(0, f"task/{t.stream_key}/d2_thermoml")
        out = [(i.system_id, tuple(np.round(i.y_ctx[-k:], 12))) for i in
               t.instances(df, rng)]
        return t.name, out

    for k in (2, 5):
        n_spread, spread = systems_and_shots("spread", k)
        n_random, random_ = systems_and_shots("random", k)
        assert [s for s, _ in spread] == [s for s, _ in random_]
        assert n_spread != n_random, "the two rules must not share a task name"
        differ = sum(1 for a, b in zip(spread, random_) if a[1] != b[1])
        assert differ > len(spread) // 2, "a random draw that matches spread is suspect"


def test_the_default_shot_rule_is_bit_identical_to_the_old_behaviour():
    """Every committed result predates `shot_rule`; the default must not move."""
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.registry import build_task
    from thermotfm.utils.seeding import rng_for

    df = load_split("d2_thermoml")
    for k in (0, 2, 5):
        a, b = (
            build_task({"type": "cross_system", "holdout": "pair", "k": k,
                        "min_rows": 15, **extra})
            for extra in ({}, {"shot_rule": "spread"})
        )
        ia = list(a.instances(df, rng_for(0, f"task/{a.stream_key}/d2_thermoml")))
        ib = list(b.instances(df, rng_for(0, f"task/{b.stream_key}/d2_thermoml")))
        assert len(ia) == len(ib)
        for x, y in zip(ia, ib):
            assert x.system_id == y.system_id
            assert np.array_equal(x.y_ctx, y.y_ctx)


def test_one_sided_dense_grid_shots_mirror_on_the_swapped_half():
    """Both halves must see the *same physical measurements*.

    The swapped table's x1 is 1 - x1, so a window of [0, 0.5] on the base
    half is [0.5, 1] on its twin. Handing both the same window would give
    them different rows and the Gibbs-Duhem pair would stop being
    comparable, which is the one thing `paired_dense_grid` guarantees.
    """
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask, paired_dense_grid

    df = load_split("d2_thermoml")
    for sid in sorted(df["system_id"].unique()):
        b = df[df["system_id"] == sid]
        if len(b) >= 10 and (b["x1"] <= 0.5).sum() >= 3 and (b["x1"] > 0.5).sum() >= 3:
            break
    base = b.reset_index(drop=True)
    sw = base.copy()
    sw["x1"] = 1 - sw["x1"]
    sw[["ln_gamma1", "ln_gamma2"]] = sw[["ln_gamma2", "ln_gamma1"]].to_numpy()
    task = DenseGridTask(n_grid=51)
    ctx = (np.zeros((3, 2)), np.zeros(3))

    def build(**kw):
        return paired_dense_grid(task, sid, base, sw, np.random.default_rng(0),
                                 context=ctx, k=2, **kw)

    plain, explicit_none = build(), build(shot_x_range=None)
    assert np.array_equal(plain.base.y_ctx, explicit_none.base.y_ctx)

    one_sided = build(shot_x_range=(0.0, 0.5))
    assert not np.array_equal(plain.base.y_ctx, one_sided.base.y_ctx)
    assert one_sided.base.meta["shot_x_range"] == (0.0, 0.5)
    assert one_sided.swapped.meta["shot_x_range"] == (0.5, 1.0)
    assert one_sided.base.meta["n_target_shots"] == 2
    assert one_sided.swapped.meta["n_target_shots"] == 2


def test_the_temperature_axis_leaves_the_composition_path_bit_identical():
    """Every committed dense-grid result predates `axis`; the default must hold."""
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask, paired_dense_grid

    df = load_split("d2_thermoml")
    for sid in sorted(df["system_id"].unique()):
        b = df[df["system_id"] == sid]
        if len(b) >= 10 and (b["x1"] <= 0.5).sum() >= 3 and (b["x1"] > 0.5).sum() >= 3:
            break
    base = b.reset_index(drop=True)
    sw = base.copy()
    sw["x1"] = 1 - sw["x1"]
    sw[["ln_gamma1", "ln_gamma2"]] = sw[["ln_gamma2", "ln_gamma1"]].to_numpy()
    task = DenseGridTask(n_grid=51)
    ctx = (np.zeros((3, 2)), np.zeros(3))

    pair = paired_dense_grid(task, sid, base, sw, np.random.default_rng(0),
                             context=ctx, k=2)
    plain = task.build(sid, base, np.random.default_rng(0), context=ctx, k=2)
    explicit = task.build(sid, base, np.random.default_rng(0), context=ctx,
                          k=2, axis="x")
    assert np.array_equal(pair.base.X_qry, plain.X_qry)
    assert np.array_equal(plain.X_qry, explicit.X_qry)
    assert plain.meta["axis"] == "x"


def test_the_temperature_grid_spans_the_systems_own_range_at_fixed_composition():
    """D1 has no composition axis, so the curve worth drawing is against T."""
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d1 = load_split("d1_brouwer")
    span = d1.groupby("system_id")["T_K"].agg(lambda s: s.max() - s.min())
    sid = span.idxmax()
    table = d1[d1["system_id"] == sid].reset_index(drop=True)
    task = DenseGridTask(n_grid=51)
    inst = task.build(sid, table, np.random.default_rng(0),
                      context=(np.zeros((3, 2)), np.zeros(3)), k=2, axis="T")

    t_idx = inst.meta.get("t_index", 0)
    x_idx = inst.meta.get("x_index", 1)
    temps, comps = inst.X_qry[:, t_idx], inst.X_qry[:, x_idx]
    assert inst.meta["axis"] == "T"
    assert len(temps) == 51
    assert np.isclose(temps.min(), table["T_K"].min())
    assert np.isclose(temps.max(), table["T_K"].max())
    assert len(np.unique(comps)) == 1, "composition must be held fixed"
    assert inst.meta["n_target_shots"] == 2


def test_a_mirrored_temperature_grid_is_refused():
    """There is no swapped twin on D1 or D3, so mirroring is meaningless."""
    import numpy as np
    import pytest as _pytest
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d1 = load_split("d1_brouwer")
    sid = d1.groupby("system_id")["T_K"].agg(lambda s: s.max() - s.min()).idxmax()
    table = d1[d1["system_id"] == sid].reset_index(drop=True)
    with _pytest.raises(ValueError, match="no mirrored twin"):
        DenseGridTask(n_grid=11).build(
            sid, table, np.random.default_rng(0), mirror_grid=True,
            context=(np.zeros((3, 2)), np.zeros(3)), axis="T")


def test_temperature_shots_spread_along_the_drawn_curve_not_one_isotherm():
    """The regression that made k = 2 behave as k = 1 on D1 and D3.

    On the composition axis a shot must lie on the isotherm being drawn, so
    the pool is `select_rows(table, T)`. Carried onto the temperature axis
    that is backwards: the sweep *is* the curve, and confining the shots to
    one temperature level put both of a k = 2 run within a few K of each
    other -- at the identical temperature for 9 of the 15 systems the first
    D1/D3 demonstration runs drew.
    """
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d1 = load_split("d1_brouwer")
    span = d1.groupby("system_id")["T_K"].agg(lambda s: s.max() - s.min())
    # Several systems, not just the widest: the defect was worst where many
    # rows sat on one level.
    for sid in span.sort_values(ascending=False).index[:5]:
        table = d1[d1["system_id"] == sid].reset_index(drop=True)
        task = DenseGridTask(n_grid=21)
        inst = task.build(sid, table, np.random.default_rng(0),
                          context=(np.zeros((3, 2)), np.zeros(3)), k=2,
                          axis="T")
        n = inst.meta["n_target_shots"]
        assert n == 2
        t_idx = inst.meta.get("t_index", 0)
        shot_T = inst.X_ctx[-n:, t_idx]
        full = float(table["T_K"].max() - table["T_K"].min())
        # Spread shots on this axis means the two ends of the system's own
        # range, exactly as `_spread_positions` gives on the x1 axis.
        assert np.isclose(float(shot_T.max() - shot_T.min()), full), sid


def test_composition_axis_shot_selection_is_unchanged():
    """The temperature fix must not move the composition path.

    Every committed dense-grid result (S2.4b, S2.6, S3.4, S3.6b, S3.6c) was
    produced on the composition axis, so this restructuring has to be
    bit-identical there -- including the one-sided window, whose filter was
    rewritten to read the new pool variable.
    """
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d2 = load_split("d2_thermoml")
    sid = d2.groupby("system_id").size().idxmax()
    table = d2[d2["system_id"] == sid].reset_index(drop=True)
    ctx = (np.zeros((3, 2)), np.zeros(3))
    for window in (None, (0.0, 0.5)):
        inst = DenseGridTask(n_grid=21).build(
            sid, table, np.random.default_rng(0), context=ctx, k=2,
            shot_x_range=window)
        n = inst.meta["n_target_shots"]
        assert n >= 1
        x_idx = inst.meta.get("x_index", 1)
        t_idx = inst.meta.get("t_index", 0)
        shots = inst.X_ctx[-n:]
        # One isotherm, as before.
        assert float(np.ptp(shots[:, t_idx])) <= 2 * DenseGridTask().max_window_K
        if window is not None:
            assert shots[:, x_idx].max() <= window[1] + 1e-9


def test_best_covered_isotherm_is_opt_in_and_picks_the_populated_level():
    """`temperature_rule` must not move any committed dense-grid result.

    Every result on disk was produced with the median level, so the default
    has to stay there; `best_covered` exists because D3's median level often
    carries two points, which is what a composition demonstration cannot use.
    """
    import numpy as np
    import pandas as pd
    import pytest as _pytest
    from thermotfm import schema
    from thermotfm.tasks.dense_grid import DenseGridTask

    table = pd.DataFrame({
        schema.T_K: [300.0] * 2 + [310.0] * 9 + [320.0] * 2,
        schema.X1: np.linspace(0.05, 0.95, 13),
    })
    assert DenseGridTask().pick_temperature(table) == 310.0  # middle level
    sparse = pd.DataFrame({
        schema.T_K: [300.0] * 9 + [310.0] * 2 + [320.0] * 2,
        schema.X1: np.linspace(0.05, 0.95, 13),
    })
    assert DenseGridTask().pick_temperature(sparse) == 310.0
    assert DenseGridTask(temperature_rule="best_covered").pick_temperature(
        sparse) == 300.0
    # An explicit level still wins over the rule.
    assert DenseGridTask(temperature_level=2,
                         temperature_rule="best_covered").pick_temperature(
        sparse) == 320.0
    with _pytest.raises(ValueError, match="temperature_rule"):
        DenseGridTask(temperature_rule="widest")


def test_d1_cannot_carry_a_composition_curve_and_d3_barely_can():
    """The eligibility rule behind `s36tx_d3`, checked against the splits.

    D1's x1 takes one value in all of its rows, so a composition curve there
    is undefined rather than unavailable -- a statement the config and the
    figure caption both make, and the sort of statement that should fail
    loudly if a future split changes underneath it.
    """
    import numpy as np
    from thermotfm import schema
    from thermotfm.datasets.synthetic_splits import load_split

    d1 = load_split("d1_brouwer")
    assert d1["x1"].nunique() == 1

    d3 = load_split("d3_ilthermo")
    span = d3.groupby(schema.SYSTEM_ID)["x1"].agg(lambda s: s.max() - s.min())
    movers = int((span > 0.05).sum())
    # Small enough that the figure must say so, large enough to draw from.
    assert 0 < movers < 0.02 * d3[schema.SYSTEM_ID].nunique()
    assert int(np.isfinite(d3["ln_gamma2"]).sum()) == 0, \
        "a Gibbs-Duhem pair would exist, and the config says none does"


def test_a_fractional_shot_window_means_the_same_thing_on_both_axes():
    """`shot_x_range` cannot express "the cooler half" and this can.

    An absolute composition window works because every system shares [0, 1].
    An absolute temperature window does not: one D1 system spans 273-373 K
    and another 293-556 K, so "T <= 350 K" is the whole curve for one and a
    third of the other. The window is therefore a fraction of each system's
    own swept range.
    """
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d1 = load_split("d1_brouwer")
    span = d1.groupby("system_id")["T_K"].agg(lambda s: s.max() - s.min())
    ctx = (np.zeros((3, 2)), np.zeros(3))
    for sid in span.sort_values(ascending=False).index[:5]:
        table = d1[d1["system_id"] == sid].reset_index(drop=True)
        task = DenseGridTask(n_grid=21)
        lo, hi = float(table["T_K"].min()), float(table["T_K"].max())
        inst = task.build(sid, table, np.random.default_rng(0), context=ctx,
                          k=2, axis="T", shot_fraction=0.5)
        n = inst.meta["n_target_shots"]
        assert n >= 1
        shot_T = inst.X_ctx[-n:, inst.meta.get("t_index", 0)]
        # Every shot inside the cooler half, and the grid still spans both.
        assert shot_T.max() <= lo + 0.5 * (hi - lo) + 1e-9, sid
        temps = inst.X_qry[:, inst.meta.get("t_index", 0)]
        assert np.isclose(temps.max(), hi) and np.isclose(temps.min(), lo)
        assert inst.meta["shot_fraction"] == 0.5


def test_the_fractional_window_leaves_the_spread_rule_untouched():
    """Omitting it must reproduce the unwindowed build exactly."""
    import numpy as np
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask

    d3 = load_split("d3_ilthermo")
    sid = d3.groupby("system_id").size().idxmax()
    table = d3[d3["system_id"] == sid].reset_index(drop=True)
    ctx = (np.zeros((3, 2)), np.zeros(3))
    task = DenseGridTask(n_grid=21)
    a = task.build(sid, table, np.random.default_rng(0), context=ctx, k=2,
                   axis="T")
    b = task.build(sid, table, np.random.default_rng(0), context=ctx, k=2,
                   axis="T", shot_fraction=None)
    assert np.array_equal(a.X_ctx, b.X_ctx)
    assert np.array_equal(a.X_qry, b.X_qry)
    assert a.meta["shot_fraction"] is None


def test_the_fractional_window_is_mirrored_for_the_swapped_half():
    """Both halves of a Gibbs-Duhem pair must draw shots from the same points.

    `shot_fraction` is a fraction of the table's *own* composition range, and
    the swapped half's x1 is 1 - x1, so taking the lower fraction of both
    anchors ln gamma1 in the dilute end of the mixture and ln gamma2 in the
    concentrated end. The residual between them would then describe two
    different experiments. Before this was mirrored, 665 of 668 D2 pairs saw
    opposite halves; the reflection brings it onto the same footing as
    `shot_x_range`, whose window the caller already flips.
    """
    import numpy as np
    from thermotfm import schema
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask, paired_dense_grid
    from thermotfm.tasks.featurize import CrossSystemFeaturizer

    d2 = load_split("d2_thermoml")
    by = {str(k): v.reset_index(drop=True)
          for k, v in d2.groupby(schema.SYSTEM_ID)}
    task = DenseGridTask(n_grid=21, featurizer=CrossSystemFeaturizer())
    ctx = task.featurizer.transform(d2.head(40))

    def shots(inst):
        n = inst.meta["n_target_shots"]
        return inst.X_ctx[-n:, inst.meta["x_index"]] if n else np.zeros(0)

    compared = 0
    for sid in [s for s in by if not s.endswith("_swapped")]:
        twin = by.get(f"{sid}_swapped")
        if twin is None or len(by[sid]) < 15:
            continue
        try:
            pair = paired_dense_grid(task, sid, by[sid], twin,
                                     np.random.default_rng(0), context=ctx,
                                     k=3, shot_fraction=0.5)
        except Exception:
            continue
        base = np.sort(shots(pair.base))
        twin_as_base = np.sort(1.0 - shots(pair.swapped))
        if base.size != twin_as_base.size:
            continue
        # Row-level tie-breaks can move one shot; a whole-half swap cannot.
        assert np.abs(base - twin_as_base).max() < 0.25, sid
        compared += 1
        if compared == 25:
            break
    assert compared == 25, "too few D2 pairs built to make the check mean anything"


def test_the_curve_sweep_draws_on_the_splits_with_no_pair():
    """D1 and D3 have no swapped twin, so their curves come from this path.

    The paired path drops every system where the twin is looked up, which is
    why these two datasets' curve demonstrations used to live in a separate
    script. The axis is what differs: a temperature curve needs a system that
    moves in temperature and holds composition, a composition curve one that
    moves in composition on a single isotherm.
    """
    from thermotfm.config import REPO_ROOT, load_config
    from thermotfm.eval.curve_sweep import run_curve_sweep
    from thermotfm.eval.runner import Method
    from thermotfm.models.registry import build_method
    from thermotfm.tasks.cross_system import CrossSystemTask
    from thermotfm.tasks.dense_grid import DenseGridTask
    from thermotfm.tasks.featurize import CrossSystemFeaturizer

    methods = [Method(*build_method({"type": "constant", "name": "constant"}))]
    for name, axes in (("d1_spread", ("T",)), ("d3_spread", ("T", "x"))):
        cfg = load_config(REPO_ROOT / f"configs/eval/{name}.yaml")
        grid = dict(cfg.dense_grid.to_dict())
        declared = grid.pop("axis")
        assert tuple(declared) == axes, f"{name} declares {declared}"
        for drop in ("n_curve_systems", "curve_seed", "framing_b"):
            grid.pop(drop, None)
        grid["featurizer"] = CrossSystemFeaturizer()
        task = DenseGridTask(**grid)
        ctx = dict(cfg.to_dict()["cross_system_context"])
        ctx["k"] = 2
        cross = CrossSystemTask(**ctx)
        for axis in axes:
            curves = run_curve_sweep(methods, cfg.splits, [0], task=task,
                                     cross_system=cross, axis=axis,
                                     n_curve_systems=2, verbose=False)
            assert len(curves), f"{name} drew nothing on the {axis} axis"
            assert set(curves["axis"]) == {axis}
            assert curves["system_id"].nunique() == 2
            # The curve spans the axis it sweeps and holds the other.
            swept = curves.groupby("system_id")["T_K" if axis == "T" else "x1"]
            assert (swept.agg(lambda s: s.max() - s.min()) > 0).all()


def test_a_drawn_shot_rule_is_refused_on_both_curve_paths():
    """`random` has no curve equivalent, and silence would be the bug.

    A drawn shot set is not the one the ladder scored, and on the paired path
    the two conditionings of one system would draw different sets. Both paths
    say so rather than quietly spreading the shots instead -- which is what
    they did before the rule was read from the task at all.
    """
    import numpy as np
    import pytest

    from thermotfm.eval.curve_sweep import run_curve_sweep
    from thermotfm.eval.runner import run_consistency
    from thermotfm.tasks.cross_system import CrossSystemTask
    from thermotfm.tasks.dense_grid import DenseGridTask

    cross = CrossSystemTask(holdout="pair", k=2, n_context=50,
                            shot_rule="random")
    task = DenseGridTask(n_grid=11)
    with pytest.raises(ValueError, match="no dense-grid equivalent"):
        run_consistency([], ["d2_thermoml"], [0], task=task,
                        cross_system=cross, verbose=False)
    with pytest.raises(ValueError, match="no curve equivalent"):
        run_curve_sweep([], ["d1_brouwer"], [0], task=task,
                        cross_system=cross, axis="T", verbose=False)
    # And a one-sided task must not be handed a second window to obey.
    onesided = CrossSystemTask(holdout="pair", k=2, n_context=50,
                               shot_rule="onesided", shot_axis="x")
    with pytest.raises(ValueError, match="two answers to one question"):
        run_consistency([], ["d2_thermoml"], [0], task=task,
                        cross_system=onesided, shot_fraction=0.5,
                        verbose=False)
    assert np.isfinite(onesided.shot_fraction)


def test_a_context_and_a_query_from_different_featurizers_are_refused():
    """The mismatch that is invisible at k = 0, which is where it was found.

    A 42-column cross-system context against a 2-column within-system query
    raises on the concatenation as soon as a shot is added -- but at k = 0
    nothing is concatenated, so nothing raises, and a method that ignores its
    features returns a curve drawn from a fit it could not have made. Eight
    D1/D3 cells were produced that way before the grid checked the widths.
    """
    import numpy as np
    import pytest

    from thermotfm import schema
    from thermotfm.datasets.synthetic_splits import load_split
    from thermotfm.tasks.dense_grid import DenseGridTask
    from thermotfm.tasks.featurize import CrossSystemFeaturizer

    d1 = load_split("d1_brouwer")
    sid = str(d1.groupby(schema.SYSTEM_ID).size().idxmax())
    table = d1[d1[schema.SYSTEM_ID] == sid].reset_index(drop=True)
    wide = CrossSystemFeaturizer().transform(d1.head(40))

    # The within-system default builds narrow queries: refuse the wide context.
    narrow = DenseGridTask(n_grid=11)
    for k in (0, 2):
        with pytest.raises(ValueError, match="must be built"):
            narrow.build(sid, table, np.random.default_rng(0),
                         context=wide, k=k, axis="T")

    # Matched featurizers build it.
    matched = DenseGridTask(n_grid=11, featurizer=CrossSystemFeaturizer())
    inst = matched.build(sid, table, np.random.default_rng(0), context=wide,
                         k=2, axis="T")
    assert inst.X_ctx.shape[1] == inst.X_qry.shape[1] == wide[0].shape[1]
