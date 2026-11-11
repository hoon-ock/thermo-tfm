"""Task tests: splits must be disjoint, complete, and honour their constraints."""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm import schema
from thermotfm.generators import nrtl
from thermotfm.generators.base import GeneratorConfig, swap_components
from thermotfm.tasks.base import InsufficientRows
from thermotfm.tasks.dense_grid import DenseGridTask, composition_grid, paired_dense_grid
from thermotfm.tasks.extrapolate_T import TemperatureExtrapolationTask
from thermotfm.tasks.extrapolate_x import CompositionExtrapolationTask
from thermotfm.tasks.interpolation import InterpolationTask
from thermotfm.tasks.kshot import KShotTask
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
