"""Task tests: splits must be disjoint, complete, and honour their constraints."""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.generators import nrtl
from thermotfm.generators.base import GeneratorConfig, swap_components
from thermotfm.tasks.dense_grid import DenseGridTask, paired_dense_grid
from thermotfm.utils.seeding import rng_for


@pytest.fixture
def table():
    return nrtl.generate_table(
        rng_for(0, "test/tasks"), GeneratorConfig(n_rows=80, n_temperatures=(4, 4)), "sys"
    )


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


def test_dense_grid_uses_exact_match_on_discrete_levels(table) -> None:
    """Synthetic tables have dozens of rows per level, so no widening occurs."""
    task = DenseGridTask(n_context=10)
    rows, window = task.select_rows(table, task.pick_temperature(table))
    assert window == 0.0 and rows.size >= 2
