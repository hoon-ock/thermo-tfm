"""The pipeline modules that every property reuses: VLE, guards, calibration, floors, nulls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.eval import calibrate, consistency, floors, guards, null_gate, vle

# --- VLE: the quantities a table reports ----------------------------------- #


def test_an_ideal_mixture_gives_raoults_pressure():
    x1 = np.array([0.3, 0.7])
    p = vle.vle_from_gamma(x1, np.zeros(2), np.zeros(2), np.full(2, 1e5), np.full(2, 5e4))
    assert np.allclose(p.P_Pa, x1 * 1e5 + (1 - x1) * 5e4)
    assert np.allclose(p.y1, x1 * 1e5 / p.P_Pa)


def test_the_volatility_does_not_depend_on_the_saturation_pressures():
    """The Psat term cancels between prediction and measurement, so the error does not."""
    l1, l2 = np.array([0.4, 0.1]), np.array([0.05, 0.6])
    m1, m2 = np.array([0.3, 0.2]), np.array([0.10, 0.5])
    a = vle.ln_alpha_from_gamma(l1, l2, np.full(2, 1e5), np.full(2, 5e4)) - \
        vle.ln_alpha_from_gamma(m1, m2, np.full(2, 1e5), np.full(2, 5e4))
    b = vle.ln_alpha_from_gamma(l1, l2, np.full(2, 7e4), np.full(2, 3e4)) - \
        vle.ln_alpha_from_gamma(m1, m2, np.full(2, 7e4), np.full(2, 3e4))
    assert np.allclose(a, b)
    assert np.allclose(a, (l1 - l2) - (m1 - m2))


def test_an_ideal_mixture_has_no_azeotrope_and_a_strong_one_does():
    g = np.linspace(0.01, 0.99, 199)
    psat1, psat2 = np.full_like(g, 1e5), np.full_like(g, 9e4)
    assert not vle.has_azeotrope(g, np.zeros_like(g), np.zeros_like(g), psat1, psat2)
    # A symmetric positive-deviation pair at nearly equal Psat must cross y1 = x1.
    assert vle.has_azeotrope(g, 1.8 * (1 - g) ** 2, 1.8 * g**2, psat1, psat2)


def test_short_smiles_resolve_to_the_molecule_not_the_element():
    cache: dict[str, str | None] = {}
    assert vle.cas_lookup("O", cache) == "7732-18-5"      # water
    assert vle.cas_lookup("CO", cache) == "67-56-1"       # methanol
    assert vle.cas_lookup("not-a-molecule", cache) is None


# --- guards: the checks that refuse ---------------------------------------- #


def _paired(k_runs):
    return pd.DataFrame(
        [{"method": "constant", "dataset": "d", "seed": 0, "k": k, "run": r,
          "system_id": s} for k, r, s in k_runs]
    )


def test_pairing_passes_when_every_rung_scores_the_same_systems():
    rows = _paired([(k, r, s) for k in (0, 2) for r in ("a", "b") for s in ("s1", "s2")])
    table = guards.require_pairing(guards.pairing_table(rows))
    assert table["ladder_identical"].all() and table["passes_identical"].all()


def test_pairing_refuses_when_a_rung_scores_different_systems():
    rows = _paired([(0, "a", "s1"), (0, "a", "s2"), (2, "a", "s1"), (2, "a", "s3")])
    with pytest.raises(guards.GuardFailure, match="different systems"):
        guards.require_pairing(guards.pairing_table(rows))


def test_the_collapse_guard_refuses_a_flat_prediction():
    flat = pd.DataFrame({"method": ["flat"] * 8, "y_pred": [0.2] * 8})
    with pytest.raises(guards.GuardFailure, match="flat against"):
        guards.require_spread(flat, reference_sd=0.05)
    moving = pd.DataFrame({"method": ["m"] * 8, "y_pred": np.linspace(0, 1, 8)})
    assert not guards.require_spread(moving, reference_sd=0.05)["collapsed"].any()


def test_the_round_trip_gate_refuses_nan_as_well_as_a_large_error():
    ok = pd.DataFrame({"P_mape_pct": [1e-13, 2e-13]})
    assert guards.require_round_trip(ok, tolerances={"P_mape_pct": 0.05})["ok"].all()
    for bad in (pd.DataFrame({"P_mape_pct": [np.nan]}),
                pd.DataFrame({"P_mape_pct": [1.0]})):
        with pytest.raises(guards.GuardFailure, match="does not close"):
            guards.require_round_trip(bad, tolerances={"P_mape_pct": 0.05})


def test_the_match_guard_refuses_a_non_unique_key():
    frame = pd.DataFrame({"id": ["a", "a"], "v": [1.0, 2.0]})
    with pytest.raises(guards.GuardFailure, match="not unique"):
        guards.require_match(frame, frame, keys=["id"], columns=["v"])


def test_the_match_guard_tolerates_two_roundings_of_zero_but_not_a_real_change():
    a = pd.DataFrame({"id": ["x"], "v": [3.5e-14]})
    b = pd.DataFrame({"id": ["x"], "v": [1.7e-14]})
    check = guards.require_match(a, b, keys=["id"], columns=["v"])
    assert (check["n_over_tolerance"] == 0).all()
    # ... and the relative difference is reported anyway, because it is huge.
    assert check["max_abs_rel_diff"].iloc[0] > 1.0
    with pytest.raises(guards.GuardFailure, match="disagrees"):
        guards.require_match(
            pd.DataFrame({"id": ["x"], "v": [0.5]}), b, keys=["id"], columns=["v"]
        )


# --- calibration: what the metric reads when the answer is right ----------- #


def _area(x, g1, g2):
    return consistency.area_test(x, g1, g2)


def test_exact_curves_sit_far_inside_the_literature_band():
    floor = calibrate.metric_floor(_area, calibrate.analytic_curves(4))
    assert floor["area_test_D_pct"].max() < 0.1 * consistency.AREA_TEST_D_LIMIT


def test_the_analytic_draws_are_deterministic():
    a = calibrate.analytic_curves(2)
    b = calibrate.analytic_curves(2)
    assert all(np.array_equal(x.ln_gamma1, y.ln_gamma1) for x, y in zip(a, b, strict=True))


def test_the_area_test_is_not_fooled_by_a_collapsed_prediction():
    probe = calibrate.degenerate_probe(_area).set_index("case")["area_test_D_pct"]
    assert probe["constant_split"] == pytest.approx(100.0)


def test_the_area_test_accepts_pure_noise_which_is_why_smoothness_rides_beside_it():
    """The probe's point: this metric integrates a symmetric wiggle away.

    A curve pair that is nothing but noise is *accepted* by the literature band,
    so the area test cannot be the only consistency number reported -- the
    oscillation measure is what sees this failure.
    """
    probe = calibrate.degenerate_probe(_area).set_index("case")["area_test_D_pct"]
    assert probe["noise"] < consistency.AREA_TEST_D_LIMIT
    # The measure that does see it: a smooth curve oscillates about once, noise
    # tens of times.
    grid = np.linspace(0.005, 0.995, 201)
    noise = consistency.smoothness(grid, np.random.default_rng(0).normal(0, 0.1, 201))
    smooth = consistency.smoothness(grid, 1.8 * (1 - grid) ** 2)
    assert noise["slope_oscillation"] > 10 * smooth["slope_oscillation"]


def test_reading_an_exact_curve_sparsely_costs_something_measurable():
    draws = calibrate.analytic_curves(3)
    sparse = [np.linspace(0.08, 0.92, 7)]
    dense = calibrate.metric_floor(_area, draws)["area_test_D_pct"].median()
    thin = calibrate.resolution_probe(_area, draws, sparse)["area_test_D_pct"].median()
    assert thin > dense


# --- floors: what the data permits ----------------------------------------- #


def _consistent_pair(x, coeffs):
    u = 2 * x - 1
    g = x * (1 - x) * sum(a * u**i for i, a in enumerate(coeffs))
    dg = sum(a * (-(u ** (i + 1)) + (2 * i * x * (1 - x) * u ** (i - 1) if i else 0.0))
             for i, a in enumerate(coeffs))
    return g + (1 - x) * dg, g - x * dg


def test_the_floor_reads_zero_on_data_from_a_consistent_surface():
    x = np.linspace(0.05, 0.95, 25)
    l1, l2 = _consistent_pair(x, [0.8, -0.3, 0.1])
    fit = floors.fit_floor(x, l1, l2, 4)
    assert fit is not None and fit["coupled_mae"] < 1e-12


def test_the_coupled_model_is_a_subspace_of_its_control_at_every_order():
    """Otherwise the cost of coupling could come out negative, which is impossible."""
    x = np.linspace(0.05, 0.95, 25)
    for order in floors.FLOOR_ORDERS[:6]:
        c = floors.rk_coupled_design(x, order)
        u = floors.rk_uncoupled_design(x, order)
        resid = np.abs(u @ np.linalg.lstsq(u, c, rcond=None)[0] - c).max()
        assert resid < 1e-10, order


def test_the_floor_declines_a_system_too_thin_to_carry_the_order():
    x = np.linspace(0.1, 0.9, 4)
    l1, l2 = _consistent_pair(x, [0.5])
    assert floors.fit_floor(x, l1, l2, 8) is None


def test_inconsistent_data_costs_the_gibbs_duhem_something_positive():
    x = np.linspace(0.05, 0.95, 25)
    l1, l2 = _consistent_pair(x, [0.8, -0.3])
    fit = floors.fit_floor(x, l1, l2 + 0.05 * np.sin(9 * x), 4)
    assert fit is not None and fit["gibbs_duhem_cost"] > 0.0


# --- the null gate --------------------------------------------------------- #


def _system(n=12, scatter=0.0, slope=1.5, seed=0):
    rng = np.random.default_rng(seed)
    x = np.repeat(np.linspace(0.05, 0.95, n // 2), 2)
    x = x + np.tile([0.0, 0.005], n // 2)          # near-duplicate pairs
    y = slope * (1 - x) ** 2 + rng.normal(0.0, scatter, x.size)
    return pd.DataFrame({schema.T_K: 330.0, schema.X1: x, schema.LN_GAMMA1: y})


def test_the_scatter_estimate_needs_near_duplicates():
    assert np.isnan(null_gate.measurement_scatter(
        pd.DataFrame({schema.T_K: 330.0, schema.X1: np.linspace(0, 1, 9),
                      schema.LN_GAMMA1: np.zeros(9)})
    ))


def test_the_scatter_estimate_recovers_the_noise_it_was_given():
    s = null_gate.measurement_scatter(_system(n=60, scatter=0.05))
    assert 0.02 < s < 0.09


def test_a_target_well_above_its_own_noise_passes_the_gate():
    t = _system(n=60, scatter=0.01)
    gate = null_gate.null_gate(
        t[schema.LN_GAMMA1].to_numpy(),
        scatter=null_gate.measurement_scatter(t),
        label="ln_gamma1",
    )
    assert set(gate["null"]) == {"zero_excess", "dataset_mean"}
    assert (gate["verdict"] == "signal").all()


def test_a_target_indistinguishable_from_its_noise_fails_the_gate():
    t = _system(n=60, scatter=0.8, slope=0.0)
    gate = null_gate.null_gate(
        t[schema.LN_GAMMA1].to_numpy(), scatter=null_gate.measurement_scatter(t)
    )
    assert (gate["verdict"] == "no signal").all()


def test_an_unknown_scatter_is_reported_as_unknown_not_as_a_pass():
    gate = null_gate.null_gate(np.linspace(0, 1, 10), scatter=float("nan"))
    assert (gate["verdict"] == "unknown").all()
