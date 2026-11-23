"""Tests for the process-modelling step 1: system selection.

The assertions that matter are the ones a selection can get silently wrong: a
reference curve that does not reproduce the physics it was fitted to, a seed
that is not reproducible between interpreter runs, an exclusion reason that no
funnel stage counts, and a hold-out list that forgets the swapped ordering --
which would leave the answer in the TFM's context.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.generators.nrtl import NRTLParams, ln_gammas
from thermotfm.process import isobar, nrtl_refit, reference, selection, spec

# --- isobar series ---------------------------------------------------------- #


def test_cluster_pressures_bounds_each_cluster_width() -> None:
    """A slow ramp must not pass as one isobar via a chain of small gaps."""
    ramp = np.array([100.0, 100.4, 100.8, 101.2, 101.6, 102.0])
    labels = isobar.cluster_pressures(ramp, rtol=0.005)
    assert labels.max() > 0, "a 2% ramp collapsed into a single level"
    for label in np.unique(labels):
        member = ramp[labels == label]
        assert (member.max() - member.min()) <= 0.005 * member.min() + 1e-9


def test_select_isobar_takes_the_largest_series() -> None:
    table = pd.DataFrame(
        {
            schema.P_PA: [101325.0] * 5 + [50000.0] * 3,
            schema.X1: [0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.4, 0.6],
        }
    )
    series = isobar.select_isobar(table)
    assert series is not None
    assert series.rows.size == 5
    assert series.P_Pa == pytest.approx(101325.0)
    assert series.n_levels == 2
    # Rows come back ordered by composition, which the reference fit relies on.
    assert np.all(np.diff(table[schema.X1].to_numpy()[series.rows]) > 0)


def test_select_isobar_returns_none_without_usable_pressure() -> None:
    table = pd.DataFrame({schema.P_PA: [np.nan, np.nan], schema.X1: [0.2, 0.8]})
    assert isobar.select_isobar(table) is None


# --- reference curve -------------------------------------------------------- #


def _ideal_series(alpha_12: float, n: int = 40):
    """An x-y curve with a constant relative volatility: ln alpha is order 0."""
    x1 = np.linspace(0.02, 0.98, n)
    y1 = alpha_12 * x1 / (1.0 + (alpha_12 - 1.0) * x1)
    return x1, y1, np.full(n, 350.0) + x1  # a mild, monotone boiling curve


def test_reference_round_trips_a_constant_volatility_curve() -> None:
    x1, y1, T = _ideal_series(2.5)
    ref = reference.fit_reference(x1, y1, T)
    assert ref.resid_sd < 1e-9
    assert ref.x_azeotrope is None
    assert np.allclose(ref.y1(x1), y1, atol=1e-10)


def test_reference_y1_hits_the_pure_limits_exactly() -> None:
    """The point of smoothing ln alpha instead of y1: the ends are free."""
    x1, y1, T = _ideal_series(1.8)
    ref = reference.fit_reference(x1, y1, T)
    assert ref.y1(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-12)
    assert ref.y1(np.array([1.0]))[0] == pytest.approx(1.0, abs=1e-12)


def test_reference_locates_a_known_azeotrope() -> None:
    """A linear ln alpha crossing zero at 0.7 must come back as 0.7."""
    x1 = np.linspace(0.05, 0.95, 40)
    ln_alpha = 1.4 * (0.7 - x1)
    y1 = reference.y1_from_ln_alpha(x1, ln_alpha)
    ref = reference.fit_reference(x1, y1, np.full(x1.size, 350.0))
    assert ref.n_roots == 1
    assert ref.x_azeotrope == pytest.approx(0.7, abs=1e-6)


def test_reference_rejects_y1_at_a_pure_limit() -> None:
    x1 = np.linspace(0.05, 0.95, 20)
    y1 = x1.copy()
    y1[0] = 0.0
    with pytest.raises(ValueError, match="strictly in"):
        reference.fit_reference(x1, y1, np.full(x1.size, 350.0))


def test_bubble_T_interpolates_the_measured_temperatures() -> None:
    x1, y1, T = _ideal_series(2.0)
    ref = reference.fit_reference(x1, y1, T)
    assert ref.bubble_T(np.array([x1[5]]))[0] == pytest.approx(T[5])


def test_bootstrap_is_zero_on_a_noiseless_curve() -> None:
    x1, y1, T = _ideal_series(2.5)
    ref = reference.fit_reference(x1, y1, T)
    boot = reference.bootstrap_spread(ref, system_id="noiseless", n_bootstrap=20)
    assert boot.y1_max_sd < 1e-9


def test_bootstrap_is_reproducible_and_keyed_on_the_system() -> None:
    x1 = np.linspace(0.05, 0.95, 30)
    rng = np.random.default_rng(1)
    ln_alpha = 1.0 - 0.8 * x1 + rng.normal(0.0, 0.03, x1.size)
    y1 = reference.y1_from_ln_alpha(x1, ln_alpha)
    ref = reference.fit_reference(x1, y1, np.full(x1.size, 350.0))
    a = reference.bootstrap_spread(ref, system_id="sys-a", n_bootstrap=50)
    again = reference.bootstrap_spread(ref, system_id="sys-a", n_bootstrap=50)
    b = reference.bootstrap_spread(ref, system_id="sys-b", n_bootstrap=50)
    assert a.y1_max_sd == again.y1_max_sd
    assert a.y1_max_sd != b.y1_max_sd


def test_stable_seed_survives_a_new_interpreter() -> None:
    """``hash`` is salted per process; a selection keyed on it would not reproduce."""
    code = (
        "from thermotfm.process.reference import stable_seed;"
        "print(stable_seed('ethanol|water'))"
    )
    out = [
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       check=True).stdout.strip()
        for _ in range(2)
    ]
    assert out[0] == out[1]
    assert out[0] == str(reference.stable_seed("ethanol|water"))


# --- NRTL parameter estimator ----------------------------------------------- #


def test_fit_nrtl_recovers_known_parameters() -> None:
    truth = NRTLParams(a12=-0.4, a21=1.1, b12_K=250.0, b21_K=-150.0, alpha=0.3)
    x1 = np.tile(np.linspace(0.05, 0.95, 19), 3)
    T = np.repeat([320.0, 340.0, 360.0], 19)
    tau12, tau21 = truth.taus(T)
    g1, g2 = ln_gammas(x1, tau12, tau21, truth.alpha)
    fit = nrtl_refit.fit_nrtl(x1, T, g1, g2)
    assert fit.rmse < 1e-6
    assert fit.form == "temperature"
    # Recovering the curve is the requirement; the parameters are identifiable
    # only up to the optimiser's basin, so the residual is what is asserted.
    tau12_fit, tau21_fit = fit.params.taus(T)
    assert np.allclose(ln_gammas(x1, tau12_fit, tau21_fit, 0.3)[0], g1, atol=1e-5)


def test_fit_nrtl_fits_both_components_not_just_the_first() -> None:
    """The reason this is not ``NRTLFitRegressor``: a simulator needs both."""
    truth = NRTLParams(a12=0.6, a21=-0.2, b12_K=0.0, b21_K=0.0, alpha=0.3)
    x1 = np.linspace(0.05, 0.95, 25)
    T = np.full(x1.size, 330.0)
    g1, g2 = ln_gammas(x1, *truth.taus(T), truth.alpha)
    fit = nrtl_refit.fit_nrtl(x1, T, g1, g2)
    g1_hat, g2_hat = ln_gammas(x1, *fit.params.taus(T), fit.params.alpha)
    assert np.allclose(g2_hat, g2, atol=1e-5)
    assert fit.form == "constant", "no temperature span should mean no b/T term"


def test_fit_nrtl_constants_match_the_practice_baseline() -> None:
    """If these drift apart, the baseline and the refit stop being the same model."""
    from thermotfm.models.baselines import nrtl_fit as baseline

    assert nrtl_refit.ALPHA == baseline.DEFAULT_ALPHA
    assert nrtl_refit.TAU_BOUND == baseline.TAU_BOUND
    assert nrtl_refit.TAU_B_BOUND_K == baseline.TAU_B_BOUND


def test_fit_nrtl_refuses_an_unfittable_table() -> None:
    with pytest.raises(ValueError, match="at least 3 rows"):
        nrtl_refit.fit_nrtl(
            np.array([0.5, 0.6]), np.array([300.0, 300.0]),
            np.array([0.1, np.nan]), np.array([np.nan, 0.2]),
        )


# --- separation spec -------------------------------------------------------- #


def test_light_key_is_the_more_volatile_component() -> None:
    assert spec.light_key_index(2.0e5, 1.0e5) == 1
    assert spec.light_key_index(1.0e5, 2.0e5) == 2


def test_to_light_key_flips_only_for_component_two() -> None:
    x1 = np.array([0.25])
    assert spec.to_light_key(x1, 1)[0] == pytest.approx(0.25)
    assert spec.to_light_key(x1, 2)[0] == pytest.approx(0.75)


def test_zeotropic_spec_uses_the_fixed_distillate_target() -> None:
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    assert problem.feasible and not problem.azeotropic
    assert problem.x_distillate == spec.X_DISTILLATE_ZEOTROPIC


def test_azeotropic_spec_approaches_the_azeotrope_from_the_feed_side() -> None:
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=0.9)
    assert problem.azeotropic and problem.feasible
    assert problem.x_distillate == pytest.approx(0.9 * 0.9)


def test_azeotrope_too_close_to_the_feed_is_infeasible() -> None:
    """0.9 x 0.55 = 0.495, under the 0.5 feed: nothing left to separate."""
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=0.55)
    assert not problem.feasible
    assert problem.reason == "distillate_spec_below_feed"


def test_azeotrope_in_component_two_terms_is_converted() -> None:
    """x_az = 0.1 in component-1 terms is 0.9 in light-key terms when LK is 2."""
    problem = spec.separation_spec(light_key=2, x_azeotrope_comp1=0.1)
    assert problem.x_azeotrope == pytest.approx(0.9)
    assert problem.feasible


# --- the selection as a whole ----------------------------------------------- #


def _tiny_split() -> pd.DataFrame:
    """Two mixtures: one usable isobar, one series that is far too short."""
    frames = []
    for sid, n in (("good", 30), ("short", 10)):
        x1 = np.linspace(0.02, 0.98, n)
        ln_alpha = 1.2 - 0.5 * x1
        y1 = reference.y1_from_ln_alpha(x1, ln_alpha)
        tau = np.full(n, 0.4)
        g1, g2 = ln_gammas(x1, tau, tau, 0.3)
        for suffix, flip in (("", False), ("_swapped", True)):
            frames.append(pd.DataFrame({
                schema.SYSTEM_ID: f"{sid}{suffix}",
                schema.COMP1: "CCO" if not flip else "O",
                schema.COMP2: "O" if not flip else "CCO",
                schema.T_K: 350.0 + 10.0 * x1,
                schema.P_PA: 101325.0,
                schema.X1: 1.0 - x1 if flip else x1,
                schema.LN_GAMMA1: g2 if flip else g1,
                schema.LN_GAMMA2: g1 if flip else g2,
                schema.Y1: 1.0 - y1 if flip else y1,
                schema.MODEL_NAME: "experiment",
                schema.SOURCE: "test",
                schema.NOISE_SIGMA: 0.0,
            }))
    return pd.concat(frames, ignore_index=True)


def test_screen_scores_only_the_base_ordering() -> None:
    screened = selection.screen(_tiny_split())
    assert set(screened["system_id"]) == {"good", "short"}


def test_short_series_is_excluded_with_a_named_reason() -> None:
    screened = selection.screen(_tiny_split()).set_index("system_id")
    assert screened.loc["short", "exclusion_reason"] == "too_few_points"
    assert not screened.loc["short", "selected"]


def test_funnel_accounts_for_every_candidate() -> None:
    screened = selection.screen(_tiny_split())
    stages = selection.funnel(screened)
    assert stages.iloc[0]["remaining"] == len(screened)
    # The last stage before "selected" must agree with the selected count.
    assert stages.iloc[-2]["remaining"] == stages.iloc[-1]["remaining"]
    assert stages.iloc[-1]["remaining"] == int(screened["selected"].sum())


def test_every_exclusion_reason_has_a_funnel_stage() -> None:
    """A reason outside EXCLUSION_ORDER would vanish from the funnel silently."""
    screened = selection.screen(_tiny_split())
    assert set(screened["exclusion_reason"].dropna()) <= set(selection.EXCLUSION_ORDER)


def test_holdout_list_carries_both_orderings() -> None:
    screened = selection.screen(_tiny_split())
    ids = selection.selected_ids(screened)
    assert ids, "the synthetic good system should have been selected"
    for sid in ids:
        if not sid.endswith("_swapped"):
            assert f"{sid}_swapped" in ids, "the mirror ordering would leak the answer"
    assert len(ids) == 2 * int(screened["selected"].sum())


def test_thresholds_are_all_recorded() -> None:
    """The manifest must be able to say what chose the selection."""
    recorded = selection.thresholds()
    for name in ("min_points", "min_x1_span", "max_nrtl_rmse",
                 "max_y1_bootstrap_sd", "z_feed", "x_bottoms", "reflux_factor"):
        assert name in recorded
