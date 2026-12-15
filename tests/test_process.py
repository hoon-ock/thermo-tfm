"""Tests for the process-modelling step 1: system selection.

The assertions that matter are the ones a selection can get silently wrong: a
reference curve that does not reproduce the physics it was fitted to, a seed
that is not reproducible between interpreter runs, an exclusion reason that no
funnel stage counts, and a hold-out list that forgets the swapped ordering --
which would leave the answer in the TFM's context.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.generators.nrtl import NRTLParams, ln_gammas
from thermotfm.process import (
    bubble,
    isobar,
    mccabe,
    nrtl_refit,
    paths,
    reference,
    reference_design,
    selection,
    shots,
    spec,
)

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


def test_fit_nrtl_refuses_a_table_with_nothing_fittable() -> None:
    """Every row has one coefficient missing, so nothing constrains a pair."""
    with pytest.raises(ValueError, match="at least 1 row"):
        nrtl_refit.fit_nrtl(
            np.array([0.5, 0.6]), np.array([300.0, 300.0]),
            np.array([0.1, np.nan]), np.array([np.nan, 0.2]),
        )


@pytest.mark.parametrize(
    ("k", "form", "n_params"),
    [(1, "symmetric", 1), (2, "constant", 2), (3, "constant", 2)],
)
def test_fit_nrtl_picks_a_form_the_data_can_identify(
    k: int, form: str, n_params: int
) -> None:
    """Practice at k = 1 or 2 is the point of the ladder, not an error.

    Each measurement supplies two residuals, so one tied parameter leaves a
    degree of freedom at k = 1 where two would leave none. The form is chosen
    from the data rather than by the caller, because four parameters fitted to
    one measurement would produce a curve that means nothing.
    """
    truth = NRTLParams(a12=0.6, a21=-0.2, b12_K=0.0, b21_K=0.0, alpha=0.3)
    x1 = np.linspace(0.2, 0.8, k)
    T = np.full(k, 340.0)
    g1, g2 = ln_gammas(x1, *truth.taus(T), truth.alpha)
    fit = nrtl_refit.fit_nrtl(x1, T, g1, g2)
    assert fit.form == form
    assert fit.n_params == n_params
    assert fit.dof == 2 * k - n_params
    assert np.isfinite(fit.rmse)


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


# --- isobaric bubble point -------------------------------------------------- #

BENZENE, TOLUENE, ETHANOL = "71-43-2", "108-88-3", "64-17-5"


def _ideal_gamma(x1: float, T_K: float) -> tuple[float, float]:
    """Raoult's law: both activity coefficients are one."""
    return 0.0, 0.0


def test_pure_boiling_point_matches_the_vapour_pressure_curve() -> None:
    from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

    T = bubble.pure_boiling_point(BENZENE, 101325.0)
    assert float(psat_pa(BENZENE, np.array([T]))[0]) == pytest.approx(101325.0, rel=1e-9)
    assert T == pytest.approx(353.2, abs=0.5), "benzene boils near 353 K at 1 atm"


def test_bubble_temperature_closes_modified_raoult() -> None:
    from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

    P = 101325.0
    T = bubble.bubble_temperature(0.4, P, _ideal_gamma, BENZENE, TOLUENE)
    recovered = 0.4 * float(psat_pa(BENZENE, np.array([T]))[0]) + 0.6 * float(
        psat_pa(TOLUENE, np.array([T]))[0]
    )
    assert recovered == pytest.approx(P, rel=1e-9)


def test_bubble_temperature_lies_between_the_pure_points_for_an_ideal_mixture() -> None:
    P = 101325.0
    lo = bubble.pure_boiling_point(BENZENE, P)
    hi = bubble.pure_boiling_point(TOLUENE, P)
    T = bubble.bubble_temperature(0.5, P, _ideal_gamma, BENZENE, TOLUENE)
    assert lo < T < hi


def test_bubble_temperature_refuses_a_non_finite_gamma_model() -> None:
    """A silently wrong temperature would become a plausible stage count.

    The realistic trigger is step 4's ablation, where a *predicted* curve can
    be undefined at some composition. ``nan`` fails every comparison, so
    without an explicit check it reaches the solver as if a root had been
    bracketed. A merely narrow bracket is **not** an error -- the solver widens
    it, which is correct and which 79 of the 184 curves rely on.
    """
    def broken(x1: float, T_K: float) -> tuple[float, float]:
        return float("nan"), float("nan")

    with pytest.raises(ValueError, match="not finite"):
        bubble.bubble_temperature(0.5, 101325.0, broken, BENZENE, TOLUENE)


def test_isobaric_curve_is_exact_at_the_pure_limits() -> None:
    curve = bubble.isobaric_curve(
        _ideal_gamma, BENZENE, TOLUENE, 101325.0, x1=np.linspace(0.0, 1.0, 11)
    )
    assert curve.n_failed == 0
    assert curve.y1[0] == 0.0 and curve.y1[-1] == 1.0
    assert curve.T_K[0] == pytest.approx(bubble.pure_boiling_point(TOLUENE, 101325.0))
    assert curve.T_K[-1] == pytest.approx(bubble.pure_boiling_point(BENZENE, 101325.0))


def test_isobaric_curve_of_an_ideal_mixture_has_y_above_x() -> None:
    """Benzene is the volatile one, so its vapour must be enriched throughout."""
    curve = bubble.isobaric_curve(
        _ideal_gamma, BENZENE, TOLUENE, 101325.0, x1=np.linspace(0.05, 0.95, 19)
    )
    assert np.all(curve.y1 > curve.x1)
    assert np.all(np.diff(curve.T_K) < 0.0), "boiling point falls as benzene increases"


def test_nrtl_gamma_model_reproduces_the_generator() -> None:
    params = NRTLParams(a12=0.3, a21=-0.2, b12_K=120.0, b21_K=-80.0, alpha=0.3)
    model = bubble.nrtl_gamma_model(params)
    got = model(0.37, 341.0)
    want = ln_gammas(np.array([0.37]), *params.taus(np.array([341.0])), params.alpha)
    assert got == pytest.approx((float(want[0][0]), float(want[1][0])))


# --- McCabe-Thiele ---------------------------------------------------------- #


def _constant_alpha_curve(alpha: float):
    def y1_of(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return alpha * x / (1.0 + (alpha - 1.0) * x)

    return y1_of


def test_minimum_reflux_matches_the_analytic_q_line_value() -> None:
    alpha, z, x_d = 2.5, 0.5, 0.95
    y_star = alpha * z / (1.0 + (alpha - 1.0) * z)
    r_min, tangent, reason = mccabe.minimum_reflux(
        _constant_alpha_curve(alpha), z_feed=z, x_distillate=x_d
    )
    assert reason is None
    assert r_min == pytest.approx((x_d - y_star) / (y_star - z), rel=1e-9)
    # A constant relative volatility has no inflection, so no tangent pinch.
    assert tangent == pytest.approx(r_min, rel=1e-3)


def test_stage_count_approaches_fenske_at_total_reflux() -> None:
    """The one place the construction can be checked against a closed form."""
    alpha, x_d, x_b = 2.0, 0.95, 0.02
    design = mccabe.design_column(
        _constant_alpha_curve(alpha), z_feed=0.5,
        x_distillate=x_d, x_bottoms=x_b, reflux_factor=5000.0,
    )
    assert design.feasible
    fenske = np.log((x_d / (1 - x_d)) * ((1 - x_b) / x_b)) / np.log(alpha)
    assert design.n_equilibrium_steps == pytest.approx(np.ceil(fenske), abs=1)


def test_n_stages_carries_the_biosteam_seed() -> None:
    """The convention that keeps the reference commensurable with BioSTEAM."""
    design = mccabe.design_column(
        _constant_alpha_curve(2.5), z_feed=0.5, x_distillate=0.95,
        x_bottoms=0.02, reflux_factor=1.5,
    )
    assert design.feasible
    assert design.n_stages == design.n_equilibrium_steps + mccabe.BIOSTEAM_STAGE_SEED
    assert design.n_stages - 1 <= design.n_stages_fractional <= design.n_stages


def test_staircase_replays_the_design_it_is_drawn_under() -> None:
    """The figure re-steps the construction, so the replay must land on it.

    `design_column` returns counts and drops the polyline, so a figure that
    draws the staircase regenerates it. :func:`mccabe.check_staircase` is
    what keeps the picture and the scored design the same calculation.
    """
    curve = _constant_alpha_curve(2.0)
    kw = dict(z_feed=0.5, x_distillate=0.95, x_bottoms=0.02)
    design = mccabe.design_column(curve, reflux_factor=1.5, **kw)
    assert design.feasible
    steps = mccabe.staircase(curve, design, **kw)
    assert mccabe.check_staircase(steps, design) == design.feed_stage
    assert len(steps) == design.n_equilibrium_steps
    assert steps[0]["x_from"] == pytest.approx(0.95)
    assert steps[-1]["reached_bottoms"]


def test_staircase_steps_between_the_curve_and_the_operating_lines() -> None:
    """Horizontal to the curve, vertical to whichever line applies."""
    curve = _constant_alpha_curve(2.0)
    kw = dict(z_feed=0.5, x_distillate=0.95, x_bottoms=0.02)
    design = mccabe.design_column(curve, reflux_factor=1.5, **kw)
    rectifying, stripping = mccabe.operating_lines(design, **kw)
    steps = mccabe.staircase(curve, design, **kw)
    for step in steps:
        # The horizontal arrives on the equilibrium curve.
        assert float(curve(np.array([step["x_stage"]]))[0]) == pytest.approx(
            step["y_in"], abs=1e-8)
        if step["reached_bottoms"]:
            continue
        line = rectifying if step["section"] == "rectifying" else stripping
        assert float(line(step["x_stage"])) == pytest.approx(step["y_out"],
                                                             abs=1e-12)


def test_check_staircase_refuses_a_replay_that_is_not_the_design() -> None:
    curve = _constant_alpha_curve(2.0)
    kw = dict(z_feed=0.5, x_distillate=0.95, x_bottoms=0.02)
    design = mccabe.design_column(curve, reflux_factor=1.5, **kw)
    steps = mccabe.staircase(curve, design, **kw)
    with pytest.raises(ValueError):
        mccabe.check_staircase(steps[:-1], design)


def test_more_reflux_needs_fewer_stages() -> None:
    curve = _constant_alpha_curve(2.0)
    counts = [
        mccabe.design_column(curve, z_feed=0.5, x_distillate=0.95, x_bottoms=0.02,
                             reflux_factor=k).n_stages
        for k in (1.2, 1.5, 3.0, 10.0)
    ]
    assert counts == sorted(counts, reverse=True)


def test_azeotrope_is_located_on_the_curve() -> None:
    def y1_of(x: np.ndarray) -> np.ndarray:
        return reference.y1_from_ln_alpha(x, 1.4 * (0.7 - np.asarray(x, float)))

    assert mccabe.azeotropes(y1_of) == pytest.approx([0.7], abs=1e-6)
    assert mccabe.azeotropes(_constant_alpha_curve(2.0)) == []


def test_azeotrope_inside_the_spec_is_infeasible() -> None:
    """A wall no reflux can cross. The failure the memo wants counted."""
    def y1_of(x: np.ndarray) -> np.ndarray:
        return reference.y1_from_ln_alpha(x, 1.4 * (0.7 - np.asarray(x, float)))

    design = mccabe.design_column(y1_of, z_feed=0.5, x_distillate=0.95,
                                  x_bottoms=0.02, reflux_factor=1.5)
    assert not design.feasible
    assert design.reason == "azeotrope_inside_spec"
    assert design.x_azeotrope == pytest.approx((0.7,), abs=1e-6)


def test_spec_below_the_azeotrope_is_designable() -> None:
    def y1_of(x: np.ndarray) -> np.ndarray:
        return reference.y1_from_ln_alpha(x, 1.4 * (0.7 - np.asarray(x, float)))

    design = mccabe.design_column(y1_of, z_feed=0.5, x_distillate=0.9 * 0.7,
                                  x_bottoms=0.02, reflux_factor=1.5)
    assert design.feasible and design.n_stages is not None


def test_unordered_spec_is_rejected() -> None:
    design = mccabe.design_column(_constant_alpha_curve(2.0), z_feed=0.5,
                                  x_distillate=0.4, x_bottoms=0.02, reflux_factor=1.5)
    assert not design.feasible and design.reason == "spec_not_ordered"


def test_feed_vapour_meeting_the_spec_is_its_own_outcome() -> None:
    """Separated from a broken curve, because it means the spec is undemanding."""
    r_min, _, reason = mccabe.minimum_reflux(
        _constant_alpha_curve(50.0), z_feed=0.5, x_distillate=0.9
    )
    assert reason == "feed_vapour_meets_distillate_spec"
    assert r_min == 0.0


def test_no_enrichment_at_the_feed_is_reported_separately() -> None:
    flat = _constant_alpha_curve(1.0)  # y = x everywhere: nothing separates
    _, _, reason = mccabe.minimum_reflux(flat, z_feed=0.5, x_distillate=0.95)
    assert reason == "no_enrichment_at_feed"


# --- light-key orientation and the simulator adapter ------------------------ #


def test_orient_to_light_key_swaps_the_parameter_indices() -> None:
    p = NRTLParams(a12=0.3, a21=-0.2, b12_K=120.0, b21_K=-80.0, alpha=0.3)
    assert spec.orient_to_light_key(p, 1) is p
    flipped = spec.orient_to_light_key(p, 2)
    assert (flipped.a12, flipped.a21) == (p.a21, p.a12)
    assert (flipped.b12_K, flipped.b21_K) == (p.b21_K, p.b12_K)
    assert flipped.alpha == p.alpha


def test_orient_to_light_key_is_an_involution() -> None:
    p = NRTLParams(a12=0.3, a21=-0.2, b12_K=120.0, b21_K=-80.0, alpha=0.3)
    back = spec.orient_to_light_key(spec.orient_to_light_key(p, 2), 2)
    assert (back.a12, back.a21, back.b12_K, back.b21_K) == (p.a12, p.a21, p.b12_K, p.b21_K)


def test_orienting_swaps_which_coefficient_is_which() -> None:
    """The check that catches a silent mirror-image design."""
    p = NRTLParams(a12=0.9, a21=-0.4, b12_K=200.0, b21_K=-100.0, alpha=0.3)
    T = np.array([340.0])
    g1, g2 = ln_gammas(np.array([0.3]), *p.taus(T), p.alpha)
    flipped = spec.orient_to_light_key(p, 2)
    f1, f2 = ln_gammas(np.array([0.7]), *flipped.taus(T), flipped.alpha)
    assert float(f1[0]) == pytest.approx(float(g2[0]))
    assert float(f2[0]) == pytest.approx(float(g1[0]))


def test_chemical_ids_are_distinct_per_component() -> None:
    """Regression test for the thermosteam cache collision.

    ``tmo.Chemical(ID, cache=True)`` caches on the id, so naming every light
    key ``"LK"`` returned the *first* system's chemical for all later systems.
    Benzene-toluene -- the system that populated the cache -- agreed with
    BioSTEAM to four digits while 1-pentanol + amyl acetate was off by 8x.
    """
    from thermotfm.process import column

    assert column.chemical_id(BENZENE) != column.chemical_id(TOLUENE)
    assert column.chemical_id(ETHANOL) == column.chemical_id(ETHANOL)
    assert column.chemical_id(BENZENE).isidentifier()


def test_nrtl_gammas_for_thermosteam_matches_the_generator() -> None:
    """The simulator must see the same coefficients the rest of the project does."""
    from thermotfm.process import column

    p = NRTLParams(a12=0.4, a21=-0.3, b12_K=150.0, b21_K=-90.0, alpha=0.3)
    T = 345.0
    got = column.nrtl_gammas_for_thermosteam(
        np.array([0.3, 0.7]), T, p.a12, p.a21, p.b12_K, p.b21_K, p.alpha
    )
    want = ln_gammas(np.array([0.3]), *p.taus(np.array([T])), p.alpha)
    assert got[0] == pytest.approx(float(np.exp(want[0][0])))
    assert got[1] == pytest.approx(float(np.exp(want[1][0])))


# --- the step 1 -> step 2 contract ------------------------------------------ #

#: Every field `experiments/check_design_agreement.py` reads out of the frozen
#: selection. Listed here so that dropping a column from step 1's record breaks
#: a test rather than step 2's run -- the two scripts live in different
#: environments and are invoked hours apart, so a runtime KeyError is the worst
#: place for this to surface.
STEP2_REQUIRED_FIELDS = (
    "system_id", "comp1_name", "comp2_name", "cas1", "cas2",
    "light_key", "P_Pa", "azeotropic", "z_feed", "x_bottoms", "x_distillate",
    "nrtl_a12", "nrtl_a21", "nrtl_b12_K", "nrtl_b21_K", "nrtl_alpha",
    "T_min_K", "T_max_K",
)

_SELECTION_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "data" / "splits" / "process_d1.json"
)
selection_required = pytest.mark.skipif(
    not _SELECTION_PATH.exists(),
    reason="run experiments/select_process_systems.py first",
)


@selection_required
def test_frozen_selection_carries_everything_step2_reads() -> None:
    frozen = json.loads(_SELECTION_PATH.read_text())
    assert frozen["systems"], "no systems in the frozen selection"
    for record in frozen["systems"]:
        missing = [f for f in STEP2_REQUIRED_FIELDS if record.get(f) is None]
        assert not missing, f"{record['system_id']} is missing {missing}"


@selection_required
def test_frozen_selection_records_are_internally_consistent() -> None:
    """The spec in each record must be the one the spec rules would produce."""
    frozen = json.loads(_SELECTION_PATH.read_text())
    for record in frozen["systems"]:
        rebuilt = spec.separation_spec(
            light_key=int(record["light_key"]),
            x_azeotrope_comp1=record["x_azeotrope_comp1"],
        )
        assert rebuilt.feasible, record["system_id"]
        assert rebuilt.x_distillate == pytest.approx(record["x_distillate"])
        assert rebuilt.x_bottoms == pytest.approx(record["x_bottoms"])
        assert rebuilt.z_feed == pytest.approx(record["z_feed"])
        assert bool(record["azeotropic"]) == rebuilt.azeotropic


@selection_required
def test_holdout_list_matches_the_selected_records() -> None:
    """Step 4 withholds these ids; both orderings of every record must be there."""
    frozen = json.loads(_SELECTION_PATH.read_text())
    held = set(frozen["holdout_system_ids"])
    assert len(held) == 2 * len(frozen["systems"])
    for record in frozen["systems"]:
        assert record["system_id"] in held
        assert record["system_id_swapped"] in held


@selection_required
def test_every_record_orients_to_a_usable_light_key() -> None:
    """Step 2 reorients each record's NRTL parameters; none may be degenerate."""
    frozen = json.loads(_SELECTION_PATH.read_text())
    for record in frozen["systems"]:
        params = NRTLParams(
            a12=record["nrtl_a12"], a21=record["nrtl_a21"],
            b12_K=record["nrtl_b12_K"], b21_K=record["nrtl_b21_K"],
            alpha=record["nrtl_alpha"],
        )
        oriented = spec.orient_to_light_key(params, int(record["light_key"]))
        assert np.isfinite([oriented.a12, oriented.a21,
                            oriented.b12_K, oriented.b21_K]).all()
        assert record["cas1"] != record["cas2"]


# --- the industrial-importance catalogue ------------------------------------ #


def test_catalogue_entries_are_well_formed() -> None:
    from thermotfm.process import importance

    assert len(importance.IMPORTANT_SYSTEMS) >= 20
    for entry in importance.IMPORTANT_SYSTEMS:
        assert len(entry.components) == 2, f"{entry.components} is not a binary"
        assert entry.category and entry.reason and entry.citation
        assert len(entry.reason) > 30, f"{entry.components}: reason is not a reason"


def test_catalogue_has_no_duplicate_pairs() -> None:
    """A duplicated pair would be weighted twice in a case-study figure."""
    from thermotfm.process import importance

    pairs = [e.components for e in importance.IMPORTANT_SYSTEMS]
    assert len(set(pairs)) == len(pairs)


def test_lookup_is_order_insensitive() -> None:
    from thermotfm.process import importance

    assert importance.lookup("benzene", "toluene") is not None
    assert importance.lookup("toluene", "benzene") is not None
    assert importance.lookup("Benzene", "TOLUENE") is not None
    assert importance.lookup("benzene", "water") is None


@selection_required
def test_every_catalogue_entry_is_a_selected_system() -> None:
    """The catalogue must not quietly name mixtures this project cannot design.

    If step 1's thresholds ever change, an entry that drops out of the
    selection has to break a test rather than silently shrink the case-study
    set.
    """
    from thermotfm.process import importance

    frozen = json.loads(_SELECTION_PATH.read_text())
    selected = {
        frozenset({r["comp1_name"].lower(), r["comp2_name"].lower()})
        for r in frozen["systems"]
    }
    missing = [
        sorted(e.components)
        for e in importance.IMPORTANT_SYSTEMS
        if {c.lower() for c in e.components} not in selected
    ]
    assert not missing, f"catalogued but not selected: {missing}"


# --- the model-free reference design (step 3) ------------------------------- #


def test_light_key_curve_reflects_the_diagram() -> None:
    """When the light key is component 2, both axes flip. 96 of 184 systems."""
    curve = _constant_alpha_curve(3.0)
    same = reference_design.light_key_curve(curve, 1)
    flipped = reference_design.light_key_curve(curve, 2)
    assert same is curve
    x = np.array([0.3])
    assert flipped(x)[0] == pytest.approx(1.0 - curve(np.array([0.7]))[0])
    # The flipped curve must still be a valid x-y diagram.
    assert flipped(np.array([0.0]))[0] == pytest.approx(0.0)
    assert flipped(np.array([1.0]))[0] == pytest.approx(1.0)


def test_light_key_curve_is_its_own_inverse() -> None:
    curve = _constant_alpha_curve(2.2)
    twice = reference_design.light_key_curve(
        reference_design.light_key_curve(curve, 2), 2
    )
    x = np.linspace(0.05, 0.95, 7)
    assert np.allclose(twice(x), curve(x))


def test_flipping_swaps_which_component_is_volatile() -> None:
    """A flipped curve must put y below x: the light key is now the other one."""
    flipped = reference_design.light_key_curve(_constant_alpha_curve(3.0), 2)
    x = np.linspace(0.05, 0.95, 9)
    assert np.all(flipped(x) < x)


def test_bootstrap_design_is_tight_on_a_noiseless_curve() -> None:
    x1, y1, T = _ideal_series(2.5)
    ref = reference.fit_reference(x1, y1, T)
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    spread = reference_design.bootstrap_design(
        ref, problem, system_id="noiseless", n_bootstrap=15
    )
    assert spread.n_feasible == spread.n_total
    assert spread.r_min_sd < 1e-9
    assert spread.n_stages_p95 == pytest.approx(spread.n_stages_p05)


def test_bootstrap_design_reports_an_empty_spread_rather_than_crashing() -> None:
    """An infeasible system must give nan, not an exception: 5 of 165 are."""
    x1 = np.linspace(0.05, 0.95, 30)
    flat = reference.y1_from_ln_alpha(x1, np.full(x1.size, 1e-9))
    ref = reference.fit_reference(x1, flat, np.full(x1.size, 350.0))
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    spread = reference_design.bootstrap_design(
        ref, problem, system_id="flat", n_bootstrap=5
    )
    assert spread.n_feasible == 0
    assert np.isnan(spread.r_min_sd)


def test_rk_fit_recovers_a_redlich_kister_curve_exactly() -> None:
    """A curve generated from the same form must come back with zero residual."""
    from thermotfm.eval.floors import rk_coupled_design

    x1 = np.tile(np.linspace(0.05, 0.95, 19), 2)
    T = np.repeat([330.0, 360.0], 19)
    truth_a = np.array([0.8, -0.2, 0.1])
    truth_b = np.array([40.0, -15.0, 5.0])
    design = rk_coupled_design(x1, 2)
    stacked_T = np.concatenate([T, T])[:, None]
    target = np.hstack([design, design / stacked_T]) @ np.concatenate([truth_a, truth_b])
    g1, g2 = target[: x1.size], target[x1.size :]

    fit = reference_design.fit_rk_gamma(x1, T, g1, g2)
    assert fit.rmse < 1e-9
    model = reference_design.rk_gamma_model(fit)
    got = model(0.37, 341.0)
    one = rk_coupled_design(np.array([0.37]), 2)
    want = one @ (truth_a + truth_b / 341.0)
    assert got == pytest.approx((float(want[0]), float(want[1])), abs=1e-7)


def test_rk_fit_is_temperature_dependent() -> None:
    """The fix that took the cross-check from 12% disagreement to 1.0%.

    A temperature-independent Redlich-Kister cannot describe data whose
    coefficients move with T, so this asserts the fitted model actually varies
    with temperature rather than quietly ignoring the argument.
    """
    from thermotfm.eval.floors import rk_coupled_design

    x1 = np.tile(np.linspace(0.05, 0.95, 19), 2)
    T = np.repeat([320.0, 380.0], 19)
    design = rk_coupled_design(x1, 1)
    stacked_T = np.concatenate([T, T])[:, None]
    target = np.hstack([design, design / stacked_T]) @ np.array([0.5, 0.0, 300.0, 0.0])
    fit = reference_design.fit_rk_gamma(x1, T, target[: x1.size], target[x1.size :])
    model = reference_design.rk_gamma_model(fit)
    cold, hot = model(0.5, 320.0), model(0.5, 380.0)
    assert abs(cold[0] - hot[0]) > 1e-3, "the model ignores temperature"


def test_rk_fit_refuses_a_series_it_cannot_carry() -> None:
    with pytest.raises(ValueError, match="cannot carry"):
        reference_design.fit_rk_gamma(
            np.array([0.4, 0.5]), np.array([340.0, 341.0]),
            np.array([0.1, 0.2]), np.array([0.2, 0.1]), orders=(4,),
        )


@selection_required
def test_frozen_reference_is_consistent_with_the_selection() -> None:
    """Step 3's frozen output must name only systems step 1 selected."""
    path = _SELECTION_PATH.parent / "process_d1_reference.json"
    if not path.exists():
        pytest.skip("run experiments/build_reference_designs.py first")
    frozen_reference = json.loads(path.read_text())
    selected = {r["system_id"] for r in json.loads(_SELECTION_PATH.read_text())["systems"]}
    for design in frozen_reference["designs"]:
        assert design["system_id"] in selected
        assert design["ref_feasible"] is True
        assert design["ref_r_min"] is not None and design["ref_r_min"] > 0.0
        assert design["ref_n_stages"] is not None and design["ref_n_stages"] >= 2


# --- step 4: shot placement, the 2-D grid, and the method paths ------------- #


def test_shot_placements_sit_where_they_say() -> None:
    x1 = np.linspace(0.02, 0.98, 30)
    low = shots.shot_positions(x1, 2, "onesided_low", system_id="s", seed=0, draw=0)
    high = shots.shot_positions(x1, 2, "onesided_high", system_id="s", seed=0, draw=0)
    mid = shots.shot_positions(x1, 1, "spread", system_id="s", seed=0, draw=0)
    assert x1[low].max() < 0.5 and x1[high].min() > 0.5
    assert 0.3 < x1[mid][0] < 0.7, "k=1 spread should sit near the middle"


def test_shot_count_never_exceeds_k() -> None:
    x1 = np.linspace(0.1, 0.9, 12)
    for k in (0, 1, 2):
        for placement in shots.PLACEMENTS:
            got = shots.shot_positions(
                x1, k, placement, system_id="s", seed=1, draw=2
            )
            assert got.size <= k
            assert np.unique(got).size == got.size


def test_shot_draws_actually_differ() -> None:
    """The draws exist so one lucky choice of measurements is not a result.

    An earlier version jittered the row index by one and produced a median of
    3 distinct shot sets across 15 runs; drawing within a composition window
    took that to 9.
    """
    x1 = np.linspace(0.02, 0.98, 40)
    sets = {
        tuple(shots.shot_positions(x1, 2, "spread", system_id="s", seed=0, draw=d))
        for d in range(10)
    }
    assert len(sets) >= 3, f"only {len(sets)} distinct draws"


def test_shot_positions_are_reproducible() -> None:
    x1 = np.linspace(0.02, 0.98, 25)
    a = shots.shot_positions(x1, 2, "spread", system_id="s", seed=3, draw=1)
    b = shots.shot_positions(x1, 2, "spread", system_id="s", seed=3, draw=1)
    c = shots.shot_positions(x1, 2, "spread", system_id="t", seed=3, draw=1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c) or x1.size < 6


def test_shot_positions_ignore_row_order() -> None:
    """Shots are chosen by composition, not by how the table was stored."""
    x1 = np.linspace(0.02, 0.98, 20)
    shuffled_order = np.array([*range(19, -1, -1)])
    straight = shots.shot_positions(x1, 2, "onesided_low", system_id="s", seed=0, draw=0)
    reversed_ = shots.shot_positions(
        x1[shuffled_order], 2, "onesided_low", system_id="s", seed=0, draw=0
    )
    assert np.allclose(np.sort(x1[straight]), np.sort(x1[shuffled_order][reversed_]))


def test_condition_grid_is_a_full_rectangle_with_x_fastest() -> None:
    from thermotfm.process.task import condition_grid

    x1, T = condition_grid((300.0, 400.0), n_x=5, n_t=3)
    assert x1.size == T.size == 15
    assert np.allclose(x1[:5], np.linspace(0.0, 1.0, 5)), "x1 must vary fastest"
    assert T[0] == T[4] and T[5] != T[0]


def test_temperature_bracket_contains_both_pure_points() -> None:
    from thermotfm.process.task import temperature_bracket

    low, high = temperature_bracket(BENZENE, TOLUENE, 101325.0)
    tb1 = bubble.pure_boiling_point(BENZENE, 101325.0)
    tb2 = bubble.pure_boiling_point(TOLUENE, 101325.0)
    assert low < min(tb1, tb2) and high > max(tb1, tb2)
    # Wide below on purpose: a minimum-boiling azeotrope boils below both.
    assert min(tb1, tb2) - low >= 20.0


def test_gamma_from_grid_recovers_the_surface_it_was_built_from() -> None:
    from thermotfm.process.task import condition_grid

    truth = NRTLParams(a12=0.4, a21=-0.3, b12_K=150.0, b21_K=-90.0, alpha=0.3)
    x1, T = condition_grid((330.0, 380.0), n_x=51, n_t=11)
    g1, g2 = ln_gammas(x1, *truth.taus(T), truth.alpha)
    model = paths.gamma_from_grid(x1, T, g1, g2)
    want = ln_gammas(np.array([0.37]), *truth.taus(np.array([341.0])), truth.alpha)
    got = model(0.37, 341.0)
    assert got[0] == pytest.approx(float(want[0][0]), abs=1e-4)
    assert got[1] == pytest.approx(float(want[1][0]), abs=1e-4)


def test_gamma_from_grid_refuses_a_ragged_grid() -> None:
    """A transposed or incomplete grid would silently give the wrong surface."""
    with pytest.raises(ValueError, match="not a full rectangle"):
        paths.gamma_from_grid(
            np.array([0.1, 0.2, 0.3]), np.array([300.0, 310.0, 320.0]),
            np.zeros(3), np.zeros(3),
        )


def test_refit_recovers_nrtl_from_a_grid() -> None:
    from thermotfm.process.task import condition_grid

    truth = NRTLParams(a12=0.4, a21=-0.3, b12_K=150.0, b21_K=-90.0, alpha=0.3)
    x1, T = condition_grid((330.0, 380.0), n_x=51, n_t=11)
    g1, g2 = ln_gammas(x1, *truth.taus(T), truth.alpha)
    fit = paths.refit_grid_to_nrtl(x1, T, g1, g2)
    assert fit.rmse < 1e-8
    assert fit.form == "temperature"


def test_refit_window_restricts_the_temperatures_fitted() -> None:
    """The fix worth a test: fitting the query rectangle's corners misled it.

    On one glycol pair, refitting the whole rectangle put ``R_min`` 23.6% off
    while the same grid used directly was 0.08% off -- the refit, not the
    prediction, was wrong, because a ``tau = a + b/T`` form extrapolated into
    temperatures no bubble point visits.
    """
    from thermotfm.process.task import condition_grid

    x1, T = condition_grid((300.0, 450.0), n_x=21, n_t=31)
    g1 = np.where(T > 400.0, 99.0, 0.3)   # nonsense outside the operating band
    g2 = np.where(T > 400.0, 99.0, 0.2)
    windowed = paths.refit_grid_to_nrtl(x1, T, g1, g2, T_window=(330.0, 360.0))
    whole = paths.refit_grid_to_nrtl(x1, T, g1, g2)
    assert windowed.rmse < whole.rmse / 10.0
    assert windowed.n_points < whole.n_points


def test_design_path_applies_the_light_key_flip() -> None:
    """Forgetting it is total: every design fails rather than being wrong.

    With the light key as component 2, the component-1 curve has ``y < x``
    throughout, so a design on the unflipped curve reports "no enrichment at
    the feed" -- which is how the omission was found, on all 468 rows of a
    validation run.
    """
    truth = NRTLParams(a12=0.2, a21=0.2, b12_K=0.0, b21_K=0.0, alpha=0.3)
    gamma = bubble.nrtl_gamma_model(truth)
    problem = spec.separation_spec(light_key=2, x_azeotrope_comp1=None)
    # Component 1 is toluene, the heavier one, so the light key is component 2
    # and the component-1 diagram has y < x throughout.
    result = paths.design_path(
        "tfm_direct", gamma=gamma, cas1=TOLUENE, cas2=BENZENE,
        P_Pa=101325.0, problem=problem, light_key=2,
    )
    unflipped = mccabe.design_column(
        bubble.isobaric_curve(gamma, TOLUENE, BENZENE, 101325.0,
                              x1=np.linspace(0.0, 1.0, 101)).y1_of,
        z_feed=problem.z_feed, x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms, reflux_factor=problem.reflux_factor,
    )
    assert not unflipped.feasible and unflipped.reason == "no_enrichment_at_feed"
    assert result.design is not None and result.design.feasible


def test_design_path_returns_failures_rather_than_raising() -> None:
    def broken(x1: float, T_K: float) -> tuple[float, float]:
        return float("nan"), float("nan")

    result = paths.design_path(
        "tfm_direct", gamma=broken, cas1=BENZENE, cas2=TOLUENE, P_Pa=101325.0,
        problem=spec.separation_spec(light_key=1, x_azeotrope_comp1=None),
        light_key=1, n_grid=11,
    )
    assert result.design is None or not result.design.feasible


def test_design_path_round_trips_a_known_nrtl_through_the_grid() -> None:
    """The end-to-end check: grid -> refit -> curve -> design must come back.

    Generating the grid from a known NRTL and running the whole step-4 path on
    it has to reproduce the design that NRTL gives directly. On three real
    systems this agrees to **0.000%** in ``R_min`` after the refit window was
    added, and to 0.03-0.24% through the interpolated path.
    """
    from thermotfm.process.task import condition_grid, temperature_bracket

    # Mild parameters on purpose: stronger ones put an azeotrope inside the
    # spec and the design is then correctly refused, which tests nothing here.
    truth = NRTLParams(a12=0.25, a21=0.15, b12_K=0.0, b21_K=0.0, alpha=0.3)
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    bracket = temperature_bracket(BENZENE, TOLUENE, 101325.0)
    x1, T = condition_grid(bracket, n_x=51, n_t=11)
    g1, g2 = ln_gammas(x1, *truth.taus(T), truth.alpha)

    direct = paths.design_path(
        "tfm_direct", gamma=paths.gamma_from_grid(x1, T, g1, g2),
        cas1=BENZENE, cas2=TOLUENE, P_Pa=101325.0, problem=problem, light_key=1,
    )
    fit = paths.refit_grid_to_nrtl(x1, T, g1, g2, T_window=direct.T_window)
    refit = paths.design_path(
        "tfm_refit", gamma=bubble.nrtl_gamma_model(fit.params),
        cas1=BENZENE, cas2=TOLUENE, P_Pa=101325.0, problem=problem, light_key=1,
    )
    exact = paths.design_path(
        "exact", gamma=bubble.nrtl_gamma_model(truth),
        cas1=BENZENE, cas2=TOLUENE, P_Pa=101325.0, problem=problem, light_key=1,
    )
    assert exact.design is not None and exact.design.feasible
    for result, tolerance in ((refit, 0.01), (direct, 0.02)):
        assert result.design is not None and result.design.feasible
        assert result.design.r_min == pytest.approx(
            exact.design.r_min, rel=tolerance
        )


def test_score_against_reference_reports_the_azeotrope_as_a_displacement() -> None:
    """S3.6d's open item: a location with a verdict, not a boolean."""
    design = mccabe.design_column(
        _constant_alpha_curve(2.5), z_feed=0.5, x_distillate=0.95,
        x_bottoms=0.02, reflux_factor=1.5,
    )
    result = paths.PathResult("tfm_direct", design, 0, float("nan"), None)
    scored = paths.score_against_reference(
        result, {"ref_r_min": 1.0, "ref_n_stages": 12, "boot_r_min_sd": 0.05,
                 "ref_n_azeotrope": 1, "ref_x_azeotrope": 0.8}
    )
    assert scored["azeotrope_verdict"] == "missed"
    assert scored["d_r_min_in_boot_sd"] == pytest.approx(
        (design.r_min - 1.0) / 0.05
    )


# --- step 5: the rigorous MESH column --------------------------------------- #


def test_column_flows_close_the_light_key_balance() -> None:
    """``D``, ``B`` and the boilup all follow from the spec and the reflux."""
    from thermotfm.process import mesh

    flows = mesh.column_flows(
        reflux=1.7, z_feed=0.5, x_distillate=0.95, x_bottoms=0.02
    )
    assert flows.distillate + flows.bottoms == pytest.approx(1.0)
    # Light key in = light key out.
    assert (flows.distillate * 0.95 + flows.bottoms * 0.02) == pytest.approx(0.5)
    # Constant molar overflow: V' = (R + 1) D, so V'/B is that over B.
    assert flows.boilup == pytest.approx(2.7 * flows.distillate / flows.bottoms)


def test_column_flows_scale_with_reflux() -> None:
    from thermotfm.process import mesh

    low = mesh.column_flows(reflux=1.0, z_feed=0.5, x_distillate=0.9, x_bottoms=0.02)
    high = mesh.column_flows(reflux=4.0, z_feed=0.5, x_distillate=0.9, x_bottoms=0.02)
    assert high.boilup > low.boilup
    # The split is set by the spec alone and must not move with reflux.
    assert high.distillate == pytest.approx(low.distillate)


def test_column_flows_refuse_an_out_of_order_spec() -> None:
    from thermotfm.process import mesh

    with pytest.raises(ValueError, match="out of order"):
        mesh.column_flows(reflux=1.5, z_feed=0.5, x_distillate=0.4, x_bottoms=0.02)


def test_shortfall_signs_say_which_way_the_column_missed() -> None:
    """Positive shortfall = distillate too impure; positive excess = bottoms too rich."""
    from thermotfm.process import mesh

    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    result = mesh.MeshResult(
        converged=True, separated=True, x_distillate=0.94, x_bottoms=0.03,
        distillate_split=0.52, recovery=0.98, n_stages=16, feed_stage=6,
        reason=None,
    )
    scored = mesh.shortfall(result, problem)
    assert scored["distillate_shortfall"] == pytest.approx(0.95 - 0.94)
    assert scored["bottoms_excess"] == pytest.approx(0.03 - 0.02)
    assert scored["mesh_converged"] is True


def test_a_column_that_only_splits_the_feed_is_flagged() -> None:
    """``x_D = z_F`` is a failure wearing a plausible number.

    The olefin-paraffin pair does exactly this: 67 stages, and the rigorous
    column returns a distillate at the feed composition.
    """
    from thermotfm.process import mesh

    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    nothing = mesh.MeshResult(
        converged=True, separated=False, x_distillate=problem.z_feed,
        x_bottoms=problem.z_feed, distillate_split=0.5, recovery=0.5,
        n_stages=67, feed_stage=30, reason=None,
    )
    scored = mesh.shortfall(nothing, problem)
    assert scored["mesh_converged"] is True
    assert scored["mesh_separated"] is False


def test_shortfall_of_a_failed_run_is_nan_not_zero() -> None:
    """A non-convergence scored as zero error would read as a perfect column."""
    from thermotfm.process import mesh

    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    failed = mesh.MeshResult(
        False, False, np.nan, np.nan, np.nan, np.nan, 16, 6, "boom")
    scored = mesh.shortfall(failed, problem)
    assert scored["mesh_converged"] is False
    assert np.isnan(scored["distillate_shortfall"])
    assert scored["mesh_reason"] == "boom"


def test_simulate_design_refuses_a_column_too_short_to_be_one() -> None:
    """No BioSTEAM needed: the guard fires before the import is used."""
    from thermotfm.process import mesh

    truth = NRTLParams(a12=0.2, a21=0.2, b12_K=0.0, b21_K=0.0, alpha=0.3)
    result = mesh.simulate_design(
        truth, cas_light=BENZENE, cas_heavy=TOLUENE, P_Pa=101325.0,
        problem=spec.separation_spec(light_key=1, x_azeotrope_comp1=None),
        n_stages=2, feed_stage=1, reflux=1.5,
    )
    assert not result.converged and result.reason == "fewer_than_three_stages"


def test_simulate_design_clamps_the_feed_inside_the_column() -> None:
    """A feed on the condenser or past the reboiler is not a column."""
    from thermotfm.process import mesh

    truth = NRTLParams(a12=0.2, a21=0.2, b12_K=0.0, b21_K=0.0, alpha=0.3)
    result = mesh.simulate_design(
        truth, cas_light=BENZENE, cas_heavy=TOLUENE, P_Pa=101325.0,
        problem=spec.separation_spec(light_key=1, x_azeotrope_comp1=None),
        n_stages=2, feed_stage=99, reflux=1.5,
    )
    assert 1 <= result.feed_stage <= 1


@pytest.mark.skipif(
    __import__("importlib.util", fromlist=["util"]).find_spec("biosteam") is None,
    reason="biosteam lives in the separate design environment",
)
def test_simulate_design_reaches_near_its_spec_on_a_simple_column() -> None:
    """The end-to-end MESH check, when the design environment is the one running.

    A McCabe-Thiele design never reaches its spec exactly -- constant molar
    overflow against a real energy balance -- so this asserts it lands close,
    not on it. Measured on benzene-toluene: 0.941 against a 0.95 spec, and
    adding stages approaches 0.945 rather than 0.95.
    """
    from thermotfm.process import mesh

    truth = NRTLParams(a12=-3.8978, a21=4.151, b12_K=1162.18, b21_K=-1179.76,
                       alpha=0.3)
    problem = spec.separation_spec(light_key=1, x_azeotrope_comp1=None)
    result = mesh.simulate_design(
        truth, cas_light=BENZENE, cas_heavy=TOLUENE, P_Pa=101300.0,
        problem=problem, n_stages=16, feed_stage=6, reflux=1.5 * 1.1325,
    )
    assert result.converged, result.reason
    assert result.x_distillate == pytest.approx(problem.x_distillate, abs=0.03)
    assert result.x_bottoms < problem.z_feed
    assert 0.0 < result.distillate_split < 1.0
    assert result.separated, "the column must actually separate something"


# --- the design's sensitivity to a wrong curve ------------------------------ #


def _sensitivity_module():
    import importlib.util

    # Archived 2026-11-29 with the rest of the first-pass reporting; the
    # probe it tests is still the only thing that measures how a bent curve
    # moves a design, so the test follows the file rather than being deleted.
    path = pathlib.Path(__file__).resolve().parents[1] / "archive" \
        / "process_v1" / "experiments" / "report_design_sensitivity.py"
    spec_ = importlib.util.spec_from_file_location("report_design_sensitivity", path)
    module = importlib.util.module_from_spec(spec_)
    sys.modules["report_design_sensitivity"] = module
    spec_.loader.exec_module(module)
    return module


def test_bending_a_curve_leaves_the_azeotrope_where_it_was() -> None:
    """The stated limitation of the sensitivity probe, asserted rather than claimed.

    Scaling ``ln alpha`` cannot move its zero crossing, so the probe changes
    how hard the separation is and not where the wall is. A real prediction
    moves both, which is why the azeotrope verdict is scored separately.
    """
    sens = _sensitivity_module()
    x1 = np.linspace(0.05, 0.95, 40)
    ln_alpha = 1.4 * (0.7 - x1)
    ref = reference.fit_reference(
        x1, reference.y1_from_ln_alpha(x1, ln_alpha), np.full(x1.size, 350.0)
    )
    for bend in (-0.2, 0.0, 0.2):
        found = mccabe.azeotropes(sens.bent_curve(ref, 1, bend))
        assert found == pytest.approx([0.7], abs=1e-5), f"moved at bend {bend}"


def test_bending_scales_the_separation_difficulty() -> None:
    """A positive bend must make every point easier, a negative one harder."""
    sens = _sensitivity_module()
    x1 = np.linspace(0.05, 0.95, 30)
    ref = reference.fit_reference(
        x1, _constant_alpha_curve(2.2)(x1), np.full(x1.size, 350.0)
    )
    probe = np.linspace(0.1, 0.9, 9)
    easier = sens.bent_curve(ref, 1, 0.10)(probe)
    truth = sens.bent_curve(ref, 1, 0.0)(probe)
    harder = sens.bent_curve(ref, 1, -0.10)(probe)
    assert np.all(easier > truth) and np.all(truth > harder)


def test_bending_respects_the_light_key_flip() -> None:
    sens = _sensitivity_module()
    x1 = np.linspace(0.05, 0.95, 30)
    ref = reference.fit_reference(
        x1, _constant_alpha_curve(2.2)(x1), np.full(x1.size, 350.0)
    )
    flipped = sens.bent_curve(ref, 2, 0.0)(np.array([0.3]))[0]
    assert flipped == pytest.approx(1.0 - ref.y1(np.array([0.7]))[0])
