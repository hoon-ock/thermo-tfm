"""Consistency-metric tests.

The contract: an analytic activity-coefficient curve must score ~0 on every
thermodynamic-consistency metric (up to finite-difference error), and a
deliberately corrupted curve must score clearly worse. Without both halves the
metrics could be silently insensitive.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.eval import calibration, consistency
from thermotfm.generators import base, nrtl, uniquac, wilson
from thermotfm.utils.seeding import rng_for

GRID = np.linspace(0.005, 0.995, 201)
T_CONST = np.full_like(GRID, 330.0)


def _analytic_curves(name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free ln gamma curves for a randomly drawn system."""
    rng = rng_for(seed, f"test/consistency/{name}")
    cfg = base.GeneratorConfig()
    c1, c2 = base.sample_pair(rng, "cons")
    pmap = base.sample_param_map(rng)
    if name == "nrtl":
        p = nrtl.sample_params(rng, c1, c2, pmap, cfg)
        return nrtl.ln_gammas(GRID, *p.taus(T_CONST), p.alpha)
    if name == "wilson":
        p = wilson.sample_params(rng, c1, c2, pmap, cfg)
        return wilson.ln_gammas(GRID, *p.lambdas(T_CONST))
    p = uniquac.sample_params(rng, c1, c2, pmap, cfg)
    return uniquac.ln_gammas(GRID, p.r1, p.r2, p.q1, p.q2, *p.taus(T_CONST))


@pytest.mark.parametrize("name", ["nrtl", "wilson", "uniquac"])
@pytest.mark.parametrize("seed", range(5))
def test_analytic_curves_are_consistent(name: str, seed: int) -> None:
    g1, g2 = _analytic_curves(name, seed)
    m = consistency.consistency_metrics(GRID, g1, g2)

    assert m["pure_limit_1"] < 2e-3, m
    assert m["pure_limit_2"] < 2e-3, m
    # Gibbs-Duhem holds exactly for these models; what is left is the O(h^2)
    # central-difference error on a 201-point grid.
    assert m["gd_residual_norm"] < 5e-3, m
    assert m["gd_integral_mismatch_norm"] < 5e-3, m
    # roughness_norm has no universal pass band (see smoothness docstring), so
    # it is only checked comparatively, below. slope_oscillation does: over
    # ~8900 random analytic systems the max was 2.66 and none exceeded 3.0.
    assert 1.0 - 1e-9 <= m["slope_oscillation"] < 3.0, m


@pytest.mark.parametrize("seed", range(5))
def test_corrupted_curve_scores_worse(seed: int) -> None:
    g1, g2 = _analytic_curves("nrtl", seed)
    clean = consistency.consistency_metrics(GRID, g1, g2)

    # Corruption 1: an offset on ln_gamma2 breaks its pure-component limit.
    off = consistency.pure_limit_violation(GRID, g1, g2 + 0.3)
    assert off["pure_limit_2"] > 10 * max(clean["pure_limit_2"], 1e-4)

    # Corruption 2: rescaling ln_gamma2 breaks Gibbs-Duhem.
    scaled = consistency.consistency_metrics(GRID, g1, 1.5 * g2)
    assert scaled["gd_residual_norm"] > 10 * max(clean["gd_residual_norm"], 1e-6)
    assert scaled["gd_integral_mismatch_norm"] > 10 * max(
        clean["gd_integral_mismatch_norm"], 1e-6
    )

    # Corruption 3: high-frequency wiggle shows up in both smoothness statistics.
    rng = rng_for(seed, "test/wiggle")
    noisy = g1 + 0.02 * np.sin(60.0 * GRID) + rng.normal(0, 0.005, GRID.size)
    wiggly = consistency.smoothness(GRID, noisy)
    assert wiggly["roughness_norm"] > 3.0 * clean["roughness_norm"]
    assert wiggly["slope_oscillation"] > 2.5


@pytest.mark.parametrize("name", ["nrtl", "wilson", "uniquac"])
@pytest.mark.parametrize("seed", range(5))
def test_piecewise_linear_interpolation_is_detected_as_rough(name: str, seed: int) -> None:
    """A model that joins sparse context points by straight lines is not smooth.

    ``slope_oscillation`` deliberately does *not* fire here: a piecewise-linear
    interpolant of a convex curve has a monotone slope. Only the curvature
    statistic can see the kinks, which is why both are reported.
    """
    g1, _ = _analytic_curves(name, seed)
    knots = np.linspace(0.005, 0.995, 6)
    piecewise = np.interp(GRID, knots, np.interp(knots, GRID, g1))
    assert (
        consistency.smoothness(GRID, piecewise)["roughness_norm"]
        > 1.5 * consistency.smoothness(GRID, g1)["roughness_norm"]
    )


def test_duplicate_x_values_are_averaged_not_crashed() -> None:
    g1, g2 = _analytic_curves("nrtl", 1)
    x = np.concatenate([GRID, GRID])
    m = consistency.gibbs_duhem_residual(x, np.concatenate([g1, g1]), np.concatenate([g2, g2]))
    assert np.isfinite(m["gd_residual_norm"])


def test_ordering_error_gap() -> None:
    assert consistency.ordering_error_gap(0.10, 0.12) == pytest.approx(0.02)
    assert np.isnan(consistency.ordering_error_gap(0.1, float("nan")))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


def test_calibration_metrics_on_a_known_gaussian() -> None:
    rng = rng_for(0, "test/calib")
    n = 20000
    mean = np.zeros(n)
    std = np.full(n, 0.2)
    y = rng.normal(mean, std)
    z = 1.6448536269514722  # 95th percentile of the standard normal
    m = calibration.calibration_metrics(
        y, mean=mean, std=std, lower=mean - z * std, upper=mean + z * std
    )
    assert m["coverage_90"] == pytest.approx(0.90, abs=0.01)
    assert m["interval_width_90"] == pytest.approx(2 * z * 0.2, rel=1e-6)
    # Differential entropy of N(0, 0.2) = 0.5*ln(2*pi*e*sigma^2).
    expected_nll = 0.5 * np.log(2 * np.pi * np.e * 0.2**2)
    assert m["gaussian_nll"] == pytest.approx(expected_nll, abs=0.02)


def test_overconfident_intervals_undercover() -> None:
    rng = rng_for(1, "test/calib2")
    y = rng.normal(0.0, 0.2, 20000)
    mean = np.zeros_like(y)
    std = np.full_like(y, 0.05)  # 4x too confident
    m = calibration.calibration_metrics(
        y, mean=mean, std=std, lower=mean - 1.645 * std, upper=mean + 1.645 * std
    )
    assert m["coverage_90"] < 0.35


# --------------------------------------------------------------------------- #
# Model adequacy (S1.7b)
# --------------------------------------------------------------------------- #


def _noisy_system(module, seed: int, sigma: float = 0.02, n_temps: int = 3):
    from thermotfm.generators.base import GeneratorConfig

    cfg = GeneratorConfig(
        n_rows=80, n_temperatures=(n_temps, n_temps), noise=True,
        noise_sigma_range=(sigma, sigma),
    )
    return module.generate_table(rng_for(seed, f"adq/{module.MODEL_NAME}"), cfg, "s")


@pytest.mark.parametrize("seed", range(3))
def test_adequacy_recovers_a_correctly_specified_model(seed: int) -> None:
    """The measure must score the generating model at ~1x the noise.

    Without this the whole S1.7b conclusion rests on an unvalidated statistic.
    The generator uses temperature-dependent tau, so the 4-parameter form is the
    correctly specified one; the 2-parameter form is genuinely mis-specified
    here, which is itself the point of reporting both.
    """
    from thermotfm import schema
    from thermotfm.eval.model_adequacy import fit_ge_model
    from thermotfm.generators import nrtl as nrtl_gen

    table = _noisy_system(nrtl_gen, seed)
    sigma = float(table[schema.NOISE_SIGMA].iloc[0])
    ratio = fit_ge_model(table, "nrtl_4param").rmse / sigma
    assert 0.5 < ratio < 2.0, f"correctly specified model scored {ratio:.2f} sigma"


def test_adequacy_penalises_a_misspecified_model() -> None:
    """A measure that scores everything at ~1x would be useless."""
    from thermotfm import schema
    from thermotfm.eval.model_adequacy import fit_ge_model
    from thermotfm.generators import nrtl as nrtl_gen

    # Single temperature, so the 4-parameter NRTL is exactly right and the
    # comparison isolates functional form rather than temperature dependence.
    table = _noisy_system(nrtl_gen, 0, sigma=0.005, n_temps=1)
    sigma = float(table[schema.NOISE_SIGMA].iloc[0])
    correct = fit_ge_model(table, "nrtl_4param").rmse / sigma
    wrong = fit_ge_model(table, "uniquac_2param").rmse / sigma
    assert correct < wrong, (
        f"mis-specified model ({wrong:.2f}) did not score worse than {correct:.2f}"
    )


def test_uniquac_degenerates_to_wilson_without_real_sizes() -> None:
    """With r = q = 1 UNIQUAC's residual term IS Wilson with swapped parameters.

    Verified to machine precision. It matters because a degenerate UNIQUAC would
    otherwise look like independent corroboration of Wilson's result.
    """
    from thermotfm.generators import uniquac as uq
    from thermotfm.generators import wilson as wl

    x = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    ones = np.ones_like(x)
    for a, b in [(0.4, 1.7), (2.0, 0.3), (0.8, 0.8)]:
        w1, w2 = wl.ln_gammas(x, ones * a, ones * b)
        u1, u2 = uq.ln_gammas(x, 1.0, 1.0, 1.0, 1.0, ones * b, ones * a)
        np.testing.assert_allclose(w1, u1, atol=1e-12)
        np.testing.assert_allclose(w2, u2, atol=1e-12)


def test_adequacy_fits_both_activity_coefficients_jointly() -> None:
    """One parameter set must explain both components.

    Fitting ln_gamma1 alone would give the model twice the freedom per
    observation and overstate how well it describes the system.
    """

    from thermotfm import schema
    from thermotfm.eval.model_adequacy import fit_ge_model
    from thermotfm.generators import nrtl as nrtl_gen

    table = _noisy_system(nrtl_gen, 1, n_temps=1)
    joint = fit_ge_model(table, "nrtl_2param")

    # Corrupting only ln_gamma2 must move the joint fit; if it does not, the
    # second component is being ignored.
    corrupted = table.copy()
    corrupted[schema.LN_GAMMA2] = corrupted[schema.LN_GAMMA2] + 0.5
    moved = fit_ge_model(corrupted, "nrtl_2param")
    assert moved.rmse > 1.5 * joint.rmse
    assert not np.allclose(
        list(joint.params.values()), list(moved.params.values()), rtol=1e-3
    )


# -- the curve behind the number -------------------------------------------- #


def test_implied_ln_gamma2_recovers_an_exact_curve():
    """On a thermodynamically exact pair, the implied curve *is* the other one.

    This is the property that makes the helper worth plotting: where the two
    coefficients really do come from one excess Gibbs energy, integrating one
    reproduces the other, so any visible gap in a figure is the model's
    inconsistency and not the method's.
    """
    from thermotfm.eval.consistency import gibbs_duhem_implied_ln_gamma2

    # Two-suffix Margules: ln g1 = A x2^2, ln g2 = A x1^2 — exact by
    # construction, and the simplest pair that is not symmetric in x.
    A = 0.9
    x = np.linspace(0.005, 0.995, 401)
    g1, g2 = A * (1 - x) ** 2, A * x**2
    xi, implied = gibbs_duhem_implied_ln_gamma2(x, g1)
    anchored = g2[x <= 0.9] - g2[x <= 0.9][0]
    assert np.max(np.abs(implied - anchored)) < 2e-3


def test_the_metric_and_the_plottable_curve_are_one_implementation():
    """The figure must not be able to drift from the published residual.

    `gibbs_duhem_integral_mismatch` now calls the helper rather than repeating
    its three lines, so this asserts the identity directly: the RMS of the gap
    the helper exposes equals the RMS the metric reports.
    """
    from thermotfm.eval.consistency import (
        gibbs_duhem_implied_ln_gamma2,
        gibbs_duhem_integral_mismatch,
    )

    rng = np.random.default_rng(0)
    x = np.linspace(0.005, 0.995, 201)
    g1 = 0.8 * (1 - x) ** 2 + 0.05 * rng.standard_normal(x.size)
    g2 = 0.8 * x**2 + 0.05 * rng.standard_normal(x.size)

    xi, implied = gibbs_duhem_implied_ln_gamma2(x, g1)
    mask = x <= 0.9
    by_hand = float(np.sqrt(np.mean((implied - (g2[mask] - g2[mask][0])) ** 2)))
    reported = gibbs_duhem_integral_mismatch(x, g1, g2)["gd_integral_mismatch"]
    assert by_hand == pytest.approx(reported, rel=1e-12)


def test_the_helper_stops_where_the_integrand_diverges():
    """`x_max` is load-bearing: -(x/(1-x)) blows up as x1 -> 1."""
    from thermotfm.eval.consistency import gibbs_duhem_implied_ln_gamma2

    x = np.linspace(0.005, 0.995, 201)
    g1 = 0.8 * (1 - x) ** 2
    xi, implied = gibbs_duhem_implied_ln_gamma2(x, g1)
    assert xi.max() <= 0.9
    assert xi.size == implied.size
    assert implied[0] == 0.0, "the curve is anchored at the first grid point"
