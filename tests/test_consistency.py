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
