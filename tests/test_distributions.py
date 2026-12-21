"""Tests for the predictive distributions the methods return."""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.models.distributions import GaussianDist, QuantileDist
from thermotfm.utils.seeding import rng_for


# --------------------------------------------------------------------------- #
# GaussianDist
# --------------------------------------------------------------------------- #


def test_gaussian_dist_matches_scipy() -> None:
    from scipy.stats import norm

    mean = np.array([0.0, 1.5, -2.0])
    std = np.array([1.0, 0.3, 2.0])
    d = GaussianDist(mean, std)
    y = np.array([0.2, 1.0, -1.0])

    np.testing.assert_allclose(d.log_prob(y), norm.logpdf(y, mean, std), rtol=1e-12)
    np.testing.assert_allclose(d.quantile(0.95), norm.ppf(0.95, mean, std), rtol=1e-10)
    lo, hi = d.interval(0.90)
    np.testing.assert_allclose(hi - lo, 2 * norm.ppf(0.95) * std, rtol=1e-10)


# --------------------------------------------------------------------------- #
# QuantileDist -- the reconstruction every frozen Tier 1 TFM goes through
# --------------------------------------------------------------------------- #

#: The grid the frozen wrappers query with. Dense enough that the
#: piecewise-constant density resolves NLL, and reaching 0.01/0.99 so the
#: exponential tails carry only 2% of the mass between them.
GRID = np.concatenate([[0.01, 0.025], np.arange(0.05, 0.96, 0.05), [0.975, 0.99]])


def _gaussian_quantile_dist(mu: np.ndarray, sd: np.ndarray) -> QuantileDist:
    """A QuantileDist that knows a Gaussian only through its quantiles."""
    from scipy.stats import norm

    return QuantileDist(GRID, mu[:, None] + sd[:, None] * norm.ppf(GRID)[None, :])


def test_quantile_dist_recovers_the_gaussian_it_was_built_from() -> None:
    mu, sd = np.array([0.3, -1.2, 2.0]), np.array([0.5, 1.0, 0.2])
    d = _gaussian_quantile_dist(mu, sd)
    # The mean is exact: it is a linear functional of the quantile function.
    assert np.allclose(d.mean, mu, atol=1e-9)
    # The std is slightly high -- a piecewise-linear CDF plus exponential tails
    # is more dispersed than the Gaussian it interpolates.
    assert np.allclose(d.std, sd, rtol=0.03)


def test_quantile_dist_reproduces_its_own_knots_exactly() -> None:
    from scipy.stats import norm

    mu, sd = np.array([0.0, 1.5]), np.array([1.0, 0.4])
    d = _gaussian_quantile_dist(mu, sd)
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        assert np.allclose(d.quantile(q), mu + sd * norm.ppf(q), atol=1e-9)


def test_quantile_dist_density_integrates_to_one() -> None:
    """The property that makes NLL meaningful; tails included."""
    d = _gaussian_quantile_dist(np.array([0.3]), np.array([0.7]))
    lo, hi = d.quantile(1e-9)[0], d.quantile(1 - 1e-9)[0]
    grid = np.linspace(lo, hi, 200_001)
    density = np.exp(np.array([d.log_prob(np.array([g]))[0] for g in grid]))
    assert np.trapezoid(density, grid) == pytest.approx(1.0, abs=2e-3)


def test_quantile_dist_interval_has_nominal_coverage() -> None:
    """Gate G4 is stated in these terms, so it is checked directly."""
    mu, sd = np.array([0.3, -1.2, 2.0]), np.array([0.5, 1.0, 0.2])
    d = _gaussian_quantile_dist(mu, sd)
    draws = rng_for(0, "test/quantile-coverage").normal(mu, sd, size=(40_000, 3))
    lo, hi = d.interval(0.90)
    coverage = ((draws >= lo) & (draws <= hi)).mean(axis=0)
    assert np.all(np.abs(coverage - 0.90) < 0.01)


def test_quantile_dist_tails_are_not_lighter_than_the_gaussian() -> None:
    """The reason the tail scale is fitted to two knots, not to one density.

    Matching the adjacent segment's mean density made the tail decay too fast
    and put 4 sigma a full nat too far out, which NLL would have charged for.
    Being slightly *heavy* out there is the safe direction.
    """
    from scipy.stats import norm

    mu, sd = np.array([0.0, 1.0]), np.array([1.0, 0.5])
    d = _gaussian_quantile_dist(mu, sd)
    far = mu + 4.0 * sd
    assert np.all(d.log_prob(far) > norm.logpdf(far, mu, sd))


def test_quantile_dist_repairs_crossed_quantiles() -> None:
    """Models that estimate each level separately can emit crossings.

    A crossed row would give a negative segment width and hence a negative
    density, so it is sorted rather than trusted.
    """
    levels = np.array([0.1, 0.5, 0.9])
    d = QuantileDist(levels, np.array([[1.0, 0.0, 2.0]]))  # middle knot crossed
    assert np.all(np.diff(d.values, axis=1) >= 0)
    assert np.isfinite(d.log_prob(np.array([0.5]))).all()
    assert d.quantile(0.5) == pytest.approx(1.0)


def test_quantile_dist_survives_a_degenerate_row() -> None:
    """All quantiles equal -- what a saturated model returns on a 1-row context."""
    d = QuantileDist(np.array([0.1, 0.5, 0.9]), np.full((1, 3), 2.0))
    assert np.isfinite(d.mean).all() and np.isfinite(d.std).all()
    assert np.isfinite(d.log_prob(np.array([2.0]))).all()


@pytest.mark.parametrize(
    "levels, values",
    [
        (np.array([0.5]), np.array([[1.0]])),                 # one level
        (np.array([0.5, 0.1]), np.array([[1.0, 2.0]])),       # not ascending
        (np.array([0.0, 0.5]), np.array([[1.0, 2.0]])),       # level at 0
        (np.array([0.1, 0.9]), np.array([[1.0, 2.0, 3.0]])),  # shape mismatch
    ],
)
def test_quantile_dist_rejects_malformed_input(levels, values) -> None:
    with pytest.raises(ValueError):
        QuantileDist(levels, values)
