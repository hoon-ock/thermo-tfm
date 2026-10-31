"""Tests for predictive distributions and regression heads.

The Riemann ("bar") distribution is the default head and the basis of the G4
calibration gate, so its mean, std, density and quantiles are checked against
independent references rather than against itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from thermotfm.models.distributions import GaussianDist, RiemannDist
from thermotfm.models.heads import GaussianHead, RiemannHead, build_head
from thermotfm.utils.seeding import rng_for


def _gaussian_bar(n_bins: int = 64, half_width: float = 4.0, mu: float = 0.0, sigma: float = 1.0):
    """A bar distribution whose bin masses come from a true Gaussian."""
    edges_std = np.linspace(-half_width, half_width, n_bins + 1)
    from scipy.stats import norm

    cdf = norm.cdf(edges_std)
    probs = np.diff(cdf)[None, :]
    probs = probs / probs.sum()
    return RiemannDist(probs=probs, edges=mu + sigma * edges_std)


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
# RiemannDist
# --------------------------------------------------------------------------- #


def _density(d: RiemannDist, row: int = 0):
    """Scalar density callable for `quad` (numpy 2 forbids float() on an array)."""
    n = d.probs.shape[0]
    return lambda y: float(np.exp(d.log_prob(np.full(n, y))[row]))


def test_riemann_density_integrates_to_one() -> None:
    d = _gaussian_bar()
    f = _density(d)
    # Integrate bin by bin: the density is discontinuous at every edge, which
    # a single adaptive call cannot resolve reliably.
    pieces = [(-80.0, d.edges[1])]
    pieces += [(d.edges[i], d.edges[i + 1]) for i in range(1, d.probs.shape[1] - 1)]
    pieces += [(d.edges[-2], 80.0)]
    total = sum(quad(f, a, b, limit=200)[0] for a, b in pieces)
    assert total == pytest.approx(1.0, abs=1e-6)


def test_riemann_approximates_the_gaussian_it_was_built_from() -> None:
    d = _gaussian_bar(n_bins=128, mu=0.7, sigma=0.4)
    from scipy.stats import norm

    assert d.mean[0] == pytest.approx(0.7, abs=5e-3)
    assert d.std[0] == pytest.approx(0.4, abs=1e-2)
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        assert d.quantile(q)[0] == pytest.approx(norm.ppf(q, 0.7, 0.4), abs=1e-2)


def test_riemann_quantile_inverts_its_own_cdf() -> None:
    """quantile(q) must land where the empirical CDF of samples reaches q."""
    rng = rng_for(0, "test/riemann")
    probs = rng.dirichlet(np.ones(32) * 0.5, size=3)
    edges = np.linspace(-4, 4, 33)
    d = RiemannDist(probs, edges)

    for q in (0.05, 0.5, 0.9):
        y = d.quantile(q)
        for row in range(3):
            f = _density(d, row)
            cut = float(y[row])
            pieces = [(-80.0, min(edges[1], cut))]
            pieces += [
                (max(edges[i], -80.0), min(edges[i + 1], cut))
                for i in range(1, 31)
                if edges[i] < cut
            ]
            if cut > edges[-2]:
                pieces.append((edges[-2], cut))
            cdf = sum(quad(f, a, b, limit=200)[0] for a, b in pieces if b > a)
            assert cdf == pytest.approx(q, abs=1e-4)


def test_riemann_has_unbounded_support() -> None:
    """A target far outside the bin grid must still get finite log density."""
    d = _gaussian_bar()
    far = d.log_prob(np.array([25.0]))
    assert np.isfinite(far).all()
    assert far[0] < d.log_prob(np.array([0.0]))[0]


def test_riemann_can_be_bimodal_unlike_a_gaussian() -> None:
    """The reason this head is the default: it can represent what a Gaussian cannot."""
    probs = np.zeros((1, 32))
    probs[0, 4] = probs[0, 27] = 0.5
    d = RiemannDist(probs, np.linspace(-4, 4, 33))
    centre = float(np.exp(d.log_prob(np.array([d.mean[0]]))[0]))
    mode = float(np.exp(d.log_prob(np.array([d.quantile(0.25)[0]]))[0]))
    assert mode > 10 * centre, "density at the modes should dwarf the density at the mean"


def test_riemann_rejects_malformed_input() -> None:
    with pytest.raises(ValueError):
        RiemannDist(np.ones((2, 4)), np.linspace(0, 1, 4))  # wrong number of edges
    with pytest.raises(ValueError):
        RiemannDist(np.ones((2, 3)), np.array([0.0, 1.0, 0.5, 2.0]))  # non-ascending


# --------------------------------------------------------------------------- #
# Heads
# --------------------------------------------------------------------------- #


def test_gaussian_head_loss_is_minimised_at_the_truth() -> None:
    head = GaussianHead()
    y = torch.zeros(500)
    good = torch.stack([torch.zeros(500), torch.full((500,), 0.5)], dim=-1)
    bad = torch.stack([torch.full((500,), 2.0), torch.full((500,), 0.5)], dim=-1)
    assert head.loss(good, y).item() < head.loss(bad, y).item()


def test_riemann_head_bin_index_covers_the_grid() -> None:
    head = RiemannHead(n_bins=8, half_width=4.0)
    y = torch.tensor([-100.0, -3.9, -0.1, 0.1, 3.9, 100.0])
    idx = head.bin_index(y)
    assert idx.min().item() == 0 and idx.max().item() == 7
    # Targets beyond the grid clamp into the tail bins rather than erroring.
    assert idx[0].item() == 0 and idx[-1].item() == 7


def test_riemann_head_recovers_a_known_distribution() -> None:
    """Training the head's logits on samples should reproduce their distribution."""
    rng = rng_for(1, "test/head")
    samples = torch.tensor(rng.normal(0.5, 0.3, size=4000), dtype=torch.float32)
    head = RiemannHead(n_bins=64)
    logits = torch.zeros(1, 64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.1)
    # Needs ~1000 steps from a uniform init: residual probability in the far
    # bins inflates the predictive std until cross-entropy has drained it.
    for _ in range(1500):
        opt.zero_grad()
        head.loss(logits.expand(4000, 64), samples).backward()
        opt.step()

    d = head.to_dist(logits.detach(), mu=0.0, sigma_ctx=1.0)
    assert d.mean[0] == pytest.approx(0.5, abs=0.03)
    assert d.std[0] == pytest.approx(0.3, abs=0.03)


def test_head_standardisation_round_trip() -> None:
    """to_dist must undo the context z-scoring exactly."""
    head = RiemannHead(n_bins=32)
    logits = torch.zeros(5, 32)
    mu, sigma = -1.25, 0.4
    d = head.to_dist(logits, mu=mu, sigma_ctx=sigma)
    # Uniform logits -> uniform over the grid -> mean at mu, span scaled by sigma.
    np.testing.assert_allclose(d.mean, np.full(5, mu), atol=1e-6)
    assert d.edges[0] == pytest.approx(mu - sigma * head.half_width)
    assert d.edges[-1] == pytest.approx(mu + sigma * head.half_width)


def test_build_head_from_config() -> None:
    assert isinstance(build_head(None), RiemannHead)
    assert isinstance(build_head("gaussian"), GaussianHead)
    h = build_head({"name": "riemann", "n_bins": 16})
    assert isinstance(h, RiemannHead) and h.num_outputs == 16
    with pytest.raises(KeyError):
        build_head({"name": "nope"})
