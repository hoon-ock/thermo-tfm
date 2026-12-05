"""Contract tests for the frozen Tier 1 TFMs and the XGBoost baseline.

Every method in a result table must satisfy the same contract, so these are
written once and parametrised rather than per model -- a model that needs its
own test is a model the evaluation runner would need its own branch for.

Each test skips when its package is absent, so the default suite still runs in
the `thermo-tfm` environment. They are marked ``slow`` because they load real
checkpoints; run them with `-m slow` in `thermo-tfm-frozen`.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from thermotfm.models.base import TFMRegressor
from thermotfm.models.distributions import PredictiveDist
from thermotfm.models.frozen.base import QUANTILE_GRID, as_rows_by_levels, widened_to_floor
from thermotfm.models.registry import build_method
from thermotfm.utils.seeding import rng_for

#: method type -> the package it needs.
FROZEN = {
    "tabpfn": "tabpfn",
    "tabicl": "tabicl",
    "causilo": "causilo",
    "tabdpt": "tabdpt",
    "xgboost": "xgboost",
}


def _build(kind: str) -> TFMRegressor:
    if importlib.util.find_spec(FROZEN[kind]) is None:
        pytest.skip(f"{FROZEN[kind]} not installed")
    _, factory = build_method({"type": kind, "name": kind})
    return factory(0)


def _toy_context(n_ctx: int = 40, n_qry: int = 12, n_features: int = 2):
    """A smooth, noisy curve -- the shape of a Framing A table."""
    rng = rng_for(0, "test/frozen-contract")
    X = rng.uniform(0.0, 1.0, size=(n_ctx + n_qry, n_features))
    y = 1.3 * X[:, 0] * (1.0 - X[:, 0]) + 0.02 * rng.normal(size=len(X))
    return X[:n_ctx], y[:n_ctx], X[n_ctx:], y[n_ctx:]


# --------------------------------------------------------------------------- #
# Shape shims -- no package needed
# --------------------------------------------------------------------------- #


def test_as_rows_by_levels_accepts_both_orientations() -> None:
    q = np.arange(6, dtype=float).reshape(2, 3)
    assert as_rows_by_levels(q, 2, 3).shape == (2, 3)
    assert np.array_equal(as_rows_by_levels(q.T, 2, 3), q)


def test_as_rows_by_levels_rejects_an_unexpected_shape() -> None:
    with pytest.raises(ValueError):
        as_rows_by_levels(np.zeros((4, 5)), 2, 3)


def test_widening_preserves_shape_and_mean() -> None:
    """The sigma floor must not quietly symmetrise a skewed distribution."""
    from thermotfm.models.distributions import QuantileDist

    levels = np.array([0.1, 0.5, 0.9])
    skewed = np.array([[0.0, 0.001, 0.01]])  # right-skewed and far too narrow
    dist = QuantileDist(levels, skewed)
    wide = widened_to_floor(dist, 0.5)
    assert wide.std[0] >= 0.5 * 0.99
    assert wide.mean[0] == pytest.approx(dist.mean[0], abs=1e-9)
    # Skew direction survives the stretch.
    before = (skewed[0, 2] - skewed[0, 1]) / (skewed[0, 1] - skewed[0, 0])
    after = (wide.values[0, 2] - wide.values[0, 1]) / (wide.values[0, 1] - wide.values[0, 0])
    assert after == pytest.approx(before, rel=1e-6)


def test_quantile_grid_is_usable_for_both_metrics() -> None:
    """Dense enough for NLL, and straddling the 90% interval gate G4 uses."""
    assert QUANTILE_GRID.size >= 15
    assert QUANTILE_GRID[0] <= 0.05 and QUANTILE_GRID[-1] >= 0.95
    assert np.all(np.diff(QUANTILE_GRID) > 0)


# --------------------------------------------------------------------------- #
# Import hygiene
# --------------------------------------------------------------------------- #


def test_wrapper_module_does_not_shadow_the_package() -> None:
    """``thermotfm.models.frozen.tabpfn`` must not intercept ``import tabpfn``.

    Python 3 resolves imports absolutely so this holds, but a module named
    after the package it wraps is exactly the kind of thing that is assumed
    rather than checked.
    """
    if importlib.util.find_spec("tabpfn") is None:
        pytest.skip("tabpfn not installed")
    import tabpfn

    import thermotfm.models.frozen.tabpfn as wrapper

    assert tabpfn is not wrapper
    assert hasattr(tabpfn, "TabPFNRegressor")
    assert wrapper.TabPFNFrozenRegressor.package == "tabpfn"


# --------------------------------------------------------------------------- #
# The contract itself
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(FROZEN))
def test_predict_dist_satisfies_the_contract(kind: str) -> None:
    model = _build(kind)
    X_ctx, y_ctx, X_qry, _ = _toy_context()

    assert model.fit(X_ctx, y_ctx) is model
    dist = model.predict_dist(X_qry)

    assert isinstance(dist, PredictiveDist)
    assert len(dist) == len(X_qry)
    assert np.isfinite(dist.mean).all()
    assert np.isfinite(dist.std).all() and np.all(dist.std > 0)
    assert np.isfinite(dist.log_prob(dist.mean)).all()
    # predict() must agree with the distribution it summarises.
    assert np.allclose(model.predict(X_qry), dist.mean)


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(FROZEN))
def test_quantiles_are_ordered(kind: str) -> None:
    model = _build(kind)
    X_ctx, y_ctx, X_qry, _ = _toy_context()
    dist = model.fit(X_ctx, y_ctx).predict_dist(X_qry)
    lo, hi = dist.interval(0.90)
    assert np.all(lo <= dist.quantile(0.5))
    assert np.all(dist.quantile(0.5) <= hi)


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(FROZEN))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_survives_a_tiny_context(kind: str, k: int) -> None:
    """k = 1, 2, 3 are evaluated tasks, so they cannot be allowed to fail.

    Stage 1 lost a full pretraining run to a one-row context producing NaN, so
    this is checked for every method rather than assumed.
    """
    model = _build(kind)
    X_ctx, y_ctx, X_qry, _ = _toy_context()
    dist = model.fit(X_ctx[:k], y_ctx[:k]).predict_dist(X_qry)
    assert np.isfinite(dist.mean).all()
    assert np.isfinite(dist.std).all() and np.all(dist.std > 0)


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(FROZEN))
def test_a_constant_context_does_not_claim_certainty(kind: str) -> None:
    """Every target identical: the honest answer is wide, not infinitely sharp."""
    model = _build(kind)
    X_ctx, _, X_qry, _ = _toy_context()
    dist = model.fit(X_ctx, np.full(len(X_ctx), 0.7)).predict_dist(X_qry)
    assert np.isfinite(dist.mean).all()
    assert np.all(dist.std > 1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(FROZEN))
def test_factory_caches_per_seed(kind: str) -> None:
    """Rebuilding thousands of times would dominate the S2.4 sweep."""
    if importlib.util.find_spec(FROZEN[kind]) is None:
        pytest.skip(f"{FROZEN[kind]} not installed")
    _, factory = build_method({"type": kind, "name": kind})
    if kind == "xgboost":
        pytest.skip("baselines are cheap to construct and are not cached")
    assert factory(0) is factory(0)
    assert factory(0) is not factory(1)


# --------------------------------------------------------------------------- #
# UNIFAC's component resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "identifier, cas",
    [
        ("c1ccccc1", "71-43-2"),       # aromatic SMILES: the form that failed
        ("Cc1ccccc1", "108-88-3"),
        ("ClC(Cl)Cl", "67-66-3"),
        ("CCC(C)=O", "78-93-3"),
        ("CCO", "64-17-5"),
        ("ethanol", "64-17-5"),        # Framing A still identifies by name
    ],
)
def test_unifac_resolves_aromatic_smiles(identifier: str, cas: str) -> None:
    """The bug that under-served the physics baseline, pinned.

    `chemicals` does not accept `SMILES=c1ccccc1`, and that was the only form
    tried. On D2 it resolved 50% of molecules, and the S2.4 log reported the
    shortfall as UNIFAC lacking group assignments -- a claim about UNIFAC's
    coverage rather than about a lookup. With the Kekulé and InChI forms, 95%
    resolve.
    """
    pytest.importorskip("chemicals")
    pytest.importorskip("rdkit")
    from thermotfm.models.baselines.unifac import _to_cas

    assert _to_cas(identifier) == cas


def test_unifac_still_refuses_a_non_molecule() -> None:
    """Broadening the search must not make it guess."""
    pytest.importorskip("chemicals")
    from thermotfm.models.baselines.unifac import UNIFACUnavailable, _to_cas

    with pytest.raises(UNIFACUnavailable):
        _to_cas("not-a-molecule")
