"""Model-wrapper tests.

Every method in the project goes through :class:`TFMRegressor`, so these tests
cover the interface contract once and apply it to all of them.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor
from thermotfm.models.baselines.constant import ConstantRegressor
from thermotfm.models.baselines.gp import GPRegressor
from thermotfm.models.baselines.nrtl_fit import NRTLFitRegressor
from thermotfm.models.baselines.unifac import UNIFACRegressor
from thermotfm.models.toy_tfm import NanoTabPFNRegressor
from thermotfm.utils.seeding import rng_for

SMALL_ARCH = {
    "embedding_size": 32,
    "num_attention_heads": 4,
    "mlp_hidden_size": 64,
    "num_layers": 2,
}


def _toy(head="riemann") -> NanoTabPFNRegressor:
    spec = {"name": head, "n_bins": 32} if head == "riemann" else {"name": head}
    return NanoTabPFNRegressor.build(SMALL_ARCH, spec, device="cpu", name=f"toy_{head}")


def all_methods() -> list[TFMRegressor]:
    return [
        _toy("riemann"),
        _toy("gaussian"),
        NRTLFitRegressor(),
        GPRegressor(),
        ConstantRegressor(),
    ]


def _data(n: int = 40):
    rng = rng_for(0, "test/models")
    T = rng.choice([300.0, 340.0, 380.0], size=n)
    x1 = rng.uniform(0.02, 0.98, size=n)
    X = np.column_stack([T, x1])
    y = 1.2 * (1 - x1) ** 2 * (1 + 200.0 / T) + rng.normal(0, 0.01, n)
    return X, y


@pytest.mark.parametrize("model", all_methods(), ids=lambda m: m.name)
def test_interface_contract(model: TFMRegressor) -> None:
    X, y = _data()
    assert model.fit(X[:30], y[:30]) is model, "fit must return self"
    dist = model.predict_dist(X[30:])

    assert dist.mean.shape == (10,)
    assert dist.std.shape == (10,)
    assert np.all(np.isfinite(dist.mean)) and np.all(np.isfinite(dist.std))
    assert np.all(dist.std > 0)
    np.testing.assert_allclose(model.predict(X[30:]), dist.mean)

    lower, upper = dist.interval(0.90)
    assert np.all(upper > lower)
    assert np.all(np.isfinite(dist.log_prob(y[30:])))
    # Quantiles must be monotone in the level.
    assert np.all(dist.quantile(0.1) <= dist.quantile(0.5))
    assert np.all(dist.quantile(0.5) <= dist.quantile(0.9))


@pytest.mark.parametrize("model", all_methods(), ids=lambda m: m.name)
@pytest.mark.parametrize("k", [1, 2, 3, 5, 10])
def test_small_context_is_supported(model: TFMRegressor, k: int) -> None:
    """k = 1..10 is the k-shot task, so every method must survive it."""
    X, y = _data()
    dist = model.fit(X[:k], y[:k]).predict_dist(X[30:])
    assert np.all(np.isfinite(dist.mean)), f"{model.name} produced non-finite means at k={k}"
    assert np.all(dist.std > 0), f"{model.name} claimed zero uncertainty at k={k}"


@pytest.mark.parametrize("model", all_methods(), ids=lambda m: m.name)
def test_rejects_mismatched_shapes(model: TFMRegressor) -> None:
    X, y = _data()
    with pytest.raises(ValueError):
        model.fit(X[:10], y[:9])
    with pytest.raises(ValueError):
        model.fit(X[:0], y[:0])


@pytest.mark.parametrize(
    "model", [NRTLFitRegressor(), GPRegressor()], ids=lambda m: m.name
)
def test_residual_based_sigma_respects_the_measurement_floor(model: TFMRegressor) -> None:
    """A saturated fit must not claim more certainty than the measurement allows."""
    X, y = _data()
    # Noise-free, perfectly fittable data drives residuals to ~0.
    y_clean = 1.2 * (1 - X[:, 1]) ** 2 * (1 + 200.0 / X[:, 0])
    dist = model.fit(X[:30], y_clean[:30]).predict_dist(X[30:])
    assert np.all(dist.std >= MEASUREMENT_SIGMA_FLOOR * 0.999)


def test_nrtl_fit_chooses_its_form_by_what_the_context_supports() -> None:
    X, y = _data(40)
    assert NRTLFitRegressor().fit(X[:1], y[:1]).form == "symmetric"
    assert NRTLFitRegressor().fit(X[:3], y[:3]).form == "constant"
    assert NRTLFitRegressor().fit(X, y).form == "temperature"
    # A single temperature cannot support the T-dependent form however many rows.
    isothermal = X.copy()
    isothermal[:, 0] = 330.0
    assert NRTLFitRegressor().fit(isothermal, y).form == "constant"


def test_nrtl_fit_recovers_parameters_it_generated() -> None:
    """The baseline must actually be able to fit NRTL data."""
    from thermotfm.generators import nrtl
    from thermotfm.generators.base import GeneratorConfig

    table = nrtl.generate_table(
        rng_for(1, "test/recover"),
        GeneratorConfig(n_rows=60, n_temperatures=(3, 3), noise=False),
        "sys",
    )
    from thermotfm.tasks.featurize import DEFAULT_FEATURIZER

    X, y = DEFAULT_FEATURIZER.transform(table)
    pred = NRTLFitRegressor().fit(X, y).predict(X)
    assert np.mean(np.abs(pred - y)) < 0.01


def test_toy_tfm_is_invariant_to_context_row_order() -> None:
    X, y = _data()
    model = _toy()
    a = model.fit(X[:30], y[:30]).predict_dist(X[30:]).mean
    perm = rng_for(2, "perm").permutation(30)
    b = model.fit(X[:30][perm], y[:30][perm]).predict_dist(X[30:]).mean
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("head", ["riemann", "gaussian"])
def test_toy_tfm_checkpoint_round_trip(head: str, tmp_path) -> None:
    X, y = _data()
    model = _toy(head)
    before = model.fit(X[:30], y[:30]).predict_dist(X[30:]).mean
    model.save(tmp_path / "m.pt")

    restored = NanoTabPFNRegressor.load(tmp_path / "m.pt", device="cpu")
    after = restored.fit(X[:30], y[:30]).predict_dist(X[30:]).mean
    np.testing.assert_allclose(before, after, rtol=0, atol=0)
    assert restored.head.config() == model.head.config()


def test_toy_tfm_rejects_a_feature_count_mismatch() -> None:
    X, y = _data()
    model = _toy().fit(X[:20], y[:20])
    with pytest.raises(ValueError):
        model.predict_dist(np.zeros((5, 3)))


def test_unifac_is_an_explicit_stub_not_a_silent_failure() -> None:
    with pytest.raises(NotImplementedError, match="functional-group"):
        UNIFACRegressor().fit(np.zeros((2, 2)), np.zeros(2))
