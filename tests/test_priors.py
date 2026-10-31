"""Prior tests.

The Stage 1 claim is a comparison between two pretrained models, so the
properties that make that comparison *controlled* are the ones worth testing:
both priors must agree on table shape, context size, standardisation and row
ordering, and differ only in the data-generating process.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from thermotfm.config import controlled_diff, load_config
from thermotfm.train.build import build_prior
from thermotfm.train.general_prior import GeneralPriorConfig, sample_random_mlp_table
from thermotfm.train.priors import TableSpec, standardize_with_context
from thermotfm.utils.seeding import rng_for

SPEC = TableSpec(n_rows=(40, 120))
PRIOR_CONFIGS = ["configs/prior/thermo_acm.yaml", "configs/prior/general_mlp.yaml"]


def make_prior(path: str, *, steps: int = 6, batch: int = 8, seed: int = 0):
    return build_prior(
        load_config(path).to_dict(), SPEC, batch_size=batch, num_steps=steps, seed=seed
    )


@pytest.mark.parametrize("path", PRIOR_CONFIGS)
def test_batch_contract_matches_nanotabpfn(path: str) -> None:
    """Shapes and types the vendored training forward pass requires."""
    prior = make_prior(path)
    for batch in prior:
        x, y, split = batch["x"], batch["y"], batch["train_test_split_index"]
        assert x.ndim == 3 and y.ndim == 2
        assert x.shape[0] == y.shape[0] == 8
        assert x.shape[1] == y.shape[1]
        assert x.shape[2] == SPEC.n_features
        assert isinstance(split, int)
        assert 1 <= split < x.shape[1]
        assert torch.isfinite(x).all() and torch.isfinite(y).all()


@pytest.mark.parametrize("path", PRIOR_CONFIGS)
def test_targets_are_standardized_with_context_statistics(path: str) -> None:
    for batch in make_prior(path):
        ctx = batch["y"][:, : batch["train_test_split_index"]]
        np.testing.assert_allclose(ctx.mean(dim=1).numpy(), 0.0, atol=1e-4)
        # correction=0 to match numpy's population std used by the loader.
        np.testing.assert_allclose(ctx.std(dim=1, correction=0).numpy(), 1.0, atol=1e-4)


@pytest.mark.parametrize("path", PRIOR_CONFIGS)
def test_priors_are_deterministic_given_a_seed(path: str) -> None:
    a = list(make_prior(path, seed=3))
    b = list(make_prior(path, seed=3))
    for ba, bb in zip(a, b, strict=True):
        torch.testing.assert_close(ba["x"], bb["x"])
        torch.testing.assert_close(ba["y"], bb["y"])
        assert ba["train_test_split_index"] == bb["train_test_split_index"]


def test_both_priors_produce_identical_table_shapes() -> None:
    """The controlled comparison depends on this, so it is asserted, not assumed."""
    thermo = list(make_prior(PRIOR_CONFIGS[0], seed=5))
    general = list(make_prior(PRIOR_CONFIGS[1], seed=5))
    for t, g in zip(thermo, general, strict=True):
        assert t["x"].shape == g["x"].shape
        assert t["y"].shape == g["y"].shape
        assert t["train_test_split_index"] == g["train_test_split_index"]


def test_rows_are_shuffled_so_context_is_not_a_structured_subset() -> None:
    """Generators emit rows sorted by temperature.

    Without shuffling, the first ``context_size`` rows would always be the
    coldest ones and every pretraining batch would secretly be a temperature
    extrapolation task.
    """
    prior = make_prior(PRIOR_CONFIGS[0], steps=8, batch=8)
    temperature_is_sorted = []
    for batch in prior:
        for b in range(batch["x"].shape[0]):
            T = batch["x"][b, :, 0].numpy()
            # Isothermal tables are trivially "sorted" and say nothing here.
            if np.unique(T).size < 2:
                continue
            temperature_is_sorted.append(bool(np.all(np.diff(T) >= 0)))
    assert len(temperature_is_sorted) > 20
    assert np.mean(temperature_is_sorted) < 0.05, "rows still look temperature-ordered"


@pytest.mark.parametrize("path", PRIOR_CONFIGS)
def test_sanity_filter_keeps_targets_in_range(path: str) -> None:
    prior = make_prior(path, steps=20, batch=8)
    worst = 0.0
    for batch in prior:
        worst = max(worst, float(batch["y"].abs().max()))
    assert worst <= SPEC.max_abs_standardized_target
    assert prior.resample_rate < 0.25, f"filter rejecting too much: {prior.resample_rate:.3f}"


def test_standardize_with_context_ignores_query_rows() -> None:
    """Query values must not influence the transform, or the answer leaks."""
    y = np.array([[0.0, 1.0, 2.0, 1000.0]])
    out = standardize_with_context(y, context_size=3)
    np.testing.assert_allclose(out[0, :3].mean(), 0.0, atol=1e-12)
    # Only the query entry is affected by its own large value.
    assert out[0, 3] > 100


def test_standardize_handles_a_constant_context() -> None:
    out = standardize_with_context(np.array([[2.0, 2.0, 2.0, 5.0]]), context_size=3)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[0, :3], 0.0)


def test_general_prior_reproduces_the_quantized_feature_quirk() -> None:
    """Matched to the thermo prior's discrete temperature levels on purpose."""
    cfg = GeneralPriorConfig(quantize_prob=1.0, quantize_levels=(1, 5))
    for seed in range(20):
        X, _ = sample_random_mlp_table(rng_for(seed, "q"), 60, 2, cfg)
        assert np.unique(X[:, 0]).size <= 5


def test_pretraining_configs_differ_only_in_the_prior() -> None:
    a = load_config("configs/pretrain/toy_thermo.yaml")
    b = load_config("configs/pretrain/toy_general.yaml")
    assert controlled_diff(a, b, allowed={"run_name", "prior_config"}) == {}


def test_prior_describe_is_json_serialisable() -> None:
    import json

    for path in PRIOR_CONFIGS:
        prior = make_prior(path, steps=1)
        list(prior)
        json.dumps(prior.describe())


def test_pretraining_actually_samples_the_k_shot_regime() -> None:
    """The configured TableSpec must produce contexts of 1, 2 and 3 points.

    Regression test for a silent failure: ``context_frac`` of 0.1 applied to
    at least 40 rows is already 4 context points, so ``min_context = 1`` never
    bound and the small-k regime was absent from pretraining entirely -- while
    the k-shot evaluation and gate G3 are built around exactly k <= 3. A model
    trained without this is being evaluated out of distribution at the one
    point the research question cares most about.
    """
    from thermotfm.train.priors import PriorLoader

    spec = TableSpec.from_mapping(
        load_config("configs/pretrain/_base.yaml").table_spec.to_dict()
    )
    rng = rng_for(0, PriorLoader.SHAPE_STREAM)
    sizes = np.array([spec.sample_shape(rng)[1] for _ in range(4000)])

    for k in (1, 2, 3, 5, 10):
        assert (sizes == k).sum() >= 20, f"context size {k} is nearly absent from pretraining"
    # Still mostly the ordinary regime: small contexts must not take over.
    assert 0.15 < np.mean(sizes <= 12) < 0.6


def test_small_context_regime_respects_its_bounds() -> None:
    spec = TableSpec(n_rows=(40, 200), small_context_prob=1.0, small_context_range=(1, 12))
    rng = rng_for(1, "shapes")
    sizes = np.array([spec.sample_shape(rng)[1] for _ in range(500)])
    assert sizes.min() == 1 and sizes.max() == 12


def test_both_arms_see_identical_context_sizes() -> None:
    """Shapes come from a shared stream, so the arms cannot diverge on them."""
    thermo = list(make_prior(PRIOR_CONFIGS[0], steps=12, seed=7))
    general = list(make_prior(PRIOR_CONFIGS[1], steps=12, seed=7))
    assert [b["train_test_split_index"] for b in thermo] == [
        b["train_test_split_index"] for b in general
    ]


def test_degenerate_context_sigma_is_shared_by_training_and_inference() -> None:
    """A mismatch here rescales every prediction made from a 1-row context.

    The prior loader standardises a degenerate context with
    DEGENERATE_CONTEXT_SIGMA; the wrapper must invert that transform with the
    same value, or the model's learned notion of "1 sigma" means something
    different at inference than it did in training.
    """
    from thermotfm.models.toy_tfm import NanoTabPFNRegressor
    from thermotfm.train.priors import DEGENERATE_CONTEXT_SIGMA

    model = NanoTabPFNRegressor.build(
        {"embedding_size": 16, "num_attention_heads": 2, "mlp_hidden_size": 32, "num_layers": 1},
        {"name": "riemann", "n_bins": 16},
        device="cpu",
    )
    assert model.default_sigma == DEGENERATE_CONTEXT_SIGMA

    base_cfg = load_config("configs/pretrain/_base.yaml")
    assert base_cfg.model.default_sigma == DEGENERATE_CONTEXT_SIGMA

    # A one-row context must reproduce the loader's transform exactly.
    model.fit(np.array([[300.0, 0.4]]), np.array([0.7]))
    assert model._sigma == DEGENERATE_CONTEXT_SIGMA
    assert model._mu == 0.7
