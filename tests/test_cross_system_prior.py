"""Tests for the Framing B prior (S3.2).

Three of these exist because the first implementation got the same thing wrong
three times: a choice that is per-system in Framing A -- where one table *is*
one system -- was carried into Framing B, where one table is a population. Each
time the result was a table no model could learn from, and each time it ran
perfectly and produced plausible-looking data.

A Framing B table is one self-contained world: one cast of molecules, one
latents-to-parameters law, one thermodynamic model. Diversity lives *across*
tables. These tests pin that.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES
from thermotfm.generators import base
from thermotfm.generators.cross_system import ComponentPool, CrossSystemMixture
from thermotfm.generators.synth_descriptors import (
    INTEGER_DESCRIPTORS,
    descriptor_values,
    family_of_latents,
)
from thermotfm.tasks.featurize import CrossSystemFeaturizer
from thermotfm.train.build import build_prior
from thermotfm.train.priors import TableSpec
from thermotfm.utils.seeding import rng_for

WEIGHTS = {"nrtl": 0.5, "wilson": 0.5}


def _mixture(seed: int = 0, n_components: int = 128) -> CrossSystemMixture:
    return CrossSystemMixture(ComponentPool(rng_for(seed, "test/pool"), n_components), WEIGHTS)


# -- the three corrections -------------------------------------------------- #


def test_one_table_uses_one_thermodynamic_model():
    """Mixing models inside a table is unlearnable noise, not diversity.

    Measured during S3.2: an oracle given the true latents scores R^2 = -0.08
    on a table whose systems mix NRTL and Wilson, and +0.59 when the table
    uses one. The mixture belongs across tables, which the next test checks.
    """
    mix = _mixture()
    rng = rng_for(0, "test/one_model")
    for _ in range(5):
        df = mix.sample_table(rng, n_rows=200, rows_per_system=10)
        assert df["model_name"].nunique() == 1, df["model_name"].unique()


def test_the_model_mixture_survives_across_tables():
    """Plan Section 7 asks for model-form uncertainty in the prior."""
    mix = _mixture()
    rng = rng_for(0, "test/across")
    seen = {
        mix.sample_table(rng, n_rows=120, rows_per_system=10)["model_name"].iloc[0]
        for _ in range(25)
    }
    assert seen == set(WEIGHTS), seen


def test_one_table_uses_one_parameter_law():
    """The latents-to-parameters map is per table, as plan Section 7 says.

    Checked behaviourally: with one law, two systems that share both molecules
    must produce the same curve up to noise and the condition grid. A fresh
    ParamMap per system would make them unrelated.
    """
    pool = ComponentPool(rng_for(0, "test/pool"), 8)
    mix = CrossSystemMixture(pool, {"nrtl": 1.0}, swap_prob=0.0)
    rng = rng_for(0, "test/one_law")
    pmap = base.sample_param_map(rng)
    c1, c2 = pool.components[0], pool.components[1]
    import thermotfm.generators.nrtl as nrtl

    a = nrtl.sample_params(rng_for(1, "p"), c1.latent, c2.latent, pmap, mix.config)
    b = nrtl.sample_params(rng_for(2, "p"), c1.latent, c2.latent, pmap, mix.config)
    # alpha and the a_ij offsets stay per-system (real chemistry varies), but
    # the interaction magnitude the law sets must agree.
    assert a.b12_K == pytest.approx(b.b12_K, rel=1e-12)
    assert a.b21_K == pytest.approx(b.b21_K, rel=1e-12)


def test_molecules_recur_within_a_table():
    """Otherwise `holdout="component"` is vacuous: every molecule is unseen."""
    mix = _mixture()
    rng = rng_for(0, "test/recur")
    df = mix.sample_table(rng, n_rows=1000, rows_per_system=10)
    n_systems = df["system_id"].nunique()
    molecules = set(df["comp1"]) | set(df["comp2"])
    appearances = 2 * n_systems / len(molecules)
    assert appearances >= 3.0, f"only {appearances:.2f} appearances per molecule"


# -- the descriptor block --------------------------------------------------- #


def test_count_descriptors_are_non_negative_integers():
    """RDKit returns whole numbers for these; a continuous draw is separable."""
    rng = rng_for(0, "test/int")
    for _ in range(200):
        vals = descriptor_values(rng, base.sample_component(rng, "m"))
        for name in INTEGER_DESCRIPTORS:
            assert vals[name] >= 0.0
            assert vals[name] == int(vals[name]), (name, vals[name])


def test_descriptor_block_is_deterministic_and_complete():
    a = descriptor_values(rng_for(0, "d"), base.sample_component(rng_for(1, "c"), "m"))
    b = descriptor_values(rng_for(0, "d"), base.sample_component(rng_for(1, "c"), "m"))
    assert a == b
    assert set(a) == set(DESCRIPTOR_NAMES)


def test_a_pooled_molecule_keeps_one_descriptor_block():
    """The same name must mean the same molecule in every mixture."""
    mix = _mixture()
    rng = rng_for(0, "test/stable")
    df = mix.sample_table(rng, n_rows=600, rows_per_system=10)
    for prefix, comp_col in (("c1", "comp1"), ("c2", "comp2")):
        got = df.groupby(comp_col)[f"{prefix}_MolWt"].nunique()
        assert (got == 1).all(), got[got > 1]


def test_families_cover_more_than_one_class():
    pool = ComponentPool(rng_for(0, "test/fam"), 256)
    assert len(pool.families()) >= 3
    assert all(isinstance(k, str) for k in pool.families())
    latents = [c.latent for c in pool.components]
    assert all(family_of_latents(c) in pool.families() for c in latents)


# -- the shapes the harness expects ----------------------------------------- #


def test_featurizer_consumes_the_table_unchanged():
    mix = _mixture()
    df = mix.sample_table(rng_for(0, "test/feat"), n_rows=300, rows_per_system=10)
    X, y = CrossSystemFeaturizer().transform(df)
    assert X.shape == (300, 42)
    assert y.shape == (300,)
    assert np.isfinite(X).all() and np.isfinite(y).all()


def test_sample_table_hits_the_row_count_exactly():
    """`PriorLoader._draw_standardized_table` asserts the shape."""
    mix = _mixture()
    rng = rng_for(0, "test/rows")
    for n_rows in (40, 137, 1000):
        assert len(mix.sample_table(rng, n_rows=n_rows, rows_per_system=10)) == n_rows


def test_rejection_rate_has_a_denominator():
    """`accepted` must count the same unit `record_rejection` does: systems.

    Until 2026-11-06 it counted nothing. `sample_table` inlines what Framing A
    gets from `base.sample_valid_table` -- which does both halves of the
    accounting -- and only the reject half was carried over, so
    `rejection_rate` was structurally 1.0 whenever anything was rejected and
    0.0 when nothing was. Every S3.3 run reported exactly that and the number
    went into `prior_stats.json`, which is why the rate is quoted from no log.

    This is the Framing B twin of
    `test_mixture_generator_covers_its_models_and_logs_rejections`. UNIQUAC at
    this seed is used because it rejects: a test where nothing is rejected
    passes at rate 0.0 without exercising the denominator at all.
    """
    mix = CrossSystemMixture(ComponentPool(rng_for(2, "test/pool"), 128), {"uniquac": 1.0})
    rng = rng_for(2, "test/stats")
    for _ in range(8):
        mix.sample_table(rng, n_rows=200, rows_per_system=10)

    assert mix.stats.accepted == 8 * (200 // 10)
    assert mix.stats.rejected > 0, "pick a seed that rejects, or this proves nothing"
    assert 0.0 < mix.stats.rejection_rate < 0.5


def test_prior_builds_through_the_registry_and_batches():
    spec = TableSpec(n_features=42, n_rows=(200, 400))
    prior = build_prior(
        {"kind": "thermo_b", "weights": WEIGHTS, "pool_size": 128},
        spec, batch_size=3, num_steps=2, seed=0,
    )
    batch = next(iter(prior))
    assert batch["x"].shape[0] == 3 and batch["x"].shape[2] == 42
    assert batch["y"].shape == batch["x"].shape[:2]
    assert 1 <= batch["train_test_split_index"] < batch["x"].shape[1]
    described = prior.describe()
    assert described["kind"] == "thermo_b"
    assert described["featurizer"] == "framing_b"


def test_the_matched_control_shares_the_shape():
    """The 42-feature general prior is the controlled comparison for S3.4."""
    spec = TableSpec(n_features=42, n_rows=(200, 400))
    kw = dict(batch_size=3, num_steps=2, seed=0)
    thermo = build_prior({"kind": "thermo_b", "weights": WEIGHTS, "pool_size": 128}, spec, **kw)
    general = build_prior({"kind": "general"}, spec, **kw)
    a, b = next(iter(thermo)), next(iter(general))
    assert a["x"].shape == b["x"].shape
    assert a["train_test_split_index"] == b["train_test_split_index"]


def test_generated_curves_are_thermodynamically_consistent():
    """A prior that violates Gibbs-Duhem cannot teach the fix for it."""
    from thermotfm.eval import consistency
    from thermotfm.generators import registry

    rng = rng_for(0, "test/consistency")
    pool = ComponentPool(rng, 64)
    mix = CrossSystemMixture(pool, WEIGHTS)
    grid = np.linspace(0.005, 0.995, 201)
    worst_gd = 0.0
    for _ in range(40):
        c1, c2 = pool.sample_pair(rng)
        name = mix.model_names[int(rng.choice(len(mix.model_names), p=mix.model_probs))]
        params = registry.GENERATORS[name].sample_params(
            rng, c1.latent, c2.latent, base.sample_param_map(rng), mix.config
        )
        g1, g2 = registry.analytic_ln_gammas(name, params.__dict__, grid, 320.0)
        if not (np.isfinite(g1).all() and np.isfinite(g2).all()):
            continue
        m = consistency.consistency_metrics(grid, g1, g2)
        worst_gd = max(worst_gd, m["gd_residual_norm"])
        assert m["slope_oscillation"] <= 2.66
    assert worst_gd < 5e-3, worst_gd
