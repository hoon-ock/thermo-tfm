"""Generator tests.

The cross-checks against ``thermo`` are the correctness anchor for the project:
our closed-form ``ln gamma`` implementations are compared to an independent
library for randomly drawn parameters, so a sign slip or a wrong denominator
cannot survive.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm import schema
from thermotfm.generators import base, mixture_prior, nrtl, registry, uniquac, wilson
from thermotfm.utils.seeding import rng_for

thermo = pytest.importorskip("thermo")

X_TEST = np.array([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])


# --------------------------------------------------------------------------- #
# Cross-checks against `thermo`
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(8))
def test_nrtl_matches_thermo(seed: int) -> None:
    rng = rng_for(seed, "test/nrtl")
    tau12, tau21 = rng.uniform(-1.0, 3.0, size=2)
    alpha = float(rng.uniform(0.2, 0.47))

    ours1, ours2 = nrtl.ln_gammas(X_TEST, tau12, tau21, alpha)

    taus = [[0.0, float(tau12)], [float(tau21), 0.0]]
    alphas = [[0.0, alpha], [alpha, 0.0]]
    for i, x1 in enumerate(X_TEST):
        ref = thermo.nrtl.NRTL_gammas([float(x1), float(1 - x1)], taus, alphas)
        assert ours1[i] == pytest.approx(np.log(ref[0]), rel=1e-10, abs=1e-12)
        assert ours2[i] == pytest.approx(np.log(ref[1]), rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_wilson_matches_thermo(seed: int) -> None:
    rng = rng_for(seed, "test/wilson")
    big12, big21 = np.exp(rng.uniform(-1.5, 1.0, size=2))

    ours1, ours2 = wilson.ln_gammas(X_TEST, big12, big21)

    params = [[1.0, float(big12)], [float(big21), 1.0]]
    for i, x1 in enumerate(X_TEST):
        ref = thermo.wilson.Wilson_gammas([float(x1), float(1 - x1)], params)
        assert ours1[i] == pytest.approx(np.log(ref[0]), rel=1e-10, abs=1e-12)
        assert ours2[i] == pytest.approx(np.log(ref[1]), rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_uniquac_matches_thermo(seed: int) -> None:
    rng = rng_for(seed, "test/uniquac")
    r1, r2 = rng.uniform(0.9, 6.0, size=2)
    q1, q2 = rng.uniform(0.9, 5.0, size=2)
    tau12, tau21 = np.exp(rng.uniform(-1.2, 1.2, size=2))

    ours1, ours2 = uniquac.ln_gammas(X_TEST, r1, r2, q1, q2, tau12, tau21)

    # thermo's UNIQUAC class takes tau as ABCDEF coefficient matrices; the
    # constant ("A") term is ln(tau), since tau = exp(A + B/T + ...).
    tau_as = [[0.0, float(np.log(tau12))], [float(np.log(tau21)), 0.0]]
    for i, x1 in enumerate(X_TEST):
        model = thermo.uniquac.UNIQUAC(
            T=300.0,
            xs=[float(x1), float(1 - x1)],
            rs=[float(r1), float(r2)],
            qs=[float(q1), float(q2)],
            tau_as=tau_as,
        )
        ref = model.gammas()
        assert ours1[i] == pytest.approx(np.log(ref[0]), rel=1e-9, abs=1e-11)
        assert ours2[i] == pytest.approx(np.log(ref[1]), rel=1e-9, abs=1e-11)


# --------------------------------------------------------------------------- #
# Physical sanity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", registry.available())
def test_pure_component_limit(name: str) -> None:
    """ln gamma_i -> 0 as x_i -> 1, for every model, with random parameters."""
    module = registry.get_generator(name)
    cfg = base.GeneratorConfig()
    for seed in range(10):
        rng = rng_for(seed, f"test/limit/{name}")
        c1, c2 = base.sample_pair(rng, "lim")
        pmap = base.sample_param_map(rng)
        params = module.sample_params(rng, c1, c2, pmap, cfg)
        x = np.array([1.0 - 1e-9, 1e-9])
        T = np.array([320.0, 320.0])

        if name == "nrtl":
            ln_g1, ln_g2 = module.ln_gammas(x, *params.taus(T), params.alpha)
        elif name == "wilson":
            ln_g1, ln_g2 = module.ln_gammas(x, *params.lambdas(T))
        else:
            ln_g1, ln_g2 = module.ln_gammas(
                x, params.r1, params.r2, params.q1, params.q2, *params.taus(T)
            )
        assert abs(ln_g1[0]) < 1e-6, f"{name}: ln_gamma1(x1->1) = {ln_g1[0]}"
        assert abs(ln_g2[1]) < 1e-6, f"{name}: ln_gamma2(x2->1) = {ln_g2[1]}"


@pytest.mark.parametrize("name", registry.available())
def test_generate_table_schema_and_determinism(name: str) -> None:
    module = registry.get_generator(name)
    cfg = base.GeneratorConfig(n_rows=40)

    first = module.generate_table(rng_for(3, f"test/gen/{name}"), cfg, "sys_0")
    second = module.generate_table(rng_for(3, f"test/gen/{name}"), cfg, "sys_0")

    schema.validate_table(first)
    assert list(first.columns)[: len(schema.REQUIRED_COLUMNS)] == list(schema.REQUIRED_COLUMNS)
    assert len(first) == 40
    assert (first[schema.MODEL_NAME] == name).all()
    # Same seed -> bit-identical table.
    assert first.equals(second)


def test_swap_components_is_an_involution() -> None:
    cfg = base.GeneratorConfig(n_rows=30, noise=False)
    df = nrtl.generate_table(rng_for(11, "test/swap"), cfg, "sys_0")
    back = base.swap_components(base.swap_components(df))
    for col in (schema.X1, schema.LN_GAMMA1, schema.LN_GAMMA2, schema.T_K):
        np.testing.assert_allclose(back[col].to_numpy(), df[col].to_numpy())


def test_mixture_generator_covers_its_models_and_logs_rejections() -> None:
    gen = mixture_prior.MixtureGenerator(
        {"nrtl": 0.5, "wilson": 0.5}, base.GeneratorConfig(n_rows=20), swap_prob=0.5
    )
    df = gen.sample_dataset(rng_for(5, "test/mixture"), n_systems=40)

    assert set(df[schema.MODEL_NAME].unique()) == {"nrtl", "wilson"}
    assert df[schema.SYSTEM_ID].nunique() == 40
    assert 0.0 <= gen.stats.rejection_rate < 1.0
    assert gen.stats.accepted >= 40


def test_generator_produces_both_deviation_signs() -> None:
    """The prior must contain negative-deviation systems, not only positive ones.

    Without them the model would never see acetone-chloroform-like behaviour.
    """
    gen = mixture_prior.MixtureGenerator(
        {"nrtl": 0.5, "wilson": 0.5}, base.GeneratorConfig(n_rows=20, noise=False)
    )
    df = gen.sample_dataset(rng_for(7, "test/signs"), n_systems=200)
    mean_by_system = df.groupby(schema.SYSTEM_ID)[schema.LN_GAMMA1].mean()
    assert (mean_by_system > 0.05).sum() >= 20, "too few positive-deviation systems"
    assert (mean_by_system < -0.05).sum() >= 20, "too few negative-deviation systems"


# -- the identity that licenses the S3.5 lambda ladder ---------------------- #


@pytest.mark.parametrize("tau", [(0.4, 1.8), (1.0, 1.0), (2.5, 0.3), (0.05, 7.0)])
def test_uniquac_at_unit_size_is_wilson_with_swapped_parameters(tau) -> None:
    """With r = q = 1, UNIQUAC *is* Wilson -- exactly, not approximately.

    The combinatorial term vanishes identically and the residual term
    rearranges into `wilson.ln_gammas` under `Lambda12 = tau21`,
    `Lambda21 = tau12`. S3.5 shrinks `r, q` toward 1 to walk UNIQUAC
    continuously onto Wilson's functional form, which is only a defensible
    *interpolation between two model forms* if the endpoint is this identity
    rather than a resemblance. Hence machine precision.
    """
    tau12, tau21 = tau
    u1, u2 = uniquac.ln_gammas(X_TEST, 1.0, 1.0, 1.0, 1.0, tau12, tau21)
    w1, w2 = wilson.ln_gammas(X_TEST, tau21, tau12)
    assert u1 == pytest.approx(w1, rel=1e-12, abs=1e-14)
    assert u2 == pytest.approx(w2, rel=1e-12, abs=1e-14)


def test_size_shrink_defaults_to_the_identity() -> None:
    """The knob must not move a single existing number.

    Every frozen split, every prior and every published table was generated
    before `size_shrink` existed, so the default has to be provably inert --
    including through `from_mapping`, which is how configs reach the generator.
    """
    assert base.GeneratorConfig().size_shrink == 1.0
    assert base.GeneratorConfig.from_mapping({"n_rows": 40}).size_shrink == 1.0

    cfg = base.GeneratorConfig(n_rows=40)
    a = uniquac.generate_table(rng_for(7, "test/shrink"), cfg, "uniquac_0")
    b = uniquac.generate_table(
        rng_for(7, "test/shrink"), cfg.with_overrides(size_shrink=1.0), "uniquac_0"
    )
    assert a.equals(b)


def test_size_shrink_moves_the_curve_away_from_the_wilson_endpoint() -> None:
    """Shrinking must change the curve, and do so monotonically in the knob.

    Measured against the *same* system's own s = 0 curve, which is the Wilson
    functional form by the identity above. That makes this a statement about
    the ladder's rungs rather than about two unrelated parameter draws.
    """
    c1, c2 = base.sample_pair(rng_for(3, "test/shrink/pair"), "uniquac_0")
    pmap = base.sample_param_map(rng_for(3, "test/shrink/pmap"))
    T = 320.0

    def curve(shrink: float) -> np.ndarray:
        cfg = base.GeneratorConfig(size_shrink=shrink)
        p = uniquac.sample_params(rng_for(3, "test/shrink/params"), c1, c2, pmap, cfg)
        g1, _ = uniquac.ln_gammas(X_TEST, p.r1, p.r2, p.q1, p.q2, *p.taus(T))
        return g1

    endpoint = curve(0.0)
    gaps = [float(np.sqrt(np.mean((curve(s) - endpoint) ** 2)))
            for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert gaps[0] == 0.0
    assert all(a < b for a, b in zip(gaps, gaps[1:], strict=False)), gaps
