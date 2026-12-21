"""The pipeline modules that every property reuses: VLE, guards, calibration, floors, nulls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.eval import guards, vle

# --- VLE: the quantities a table reports ----------------------------------- #


def test_an_ideal_mixture_gives_raoults_pressure():
    x1 = np.array([0.3, 0.7])
    p = vle.vle_from_gamma(x1, np.zeros(2), np.zeros(2), np.full(2, 1e5), np.full(2, 5e4))
    assert np.allclose(p.P_Pa, x1 * 1e5 + (1 - x1) * 5e4)
    assert np.allclose(p.y1, x1 * 1e5 / p.P_Pa)


def test_the_volatility_does_not_depend_on_the_saturation_pressures():
    """The Psat term cancels between prediction and measurement, so the error does not."""
    l1, l2 = np.array([0.4, 0.1]), np.array([0.05, 0.6])
    m1, m2 = np.array([0.3, 0.2]), np.array([0.10, 0.5])
    a = vle.ln_alpha_from_gamma(l1, l2, np.full(2, 1e5), np.full(2, 5e4)) - \
        vle.ln_alpha_from_gamma(m1, m2, np.full(2, 1e5), np.full(2, 5e4))
    b = vle.ln_alpha_from_gamma(l1, l2, np.full(2, 7e4), np.full(2, 3e4)) - \
        vle.ln_alpha_from_gamma(m1, m2, np.full(2, 7e4), np.full(2, 3e4))
    assert np.allclose(a, b)
    assert np.allclose(a, (l1 - l2) - (m1 - m2))


def test_an_ideal_mixture_has_no_azeotrope_and_a_strong_one_does():
    g = np.linspace(0.01, 0.99, 199)
    psat1, psat2 = np.full_like(g, 1e5), np.full_like(g, 9e4)
    assert not vle.has_azeotrope(g, np.zeros_like(g), np.zeros_like(g), psat1, psat2)
    # A symmetric positive-deviation pair at nearly equal Psat must cross y1 = x1.
    assert vle.has_azeotrope(g, 1.8 * (1 - g) ** 2, 1.8 * g**2, psat1, psat2)


def test_short_smiles_resolve_to_the_molecule_not_the_element():
    cache: dict[str, str | None] = {}
    assert vle.cas_lookup("O", cache) == "7732-18-5"      # water
    assert vle.cas_lookup("CO", cache) == "67-56-1"       # methanol
    assert vle.cas_lookup("not-a-molecule", cache) is None


# --- guards: the checks that refuse ---------------------------------------- #


def _paired(k_runs):
    return pd.DataFrame(
        [{"method": "tabicl", "dataset": "d", "seed": 0, "k": k, "run": r,
          "system_id": s} for k, r, s in k_runs]
    )


def test_pairing_passes_when_every_rung_scores_the_same_systems():
    rows = _paired([(k, r, s) for k in (0, 2) for r in ("a", "b") for s in ("s1", "s2")])
    table = guards.require_pairing(guards.pairing_table(rows))
    assert table["ladder_identical"].all() and table["passes_identical"].all()


def test_pairing_refuses_when_a_rung_scores_different_systems():
    rows = _paired([(0, "a", "s1"), (0, "a", "s2"), (2, "a", "s1"), (2, "a", "s3")])
    with pytest.raises(guards.GuardFailure, match="different systems"):
        guards.require_pairing(guards.pairing_table(rows))


def test_the_collapse_guard_refuses_a_flat_prediction():
    flat = pd.DataFrame({"method": ["flat"] * 8, "y_pred": [0.2] * 8})
    with pytest.raises(guards.GuardFailure, match="flat against"):
        guards.require_spread(flat, reference_sd=0.05)
    moving = pd.DataFrame({"method": ["m"] * 8, "y_pred": np.linspace(0, 1, 8)})
    assert not guards.require_spread(moving, reference_sd=0.05)["collapsed"].any()


def test_the_round_trip_gate_refuses_nan_as_well_as_a_large_error():
    ok = pd.DataFrame({"P_mape_pct": [1e-13, 2e-13]})
    assert guards.require_round_trip(ok, tolerances={"P_mape_pct": 0.05})["ok"].all()
    for bad in (pd.DataFrame({"P_mape_pct": [np.nan]}),
                pd.DataFrame({"P_mape_pct": [1.0]})):
        with pytest.raises(guards.GuardFailure, match="does not close"):
            guards.require_round_trip(bad, tolerances={"P_mape_pct": 0.05})


def test_the_match_guard_refuses_a_non_unique_key():
    frame = pd.DataFrame({"id": ["a", "a"], "v": [1.0, 2.0]})
    with pytest.raises(guards.GuardFailure, match="not unique"):
        guards.require_match(frame, frame, keys=["id"], columns=["v"])


def test_the_match_guard_tolerates_two_roundings_of_zero_but_not_a_real_change():
    a = pd.DataFrame({"id": ["x"], "v": [3.5e-14]})
    b = pd.DataFrame({"id": ["x"], "v": [1.7e-14]})
    check = guards.require_match(a, b, keys=["id"], columns=["v"])
    assert (check["n_over_tolerance"] == 0).all()
    # ... and the relative difference is reported anyway, because it is huge.
    assert check["max_abs_rel_diff"].iloc[0] > 1.0
    with pytest.raises(guards.GuardFailure, match="disagrees"):
        guards.require_match(
            pd.DataFrame({"id": ["x"], "v": [0.5]}), b, keys=["id"], columns=["v"]
        )


# --- floors: what the data permits ----------------------------------------- #


def _consistent_pair(x, coeffs):
    u = 2 * x - 1
    g = x * (1 - x) * sum(a * u**i for i, a in enumerate(coeffs))
    dg = sum(a * (-(u ** (i + 1)) + (2 * i * x * (1 - x) * u ** (i - 1) if i else 0.0))
             for i, a in enumerate(coeffs))
    return g + (1 - x) * dg, g - x * dg


# --- the null gate --------------------------------------------------------- #


def _system(n=12, scatter=0.0, slope=1.5, seed=0):
    rng = np.random.default_rng(seed)
    x = np.repeat(np.linspace(0.05, 0.95, n // 2), 2)
    x = x + np.tile([0.0, 0.005], n // 2)          # near-duplicate pairs
    y = slope * (1 - x) ** 2 + rng.normal(0.0, scatter, x.size)
    return pd.DataFrame({schema.T_K: 330.0, schema.X1: x, schema.LN_GAMMA1: y})
