"""Guards for S3.6d, the coupling evaluation.

Three failures this step must not commit:

* **a new metric that is not on the same footing as the old ones.** The area
  test is computed here, from the curves, while every other consistency column
  was computed by the runner and published by S3.6b. If the two readings of the
  same grid disagree, the new column cannot be compared with them;
* **a correlation that is really the mixture's difficulty.** A model that gets
  a mixture wrong gets it wrong in every way at once, so "the coupling
  violation predicts the pressure error" needs the accuracy regressed out
  before it means anything;
* **a figure that does not say how much of the ladder it rests on.** One seed
  and three seeds look identical on a page.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermotfm.eval.guards import GuardFailure

REPO = Path(__file__).resolve().parents[1]


def _module():
    path = REPO / "experiments" / "report_gibbs_duhem.py"
    spec = importlib.util.spec_from_file_location("report_gibbs_duhem", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_gibbs_duhem"] = module
    spec.loader.exec_module(module)
    return module


S36D = _module()


def _curves(n: int = 61, method: str = "m", k: int = 0, seed: int = 0,
            sid: str = "s") -> pd.DataFrame:
    """One consistent curve pair: ``G^E/RT = A x1 x2`` differentiated."""
    x = np.linspace(0.005, 0.995, n)
    a = 0.6
    return pd.DataFrame(
        {
            "method": method, "seed": seed, "system_id": sid, "k": k,
            "run": f"s36b_base_d1_k{k}_s{seed}", "T_K": 330.0, "x1": x,
            "ln_gamma1": a * (1 - x) ** 2, "ln_gamma2": a * x**2,
        }
    )


def test_every_pass_is_one_source_rather_than_nine():
    """`k` and the seed are columns, so a pass is a run and not a run per cell.

    The ladder used to be 27 directories named for their rung and seed. The
    cell table still accounts for all 27, which is what `gibbs_duhem_cells.csv`
    is for -- but they come from three sources.
    """
    assert len(S36D.SOURCES) == 3
    keys = [key for _kind, key in S36D.SOURCES.values()]
    assert len(set(keys)) == len(keys), "two passes read the same source"
    assert S36D.SOURCES["base"][0] == "grid"
    assert all(kind == "satellite" for kind, _ in
               (v for k, v in S36D.SOURCES.items() if k != "base"))


def _stored_like(per: pd.DataFrame) -> pd.DataFrame:
    cols = ["method", "k", "seed", "system_id", "run"] + list(S36D.SHARED_METRICS)
    return per[[c for c in cols if c in per.columns]].copy()


def test_the_recomputation_refuses_a_disagreement(monkeypatch):
    """The gate that makes the area test comparable to the columns beside it."""
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: pd.DataFrame(
        {"system_id": [], "T_K": [], "x1": [], "ln_gamma1": [], "ln_gamma2": []}))
    per = S36D.per_system(_curves())
    stored = _stored_like(per)

    # Agreeing with itself passes.
    check = S36D.verify_against_stored(per, stored)
    assert (check["n_over_tolerance"] == 0).all()

    # A column read differently does not.
    stored = stored.copy()
    stored["gd_integral_mismatch"] = stored["gd_integral_mismatch"] * 1.02 + 1e-3
    with pytest.raises(GuardFailure, match="disagree"):
        S36D.verify_against_stored(per, stored)


def test_the_verification_key_separates_the_three_passes(monkeypatch):
    """The bug the full 27-cell set exposed and the 3-cell subset hid.

    All three passes score `constant` and `unifac` on the same systems, so
    `(method, k, seed, system_id)` is not unique across them: merging on it
    alone fans each such row out against every pass and compares one cell
    against a different cell. Here the two passes genuinely differ, and the
    gate must notice.
    """
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: pd.DataFrame(
        {"system_id": [], "T_K": [], "x1": [], "ln_gamma1": [], "ln_gamma2": []}))
    a = _curves()
    a["run"] = "s36b_base_d1_k0_s0"
    b = _curves()
    b["run"] = "s36b_s34_thermo_d1_k0_s0"
    b["ln_gamma2"] = b["ln_gamma2"] * 1.4          # a genuinely different cell
    per = S36D.per_system(pd.concat([a, b], ignore_index=True))
    assert per["run"].nunique() == 2
    # Its own values, per run, agree.
    assert (S36D.verify_against_stored(per, _stored_like(per))["n_over_tolerance"]
            == 0).all()
    # Swapping the two runs' labels makes each row face the other cell, which
    # is exactly what the un-keyed merge did silently.
    swapped = _stored_like(per)
    swapped["run"] = swapped["run"].map(
        {"s36b_base_d1_k0_s0": "s36b_s34_thermo_d1_k0_s0",
         "s36b_s34_thermo_d1_k0_s0": "s36b_base_d1_k0_s0"})
    with pytest.raises(GuardFailure, match="disagree"):
        S36D.verify_against_stored(per, swapped)


def test_the_tolerance_is_absolute_where_the_metric_is_noise():
    """Two different roundings of zero are not a disagreement.

    A flat prediction's Gibbs-Duhem residual is ~1e-14, and a purely relative
    comparison calls 3.5e-14 against 1.7e-14 a 100% mismatch. The gate has to
    pass that and still fail a real difference just above the floor.
    """
    keys = {"method": ["m"], "k": [0], "seed": [0], "system_id": ["s"],
            "run": ["r"]}
    base = {m: [0.0] for m in S36D.SHARED_METRICS}
    per = pd.DataFrame({**keys, **base})
    per["gd_residual_norm"] = [3.5e-14]
    stored = pd.DataFrame({**keys, **base})
    stored["gd_residual_norm"] = [1.7e-14]
    check = S36D.verify_against_stored(per, stored)
    row = check[check["metric"] == "gd_residual_norm"].iloc[0]
    assert row["n_over_tolerance"] == 0
    assert row["max_abs_rel_diff"] > 1.0, "the relative view must still be large"

    per["gd_residual_norm"] = [2e-5 * 1.001]
    stored["gd_residual_norm"] = [2e-5]
    with pytest.raises(GuardFailure, match="disagree"):
        S36D.verify_against_stored(per, stored)


def test_a_consistent_pair_passes_the_area_test_and_a_decoupled_one_does_not(monkeypatch):
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: pd.DataFrame(
        {"system_id": [], "T_K": [], "x1": [], "ln_gamma1": [], "ln_gamma2": []}))
    good = S36D.per_system(_curves()).iloc[0]
    assert bool(good["area_test_pass"])

    bad = _curves()
    bad["ln_gamma2"] = bad["ln_gamma2"] * 1.4
    assert not bool(S36D.per_system(bad).iloc[0]["area_test_pass"])


def test_the_accuracy_control_excludes_the_rows_the_model_was_given(monkeypatch):
    """Without this the control is computed on the model's own context."""
    x = np.linspace(0.05, 0.95, 12)
    measured = pd.DataFrame(
        {
            "system_id": "s", "T_K": 330.0, "P_Pa": np.linspace(2e4, 9e4, 12),
            "x1": x, "ln_gamma1": 0.6 * (1 - x) ** 2, "ln_gamma2": 0.6 * x**2,
            "y1": np.linspace(0.1, 0.99, 12), "comp1": "CCCC(C)C",
            "comp2": "CC1=CSC=C1",
        }
    )
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: measured)
    at0 = S36D.per_system(_curves(k=0)).iloc[0]
    at5 = S36D.per_system(_curves(k=5)).iloc[0]
    assert at0["n_shot_excluded"] == 0
    assert at5["n_shot_excluded"] > 0
    assert at5["n_scored_rows"] == at0["n_scored_rows"] - at5["n_shot_excluded"]


def test_the_partial_correlation_removes_a_difficulty_driven_link():
    """The control, tested on data where the answer is known.

    Difficulty drives both the coupling violation and the pressure error, and
    the coupling adds nothing of its own. The raw correlation must be large and
    the partial one must not be -- otherwise the table would report a shared
    cause as a finding, which is the shape of the mistake S3.5 had to retract.
    """
    rng = np.random.default_rng(0)
    n = 120
    difficulty = rng.lognormal(0.0, 1.0, n)
    joined = pd.DataFrame(
        {
            "method": "tabicl", "k": 0, "seed": 0,
            "system_id": [f"s{i}" for i in range(n)],
            "ln_gamma_mae": difficulty * np.exp(rng.normal(0, 0.05, n)),
            "area_test_D_pct": difficulty * np.exp(rng.normal(0, 0.2, n)),
            "gd_integral_mismatch": difficulty * np.exp(rng.normal(0, 0.2, n)),
            "P_mape_pct": difficulty * np.exp(rng.normal(0, 0.2, n)),
            "n_rows": 10,
        }
    )
    press = joined.assign(run_family=S36D.BASE_RUN, unresolved_component=False,
                          all_rows_were_shots=False)
    real = S36D.PRESSURE_TABLE
    try:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            press.to_csv(fh.name, index=False)
            S36D.PRESSURE_TABLE = Path(fh.name)
            summary, _ = S36D.link(joined.drop(columns=["n_rows"]))
    finally:
        S36D.PRESSURE_TABLE = real
    row = summary[summary["metric"] == "area_test_D_pct"].iloc[0]
    assert row["spearman_rho"] > 0.5, "the shared cause must show up raw"
    assert abs(row["rho_given_accuracy"]) < 0.25, (
        "with difficulty regressed out there is nothing left; a large value "
        "here would mean the control is not working"
    )


def test_the_pass_rate_is_per_seed_before_it_is_averaged():
    """Pooling seeds would weight a seed with more systems more heavily."""
    per = pd.concat(
        [
            pd.DataFrame({"method": "m", "k": 0, "seed": 0,
                          "system_id": [f"a{i}" for i in range(10)],
                          "area_test_D_pct": 1.0, "area_test_D_pct_grid": 1.0,
                          "area_net": 0.0, "area_gross": 1.0,
                          "area_test_pass": True}),
            pd.DataFrame({"method": "m", "k": 0, "seed": 1,
                          "system_id": [f"b{i}" for i in range(2)],
                          "area_test_D_pct": 50.0, "area_test_D_pct_grid": 50.0,
                          "area_net": 0.5, "area_gross": 1.0,
                          "area_test_pass": False}),
        ],
        ignore_index=True,
    )
    row = S36D.area_ladder(per).iloc[0]
    # Per seed: 1.0 and 0.0 -> 0.5. Pooled over rows it would be 10/12 = 0.83.
    assert row["pass_rate_mean"] == pytest.approx(0.5)
    assert row["n_seeds"] == 2


def test_the_measured_reference_carries_its_sparse_control(monkeypatch):
    """Half the question about the data's own score is the grid, not the data."""
    x = np.linspace(0.05, 0.95, 9)
    measured = pd.DataFrame(
        {"system_id": "s", "T_K": 330.0, "x1": x,
         "ln_gamma1": 0.6 * (1 - x) ** 2 + 0.05, "ln_gamma2": 0.6 * x**2}
    )
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: measured)
    per = pd.DataFrame({"system_id": ["s"], "T_K": [330.0]})
    out = S36D.measured_reference(per, _curves(method="unifac"))
    assert len(out) == 1 and not bool(out["too_few_rows"].iloc[0])
    assert np.isfinite(out["sparse_control_D_pct"].iloc[0])
    assert np.isfinite(out["herington_J_pct"].iloc[0])
    # The control reads a structurally consistent curve at the measured points,
    # so it bounds how much of the data's D is the grid.
    assert out["sparse_control_D_pct"].iloc[0] < out["area_test_D_pct"].iloc[0]


def test_too_few_rows_is_recorded_rather_than_scored(monkeypatch):
    measured = pd.DataFrame(
        {"system_id": "s", "T_K": 330.0, "x1": [0.2, 0.5],
         "ln_gamma1": [0.3, 0.1], "ln_gamma2": [0.02, 0.15]}
    )
    monkeypatch.setattr(S36D, "load_split", lambda *a, **k: measured)
    out = S36D.measured_reference(pd.DataFrame({"system_id": ["s"], "T_K": [330.0]}),
                                  _curves(method="unifac"))
    assert bool(out["too_few_rows"].iloc[0])
    assert "area_test_D_pct" not in out or pd.isna(out["area_test_D_pct"].iloc[0])


def test_every_figure_states_its_own_coverage():
    note = S36D._coverage_note(
        pd.DataFrame({"present": [True] * 3 + [False] * 24}),
        pd.DataFrame({"seed": [0] * 5, "system_id": [f"s{i}" for i in range(5)]}),
    )
    assert "3 of 27" in note and "1 seed" in note and "5 mixtures" in note


def test_the_family_name_refuses_a_kind_it_does_not_have():
    from thermotfm.reports.figures import gibbs_duhem_name

    assert gibbs_duhem_name("demo", "d1_thermoml", "spread") == "gibbs_duhem_demo_d1_spread"
    with pytest.raises(ValueError):
        gibbs_duhem_name("parity", "d1_thermoml", "spread")


def test_two_passes_holding_the_same_cell_stay_separate():
    """`per_system` keys on the run, and the aggregates then keep one of them.

    Without the first half, two passes' curves for `constant` and `unifac`
    land in one group and `_sorted_unique` averages them into a curve nobody
    predicted. Without the second, those methods are weighted triple in a
    median over systems.
    """
    import types

    a, b = _curves(method="unifac"), _curves(method="unifac")
    a["run"], a["pass"] = "s36b_base_d1_k0_s0", "base"
    b["run"], b["pass"] = "s36b_s34_thermo_d1_k0_s0", "s34_thermo"
    stub = types.SimpleNamespace(shot_rows=lambda *a, **k: np.array([], dtype=int))
    real = S36D._s36c
    try:
        S36D._s36c = lambda: stub
        S36D.load_split = lambda *a, **k: pd.DataFrame(
            {"system_id": [], "T_K": [], "x1": [], "ln_gamma1": [], "ln_gamma2": []})
        per = S36D.per_system(pd.concat([a, b], ignore_index=True))
    finally:
        S36D._s36c = real
    assert len(per) == 2 and per["run"].nunique() == 2

    kept = S36D.dedupe_passes(per)
    assert len(kept) == 1
    assert kept["pass"].iloc[0] == S36D.BASE_PASS


# -- the consistency floor -------------------------------------------------- #
#
# The instrument behind "satisfying Gibbs-Duhem does not mean fitting the
# data, because the data does not satisfy it either" (user, 2026-11-18). It
# only means that if it reads **zero** on data that is consistent, so that is
# the first thing asserted.


@pytest.mark.parametrize("order", [1, 3, 5])
def test_the_coupled_basis_cannot_violate_thermodynamics(order: int) -> None:
    """Whatever coefficients it is given -- that is what makes it a floor."""
    from thermotfm.eval import consistency

    rng = np.random.default_rng(order)
    x = np.linspace(0.005, 0.995, 201)
    design = S36D._rk_coupled(x, order)
    for _ in range(3):
        y = design @ rng.normal(0.0, 0.5, order + 1)
        g1, g2 = y[: x.size], y[x.size:]
        assert consistency.area_test(x, g1, g2)["area_test_D_pct"] < 0.05
        # The finite-difference floor on a high-order polynomial, not a
        # violation: `tests/test_consistency.py` holds exact analytic NRTL,
        # Wilson and UNIQUAC curves to 5e-3 on the same statistic.
        assert consistency.gibbs_duhem_residual(x, g1, g2)["gd_residual_norm"] < 5e-3
        # 2e-3 is the bound `tests/test_consistency.py` holds exact analytic
        # curves to on this statistic: the limit is reached by a four-point
        # linear extrapolation, which has its own error on a steep curve.
        assert consistency.pure_limit_violation(x, g1, g2)["pure_limit_max"] < 2e-3


def test_the_uncoupled_basis_is_a_real_control() -> None:
    """It has to be able to break the coupling, or the gap measures nothing."""
    from thermotfm.eval import consistency

    rng = np.random.default_rng(0)
    x = np.linspace(0.005, 0.995, 201)
    design = S36D._rk_uncoupled(x, 3)
    failures = 0
    for _ in range(20):
        y = design @ rng.normal(0.0, 0.5, design.shape[1])
        d = consistency.area_test(x, y[: x.size], y[x.size:])["area_test_D_pct"]
        failures += d > consistency.AREA_TEST_D_LIMIT
    assert failures == 20, failures


def test_the_gap_vanishes_on_data_that_is_consistent() -> None:
    """The decisive check: the floor is the data's inconsistency, not the basis.

    Measurements generated from an exact Redlich-Kister surface are fitted by
    the coupled basis to machine precision, so the coupled and uncoupled
    residuals coincide at zero. Any gap this instrument reports on real data is
    therefore the data's own incoherence, not a rigidity of the form.
    """
    rng = np.random.default_rng(3)
    x = np.linspace(0.05, 0.95, 15)
    truth = S36D._rk_coupled(x, 3) @ rng.normal(0.0, 0.4, 4)
    for order in (3, 4, 5):
        resid = {}
        for name, design in (("coupled", S36D._rk_coupled),
                             ("uncoupled", S36D._rk_uncoupled)):
            m = design(x, order)
            coef, *_ = np.linalg.lstsq(m, truth, rcond=None)
            resid[name] = float(np.abs(m @ coef - truth).mean())
        assert resid["coupled"] < 1e-12, resid
        assert abs(resid["coupled"] - resid["uncoupled"]) < 1e-10, resid


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_the_constrained_fit_is_a_subspace_of_its_control(order: int) -> None:
    """The gap can only be non-negative if it is, and on the first version of
    the control it was not: matching `order` term for term gave each curve a
    polynomial one degree too low, and at order 0 the *constrained* fit won.
    A negative cost of coupling is impossible and was the symptom."""
    rng = np.random.default_rng(order + 7)
    x = np.linspace(0.05, 0.95, 15)
    truth = S36D._rk_coupled(x, order) @ rng.normal(0.0, 0.4, order + 1)
    resid = {}
    for name, design in (("coupled", S36D._rk_coupled),
                         ("uncoupled", S36D._rk_uncoupled)):
        m = design(x, order)
        coef, *_ = np.linalg.lstsq(m, truth, rcond=None)
        resid[name] = float(np.abs(m @ coef - truth).mean())
    assert resid["uncoupled"] <= resid["coupled"] + 1e-10, resid


def test_below_floor_rate_counts_what_it_says() -> None:
    per = pd.DataFrame(
        {
            "method": "m", "k": 5, "seed": 0,
            "system_id": ["a", "b", "c", "d"],
            "ln_gamma1_mae": [0.01, 0.01, 0.05, 0.05],
            "ln_gamma2_mae": [0.01, 0.01, 0.05, 0.05],
            "ln_gamma_mae": [0.01, 0.01, 0.05, 0.05],
            "ln_gamma_mae_asymmetry": 0.0,
            "area_test_D_pct": 20.0,
            "gd_integral_mismatch": 0.05,
        }
    )
    floor = pd.DataFrame(
        {"system_id": ["a", "b", "c", "d"], "order": S36D.FLOOR_ORDER,
         "coupled_mae_k5": [0.02, 0.02, 0.02, 0.02]}
    )
    row = S36D.accuracy_against_consistency(per, floor).iloc[0]
    assert row["below_floor_rate"] == pytest.approx(0.5)
    assert row["floor_mae_median"] == pytest.approx(0.02)
