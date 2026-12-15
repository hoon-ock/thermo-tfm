"""Guards for S3.6c, the bubble-point translation of the coupling violation.

Two failures this script must not commit:

* **grading a model on its own context.** The k shots are drawn from the rows
  around the grid temperature and the bubble point is scored on the rows
  around the grid temperature, so the two overlap by construction -- measured
  at 195 of 571 rows (34.2%) on the k = 5 ladder. The score must exclude them;
* **reporting a pressure when the Psat path is wrong.** The round trip is an
  identity, so if it does not close the number under a model's name is not
  that model's error.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _module():
    path = REPO / "experiments" / "report_vle.py"
    spec = importlib.util.spec_from_file_location("report_vle", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_vle"] = module
    spec.loader.exec_module(module)
    return module


S36C = _module()


def _table(n=12, T=330.0):
    return pd.DataFrame(
        {
            "system_id": ["s"] * n,
            "T_K": [T] * n,
            "x1": np.linspace(0.05, 0.95, n),
            "P_Pa": np.linspace(2e4, 9e4, n),
            "ln_gamma1": np.linspace(0.6, 0.0, n),
            "ln_gamma2": np.linspace(0.0, 0.6, n),
            "y1": np.linspace(0.1, 0.99, n),
            "comp1": ["CCCC(C)C"] * n,
            "comp2": ["CC1=CSC=C1"] * n,
        }
    )


def test_shot_rows_are_identified_and_are_inside_the_window():
    t = _table()
    shots = S36C.shot_rows(t, 330.0, 5)
    assert 0 < shots.size <= 5
    assert len(set(shots.tolist())) == shots.size, "positions must be distinct"
    assert np.all(np.abs(t["T_K"].to_numpy()[shots] - 330.0) <= S36C.WINDOW_K)


def test_no_shots_are_claimed_at_k_zero():
    """k = 0 scores every window row, which is what S2.4b and S2.6 measured."""
    assert S36C.shot_rows(_table(), 330.0, 0).size == 0


def test_shot_selection_is_deterministic():
    """Reconstruction is only sound if the original choice drew no randomness."""
    t = _table()
    a = S36C.shot_rows(t, 330.0, 5)
    b = S36C.shot_rows(t, 330.0, 5)
    np.testing.assert_array_equal(a, b)


def test_the_excluded_rows_are_the_ones_the_model_was_given():
    """The whole correction in one assertion: scored rows and shots are disjoint."""
    t = _table()
    shots = set(S36C.shot_rows(t, 330.0, 5).tolist())
    window = set(np.flatnonzero((t["T_K"] - 330.0).abs().to_numpy() <= S36C.WINDOW_K))
    scored = window - shots
    assert shots <= window, "a shot outside the scored window would make this moot"
    assert scored.isdisjoint(shots)
    assert len(scored) == len(window) - len(shots) > 0


def test_bubble_point_actually_drops_the_shots_it_was_given():
    """The wiring, not just the helper.

    The first version of this correction read k off the curves frame, which the
    runner never writes, so the exclusion ran at k = 0 for every cell and
    changed nothing. The helper was right and unused.
    """
    t = _table()
    curves = pd.DataFrame(
        {
            "method": ["m"] * 21, "seed": [0] * 21, "system_id": ["s"] * 21,
            "T_K": [330.0] * 21, "x1": np.linspace(0.01, 0.99, 21),
            "ln_gamma1": np.linspace(0.6, 0.0, 21),
            "ln_gamma2": np.linspace(0.0, 0.6, 21),
        }
    )
    at0 = S36C.bubble_point(curves, t, {}, 0).iloc[0]
    at5 = S36C.bubble_point(curves, t, {}, 5).iloc[0]
    assert at0["n_rows_shot_excluded"] == 0
    assert at5["n_rows_shot_excluded"] > 0, "k = 5 must remove rows from the score"
    assert at5["n_rows"] == at0["n_rows"] - at5["n_rows_shot_excluded"]


def test_round_trip_tolerance_is_tight_enough_to_catch_a_wrong_psat():
    """The gate is an identity check, not a fit: it must not tolerate percents."""
    assert S36C.ROUND_TRIP_TOL_PCT <= 0.1


def test_the_decoupling_figure_needs_both_halves(tmp_path, monkeypatch):
    """It is the contrast or it is nothing: no consistency table, no figure."""
    monkeypatch.setattr(S36C, "FIGURE_DIR", tmp_path)
    summary = pd.DataFrame(
        {"run_family": ["s36b_base_d1"], "k": [0], "method": ["tabicl"],
         "P_mape_pct_mean": [3.3], "P_mape_pct_std": [0.4]}
    )
    assert S36C.decoupling_figure(summary, tmp_path / "absent.csv") is None


def test_the_two_s34_variants_are_renamed_to_match_the_consistency_table():
    """Both arrive as `tabicl_s34`; the run family is the only thing that
    distinguishes them, and the left panel keys on the S3.6b names."""
    summary = pd.DataFrame(
        {
            "run_family": ["variant_thermo_d1_n1000", "variant_general_d1_n1000",
                           "d1_spread_n1000", "variant_thermo_d1_n1000"],
            "k": [0, 0, 0, 0],
            "method": ["tabicl_s34", "tabicl_s34", "constant", "constant"],
            "P_mape_pct_mean": [4.1, 3.5, 17.0, 17.0],
            "P_mape_pct_std": [0.7, 0.3, 3.1, 3.1],
        }
    )
    out = S36C._ladder_frame(summary)
    assert set(out["method"]) == {"tabicl_thermo", "tabicl_general", "constant"}
    assert (out["method"] == "constant").sum() == 1, "one copy of the floor"


def test_constant_is_excluded_from_the_diagnostic_panel_by_name():
    """A `y > 0` filter does not exclude it: its residual is 2.99e-14, not 0.

    Left in, it stretches a log axis over fourteen decades and flattens the
    four that carry the result -- which the first render did, while the caption
    claimed it had been dropped.
    """
    assert "constant" in S36C.DRAWN, "it belongs on the pressure panel"
    assert "constant" not in S36C.LEFT_DRAWN


def test_both_halves_of_practice_are_on_the_k_ladder():
    """`nrtl_fit_target` was off the ladder and the figure log called it a data gap.

    It was not. The rows were in `s36c_bubble_point.csv` under the ladder
    family on the same systems and seeds as everything else; this tuple
    dropped them before the table was written, so the comparison ran
    against the half of practice that cannot read a measurement and left
    out the half that can -- which is the stronger half at k = 1. Dropping
    it again would weaken R4's claim without anything saying so.
    """
    assert "unifac" in S36C.DRAWN
    assert "nrtl_fit_target" in S36C.DRAWN
    assert set(S36C.PRACTICE) <= set(S36C.DRAWN)


def test_the_decoupling_figure_draws_only_methods_it_can_diagnose():
    """One panel is the diagnostic and the other is its cost, for the same model.

    A method with no consistency row has no left-hand counterpart, so a
    line for it on the right invites the reader to pair it with whichever
    curve is nearest. `nrtl_fit_target` is that case.
    """
    src = (REPO / "experiments" / "report_vle.py").read_text()
    body = src.split("# Right: what it costs.", 1)[1].split("for ax, title", 1)[0]
    assert "if method not in diagnosed:" in body, (
        "the right panel draws every method in DRAWN again"
    )


def test_a_rung_practice_cannot_score_gets_no_ratio():
    """Two parameters on zero points is not a fit, so k = 0 has no NRTL row.

    The ratio table must leave it out rather than carry a 1.0 or a NaN that
    a reader averages over.
    """
    lad = pd.DataFrame(
        {
            "method": ["tabpfn", "unifac", "tabpfn", "unifac",
                       "nrtl_fit_target"],
            "k": [0, 0, 5, 5, 5],
            "P_mape_pct_mean": [3.4, 3.3, 0.52, 3.1, 0.74],
            "P_mape_pct_std": [0.4, 0.3, 0.05, 0.3, 0.1],
            "n_systems": [40, 37, 36, 33, 36],
            "n_seeds": [3, 3, 3, 3, 3],
        }
    )
    out = S36C._vs_practice(
        lad, (("P_mape_pct_mean", "bubble point", True),))
    pairs = set(zip(out["k"], out["practice"]))
    assert (0, "nrtl_fit_target") not in pairs, "a fit to zero points"
    assert (0, "unifac") in pairs, "UNIFAC does score k = 0"
    at5 = out[(out["k"] == 5) & (out["practice"] == "nrtl_fit_target")]
    assert len(at5) == 1
    assert at5["ratio"].iloc[0] == pytest.approx(0.74 / 0.52)
    assert bool(at5["model_better"].iloc[0])


def test_the_ratio_table_covers_only_the_models_the_claim_is_about():
    """XGBoost and `constant` are controls on the figure, not the claim."""
    assert set(S36C.RELEASED) == {"tabpfn", "tabicl", "causilo", "tabdpt"}
    assert not set(S36C.RELEASED) & {"xgboost", "constant"}


def test_short_smiles_resolve_to_the_molecule_not_the_element():
    """`CAS_from_any` reads `O`, `N`, `C` and `CO` as elements.

    Three return NaN Psat and silently drop their systems; `CO` returns a
    finite 8.2e11 Pa for carbon monoxide where methanol is 74 kPa, which no
    NaN check catches and which lands under a model's name.
    """
    cache: dict = {}
    assert S36C._cas_lookup("O", cache) == "7732-18-5", "water"
    assert S36C._cas_lookup("N", cache) == "7664-41-7", "ammonia"
    assert S36C._cas_lookup("C", cache) == "74-82-8", "methane"
    assert S36C._cas_lookup("CO", cache) == "67-56-1", "methanol"


def test_an_unvalidated_resolution_is_refused_rather_than_used():
    """A dropped system shows up in `n_systems`; a wrong Psat does not."""
    cache: dict = {}
    # Ordinary components still resolve.
    assert S36C._cas_lookup("CCO", cache) == "64-17-5"
    assert S36C._cas_lookup("CCCO", cache) == "71-23-8"
    # Something unresolvable must come back None, not a guess.
    assert S36C._cas_lookup("not-a-smiles", cache) is None


def test_the_round_trip_gate_does_not_step_over_nan():
    """`max()` skips NaN, which is how two mis-resolved systems passed."""
    import inspect

    src = inspect.getsource(S36C.main)
    assert "isna().sum()" in src, "the gate must count undefined round trips"
    assert "undefined round trip" in src, "and refuse on them"


# -- the two companions of the pressure ------------------------------------- #
#
# A VLE table reports P, y1 and the relative volatility together, and the
# third is the one the coupling should hurt: the pressure is a weighted *sum*
# of the two activity coefficients, where the dilute one's error is scaled
# down before it arrives, while the volatility is their *ratio*.


def test_the_vapour_composition_is_scored_against_the_measurement():
    t = _table()
    curves = pd.DataFrame(
        {
            "method": ["m"] * 21, "seed": [0] * 21, "system_id": ["s"] * 21,
            "T_K": [330.0] * 21, "x1": np.linspace(0.01, 0.99, 21),
            "ln_gamma1": np.linspace(0.6, 0.0, 21),
            "ln_gamma2": np.linspace(0.0, 0.6, 21),
        }
    )
    row = S36C.bubble_point(curves, t, {}, 0).iloc[0]
    assert row["n_rows_y1"] == row["n_rows"]
    assert 0.0 <= row["y1_aad"] <= 1.0
    assert np.isfinite(row["y1_bias"]) and np.isfinite(row["y1_max_abs"])


def test_the_volatility_error_does_not_depend_on_the_saturation_pressures():
    """``ln alpha = ln g1 - ln g2 + ln(Psat1/Psat2)`` and the last term cancels.

    So ``|D ln alpha|`` is exactly the error in the *difference* of the two
    coefficients. Asserted by moving the Psat path -- which changes the
    pressure error -- and checking the volatility error does not move. If a
    future refactor computed the volatility from the measured ``y1`` instead,
    this test fails, and it should: that form divides by a mole fraction twice
    and blows up at both ends.
    """
    t = _table()
    curves = pd.DataFrame(
        {
            "method": ["m"] * 21, "seed": [0] * 21, "system_id": ["s"] * 21,
            "T_K": [330.0] * 21, "x1": np.linspace(0.01, 0.99, 21),
            "ln_gamma1": np.linspace(0.9, 0.0, 21),
            "ln_gamma2": np.linspace(0.0, 0.3, 21),
        }
    )
    base = S36C.bubble_point(curves, t, {}, 0).iloc[0]
    real_psat = S36C._psat
    try:
        S36C._psat = lambda cas, T: 1.7 * real_psat(cas, T)
        moved = S36C.bubble_point(curves, t, {}, 0).iloc[0]
    finally:
        S36C._psat = real_psat
    assert moved["P_mape_pct"] != pytest.approx(base["P_mape_pct"], rel=1e-6), \
        "scaling one Psat must move the pressure, or the test proves nothing"
    assert moved["ln_alpha_mae"] == pytest.approx(base["ln_alpha_mae"], rel=1e-9)


def test_the_round_trip_gate_covers_the_vapour_composition_too():
    """`y1` is a ratio of partial pressures, so the pressure's gate is not its gate."""
    assert S36C.ROUND_TRIP_TOL_Y1 <= 1e-3
    rt = S36C.round_trip(_table(), {})
    assert "y1_max_abs_err" in rt
    # The table's own gamma, pressure and y1 are not a consistent set -- it is
    # a fixture -- so this asserts the column exists and is finite, not that it
    # closes. The closing case is the real D1 data, which `main` gates on.
    assert np.isfinite(rt["y1_max_abs_err"]).all()
