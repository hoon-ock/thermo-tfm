"""Tests for the S3.3 report's selection logic.

The report ends in a choice -- which prior settings S3.4 continue-pretrains
TabICLv2 on -- so the failure that matters is not a wrong cell in a table but a
rule that picks the wrong arm while looking reasonable. Three ways that can
happen are pinned here:

* pooling seeds before computing a metric, the shape of the recorded S1.7c bug;
* letting an arm win on consistency by having collapsed to a flat prediction,
  which scores near-perfect Gibbs-Duhem *because* it stopped predicting;
* reading a NaN oscillation as a passing check rather than as undefined.

The fixtures are in-memory frames matching the saved parquet schema, so these
run with no `results/` present.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"


def _report_module():
    path = REPO_ROOT / "experiments" / "archive" / "s33_report.py"
    spec = importlib.util.spec_from_file_location("s33_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s33_report"] = module
    spec.loader.exec_module(module)
    return module


S33 = _report_module()

SPLIT, TASK = "d1_thermoml", "xsys_pair_k0"


def _predictions(rows) -> pd.DataFrame:
    """`rows` is (method, seed, y_true, pred_mean); intervals are generous."""
    out = []
    for i, (method, seed, y_true, pred) in enumerate(rows):
        out.append(
            {
                "method": method,
                "seed": seed,
                "split": SPLIT,
                "task": TASK,
                "system_id": f"sys_{i % 7}",
                "model_name": "real",
                "n_context": 1000,
                "query_index": i,
                "T_K": 298.15,
                "x1": 0.5,
                "y_true": y_true,
                "pred_mean": pred,
                "pred_std": 0.3,
                "pred_lo90": pred - 0.5,
                "pred_hi90": pred + 0.5,
                "log_prob": -0.5,
            }
        )
    return pd.DataFrame(out)


def _consistency(rows) -> pd.DataFrame:
    """`rows` is (method, seed, system, gd_residual_norm, pure_limit_max, osc)."""
    out = []
    for method, seed, system, gd, limit, osc in rows:
        out.append(
            {
                "method": method,
                "seed": seed,
                "split": SPLIT,
                "system_id": system,
                "model_name": "real",
                "T_K": 298.15,
                "n_context": 10,
                "pure_limit_1": limit,
                "pure_limit_2": limit,
                "pure_limit_max": limit,
                "roughness": 0.1,
                "roughness_norm": 0.1,
                "slope_oscillation": osc,
                "gd_residual": gd,
                "gd_residual_norm": gd,
                "gd_max": gd,
                "gd_integral_mismatch": gd,
                "gd_integral_mismatch_norm": gd,
            }
        )
    return pd.DataFrame(out)


# -- the statistic ---------------------------------------------------------- #


def test_metrics_are_per_seed_then_across_seeds() -> None:
    """Pooling first and averaging first give different answers; take the latter.

    This is the recorded S1.7c failure (CLAUDE.md): a `pooled` statistic
    inflated an `nrtl_fit` number from 0.264 to 0.476. Here seed 0 contributes
    one row with error 3 and seed 1 contributes nine rows with error 1. Per
    seed then across seeds is (3 + 1)/2 = 2.0; pooling all ten rows first is
    (3 + 9)/10 = 1.2.
    """
    rows = [("fb_ratio100", 0, 3.0, 0.0)]
    rows += [("fb_ratio100", 1, 1.0, 0.0)] * 9
    out = S33._arm_metrics(_predictions(rows), pd.DataFrame())

    assert out["mae_mean"].iloc[0] == pytest.approx(2.0)
    assert out["mae_mean"].iloc[0] != pytest.approx(1.2)


def test_consistency_is_median_over_systems_within_a_seed() -> None:
    """The corrected S2.1 statistic, not a flat mean of the raw column.

    One heavy-tailed system must not drag the arm's score: four systems at
    0.1 and one at 100 median to 0.1, where a mean would read 20.08.
    """
    cons = _consistency(
        [("fb_ratio100", 0, f"sys_{i}", 0.1, 0.05, 1.0) for i in range(4)]
        + [("fb_ratio100", 0, "sys_outlier", 100.0, 0.05, 1.0)]
    )
    out = S33._arm_metrics(_predictions([("fb_ratio100", 0, 0.0, 0.0)]), cons)

    assert out["gd_residual_norm_mean"].iloc[0] == pytest.approx(0.1)


def test_nan_oscillation_is_undefined_not_a_pass() -> None:
    """A flat curve has no oscillation to measure, and NaN must not read as ok.

    `constant` produces exactly this, and it is one of the seven methods in
    `configs/eval/s33_ablation.yaml`.
    """
    cons = _consistency([(S33.CONSTANT, 0, "sys_0", 0.0, 0.0, np.nan)])
    out = S33._arm_metrics(_predictions([(S33.CONSTANT, 0, 0.0, 0.0)]), cons)

    assert not bool(out["oscillation_below_ceiling"].iloc[0])


# -- the decision ----------------------------------------------------------- #


def _metrics_frame(rows) -> pd.DataFrame:
    """One row per method: (method, mae, mae_std, coverage, gd, limit, osc)."""
    out = []
    for method, mae, mae_std, coverage, gd, limit, osc in rows:
        out.append(
            {
                "split": SPLIT,
                "task": TASK,
                "method": method,
                "n_seeds": 3,
                "mae_mean": mae,
                "mae_std": mae_std,
                "rmse_mean": mae * 1.3,
                "coverage_90_mean": coverage,
                "coverage_90_std": 0.01,
                "interval_width_90_mean": 0.4,
                "nll_median_mean": 0.1,
                "gd_residual_norm_mean": gd,
                "gd_integral_mismatch_norm_mean": gd,
                "pure_limit_max_mean": limit,
                "roughness_norm_mean": 0.1,
                "slope_oscillation_mean": osc,
                "coverage_in_g4_band": S33.G4_BAND[0] <= coverage <= S33.G4_BAND[1],
                "oscillation_below_ceiling": osc <= S33.OSCILLATION_CEILING,
            }
        )
    return pd.DataFrame(out)


def test_a_collapsed_arm_cannot_win_on_consistency() -> None:
    """The eligibility stage exists for exactly this arm, so it has to fire.

    `fb_ratio000` here is the degenerate case the rule guards against: perfect
    Gibbs-Duhem and perfect limits, because it predicts a near-constant and has
    therefore stopped predicting. Its MAE sits at `constant`'s level. Ranked on
    consistency alone it would win every column; it must instead be ruled
    ineligible, and the arm that actually predicts must be selected.
    """
    metrics = _metrics_frame(
        [
            ("fb_ratio000", 0.400, 0.01, 0.99, 0.000, 0.000, 0.1),
            ("fb_ratio100", 0.100, 0.01, 0.90, 0.020, 0.050, 1.0),
            (S33.CONSTANT, 0.405, 0.01, 0.60, 0.000, 0.000, np.nan),
        ]
    )
    out = S33.arm_selection(metrics).set_index("arm")

    assert not bool(out.loc["fb_ratio000", "eligible"])
    assert "MAE above best" in out.loc["fb_ratio000", "ineligible_because"]
    assert bool(out.loc["fb_ratio100", "selected"])


def test_an_arm_that_does_not_beat_constant_is_ineligible() -> None:
    metrics = _metrics_frame(
        [
            ("fb_ratio000", 0.500, 0.01, 0.90, 0.01, 0.01, 1.0),
            ("fb_ratio100", 0.100, 0.01, 0.90, 0.02, 0.05, 1.0),
            (S33.CONSTANT, 0.450, 0.01, 0.60, 0.00, 0.00, np.nan),
        ]
    )
    out = S33.arm_selection(metrics).set_index("arm")

    assert out.loc["fb_ratio000", "ineligible_because"] == (
        "does not beat constant on MAE"
    )


def test_coverage_outranks_consistency_among_eligible_arms() -> None:
    """The pre-registered order: in-band coverage first, then consistency.

    Both arms here are eligible on accuracy and the out-of-band arm has the
    better Gibbs-Duhem residual. The rule still prefers the in-band one, which
    is what "consistency *and* calibration decide" means.
    """
    metrics = _metrics_frame(
        [
            ("fb_ratio050", 0.105, 0.01, 0.62, 0.005, 0.02, 1.0),
            ("fb_ratio100", 0.100, 0.01, 0.90, 0.020, 0.05, 1.0),
            (S33.CONSTANT, 0.400, 0.01, 0.60, 0.000, 0.00, np.nan),
        ]
    )
    out = S33.arm_selection(metrics).set_index("arm")

    assert bool(out.loc["fb_ratio050", "eligible"])
    assert bool(out.loc["fb_ratio100", "selected"])


def test_disagreement_between_accuracy_and_the_primary_is_recorded() -> None:
    """The rule says a disagreement is reported, so it has to be in the table."""
    metrics = _metrics_frame(
        [
            ("fb_ratio050", 0.100, 0.02, 0.62, 0.005, 0.02, 1.0),
            ("fb_ratio100", 0.110, 0.02, 0.90, 0.020, 0.05, 1.0),
            (S33.CONSTANT, 0.400, 0.01, 0.60, 0.000, 0.00, np.nan),
        ]
    )
    out = S33.arm_selection(metrics)

    assert set(out["accuracy_best_arm"]) == {"fb_ratio050"}
    assert set(out["primary_selected_arm"]) == {"fb_ratio100"}
    assert not out["accuracy_and_primary_agree"].any()


def test_a_missing_seed_does_not_borrow_the_others() -> None:
    """Two seeds must report n_seeds = 2, not inherit a third."""
    rows = [("fb_ratio100", 0, 1.0, 0.0), ("fb_ratio100", 1, 1.0, 0.0)]
    out = S33._arm_metrics(_predictions(rows), pd.DataFrame())

    assert int(out["n_seeds"].iloc[0]) == 2


# -- guard and provenance --------------------------------------------------- #


def test_the_arms_are_a_controlled_comparison() -> None:
    """Checked over the committed configs; the result-dir half needs results."""
    guard = S33.controlled_check()
    config_side = guard[guard["source"] == "config_file"]

    assert len(config_side) == len(S33.ARMS)
    assert config_side["ok"].all(), config_side[~config_side["ok"]].to_string()
    # Every other S3.3 arm must be a sibling. The count itself is *not* pinned:
    # S3.5 added four more variants over the same `_base_fb.yaml`, which widens
    # the group and strengthens the check. Pinning the count would make this
    # test fail whenever the ablation grows, which is testing the calendar.
    assert config_side["covers_the_ablation"].all()
    assert (config_side["n_siblings"] >= len(S33.ARMS) - 1).all()


@pytest.mark.skipif(
    not (REPO_ROOT / "results" / "pretrain" / "fb_ratio100_seed0" / "COMPLETE").exists(),
    reason="S3.3 checkpoints absent",
)
def test_the_broken_accept_counter_is_never_read() -> None:
    """`rejection_rate` was structurally 1.0 in these runs; it must not appear.

    The per-reason counts are sound and are what the table carries, normalised
    by the one denominator that was actually recorded.
    """
    out = S33.prior_rejections()

    assert "rejection_rate" not in out.columns
    assert not out["accept_counter_valid_in_these_runs"].any()
    assert "rejections_per_thermo_table_attempt" in out.columns
    # The realised mixture has to match what each arm asked for, or the two
    # sweeps are not the sweeps they claim to be.
    asked = out["thermo_frac_requested"].to_numpy()
    got = out["thermo_frac_realised_mean"].to_numpy()
    np.testing.assert_allclose(got, asked, atol=0.01)


@pytest.mark.skipif(
    not (EVAL_DIR / S33.RUN / "predictions.parquet").exists(),
    reason="results/ absent",
)
def test_real_results_carry_every_arm_and_three_seeds() -> None:
    pytest.importorskip("pyarrow")
    predictions, consistency = S33.load()

    assert set(S33.ARMS) <= set(predictions["method"].unique())
    assert S33.CONSTANT in set(predictions["method"].unique())
    assert sorted(predictions["seed"].unique()) == list(S33.SEEDS)
    if not consistency.empty:
        assert set(S33.ARMS) <= set(consistency["method"].unique())


def test_a_single_seed_still_selects_an_arm() -> None:
    """With one seed every std is NaN; the rule must not rule out everything.

    Left as NaN the eligibility comparison is NaN -> False for all six arms and
    the report selects nothing, which reads as "no decision yet" rather than as
    a bug. A one-seed run has no measurable scatter, so the tolerance is zero.
    """
    metrics = _metrics_frame(
        [
            ("fb_ratio000", 0.400, np.nan, 0.90, 0.010, 0.02, 1.0),
            ("fb_ratio100", 0.100, np.nan, 0.90, 0.020, 0.05, 1.0),
            (S33.CONSTANT, 0.450, np.nan, 0.60, 0.000, 0.00, np.nan),
        ]
    )
    out = S33.arm_selection(metrics)

    assert out["selected"].sum() == 1
    assert out.loc[out["selected"], "arm"].iloc[0] == "fb_ratio100"
    assert out["pooled_seed_std_mae"].iloc[0] == 0.0
