"""Tests for the Stage 1 rollup's aggregation.

The rollup exists because its four aggregates were first computed
interactively, and three of this project's recorded bugs were exactly that:
a hand-typed aggregate that looked plausible. The two statistics most likely
to go wrong the same way again are pinned here.

* ``median_ratio`` must be a median over tasks of the per-task ratio. A ratio
  of pooled means is dominated by the largest-error task and would read as a
  bigger or smaller prior effect than the tasks actually show.
* ``slope_oscillation`` is undefined for a flat prediction. Counting that NaN
  as a pass once gave the ``constant`` baseline perfect consistency.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = REPO_ROOT / "reports" / "tables"


def _report_module():
    """Import ``experiments/archive/stage1_summary.py``, which is a script, not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "stage1_summary.py"
    spec = importlib.util.spec_from_file_location("stage1_summary", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage1_summary"] = module
    spec.loader.exec_module(module)
    return module


S1 = _report_module()

_HAVE_TABLES = (TABLE_DIR / "stage1_accuracy_by_split.csv").exists()
needs_tables = pytest.mark.skipif(not _HAVE_TABLES, reason="stage1 tables not built")


# --------------------------------------------------------------------------- #
# median_ratio: median over tasks, never a ratio of pooled means
# --------------------------------------------------------------------------- #


def _rollup_frame(pairs, split="toy_real"):
    """Build an accuracy rollup directly, one row per (thermo, general) pair."""
    rows = [
        {
            "split": split,
            "task": f"task_{i}",
            "mae_thermo": thermo,
            "mae_general": general,
            "ratio_general_over_thermo": general / thermo,
            "thermo_wins": thermo < general,
        }
        for i, (thermo, general) in enumerate(pairs)
    ]
    frame = pd.DataFrame(rows)
    frame["split"] = pd.Categorical(frame["split"], categories=S1.SPLIT_ORDER, ordered=True)
    return frame


def test_median_ratio_is_median_of_ratios_not_ratio_of_means():
    # Ratios are 2.0, 2.0, 2.0 and one task with a huge absolute error at 1.1.
    # Median of ratios = 2.0. Ratio of pooled means = 11.06 / 10.03 = 1.10, the
    # wrong answer, because the one large-error task swamps the other three.
    pairs = [(0.01, 0.02), (0.01, 0.02), (0.01, 0.02), (10.0, 11.0)]
    out = S1.accuracy_by_split(_rollup_frame(pairs))

    assert out.loc[0, "median_ratio"] == pytest.approx(2.0)

    pooled = sum(g for _, g in pairs) / sum(t for t, _ in pairs)
    assert pooled == pytest.approx(1.1027, abs=1e-3)
    assert out.loc[0, "median_ratio"] != pytest.approx(pooled, abs=0.1)


def test_wins_and_lost_tasks_agree():
    pairs = [(0.02, 0.01), (0.01, 0.02), (0.01, 0.02)]  # thermo loses task_0 only
    out = S1.accuracy_by_split(_rollup_frame(pairs))

    assert out.loc[0, "n_tasks"] == 3
    assert out.loc[0, "thermo_wins"] == 2
    assert out.loc[0, "lost_tasks"] == "task_0"


def test_min_and_max_ratio_bracket_the_median():
    pairs = [(0.01, 0.005), (0.01, 0.02), (0.01, 0.04)]
    out = S1.accuracy_by_split(_rollup_frame(pairs)).iloc[0]

    assert out["min_ratio"] <= out["median_ratio"] <= out["max_ratio"]
    assert out["min_ratio"] == pytest.approx(0.5)
    assert out["max_ratio"] == pytest.approx(4.0)


def test_accuracy_rollup_ratio_direction_is_general_over_thermo(monkeypatch):
    """Above 1 must mean the thermodynamic prior helped."""
    acc = pd.DataFrame(
        [
            {"split": "toy_real", "task": "t", "method": S1.THERMO_ARM, "mae_mean": 0.05},
            {"split": "toy_real", "task": "t", "method": S1.GENERAL_ARM, "mae_mean": 0.10},
            {"split": "toy_real", "task": "t", "method": "nrtl_fit", "mae_mean": 0.01},
        ]
    )
    monkeypatch.setattr(S1, "_read", lambda name: acc)
    monkeypatch.setattr(S1, "ACCURACY_SOURCES", ("stub.csv",))

    out = S1.accuracy_rollup()
    assert len(out) == 1
    assert out.loc[0, "ratio_general_over_thermo"] == pytest.approx(2.0)
    assert bool(out.loc[0, "thermo_wins"]) is True


def test_accuracy_rollup_refuses_a_missing_arm(monkeypatch):
    acc = pd.DataFrame(
        [{"split": "toy_real", "task": "t", "method": S1.THERMO_ARM, "mae_mean": 0.05}]
    )
    monkeypatch.setattr(S1, "_read", lambda name: acc)
    monkeypatch.setattr(S1, "ACCURACY_SOURCES", ("stub.csv",))

    with pytest.raises(ValueError, match="no rows for"):
        S1.accuracy_rollup()


# --------------------------------------------------------------------------- #
# Calibration band: inclusive at both ends, no method dropped
# --------------------------------------------------------------------------- #


def _calibration_frame(by_method, widths=None):
    """One row per (method, task). ``widths`` defaults to a constant per method."""
    rows = []
    for method, covs in by_method.items():
        w = (widths or {}).get(method, [1.0] * len(covs))
        for i, (cov, width) in enumerate(zip(covs, w)):
            rows.append(
                {
                    "split": "toy_real",
                    "task": f"task_{i}",
                    "method": method,
                    "coverage_90_mean": cov,
                    "interval_width_90_mean": width,
                }
            )
    return pd.DataFrame(rows)


def test_band_is_inclusive_at_both_ends(monkeypatch):
    frame = _calibration_frame({"gp": [S1.BAND_LOW, S1.BAND_HIGH]})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band()
    assert out.loc[0, "n_in_band"] == 2
    assert out.loc[0, "misses"] == ""


def test_band_excludes_just_outside(monkeypatch):
    frame = _calibration_frame({"gp": [S1.BAND_LOW - 1e-6, S1.BAND_HIGH + 1e-6]})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band()
    assert out.loc[0, "n_in_band"] == 0
    # Both directions of failure are recorded, not just the narrow one.
    assert "task_0=" in out.loc[0, "misses"]
    assert "task_1=" in out.loc[0, "misses"]


def test_every_method_appears(monkeypatch):
    frame = _calibration_frame({"gp": [0.85], "nrtl_fit": [0.99], "unifac": [0.40]})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band()
    assert set(out["method"]) == {"gp", "nrtl_fit", "unifac"}
    # Intrinsic first, then attached by n_in_band desc, then method name.
    assert out["method"].tolist() == ["gp", "nrtl_fit", "unifac"]
    assert out["n_in_band"].tolist() == [1, 0, 0]


# --------------------------------------------------------------------------- #
# Interval width: the half of calibration that coverage alone cannot show
# --------------------------------------------------------------------------- #


def test_width_median_is_a_median_over_tasks(monkeypatch):
    """Same convention as coverage: median over tasks, not a pooled statistic."""
    frame = _calibration_frame({"gp": [0.9] * 4}, widths={"gp": [0.1, 0.2, 0.4, 10.0]})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band().iloc[0]
    assert out["width_median"] == pytest.approx(0.3)  # median(0.1,0.2,0.4,10) = 0.3
    assert out["width_min"] == pytest.approx(0.1)
    assert out["width_max"] == pytest.approx(10.0)
    # The one huge task must not drag the median, which a mean would.
    assert out["width_median"] != pytest.approx(2.675, abs=0.01)


def test_width_is_constant_flags_an_assumed_sigma(monkeypatch):
    """A width identical on every task is an assumption, not a prediction."""
    frame = _calibration_frame(
        {"unifac": [0.98] * 8, "gp": [0.9] * 8},
        widths={"unifac": [0.658] * 8, "gp": [0.658] * 7 + [0.659]},
    )
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band().set_index("method")
    assert bool(out.loc["unifac", "width_is_constant"]) is True
    assert bool(out.loc["gp", "width_is_constant"]) is False


def test_coverage_and_width_are_independent_columns(monkeypatch):
    """In-band coverage must not hide a useless width, nor the reverse."""
    sharp, wide = "toy_tfm_thermo", "toy_tfm_general"
    frame = _calibration_frame(
        {sharp: [0.88] * 4, wide: [0.88] * 4},
        widths={sharp: [0.2] * 4, wide: [5.0] * 4},
    )
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band().set_index("method")
    # Identical coverage, identical band count...
    assert out.loc[sharp, "n_in_band"] == out.loc[wide, "n_in_band"] == 4
    assert out.loc[sharp, "coverage_median"] == out.loc[wide, "coverage_median"]
    # ...but the width column separates them by 25x.
    assert out.loc[wide, "width_median"] / out.loc[sharp, "width_median"] == pytest.approx(25.0)


# --------------------------------------------------------------------------- #
# Consistency: a NaN oscillation is neither a pass nor a failure
# --------------------------------------------------------------------------- #


def _consistency_frame(rows):
    base = {c: 0.0 for c in S1.CONSISTENCY_COLUMNS}
    return pd.DataFrame([{**base, **row} for row in rows])


def test_nan_oscillation_is_neither_pass_nor_fail(monkeypatch):
    frame = _consistency_frame(
        [
            {"method": "constant", "slope_oscillation_mean": np.nan, "gd_residual_norm_mean": 0.0},
            {"method": S1.THERMO_ARM, "slope_oscillation_mean": 2.17, "gd_residual_norm_mean": 0.2},
            {"method": S1.GENERAL_ARM, "slope_oscillation_mean": 4.56, "gd_residual_norm_mean": 0.5},
        ]
    )
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.consistency_rollup().set_index("method")
    assert out.loc["constant", "inside_oscillation_ceiling"] is None
    assert out.loc[S1.THERMO_ARM, "inside_oscillation_ceiling"] is True
    assert out.loc[S1.GENERAL_ARM, "inside_oscillation_ceiling"] is False


def test_thermo_win_count_skips_columns_with_a_nan(monkeypatch):
    """A NaN on either arm must shrink the denominator, not score a win."""
    frame = _consistency_frame(
        [
            {
                "method": S1.THERMO_ARM,
                "pure_limit_max_mean": 0.03,
                "gd_residual_norm_mean": 0.18,
                "gd_integral_mismatch_norm_mean": 0.08,
                "roughness_norm_mean": 8.7,
                "slope_oscillation_mean": np.nan,
            },
            {
                "method": S1.GENERAL_ARM,
                "pure_limit_max_mean": 0.04,
                "gd_residual_norm_mean": 0.55,
                "gd_integral_mismatch_norm_mean": 0.16,
                "roughness_norm_mean": 50.2,
                "slope_oscillation_mean": 4.56,
            },
        ]
    )
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.consistency_rollup().set_index("method")
    assert out.loc[S1.THERMO_ARM, "thermo_better_than_general"] == "4/4"


def test_consistency_refuses_a_missing_column(monkeypatch):
    frame = pd.DataFrame([{"method": S1.THERMO_ARM, "pure_limit_max_mean": 0.03}])
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    with pytest.raises(ValueError, match="missing"):
        S1.consistency_rollup()


# --------------------------------------------------------------------------- #
# Only methods whose uncertainty is their own may be ranked on calibration
# --------------------------------------------------------------------------- #


def test_unclassified_method_raises_rather_than_joining_the_ranking(monkeypatch):
    """A new baseline must be classified deliberately, not default into the table."""
    frame = _calibration_frame({"toy_tfm_thermo": [0.9], "brand_new_model": [0.9]})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    with pytest.raises(ValueError, match="brand_new_model"):
        S1.calibration_band()


def test_rankable_marks_exactly_the_intrinsic_methods(monkeypatch):
    frame = _calibration_frame({m: [0.9] for m in S1.UNCERTAINTY_SOURCE})
    monkeypatch.setattr(S1, "_read", lambda name: frame)

    out = S1.calibration_band()
    assert set(out.loc[out["rankable"], "method"]) == {
        "toy_tfm_thermo",
        "toy_tfm_general",
        "gp",
    }
    # Row order itself carries the distinction, so a reader scanning the CSV
    # cannot mistake an attached interval for a competitor.
    assert out["rankable"].tolist() == sorted(out["rankable"].tolist(), reverse=True)


@needs_tables
def test_committed_calibration_table_separates_the_two_kinds():
    out = pd.read_csv(TABLE_DIR / "stage1_calibration_band.csv")
    assert set(out.loc[out["rankable"], "method"]) == {
        "toy_tfm_thermo",
        "toy_tfm_general",
        "gp",
    }
    assert out["rankable"].tolist() == sorted(out["rankable"].tolist(), reverse=True)
    # unifac is the extreme case: its interval never responds to the data.
    unifac = out.set_index("method").loc["unifac"]
    assert unifac["uncertainty_source"] == "attached"
    assert bool(unifac["width_is_constant"]) is True


# --------------------------------------------------------------------------- #
# interval_vs_error: the accuracy-to-calibration join
# --------------------------------------------------------------------------- #


def _ivse_inputs(rows):
    """``rows`` = (task, method, mae, width, coverage); returns the two frames."""
    acc = pd.DataFrame(
        [{"task": t, "method": m, "mae_mean": mae} for t, m, mae, _, _ in rows]
    )
    cal = pd.DataFrame(
        [
            {
                "task": t,
                "method": m,
                "interval_width_90_mean": w,
                "coverage_90_mean": c,
            }
            for t, m, _, w, c in rows
        ]
    )
    return acc, cal


def _patch_ivse(monkeypatch, acc, cal):
    def fake(name):
        return acc if "accuracy" in name else cal

    monkeypatch.setattr(S1, "_read", fake)


def test_implied_sigma_round_trips_through_the_width(monkeypatch):
    # The width a Gaussian with sigma = 0.2 actually produces. Feeding the
    # rounded 0.658 instead would recover 0.20002, which is the inversion
    # working correctly on a rounded input, not a bug.
    width = 2 * S1.Z_90 * 0.2
    acc, cal = _ivse_inputs([("t", "m", 0.1, width, 0.98)])
    _patch_ivse(monkeypatch, acc, cal)

    out = S1.interval_vs_error().iloc[0]
    assert out["half_width"] == pytest.approx(width / 2)
    # The inversion must be exact: sigma -> width -> sigma.
    assert out["implied_sigma"] * S1.Z_90 * 2 == pytest.approx(out["interval_width_90"])
    # And for a Gaussian method it recovers the sigma that produced the width.
    assert out["implied_sigma"] == pytest.approx(0.2, abs=1e-12)


def test_halfwidth_over_mae_is_per_row_not_pooled(monkeypatch):
    """A ratio of column means is not the per-task ratio this column states."""
    rows = [
        ("t1", "m", 0.01, 0.10, 0.9),   # half 0.05  -> ratio 5.0
        ("t2", "m", 10.0, 2.00, 0.9),   # half 1.00  -> ratio 0.1
    ]
    acc, cal = _ivse_inputs(rows)
    _patch_ivse(monkeypatch, acc, cal)

    out = S1.interval_vs_error().set_index("task")
    assert out.loc["t1", "halfwidth_over_mae"] == pytest.approx(5.0)
    assert out.loc["t2", "halfwidth_over_mae"] == pytest.approx(0.1)
    # The pooled version would be (0.05+1.00)/(0.01+10.0) = 0.105 for both.
    pooled = (0.05 + 1.00) / (0.01 + 10.0)
    assert out.loc["t1", "halfwidth_over_mae"] != pytest.approx(pooled, abs=0.01)


def test_mismatched_task_method_keys_raise(monkeypatch):
    acc, cal = _ivse_inputs([("t", "m", 0.1, 0.5, 0.9)])
    # A method the calibration table does not have.
    acc = pd.concat(
        [acc, pd.DataFrame([{"task": "t", "method": "ghost", "mae_mean": 0.2}])],
        ignore_index=True,
    )
    _patch_ivse(monkeypatch, acc, cal)

    with pytest.raises(ValueError, match="ghost"):
        S1.interval_vs_error()


# --------------------------------------------------------------------------- #
# The committed artifacts
# --------------------------------------------------------------------------- #


@needs_tables
def test_committed_tables_are_self_consistent():
    rollup = pd.read_csv(TABLE_DIR / "stage1_accuracy_rollup.csv")
    by_split = pd.read_csv(TABLE_DIR / "stage1_accuracy_by_split.csv")

    for _, row in by_split.iterrows():
        group = rollup[rollup["split"] == row["split"]]
        assert len(group) == row["n_tasks"]
        assert group["thermo_wins"].sum() == row["thermo_wins"]
        assert group["ratio_general_over_thermo"].median() == pytest.approx(
            row["median_ratio"], rel=1e-6
        )


@needs_tables
def test_committed_splits_cover_the_expected_axis():
    by_split = pd.read_csv(TABLE_DIR / "stage1_accuracy_by_split.csv")
    assert by_split["split"].tolist() == list(S1.SPLIT_ORDER)


@needs_tables
def test_stage1_summary_quotes_nothing_absent_from_its_csvs():
    """The crossover k the log quotes must be readable off the committed table."""
    kshot = pd.read_csv(TABLE_DIR / "stage1_kshot_crossover.csv")
    beats = kshot[kshot["thermo_beats_nrtl_fit"]]
    assert not beats.empty
    assert int(beats["k"].min()) == 10
