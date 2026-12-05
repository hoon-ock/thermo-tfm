"""Tests for the Stage 2 synthesis rollups.

A synthesis has a failure mode its inputs do not: every number it prints is
already committed somewhere, so a wrong aggregate looks exactly like a right
one. The four shapes that have actually gone wrong in this project are pinned
here, retargeted from Stage 1's grid to Stage 2's:

* pooling before aggregating (`pooled` in S1.7c, which inflated a published
  number by 80%);
* reading a consistency column on its own, when three of the five are satisfied
  for free by a prediction that has collapsed;
* ranking methods that three seeds cannot separate;
* letting an `undefined` cell read as a pass.

Each test asserts the right answer **and** that the known-wrong answer is
absent, so a regression into the historical bug fails rather than merely
changing a number.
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
    """Import ``experiments/archive/stage2_summary.py``, which is a script, not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "stage2_summary.py"
    spec = importlib.util.spec_from_file_location("stage2_summary", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage2_summary"] = module
    spec.loader.exec_module(module)
    return module


S2 = _report_module()

_HAVE_TABLES = (TABLE_DIR / "stage2_accuracy_by_method.csv").exists()
needs_tables = pytest.mark.skipif(not _HAVE_TABLES, reason="stage2 tables not built")


# -- builders --------------------------------------------------------------- #


def _accuracy_frame(rows) -> pd.DataFrame:
    """`rows` is (split, task, method, mae)."""
    return pd.DataFrame(
        [
            {
                "split": split, "task": task, "method": method,
                "mae_mean": mae, "mae_std": 0.01,
                "rmse_mean": mae * 1.3, "rmse_std": 0.01, "n_seeds": 3,
            }
            for split, task, method, mae in rows
        ]
    )


def _calibration_frame(rows) -> pd.DataFrame:
    """`rows` is (split, task, method, coverage, width)."""
    return pd.DataFrame(
        [
            {
                "split": split, "task": task, "method": method,
                "coverage_90_mean": cov, "coverage_90_std": 0.01,
                "interval_width_90_mean": width, "interval_width_90_std": 0.01,
                "nll_mean": 0.0, "nll_std": 0.1,
                "nll_median_mean": 0.0, "nll_median_std": 0.1, "n_seeds": 3,
            }
            for split, task, method, cov, width in rows
        ]
    )


def _per_seed_frame(methods) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "d1_thermoml", "task": "xsys_pair_k0", "method": m,
                "seed": s, "mae": 0.1, "coverage_90": 0.9, "nll_median": 0.0,
                "n_overconfident": 0, "n_rows": 100, "n_systems": 50,
            }
            for m in methods for s in (0, 1, 2)
        ]
    )


def _consistency_frame(rows) -> pd.DataFrame:
    """`rows` is (method, pure_limit, gd, roughness, oscillation)."""
    out = []
    for method, limit, gd, rough, osc in rows:
        out.append(
            {
                "split": "d1_thermoml", "method": method,
                "pure_limit_max_mean": limit, "pure_limit_max_std": 0.0,
                "gd_residual_norm_mean": gd, "gd_residual_norm_std": 0.0,
                "gd_integral_mismatch_norm_mean": gd, "gd_integral_mismatch_norm_std": 0.0,
                "roughness_norm_mean": rough, "roughness_norm_std": 0.0,
                "slope_oscillation_mean": osc, "slope_oscillation_std": 0.0,
                "n_seeds": 3,
            }
        )
    return pd.DataFrame(out)


def _pass_rate_frame(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "d1_thermoml", "method": m, "pass_rate_mean": rate,
                "pass_rate_std": 0.1, "n_systems": 40, "n_seeds": 3,
            }
            for m, rate in rows
        ]
    )


def _patch(monkeypatch, mapping) -> None:
    """Point `_read` at in-memory frames, keyed by filename substring."""

    def fake(name):
        for key, frame in mapping.items():
            if key in name:
                return frame
        raise FileNotFoundError(name)

    monkeypatch.setattr(S2, "_read", fake)


# -- skill: per cell, then median over cells -------------------------------- #


def test_median_skill_is_a_median_over_cells_not_a_pooled_ratio(monkeypatch) -> None:
    """The S1.7c bug shape, retargeted to Stage 2's grid.

    Three tiny cells where the method is far better than the floor, and one
    large cell where it is barely better. Per cell then median gives ~0.90;
    pooling the errors first and taking one ratio gives ~0.09. The second is
    what a reader would get by dividing column sums, and it is 10x wrong.
    """
    rows = []
    for i in range(3):
        rows += [("d1_thermoml", f"t{i}", "tabpfn", 0.01),
                 ("d1_thermoml", f"t{i}", "constant", 0.10)]
    rows += [("d1_thermoml", "big", "tabpfn", 10.0),
             ("d1_thermoml", "big", "constant", 11.0)]
    _patch(monkeypatch, {"s24_accuracy": _accuracy_frame(rows)})

    rollup = S2.accuracy_rollup()
    out = S2.accuracy_by_method(rollup).set_index("method")

    assert out.loc["tabpfn", "median_skill"] == pytest.approx(0.90)
    pooled = 1 - (0.01 * 3 + 10.0) / (0.10 * 3 + 11.0)
    assert out.loc["tabpfn", "median_skill"] != pytest.approx(pooled, abs=1e-3)


def test_constant_scores_exactly_zero_skill_against_itself(monkeypatch) -> None:
    """The floor is the origin of this axis, so it must land on it exactly."""
    rows = [("d1_thermoml", "t0", "constant", 0.3),
            ("d1_thermoml", "t0", "tabpfn", 0.15)]
    _patch(monkeypatch, {"s24_accuracy": _accuracy_frame(rows)})

    out = S2.accuracy_by_method(S2.accuracy_rollup()).set_index("method")

    assert out.loc["constant", "median_skill"] == 0.0
    assert int(out.loc["constant", "n_beats_constant"]) == 0
    assert out.loc["tabpfn", "median_skill"] == pytest.approx(0.5)


def test_lost_cells_names_every_cell_it_counts(monkeypatch) -> None:
    rows = [("d1_thermoml", "t0", "constant", 0.3),
            ("d1_thermoml", "t0", "tabpfn", 0.15),
            ("d2_brouwer", "t0", "constant", 0.3),
            ("d2_brouwer", "t0", "tabpfn", 0.45)]
    _patch(monkeypatch, {"s24_accuracy": _accuracy_frame(rows)})

    out = S2.accuracy_by_method(S2.accuracy_rollup()).set_index("method")

    assert int(out.loc["tabpfn", "n_cells"]) == 2
    assert int(out.loc["tabpfn", "n_beats_constant"]) == 1
    assert out.loc["tabpfn", "lost_cells"] == "D2/t0"


def test_an_unknown_split_raises_rather_than_dropping_a_dataset(monkeypatch) -> None:
    rows = [("d4_future", "t0", "constant", 0.3), ("d4_future", "t0", "tabpfn", 0.1)]
    _patch(monkeypatch, {"s24_accuracy": _accuracy_frame(rows)})

    with pytest.raises(ValueError, match="unknown split"):
        S2.accuracy_rollup()


# -- calibration: coverage is not readable without width -------------------- #


def test_band_is_inclusive_at_both_ends(monkeypatch) -> None:
    rows = [("d1_thermoml", "t0", "tabpfn", S2.BAND_LOW, 0.5),
            ("d1_thermoml", "t1", "tabpfn", S2.BAND_HIGH, 0.5)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["tabpfn"]),
    })

    out = S2.calibration_band().set_index("method")

    assert int(out.loc["tabpfn", "n_in_band"]) == 2
    assert out.loc["tabpfn", "misses"] == ""


def test_band_excludes_just_outside_and_records_the_direction(monkeypatch) -> None:
    rows = [("d1_thermoml", "lo", "tabpfn", S2.BAND_LOW - 1e-6, 0.5),
            ("d1_thermoml", "hi", "tabpfn", S2.BAND_HIGH + 1e-6, 0.5)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["tabpfn"]),
    })

    out = S2.calibration_band().set_index("method")

    assert int(out.loc["tabpfn", "n_in_band"]) == 0
    misses = out.loc["tabpfn", "misses"]
    assert "D1/hi=0.950" in misses and "D1/lo=0.800" in misses


def test_identical_coverage_is_separated_by_width(monkeypatch) -> None:
    """The half of calibration coverage cannot show.

    Two methods at exactly the same coverage and the same in-band count, one of
    them 25x wider. Reported on coverage alone they are indistinguishable; the
    wide one is hedging. This is the shape the shrinkage finding says the
    frozen TFMs are partly in on D1 at k = 0.
    """
    rows = [("d1_thermoml", "t0", "tabpfn", 0.90, 0.2),
            ("d1_thermoml", "t0", "xgboost", 0.90, 5.0)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["tabpfn", "xgboost"]),
    })

    out = S2.calibration_band().set_index("method")

    assert out.loc["tabpfn", "n_in_band"] == out.loc["xgboost", "n_in_band"]
    assert out.loc["xgboost", "width_median"] == 25 * out.loc["tabpfn", "width_median"]


def test_unclassified_method_raises_rather_than_joining_the_ranking(monkeypatch) -> None:
    """Six wrappers are still deferred; none may default into the comparison."""
    rows = [("d1_thermoml", "t0", "hanna", 0.9, 0.5)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["hanna"]),
    })

    with pytest.raises(ValueError, match="absent from UNCERTAINTY_SOURCE"):
        S2.calibration_band()


def test_width_is_constant_flags_an_assumed_sigma(monkeypatch) -> None:
    """UNIFAC's interval is a hand-set number, identical on every row."""
    width = 2 * S2.Z_90 * 0.2
    rows = [("d1_thermoml", f"t{i}", "unifac", 0.7, width) for i in range(3)]
    rows += [("d1_thermoml", f"t{i}", "tabpfn", 0.9, 0.5 + 0.01 * i) for i in range(3)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["unifac", "tabpfn"]),
    })

    out = S2.calibration_band().set_index("method")

    assert bool(out.loc["unifac", "width_is_constant"])
    assert not bool(out.loc["tabpfn", "width_is_constant"])
    assert out.loc["unifac", "implied_sigma_median"] == pytest.approx(0.2)
    assert not bool(out.loc["unifac", "rankable"])


def test_the_sigma_floor_is_reported_and_does_not_bind(monkeypatch) -> None:
    """A project-applied uncertainty choice gets stated, not left in the source."""
    rows = [("d1_thermoml", "t0", "tabpfn", 0.9, 0.15)]
    _patch(monkeypatch, {
        "s24_calibration": _calibration_frame(rows),
        "s24_per_seed": _per_seed_frame(["tabpfn"]),
    })

    out = S2.calibration_band().set_index("method")

    assert bool(out.loc["tabpfn", "sigma_floor_applied"])
    assert out.loc["tabpfn", "sigma_floor_implied_width"] == pytest.approx(
        2 * S2.Z_90 * S2.MEASUREMENT_SIGMA_FLOOR
    )
    assert not bool(out.loc["tabpfn", "sigma_floor_binds"])


# -- consistency: no column reads on its own -------------------------------- #


def test_nan_oscillation_is_neither_pass_nor_fail(monkeypatch) -> None:
    """`constant` has no oscillation to measure, and NaN must not read as a pass."""
    cons = _consistency_frame([
        ("constant", 0.21, 3e-14, 4e-12, np.nan),
        ("tabicl", 0.009, 0.154, 11.7, 2.35),
        ("tabpfn", 0.008, 0.204, 67.1, 13.5),
    ])
    _patch(monkeypatch, {
        "s24b_consistency": cons,
        "s24b_oscillation_pass_rate": _pass_rate_frame(
            [("constant", np.nan), ("tabicl", 0.69), ("tabpfn", 0.0)]
        ),
    })

    out = S2.consistency_rollup().set_index("method")

    assert out.loc["constant", "inside_oscillation_ceiling"] is None
    assert out.loc["tabicl", "inside_oscillation_ceiling"] is True
    assert out.loc["tabpfn", "inside_oscillation_ceiling"] is False


def test_the_collapse_trap_is_a_column_not_a_footnote(monkeypatch) -> None:
    """`constant` wins Gibbs-Duhem and loses pure limits, and the table says why.

    This is the trap S3.3 nearly fell into: three of the five metrics are
    satisfied for free by a prediction that has stopped varying. If a future
    reader sorts this table by `gd_residual_norm_mean` they land on `constant`
    first, so the reason has to travel with the number.
    """
    cons = _consistency_frame([
        ("constant", 0.2135, 3e-14, 4e-12, np.nan),
        ("tabicl", 0.0089, 0.154, 11.7, 2.35),
    ])
    _patch(monkeypatch, {
        "s24b_consistency": cons,
        "s24b_oscillation_pass_rate": _pass_rate_frame(
            [("constant", np.nan), ("tabicl", 0.69)]
        ),
    })

    out = S2.consistency_rollup()

    assert out.iloc[0]["method"] == "constant"          # best GD, worst predictor
    assert bool(out.iloc[0]["gd_residual_norm_mean__trivial_if_collapsed"])
    assert not bool(out.iloc[0]["pure_limit_max_mean__trivial_if_collapsed"])
    assert not bool(out.iloc[0]["slope_oscillation_mean__trivial_if_collapsed"])
    # The evidence for the flag travels beside it.
    assert out.iloc[0]["pure_limit_max_mean__constant_value"] == pytest.approx(0.2135)


# -- what three seeds can order --------------------------------------------- #


def test_separation_counts_and_names_the_pairs_it_cannot_order(monkeypatch) -> None:
    sep = pd.DataFrame(
        [
            {"axis": "shape", "method_a": "tabdpt", "method_b": "tabicl",
             "value_a": 0.64, "value_b": 0.69, "gap": 0.05, "pooled_std": 0.19,
             "gap_over_pooled_std": 0.263, "n_seeds_min": 3, "separated": False},
            {"axis": "shape", "method_a": "tabpfn", "method_b": "tabicl",
             "value_a": 0.0, "value_b": 0.69, "gap": 0.69, "pooled_std": 0.17,
             "gap_over_pooled_std": 4.06, "n_seeds_min": 3, "separated": True},
        ]
    )
    _patch(monkeypatch, {"s25_architecture_separation": sep})

    out = S2.separation().set_index("axis")

    assert int(out.loc["shape", "n_separated"]) == 1
    assert int(out.loc["shape", "n_pairs"]) == 2
    assert out.loc["shape", "closest_unseparated"] == "tabdpt-tabicl=0.26s"
    assert out.loc["shape", "separation_threshold_sigma"] == S2.SEPARATION_K


# -- the coverage ledger ---------------------------------------------------- #


def test_an_undefined_constraint_never_reads_as_passed(monkeypatch) -> None:
    """A metric undefined on a dataset is not a metric that dataset passed."""
    cover = pd.DataFrame(
        [
            {"constraint": "gibbs_duhem", "dataset": "D2", "status": "undefined",
             "n_systems_eligible": 0, "n_systems_scored": 0,
             "frac_infinite_dilution": 1.0,
             "measurable_reason": "needs a composition curve", "artifact": ""},
            {"constraint": "component_order_symmetry", "dataset": "D3",
             "status": "not_measured", "n_systems_eligible": 0,
             "n_systems_scored": 0, "frac_infinite_dilution": 0.97,
             "measurable_reason": "D3 stores no swapped orderings", "artifact": ""},
        ]
    )
    monkeypatch.setattr(S2, "_read", lambda name: cover)
    monkeypatch.setattr(S2, "_constraint_evidence", lambda: {})

    out = S2.rq1_verdict().set_index(["constraint", "dataset"])

    assert out.loc[("gibbs_duhem", "D2"), "verdict"] == "undefined"
    assert out.loc[("component_order_symmetry", "D3"), "verdict"] == "not_measured"
    assert set(out["verdict"]) & {"passed"} == set()


def test_a_directional_control_is_not_graded(monkeypatch) -> None:
    """D2 and D3's deviation bands are banded on a different quantity than D1's.

    The CSV says so in `measurable_reason`, and a verdict that ignored it would
    turn a control into a replication.
    """
    cover = pd.DataFrame(
        [
            {"constraint": "deviation_class_bias", "dataset": "D2",
             "status": "measured", "n_systems_eligible": 6416,
             "n_systems_scored": 50, "frac_infinite_dilution": 1.0,
             "measurable_reason": "a directional control, not a replication",
             "artifact": "s25_deviation_bias.csv"},
            {"constraint": "deviation_class_bias", "dataset": "D1",
             "status": "measured", "n_systems_eligible": 956,
             "n_systems_scored": 50, "frac_infinite_dilution": 0.0,
             "measurable_reason": "banded on the committed mean GE/RT label",
             "artifact": "s25_deviation_bias.csv"},
        ]
    )
    monkeypatch.setattr(S2, "_read", lambda name: cover)
    monkeypatch.setattr(
        S2, "_constraint_evidence",
        lambda: {("deviation_class_bias", "D1"): {"verdict": "failed"}},
    )

    out = S2.rq1_verdict().set_index(["constraint", "dataset"])

    assert out.loc[("deviation_class_bias", "D2"), "verdict"] == "control_only"
    assert out.loc[("deviation_class_bias", "D1"), "verdict"] == "failed"


def test_every_verdict_carries_its_rule(monkeypatch) -> None:
    """The CSV argues for itself; a verdict with no stated rule is an opinion."""
    cover = pd.DataFrame(
        [{"constraint": c, "dataset": "D1", "status": "measured",
          "n_systems_eligible": 956, "n_systems_scored": 40,
          "frac_infinite_dilution": 0.0, "measurable_reason": "", "artifact": ""}
         for c in S2.VERDICT_RULES]
    )
    monkeypatch.setattr(S2, "_read", lambda name: cover)
    monkeypatch.setattr(S2, "_constraint_evidence", lambda: {})

    out = S2.rq1_verdict()

    assert (out["verdict_rule"].str.len() > 0).all()


# -- the cross-stage table -------------------------------------------------- #


@needs_tables
def test_cross_stage_rows_are_marked_as_not_comparable() -> None:
    """S3.3's arms are a different statistic, run and code version.

    The direction and the mechanism match; the numbers are not paired. The
    table has to say so, or a later reader will put a 368k toy model's spread
    beside a production TFM's parity slope and call it a comparison.
    """
    out = pd.read_csv(TABLE_DIR / "stage2_shrinkage_rollup.csv")
    s33 = out[out["source"] == "s33_prediction_spread"]
    s24 = out[out["source"] == "s24_shrinkage"]

    assert len(s33) and not s33["comparable_with_s24"].any()
    assert s24["comparable_with_s24"].all()
    # Both sources populate the one orientation-normalised column.
    assert out["signal_tracked"].notna().all()


@needs_tables
def test_the_two_shrinkage_estimates_agree_on_the_tfms() -> None:
    """Observational (S2.4) and causal (S2.5a) are independent artifacts.

    They were written by different scripts from different runs, so their
    agreement is a real check rather than a tautology. S2.5a's own log puts the
    agreement at "within 0.12"; this pins that it did not drift.
    """
    out = pd.read_csv(TABLE_DIR / "stage2_shrinkage_rollup.csv").set_index("method")
    tfms = [m for m in S2.TFMS if m in out.index]

    assert len(tfms) == 4
    assert out.loc[tfms, "w_minus_one_minus_slope"].max() < 0.13


@needs_tables
def test_committed_tables_are_self_consistent() -> None:
    """`by_method` must not drift from the per-cell table it summarises."""
    rollup = pd.read_csv(TABLE_DIR / "stage2_accuracy_rollup.csv")
    by_method = pd.read_csv(TABLE_DIR / "stage2_accuracy_by_method.csv").set_index(
        "method"
    )
    recomputed = S2.accuracy_by_method(rollup).set_index("method")

    for method in by_method.index:
        assert by_method.loc[method, "median_skill"] == pytest.approx(
            recomputed.loc[method, "median_skill"], rel=1e-6
        )
        assert int(by_method.loc[method, "n_cells"]) == int(
            recomputed.loc[method, "n_cells"]
        )


@needs_tables
def test_the_committed_ledger_keeps_d2_and_d3_consistency_undefined() -> None:
    """The single most load-bearing fact about Stage 2's scope."""
    out = pd.read_csv(TABLE_DIR / "stage2_rq1_verdict.csv")
    curve_constraints = [
        "gibbs_duhem", "pure_component_limits", "curve_shape_oscillation",
    ]
    for constraint in curve_constraints:
        for dataset in ("D2", "D3"):
            row = out[(out["constraint"] == constraint) & (out["dataset"] == dataset)]
            assert row["verdict"].iloc[0] == "undefined", (constraint, dataset)
        d1 = out[(out["constraint"] == constraint) & (out["dataset"] == "D1")]
        assert d1["verdict"].iloc[0] != "undefined"


# -- the dataset description table ------------------------------------------ #


@needs_tables
def test_the_dataset_table_says_which_one_carries_the_diagnosis() -> None:
    """D1 is the only dataset a consistency constraint can be computed on.

    This is the single most load-bearing fact about Stage 2's scope, and the
    table has to carry it rather than leaving it to the prose: 956 against 0
    and 0, mirrored by the fraction of rows at infinite dilution.
    """
    out = pd.read_csv(TABLE_DIR / "stage2_datasets.csv").set_index("dataset")

    assert int(out.loc["D1", "n_supports_gibbs_duhem"]) == 956
    assert int(out.loc["D2", "n_supports_gibbs_duhem"]) == 0
    assert int(out.loc["D3", "n_supports_gibbs_duhem"]) == 0
    assert out.loc["D1", "frac_infinite_dilution"] == 0.0
    assert out.loc["D2", "frac_infinite_dilution"] == 1.0
    assert out.loc["D3", "frac_infinite_dilution"] > 0.96


@needs_tables
def test_ionic_liquids_live_only_in_d3_and_the_count_is_the_union() -> None:
    """The corrected count, and the fact that prompted correcting it."""
    out = pd.read_csv(TABLE_DIR / "stage2_datasets.csv").set_index("dataset")

    assert int(out.loc["D3", "distinct_ionic_liquids"]) == 242
    assert int(out.loc["D2", "distinct_ionic_liquids"]) == 0
    assert int(out.loc["D1", "distinct_ionic_liquids"]) == 0


@needs_tables
def test_every_dataset_carries_its_description_and_its_limitation() -> None:
    """A size table with no statement of what the data *is* is not a section."""
    out = pd.read_csv(TABLE_DIR / "stage2_datasets.csv")

    for column in ("name", "property", "geometry", "role", "limitation"):
        assert (out[column].str.len() > 10).all(), column
    assert set(out["dataset"]) == {"D1", "D2", "D3"}
