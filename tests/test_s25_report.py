"""Tests for the S2.5 diagnosis report's aggregation.

Three of this project's recorded bugs were aggregation errors that produced a
plausible number: a pooled statistic standing in for a per-system one, a flat
mean of a raw column standing in for a median of a normalised one, and an
inline snippet nobody could regenerate. S2.5 adds a signed statistic on a
4-to-8-system band, which is exactly the shape where such an error survives
review -- so the invariants are pinned here rather than argued in the log.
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
    """Import ``experiments/archive/s25_report.py``, which is a script, not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "s25_report.py"
    spec = importlib.util.spec_from_file_location("s25_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s25_report"] = module
    spec.loader.exec_module(module)
    return module


S25 = _report_module()

_HAVE_RESULTS = (EVAL_DIR / "s24_d1" / "predictions.parquet").exists()
_HAVE_TABLES = (TABLE_DIR / "s25_deviation_bias.csv").exists()
needs_results = pytest.mark.skipif(not _HAVE_RESULTS, reason="results/ absent")
needs_tables = pytest.mark.skipif(not _HAVE_TABLES, reason="s25 tables not built")


def _rows(method, seed, y_true, pred, *, band_system="SYS_A", task="xsys_pair_k0"):
    """Prediction rows for one (method, seed) on one system."""
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return pd.DataFrame(
        {
            "method": method,
            "seed": seed,
            "split": "d1_thermoml",
            "dataset": "D1",
            "task": task,
            "system_id": band_system,
            "base_id": band_system,
            "ordering": "base",
            "y_true": y_true,
            "pred_mean": pred,
            "pred_lo90": pred - 1.0,
            "pred_hi90": pred + 1.0,
        }
    )


def _bands(mapping):
    return pd.DataFrame(
        {
            "base_id": list(mapping),
            "band": list(mapping.values()),
            "band_basis": "test",
            "band_value": 0.0,
        }
    )


# -- 1. the UNIFAC replacement ------------------------------------------- #


def test_stale_unifac_rows_are_replaced_not_averaged(tmp_path, monkeypatch):
    """The pre-fix UNIFAC rows in the sweeps must not survive the merge.

    12,110 of them sit in ``s24_d1`` and 493 in ``s24_d2``; they evaluate an
    activity-coefficient model at a descriptor value. Averaging them in would
    not crash, it would just make UNIFAC look broken.
    """
    sweep = _rows("unifac", 0, [1.0, 1.0], [9.0, 9.0])
    sweep = pd.concat([sweep, _rows("tabpfn", 0, [1.0, 1.0], [1.1, 1.1])])
    correct = _rows("unifac", 0, [1.0, 1.0], [1.2, 1.2])
    for frame, run in ((sweep, "s24_d1"), (correct, "s24_unifac")):
        (tmp_path / run).mkdir(parents=True)
        frame.drop(columns=["dataset", "base_id", "ordering"]).to_parquet(
            tmp_path / run / "predictions.parquet", index=False
        )
    monkeypatch.setattr(S25, "EVAL_DIR", tmp_path)
    preds, _ = S25.load_predictions(("s24_d1",))
    unifac = preds[preds["method"] == "unifac"]
    assert len(unifac) == 2
    assert set(unifac["pred_mean"]) == {1.2}, "stale UNIFAC rows survived"


# -- 2-3. the aggregation invariant --------------------------------------- #


def test_bias_is_per_seed_then_across_seeds():
    """Pooling seeds first would weight the seed with more rows more heavily.

    Seed 0 contributes 1 row with residual +3; seed 1 contributes 9 rows with
    residual -1. Per seed then across: (3 + -1)/2 = +1. Pooled first:
    (3 - 9)/10 = -0.6. The sign itself differs.
    """
    preds = pd.concat(
        [
            _rows("tabpfn", 0, [1.0], [4.0]),
            _rows("tabpfn", 1, [1.0] * 9, [0.0] * 9),
        ]
    )
    out, per_seed, _ = S25.deviation_bias(
        preds, _bands({"SYS_A": "positive"}), {("d1_thermoml", "tabpfn"): True}
    )
    assert sorted(np.round(per_seed["bias"], 6)) == [-1.0, 3.0]
    assert out["bias_mean"].iloc[0] == pytest.approx(1.0)
    assert out["bias_mean"].iloc[0] != pytest.approx(-0.6)


def test_band_absent_from_one_seed_does_not_borrow_the_others():
    """D1 ``family_k0`` really has a seed with no negative-deviation system."""
    preds = pd.concat(
        [
            _rows("tabpfn", 0, [-1.0], [0.0], band_system="NEG"),
            _rows("tabpfn", 1, [-1.0], [0.0], band_system="NEG"),
            _rows("tabpfn", 2, [1.0], [1.0], band_system="POS"),
        ]
    )
    out, _, _ = S25.deviation_bias(
        preds,
        _bands({"NEG": "negative", "POS": "positive"}),
        {("d1_thermoml", "tabpfn"): True},
    )
    neg = out[out["band"] == "negative"].iloc[0]
    assert int(neg["n_seeds"]) == 2
    assert int(neg["n_systems_min"]) == 1


# -- 4. join integrity and the swapped suffix ----------------------------- #


def test_unknown_system_raises_rather_than_producing_a_nan_band():
    """A NaN band is silently dropped from a groupby mean. Fail loudly."""
    preds = _rows("tabpfn", 0, [1.0], [1.0], band_system="UNKNOWN")
    with pytest.raises(AssertionError, match="no band"):
        S25.deviation_bias(
            preds, _bands({"SYS_A": "positive"}), {("d1_thermoml", "tabpfn"): True}
        )


def test_swapped_rows_join_to_their_base_band(tmp_path, monkeypatch):
    """``deviation`` is a property of the unordered pair, so the suffix must
    be stripped before the join -- otherwise a future run emitting both
    orderings would drop every swapped row."""
    frame = _rows("tabpfn", 0, [1.0], [1.0], band_system="SYS_A")
    swapped = _rows("tabpfn", 0, [1.0], [1.0], band_system="SYS_A_swapped")
    both = pd.concat([frame, swapped]).drop(
        columns=["dataset", "base_id", "ordering"]
    )
    (tmp_path / "s24_d1").mkdir(parents=True)
    both.to_parquet(tmp_path / "s24_d1" / "predictions.parquet", index=False)
    monkeypatch.setattr(S25, "EVAL_DIR", tmp_path)
    preds, stripped = S25.load_predictions(("s24_d1",))
    assert stripped["D1"] == 1
    assert set(preds["base_id"]) == {"SYS_A"}
    assert set(preds["ordering"]) == {"base", "swapped"}


# -- 5-6. the statistics themselves --------------------------------------- #


def test_bias_sign_convention():
    """Over-prediction is a positive bias. All of section 4 hangs on this."""
    preds = _rows("tabpfn", 0, [0.0, 0.0], [0.5, 0.5])
    out, _, _ = S25.deviation_bias(
        preds, _bands({"SYS_A": "near_ideal"}), {("d1_thermoml", "tabpfn"): True}
    )
    assert out["bias_mean"].iloc[0] == pytest.approx(0.5)


def test_bias_over_constant_is_nan_when_the_floor_is_near_zero():
    """A near-zero denominator produces a large finite ratio that looks like a
    finding. ``s24b_report.framing_comparison`` guards the same way."""
    preds = pd.concat(
        [
            _rows("constant", 0, [1.0], [1.0 + S25.SIGN_THRESHOLD / 10]),
            _rows("tabpfn", 0, [1.0], [1.5]),
        ]
    )
    _, per_seed, _ = S25.deviation_bias(
        preds,
        _bands({"SYS_A": "positive"}),
        {("d1_thermoml", "tabpfn"): True, ("d1_thermoml", "constant"): True},
    )
    assert per_seed["bias_over_constant"].isna().all()


def test_bias_over_constant_is_nan_for_a_method_on_a_different_sample():
    """UNIFAC's floor would come from a population it was not scored on."""
    preds = pd.concat(
        [
            _rows("constant", 0, [1.0], [2.0]),
            _rows("unifac", 0, [1.0], [1.5]),
        ]
    )
    _, per_seed, _ = S25.deviation_bias(
        preds,
        _bands({"SYS_A": "positive"}),
        {("d1_thermoml", "constant"): True, ("d1_thermoml", "unifac"): False},
    )
    unifac = per_seed[per_seed["method"] == "unifac"]
    assert unifac["bias_over_constant"].isna().all()


def test_sign_test_excludes_near_zero_truths():
    """Without the threshold the statistic is dominated by truths at +0.002."""
    y = [0.001, -0.001, 1.0, -1.0]
    preds = _rows("tabpfn", 0, y, [-1.0, 1.0, 1.0, 1.0])
    out, per_seed, _ = S25.deviation_bias(
        preds, _bands({"SYS_A": "positive"}), {("d1_thermoml", "tabpfn"): True}
    )
    assert int(per_seed["n_rows"].iloc[0]) == 4
    assert int(per_seed["n_rows_signtest"].iloc[0]) == 2
    # Of the two tested rows, only the -1.0 truth gets the wrong sign.
    assert per_seed["sign_error_rate"].iloc[0] == pytest.approx(0.5)


def test_constant_oscillation_is_undefined_not_a_failure():
    """A flat curve has no slope to oscillate. Counting NaN as a failed check
    would hand ``constant`` a 0.00 pass rate, which reads as a curve-shape
    violation when its actual violation is on the pure-component limits."""
    cons = pd.DataFrame(
        {
            "split": "d1_thermoml",
            "dataset": "D1",
            "method": ["constant", "tabicl"],
            "seed": 0,
            "base_id": "SYS_A",
            "slope_oscillation": [np.nan, 1.5],
            "pure_limit_max": 0.1,
            "gd_residual": 0.0,
            "gd_residual_norm": 0.0,
            "gd_integral_mismatch": 0.0,
            "gd_integral_mismatch_norm": 0.0,
            "roughness": 0.0,
            "roughness_norm": 0.0,
        }
    )
    out = S25.consistency_by_deviation(
        cons, _bands({"SYS_A": "positive"}), pd.Series({"SYS_A": 0.3})
    )
    rate = out.set_index("method")["oscillation_pass_rate_mean"]
    assert np.isnan(rate["constant"])
    assert rate["tabicl"] == pytest.approx(1.0)


# -- 9. the coverage matrix ----------------------------------------------- #


@needs_tables
def test_coverage_matrix_keeps_undefined_distinct_from_passed():
    cov = pd.read_csv(TABLE_DIR / "s25_rq1_coverage.csv")
    assert not ((cov["status"] == "measured") & (cov["n_systems_scored"] == 0)).any()
    assert (cov["n_systems_scored"] <= cov["n_systems_eligible"]).all()
    for constraint in ("pure_component_limits", "gibbs_duhem", "curve_shape_oscillation"):
        for dataset in ("D2", "D3"):
            row = cov[(cov["constraint"] == constraint) & (cov["dataset"] == dataset)]
            assert row["status"].iloc[0] == "undefined"
            assert row["measurable_reason"].iloc[0].strip()


@needs_tables
def test_every_method_has_a_sourced_architecture_label():
    fp = pd.read_csv(TABLE_DIR / "s25_failure_fingerprint.csv")
    assert fp["architecture_family"].notna().all()
    assert fp["architecture_source"].str.strip().str.len().gt(0).all()


# -- 8. the fingerprint is a view ----------------------------------------- #


@needs_tables
def test_fingerprint_does_not_drift_from_its_sources():
    """Every borrowed column must still equal the table it was read from."""
    fp = pd.read_csv(TABLE_DIR / "s25_failure_fingerprint.csv").set_index("method")
    checks = [
        ("s24_accuracy.csv", "mae_mean", "mae_d1_pair_k0",
         {"split": "d1_thermoml", "task": "xsys_pair_k0"}),
        ("s24_calibration.csv", "coverage_90_mean", "coverage_90_d1_mean",
         {"split": "d1_thermoml", "task": "xsys_pair_k0"}),
        ("s24_shrinkage.csv", "slope", "shrinkage_slope_d1_pair_k0",
         {"split": "d1_thermoml", "task": "xsys_pair_k0"}),
        ("s24b_oscillation_pass_rate.csv", "pass_rate_mean",
         "oscillation_pass_rate_d1_mean", {"split": "d1_thermoml"}),
        ("s24b_consistency.csv", "gd_residual_norm_mean",
         "gd_residual_norm_d1_mean", {"split": "d1_thermoml"}),
    ]
    for filename, source_col, fp_col, where in checks:
        src = pd.read_csv(TABLE_DIR / filename)
        for key, value in where.items():
            src = src[src[key] == value]
        src = src.set_index("method")[source_col]
        for method, value in src.items():
            if method not in fp.index or not np.isfinite(fp.loc[method, fp_col]):
                continue
            assert fp.loc[method, fp_col] == pytest.approx(value, rel=1e-9), (
                f"{fp_col} drifted from {filename}:{source_col} for {method}"
            )


# -- 12. the audit reproduces reality ------------------------------------- #


@needs_results
@needs_tables
def test_overlap_audit_matches_the_saved_results():
    """The log's central negative claims are claims about these numbers."""
    audit = pd.read_csv(TABLE_DIR / "s25_overlap_audit.csv")
    preds, _ = S25.load_predictions(S25.DEFAULT_RUNS)
    assert (audit["n_unmatched_metadata"] == 0).all()
    sub = audit[audit["comparison"] == "tfm_vs_unifac_query_set"]
    for row in sub.itertuples():
        a = S25._systems(preds, row.dataset, row.task, S25.REFERENCE_METHOD, row.seed)
        b = S25._systems(preds, row.dataset, row.task, "unifac", row.seed)
        assert len(a & b) == row.n_overlap
    # The confound the log reports: UNIFAC shares almost nothing with the TFMs.
    d2 = sub[(sub["dataset"] == "D2") & (sub["task"] == "xsys_pair_k0")]
    assert d2["n_overlap"].max() == 0


@needs_results
@needs_tables
def test_negative_band_bias_survives_a_wider_band_threshold(monkeypatch):
    """The finding must not be an artefact of where the band was cut."""
    bias = pd.read_csv(TABLE_DIR / "s25_deviation_bias.csv")
    base = bias[
        (bias["dataset"] == "D1")
        & (bias["task"] == "xsys_pair_k0")
        & (bias["band"] == "negative")
    ].set_index("method")["bias_mean"]

    monkeypatch.setattr(S25, "BAND_THRESHOLD", 0.10)
    monkeypatch.setattr(S25, "SIGN_THRESHOLD", 0.10)
    preds, stripped = S25.load_predictions(S25.DEFAULT_RUNS)
    cons, _ = S25.load_consistency()
    bands, _ = S25.system_bands()
    _, matched = S25.overlap_audit(preds, cons, stripped, 0)
    wider, _, _ = S25.deviation_bias(preds, bands, matched)
    moved = wider[
        (wider["dataset"] == "D1")
        & (wider["task"] == "xsys_pair_k0")
        & (wider["band"] == "negative")
    ].set_index("method")["bias_mean"]
    for method in ("tabpfn", "tabicl", "tabdpt", "causilo"):
        assert base[method] > 0 and moved[method] > 0, (
            f"{method}: negative-band bias changed sign under a wider band"
        )
