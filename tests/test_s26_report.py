"""Tests for the S2.6 GP-baseline report.

This run exists to produce a comparison, so its failure mode is a comparison
that looks fine and is not one. Three ways that happens, all pinned here:

* the methods did not actually see the same query systems, so the pairing the
  run was designed around never held;
* S2.6's rows get pooled with S2.4's, which measure the same statistic on a
  different partition;
* `run_consistency` swallowed a method's failures into a silent counter and the
  shorter table read as a smaller sample rather than as a failure.

Fixtures are in-memory frames matching the saved schema, so these run with no
`results/` present.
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
    path = REPO_ROOT / "experiments" / "archive" / "s26_report.py"
    spec = importlib.util.spec_from_file_location("s26_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s26_report"] = module
    spec.loader.exec_module(module)
    return module


S26 = _report_module()

_HAVE_TABLES = (TABLE_DIR / "s26_accuracy.csv").exists()
needs_tables = pytest.mark.skipif(not _HAVE_TABLES, reason="S2.6 tables not built")

SPLIT, TASK = S26.SPLIT, S26.TASK


def _predictions(rows) -> pd.DataFrame:
    """`rows` is (method, seed, system_id, y_true, pred_mean)."""
    out = []
    for i, (method, seed, system, y_true, pred) in enumerate(rows):
        out.append(
            {
                "method": method, "seed": seed, "split": SPLIT, "task": TASK,
                "system_id": system, "model_name": "real", "n_context": 1000,
                "query_index": i, "T_K": 298.15, "x1": 0.5,
                "y_true": y_true, "pred_mean": pred, "pred_std": 0.3,
                "pred_lo90": pred - 0.5, "pred_hi90": pred + 0.5, "log_prob": -0.5,
            }
        )
    return pd.DataFrame(out)


def _consistency(rows) -> pd.DataFrame:
    """`rows` is (method, seed, system_id, oscillation)."""
    out = []
    for method, seed, system, osc in rows:
        out.append(
            {
                "method": method, "seed": seed, "split": SPLIT,
                "system_id": system, "model_name": "real", "T_K": 298.15,
                "n_context": 10,
                "pure_limit_1": 0.01, "pure_limit_2": 0.01, "pure_limit_max": 0.01,
                "roughness": 0.1, "roughness_norm": 0.1, "slope_oscillation": osc,
                "gd_residual": 0.1, "gd_residual_norm": 0.1, "gd_max": 0.1,
                "gd_integral_mismatch": 0.1, "gd_integral_mismatch_norm": 0.1,
            }
        )
    return pd.DataFrame(out)


# -- the pairing this run was designed around ------------------------------- #


def test_pairing_check_passes_when_every_method_sees_the_same_systems() -> None:
    rows = [
        (m, seed, f"sys_{i}", 1.0, 0.9)
        for m in ("gp", "tabpfn", "constant")
        for seed in (0, 1)
        for i in range(3)
    ]
    out = S26.pairing_check(_predictions(rows))

    assert out["is_subset_of_subject"].all()
    assert (out["frac_shared"] == 1.0).all()
    assert set(out["n_systems"]) == {3}


def test_pairing_check_catches_a_method_on_a_different_sample() -> None:
    """The exact confound this run was shaped to avoid.

    `tabpfn` here saw `sys_9`, which the GP never scored. Pooling the two would
    compare scores on different problems -- which is what S2.4's UNIFAC rows do
    and why they carry `sample_matched = False`.
    """
    rows = [("gp", 0, f"sys_{i}", 1.0, 0.9) for i in range(3)]
    rows += [("tabpfn", 0, s, 1.0, 0.9) for s in ("sys_0", "sys_1", "sys_9")]
    out = S26.pairing_check(_predictions(rows)).set_index("method")

    assert bool(out.loc["gp", "is_subset_of_subject"])
    assert not bool(out.loc["tabpfn", "is_subset_of_subject"])
    assert out.loc["tabpfn", "frac_shared"] == pytest.approx(2 / 3)


def test_unifac_serving_fewer_systems_is_not_a_pairing_failure() -> None:
    """UNIFAC lacks DDBST groups for some molecules; that is the method, not the split."""
    rows = [("gp", 0, f"sys_{i}", 1.0, 0.9) for i in range(3)]
    rows += [("unifac", 0, "sys_0", 1.0, 0.9)]
    out = S26.pairing_check(_predictions(rows)).set_index("method")

    assert bool(out.loc["unifac", "is_subset_of_subject"])
    assert int(out.loc["unifac", "n_systems"]) == 1


def test_seed_variation_is_labelled_by_what_actually_varies() -> None:
    """The GP is deterministic given the partition; a TFM is not.

    `GPRegressor` hardcodes `random_state=0` and `_simple_factory` ignores the
    seed, so a GP seed std measures the split alone. Reading it as a model's
    run-to-run spread would overstate how stable the GP is relative to a TFM.
    """
    rows = [(m, 0, "sys_0", 1.0, 0.9) for m in ("gp", "tabpfn", "constant", "unifac")]
    out = S26.pairing_check(_predictions(rows)).set_index("method")

    assert not bool(out.loc["gp", "seed_varies_model"])
    assert not bool(out.loc["constant", "seed_varies_model"])
    assert not bool(out.loc["unifac", "seed_varies_model"])
    assert bool(out.loc["tabpfn", "seed_varies_model"])


# -- the silent consistency failure ----------------------------------------- #


def test_a_method_missing_from_the_grid_is_reported_not_hidden() -> None:
    """`run_consistency` counts failures into a local it never prints.

    A GP that died on half the systems would otherwise look like a method with
    a smaller sample. The audit turns the row count back into a verdict.
    """
    rows = [("tabpfn", 0, f"sys_{i}", 1.0) for i in range(4)]
    rows += [("gp", 0, "sys_0", 1.0), ("gp", 0, "sys_1", 1.0)]
    out = S26.coverage_audit(pd.DataFrame(), _consistency(rows)).set_index("method")

    assert bool(out.loc["tabpfn", "complete"])
    assert not bool(out.loc["gp", "complete"])
    assert int(out.loc["gp", "n_missing"]) == 2


def test_a_complete_grid_reports_complete() -> None:
    rows = [(m, 0, f"sys_{i}", 1.0) for m in ("gp", "tabpfn") for i in range(4)]
    out = S26.coverage_audit(pd.DataFrame(), _consistency(rows))

    assert out["complete"].all()
    assert (out["n_missing"] == 0).all()


def test_nan_oscillation_is_not_counted_as_inside_the_band() -> None:
    """`constant` produces an undefined oscillation; it must not score a pass."""
    rows = [("constant", 0, "sys_0", np.nan), ("gp", 0, "sys_0", 1.0)]
    out = S26.oscillation_pass_rate(_consistency(rows))

    assert set(out["method"]) == {"gp"}


# -- the two runs must not be pooled ---------------------------------------- #


@needs_tables
def test_s26_is_never_marked_as_sharing_s24s_partition() -> None:
    """Different query samples, by construction: stream_key changed after S2.4."""
    out = pd.read_csv(TABLE_DIR / "s26_vs_s24.csv")

    assert len(out)
    assert not out["same_partition"].any()


@needs_tables
def test_the_gp_is_present_in_s26_and_absent_from_s24() -> None:
    """The hole this run exists to fill, asserted from both sides."""
    out = pd.read_csv(TABLE_DIR / "s26_vs_s24.csv").set_index("method")

    assert S26.SUBJECT in out.index
    assert pd.notna(out.loc[S26.SUBJECT, "mae_s26"])
    assert pd.isna(out.loc[S26.SUBJECT, "mae_s24"])
    assert "absent from S2.4" in str(out.loc[S26.SUBJECT, "note"])


@needs_tables
def test_the_committed_run_is_internally_paired() -> None:
    out = pd.read_csv(TABLE_DIR / "s26_pairing_check.csv")

    assert out["is_subset_of_subject"].all(), out[~out["is_subset_of_subject"]].to_string()
    assert sorted(out["seed"].unique()) == [0, 1, 2]


@needs_tables
def test_coverage_is_read_with_width() -> None:
    """Both columns present, so neither can be quoted alone."""
    out = pd.read_csv(TABLE_DIR / "s26_calibration.csv")

    assert {"coverage_90_mean", "interval_width_90_mean", "in_g4_band"} <= set(out.columns)


def test_a_capped_smoke_run_is_refused_not_reported(tmp_path, monkeypatch) -> None:
    """`--max-systems N` caps the dataset, which collapses the context with it.

    The S2.6 smoke ran at 17 context rows against the configured 1,000 and
    scored one query system. Its directory is named exactly like a real one, so
    the refusal has to key on the saved config rather than on anyone
    remembering to delete it.
    """
    pytest.importorskip("pyarrow")
    run_dir = tmp_path / S26.RUNS[0]
    run_dir.mkdir(parents=True)
    _predictions([("gp", 0, "sys_0", 1.0, 0.9)]).to_parquet(
        run_dir / "predictions.parquet"
    )
    (run_dir / "config.json").write_text(
        '{"max_systems": 3, "max_systems_consistency": 3, "elapsed_seconds": 1.0}'
    )
    monkeypatch.setattr(S26, "EVAL_DIR", tmp_path)

    with pytest.raises(SystemExit, match="smoke test, not a result"):
        S26.load_runs()


def test_an_uncapped_run_is_accepted(tmp_path, monkeypatch) -> None:
    pytest.importorskip("pyarrow")
    run_dir = tmp_path / S26.RUNS[0]
    run_dir.mkdir(parents=True)
    _predictions([("gp", 0, "sys_0", 1.0, 0.9)]).to_parquet(
        run_dir / "predictions.parquet"
    )
    (run_dir / "config.json").write_text(
        '{"max_systems": null, "max_systems_consistency": 40, "elapsed_seconds": 1.0}'
    )
    monkeypatch.setattr(S26, "EVAL_DIR", tmp_path)

    predictions, consistency, configs = S26.load_runs()

    assert len(predictions) == 1
    assert consistency.empty
    assert len(configs) == 1
