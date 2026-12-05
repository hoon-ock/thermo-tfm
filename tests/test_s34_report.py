"""Tests for the S3.4 report.

S3.4 is a two-arm controlled comparison, so its failure mode is a comparison
that looks fine and is not one. The first S3.4 run produced three of those at
once, and each is pinned here:

* the arm trained on a different prior than the one the step claims, with
  nothing in the artifacts saying so;
* the two arms scored on different query samples, so a delta between them
  measures the sample;
* an arm that has stopped predicting, which wins coverage and Gibbs-Duhem for
  free -- S3.3's collapsed arms held the best residual in that table.

Fixtures are in-memory frames matching the saved schema, so these run with no
`results/` present.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _report_module():
    path = REPO_ROOT / "experiments" / "archive" / "s34_report.py"
    spec = importlib.util.spec_from_file_location("s34_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s34_report"] = module
    spec.loader.exec_module(module)
    return module


S34 = _report_module()

SPLIT = S34.DATASETS["d1"]
TASK = "xsys_pair_k0"


def _predictions(rows) -> pd.DataFrame:
    """`rows` is (arm, method, seed, system_id, query_index, y_true, pred_mean)."""
    out = []
    for arm, method, seed, system, qi, y_true, pred in rows:
        out.append(
            {
                "method": method, "seed": seed, "split": SPLIT, "task": TASK,
                "system_id": system, "model_name": "real", "n_context": 1000,
                "query_index": qi, "T_K": 298.15, "x1": 0.5,
                "y_true": y_true, "pred_mean": pred, "pred_std": 0.3,
                "pred_lo90": pred - 0.5, "pred_hi90": pred + 0.5, "log_prob": -0.5,
                "arm": arm, "dataset": "d1", "run": f"s34_{arm}_d1_s{seed}",
            }
        )
    return pd.DataFrame(out)


def _both_arms(same_points: bool = True):
    rows = []
    for arm in ("thermo", "general"):
        for seed in (0, 1, 2):
            for i in range(4):
                # The floor is scored in both arms' configs, by construction.
                system = f"sys_{i}" if same_points or arm == "thermo" else f"other_{i}"
                rows.append((arm, "constant", seed, system, i, 1.0, 0.0))
                rows.append((arm, f"tabicl_{arm}", seed, system, i, 1.0, 0.9))
    return _predictions(rows)


# -- was it the same sample? ------------------------------------------------ #


def test_arm_pairing_passes_when_both_arms_saw_the_same_points() -> None:
    out = S34.arm_pairing_check(_both_arms(same_points=True))
    assert len(out) == 3, "one row per seed"
    assert out["identical_points"].all()
    assert out["identical_targets"].all()


def test_arm_pairing_fails_when_the_arms_saw_different_systems() -> None:
    out = S34.arm_pairing_check(_both_arms(same_points=False))
    assert not out["identical_points"].any()


def test_arm_pairing_reports_a_missing_arm_rather_than_passing() -> None:
    frame = _both_arms()
    out = S34.arm_pairing_check(frame[frame["arm"] == "thermo"])
    assert (out["arms_present"] == "thermo").all()
    assert out["identical_points"].isna().all(), "a missing arm is not a pass"


def test_arm_contrast_carries_the_pairing_verdict_rather_than_assuming_it() -> None:
    frame = _both_arms(same_points=False)
    acc, cal = S34.accuracy(frame), S34.calibration(frame)
    contrast = S34.arm_contrast(acc, cal, S34.arm_pairing_check(frame))
    assert len(contrast) == 1
    assert not bool(contrast["paired"].iloc[0])


# -- the floor must not be double-counted ----------------------------------- #


def test_the_floor_is_scored_once_even_though_both_arms_run_it() -> None:
    acc = S34.accuracy(_both_arms())
    floor = acc[acc["method"] == "constant"]
    assert len(floor) == 1
    assert int(floor["n_seeds"].iloc[0]) == 3, "three seeds, not six"


def test_skill_is_measured_against_the_floor_in_the_same_cell() -> None:
    acc = S34.accuracy(_both_arms())
    row = acc[acc["method"] == "tabicl_thermo"].iloc[0]
    # pred 0.9 against y 1.0 is MAE 0.1; the floor predicts 0.0, MAE 1.0.
    assert row["skill_vs_constant"] == 0.9


# -- is each arm still predicting? ------------------------------------------ #


def test_prediction_spread_sees_a_collapsed_arm() -> None:
    """Spread is measured *within* a system, so a system needs several queries."""
    rows = []
    for seed in (0, 1, 2):
        for sysi in range(2):
            for qi in range(3):
                system = f"sys_{sysi}"
                truth = float(qi)
                # thermo tracks the query; general returns one value regardless.
                rows.append(("thermo", "constant", seed, system, qi, truth, 0.0))
                rows.append(("thermo", "tabicl_thermo", seed, system, qi, truth, truth))
                rows.append(("general", "constant", seed, system, qi, truth, 0.0))
                rows.append(("general", "tabicl_general", seed, system, qi, truth, 0.5))
    spread = S34.prediction_spread(_predictions(rows)).set_index("method")
    assert float(spread.loc["tabicl_general", "pred_spread_mean"]) == 0.0
    assert float(spread.loc["tabicl_thermo", "pred_spread_mean"]) > 0.0
    # The ratio against the truth's own spread is what makes "collapsed" legible.
    assert float(spread.loc["tabicl_general", "pred_spread_over_truth"]) == 0.0
    assert float(spread.loc["tabicl_thermo", "pred_spread_over_truth"]) == 1.0


# -- which prior did these weights learn? ----------------------------------- #


def test_provenance_reads_the_resolved_weights_back(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(S34, "PRIOR_DIR", tmp_path)
    monkeypatch.setattr(S34, "PROVENANCE_CSV", tmp_path / "absent.csv")
    for arm, weights in (
        ("thermo", {"nrtl": 0.34, "wilson": 0.33, "uniquac": 0.33}),
        ("general", {}),
    ):
        for seed in (0, 1, 2):
            d = tmp_path / f"{arm}_s{seed}"
            d.mkdir()
            (d / "_slice_000000.json").write_text(
                json.dumps(
                    {
                        "arm": arm, "seed": seed, "steps_total": 2000,
                        "batch_size": 32,
                        "prior_config": f"configs/prior/s34_{arm}.yaml",
                        "prior_config_resolved": {
                            "kind": "mixed",
                            "thermo_frac": 1.0 if arm == "thermo" else 0.0,
                            "thermo": {"weights": weights},
                        },
                    }
                )
            )
    out = S34.provenance().set_index(["arm", "seed"])
    assert out.loc[("thermo", 0), "n_models"] == 3
    assert "uniquac=0.33" in out.loc[("thermo", 0), "weights"]
    assert out.loc[("general", 0), "thermo_frac"] == 0.0
    assert out["resolved_recorded"].all()


def test_provenance_says_missing_rather_than_guessing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(S34, "PRIOR_DIR", tmp_path)
    monkeypatch.setattr(S34, "PROVENANCE_CSV", tmp_path / "absent.csv")
    out = S34.provenance()
    assert (out["slice_json"] == "missing").all()
    assert out["thermo_frac"].isna().all()
    assert out["evidence"].isna().all(), "no evidence is not an attribution"


def test_provenance_falls_back_to_byte_identification(tmp_path, monkeypatch) -> None:
    """The general arm's prior predates the fix, so its json has only a path."""
    monkeypatch.setattr(S34, "PRIOR_DIR", tmp_path)
    csv = tmp_path / "prov.csv"
    pd.DataFrame(
        [
            {"arm": "general", "seed": s, "candidate_config":
             "configs/prior/s34_general.yaml", "thermo_frac": 0.0,
             "weights": "nrtl=0.5;wilson=0.5", "exact_match": 1}
            for s in (0, 1, 2)
        ]
        + [
            {"arm": "general", "seed": 0, "candidate_config":
             "configs/prior/s34_thermo.yaml", "thermo_frac": 1.0,
             "weights": "nrtl=0.5;wilson=0.5", "exact_match": 0}
        ]
    ).to_csv(csv, index=False)
    monkeypatch.setattr(S34, "PROVENANCE_CSV", csv)
    for seed in (0, 1, 2):
        d = tmp_path / f"general_s{seed}"
        d.mkdir()
        (d / "_slice_000000.json").write_text(
            json.dumps({"arm": "general", "seed": seed,
                        "prior_config": "configs/prior/s34_general.yaml"})
        )
    out = S34.provenance().set_index(["arm", "seed"])
    row = out.loc[("general", 0)]
    assert row["evidence"] == "byte_identified"
    assert row["thermo_frac"] == 0.0
    # thermo_frac 0 makes the weights column inert, and the table says so.
    assert bool(row["weights_apply"]) is False
    # A non-matching candidate must not be mistaken for the answer.
    assert row["matched_config"] == "configs/prior/s34_general.yaml"
    assert out.loc[("thermo", 0), "evidence"] is None or pd.isna(
        out.loc[("thermo", 0), "evidence"]
    )


def test_provenance_flags_a_slice_that_recorded_only_the_path(tmp_path, monkeypatch) -> None:
    """The first S3.4 run's shape: a path and no values."""
    monkeypatch.setattr(S34, "PRIOR_DIR", tmp_path)
    monkeypatch.setattr(S34, "PROVENANCE_CSV", tmp_path / "absent.csv")
    d = tmp_path / "thermo_s0"
    d.mkdir()
    (d / "_slice_000000.json").write_text(
        json.dumps({"arm": "thermo", "seed": 0,
                    "prior_config": "configs/prior/s34_thermo.yaml"})
    )
    out = S34.provenance()
    row = out[(out["arm"] == "thermo") & (out["seed"] == 0)].iloc[0]
    assert row["resolved_recorded"] is False or not bool(row["resolved_recorded"])


# -- did the right checkpoint get scored? ----------------------------------- #


def test_checkpoint_match_catches_a_miswired_array() -> None:
    cost = pd.DataFrame(
        [
            {"run": "s34_thermo_d1_s0", "arm": "thermo", "dataset": "d1",
             "seeds_run": "0", "model_path": "/w/results/s34_ckpt/thermo_s0/step-2000.ckpt",
             "elapsed_seconds": 1.0, "elapsed_hours": 1.0},
            {"run": "s34_thermo_d1_s1", "arm": "thermo", "dataset": "d1",
             "seeds_run": "1", "model_path": "/w/results/s34_ckpt/thermo_s0/step-2000.ckpt",
             "elapsed_seconds": 1.0, "elapsed_hours": 1.0},
        ]
    )
    out = S34.checkpoint_match(cost)
    assert bool(out.loc[0, "matches"])
    assert not bool(out.loc[1, "matches"]), "seed 1 scored seed 0's weights"


# -- the consistency grid fails quietly ------------------------------------- #


def _consistency(rows) -> pd.DataFrame:
    out = []
    for run, method, seed, system in rows:
        out.append(
            {
                "method": method, "seed": seed, "split": SPLIT,
                "system_id": system, "model_name": "real", "T_K": 298.15,
                "n_context": 10,
                "pure_limit_1": 0.01, "pure_limit_2": 0.01, "pure_limit_max": 0.01,
                "roughness": 0.1, "roughness_norm": 0.1, "slope_oscillation": 1.0,
                "gd_residual": 0.1, "gd_residual_norm": 0.1, "gd_max": 0.1,
                "gd_integral_mismatch": 0.1, "gd_integral_mismatch_norm": 0.1,
                "arm": "thermo", "dataset": "d1", "run": run,
            }
        )
    return pd.DataFrame(out)


def test_coverage_audit_turns_a_short_table_into_a_failure() -> None:
    rows = [("s34_thermo_d1_s0", "tabicl_thermo", 0, f"sys_{i}") for i in range(4)]
    rows += [("s34_thermo_d1_s0", "constant", 0, f"sys_{i}") for i in range(2)]
    out = S34.coverage_audit(_consistency(rows)).set_index("method")
    assert bool(out.loc["tabicl_thermo", "complete"])
    assert not bool(out.loc["constant", "complete"])
    assert int(out.loc["constant", "n_missing"]) == 2


def test_oscillation_pass_rate_is_empty_without_a_dense_grid() -> None:
    assert S34.oscillation_pass_rate(pd.DataFrame()).empty
    assert S34.consistency_rollup(pd.DataFrame()).empty


# -- the figure ------------------------------------------------------------- #


def test_arm_contrast_figure_draws_and_survives_a_missing_seed_std(tmp_path, monkeypatch) -> None:
    """A NaN std is the realistic single-seed case; it must not reach errorbar."""
    monkeypatch.setattr(S34, "FIGURE_DIR", tmp_path)
    contrast = pd.DataFrame(
        [
            {"split": SPLIT, "task": "xsys_pair_k0", "mae_thermo": 0.11,
             "mae_std_thermo": 0.01, "mae_general": 0.19, "mae_std_general": float("nan"),
             "coverage_thermo": 0.9, "coverage_general": 0.8,
             "width_thermo": 0.5, "width_general": 0.9, "mae_constant": 0.30,
             "paired": True},
        ]
    )
    vs = pd.DataFrame(
        [{"split": SPLIT, "task": "xsys_pair_k0", "method": "tabicl",
          "run": "s24 (frozen)", "mae_mean": 0.14, "mae_std": 0.01,
          "coverage_90_mean": 0.9, "interval_width_90_mean": 0.6}]
    )
    path = S34.arm_contrast_figure(contrast, vs)
    assert path is not None and path.exists() and path.stat().st_size > 0


def test_arm_contrast_figure_is_skipped_when_there_is_nothing_to_draw() -> None:
    assert S34.arm_contrast_figure(pd.DataFrame(), pd.DataFrame()) is None
