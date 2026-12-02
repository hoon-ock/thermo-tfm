"""Tests for the process-modelling headline report.

The report is aggregation only, so what can go wrong is the *statistic*, not
the arithmetic. Two failure modes are specifically guarded:

* **a pooled mean dressed as a per-system one.** CLAUDE.md records three
  errors in this project from that substitution, and here it bites hard:
  systems contribute unequal numbers of designs once some configurations are
  infeasible, so a flat mean over rows weights the systems that happened to
  succeed most often.
* **a method that wins by declining the hard systems.** The headline pairs each
  method against practice on the *same* systems at the same seed, so practice's
  own baseline moves with the subset; without that, a selective method reads as
  accurate.

Fixtures are in-memory frames matching step 4b's saved schema, so these run
with no `results/` present.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _report_module():
    path = REPO_ROOT / "archive" / "process_v1" / "experiments" / "report_process_designs.py"
    spec = importlib.util.spec_from_file_location("report_process_designs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_process_designs"] = module
    spec.loader.exec_module(module)
    return module


REPORT = _report_module()


def _design(system_id, method, path, *, k=2, placement="spread", seed=0, draw=0,
            rel_r_min=0.05, feasible=True, reason=None, verdict="both_zeotropic"):
    return {
        "system_id": system_id, "comp1_name": "a", "comp2_name": "b",
        "tier_a": True, "azeotropic": False, "k": k, "placement": placement,
        "seed": seed, "draw": draw, "n_target_shots": k, "method": method,
        # One stored draw standing for one requested draw. The real table
        # records more where deduplication collapsed repeats; the report
        # expands on this column before any statistic.
        "draw_multiplicity": 1, "draws_represented": str(draw),
        "path": path, "feasible": feasible, "reason": reason,
        "ref_r_min": 1.0, "ref_n_stages": 12, "boot_r_min_sd": 0.02,
        "r_min": 1.0 + rel_r_min if feasible else np.nan,
        "n_stages": 12 if feasible else np.nan, "feed_stage": 6,
        "rel_r_min": rel_r_min if feasible else np.nan,
        "d_r_min_in_boot_sd": rel_r_min / 0.02 if feasible else np.nan,
        "d_n_stages": 0 if feasible else np.nan,
        "azeotrope_verdict": verdict if feasible else None,
    }


# --- the statistic ---------------------------------------------------------- #


def test_by_cell_takes_the_median_over_systems_not_a_pooled_mean() -> None:
    """One system contributing many designs must not outweigh the others.

    Built so the two statistics cannot agree: system A succeeds on nine draws
    at an error of 0.01, system B on one draw at 0.91. A flat mean over rows is
    0.10; the median over systems is 0.46.
    """
    rows = [_design("A", "m", "tfm_refit", draw=d, rel_r_min=0.01) for d in range(9)]
    rows.append(_design("B", "m", "tfm_refit", draw=0, rel_r_min=0.91))
    cells = REPORT.by_cell(pd.DataFrame(rows))
    assert len(cells) == 1
    assert cells["rel_r_min_mean"].iloc[0] == pytest.approx(0.46)
    assert cells["n_systems"].iloc[0] == 2
    assert cells["n_designs"].iloc[0] == 10


def test_by_cell_averages_over_seeds_after_the_median() -> None:
    rows = []
    for seed, err in ((0, 0.02), (1, 0.04), (2, 0.06)):
        rows += [_design(s, "m", "tfm_refit", seed=seed, rel_r_min=err)
                 for s in ("A", "B")]
    cells = REPORT.by_cell(pd.DataFrame(rows))
    assert cells["rel_r_min_mean"].iloc[0] == pytest.approx(0.04)
    assert cells["rel_r_min_std"].iloc[0] == pytest.approx(0.02)
    assert cells["n_seeds"].iloc[0] == 3


def test_by_cell_marks_errors_inside_the_reference_uncertainty() -> None:
    """Within the reference's own bootstrap spread is "as good as the truth"."""
    inside = [_design(s, "tight", "tfm_refit", rel_r_min=0.01) for s in ("A", "B")]
    outside = [_design(s, "loose", "tfm_refit", rel_r_min=0.30) for s in ("A", "B")]
    cells = REPORT.by_cell(pd.DataFrame(inside + outside)).set_index("method")
    assert bool(cells.loc["tight", "indistinguishable_from_reference"])
    assert not bool(cells.loc["loose", "indistinguishable_from_reference"])


def test_by_cell_ignores_infeasible_designs() -> None:
    rows = [_design("A", "m", "tfm_refit", rel_r_min=0.05),
            _design("B", "m", "tfm_refit", feasible=False, reason="pinched")]
    cells = REPORT.by_cell(pd.DataFrame(rows))
    assert cells["n_systems"].iloc[0] == 1
    assert cells["rel_r_min_mean"].iloc[0] == pytest.approx(0.05)


# --- the comparison against practice ---------------------------------------- #


def _ladder(method_err, practice_err, *, ks=(0, 1, 2), seeds=(0, 1, 2),
            systems=("A", "B", "C"), method="m", feasible_systems=None):
    rows = []
    for k in ks:
        for seed in seeds:
            for s in systems:
                rows.append(_design(s, "unifac", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=practice_err))
                ok = feasible_systems is None or s in feasible_systems
                rows.append(_design(s, method, "tfm_refit", k=k, seed=seed,
                                    rel_r_min=method_err, feasible=ok,
                                    reason=None if ok else "stepping_pinched"))
    return pd.DataFrame(rows)


def test_headline_counts_a_clear_win() -> None:
    head = REPORT.headline(_ladder(0.02, 0.20))
    assert len(head) == 3
    assert head["beats_practice"].all()
    assert head["clears_replicate_scatter"].all()


def test_headline_refuses_a_win_inside_the_replicate_scatter() -> None:
    """The honesty column. A gap smaller than the replicate std is not a result.

    The replicate is (seed, draw) since 2026-11-27, so the jitter here is
    applied per seed and every system carries the same single draw -- the
    spread then has three replicates, as it did when it was a seed std.
    """
    rows = []
    for k in (0, 1, 2):
        for seed, jitter in ((0, -0.03), (1, 0.0), (2, 0.03)):
            for s in ("A", "B", "C"):
                rows.append(_design(s, "unifac", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=0.20))
                rows.append(_design(s, "m", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=0.199 + jitter))
    head = REPORT.headline(pd.DataFrame(rows))
    assert head["beats_practice"].all(), "it does win on the mean"
    assert not head["clears_replicate_scatter"].any(), "but by less than the scatter"


def test_a_degenerate_reflux_is_scored_not_dropped() -> None:
    """``R_min = 0`` is a prediction, and a wrong one where the reference is not.

    `feed_vapour_meets_distillate_spec` is infeasible -- no column is stepped
    -- but the construction did determine the reflux, so the row belongs in
    the accuracy comparison. Keying it on `feasible` hid 571 of this run's
    rows there and showed them only as an infeasible rate, which neither
    UNIFAC nor the constant predictor ever pays.
    """
    rows = []
    for seed in (0, 1, 2):
        rows.append(_design("A", "m", "tfm_direct", seed=seed, rel_r_min=0.05))
        degenerate = _design("B", "m", "tfm_direct", seed=seed, feasible=False,
                             reason=REPORT.DEGENERATE_REASON)
        degenerate["r_min"] = 0.0
        degenerate["rel_r_min"] = -1.0
        rows.append(degenerate)
    frame = pd.DataFrame(rows)

    cells = REPORT.by_cell(frame)
    assert cells["n_systems"].iloc[0] == 2, "the degenerate system is scored"
    assert cells["rel_r_min_mean"].iloc[0] == pytest.approx(0.525)

    rate = REPORT.feasibility(frame)
    assert rate["n_degenerate"].iloc[0] == 3
    assert rate["n_failed"].iloc[0] == 0, "not a failure of the thermodynamics"
    assert rate["failure_rate"].iloc[0] == pytest.approx(0.0)
    assert rate["infeasible_rate"].iloc[0] == pytest.approx(0.5), "still counted"


def test_draw_weights_are_restored_before_any_statistic() -> None:
    """A stored draw standing for three must count three times.

    `predict_process_curves` drops a draw that lands on the same measurements
    as an earlier one, so the stored rows are distinct *shot sets* rather than
    a sample of the draw distribution. Here system A's lucky set was drawn
    once and its unlucky one four times; without the weights the median inside
    A is 0.30, with them it is 0.50.
    """
    lucky = _design("A", "m", "tfm_refit", draw=0, rel_r_min=0.10)
    lucky["draw_multiplicity"], lucky["draws_represented"] = 1, "0"
    unlucky = _design("A", "m", "tfm_refit", draw=1, rel_r_min=0.50)
    unlucky["draw_multiplicity"], unlucky["draws_represented"] = 4, "1,2,3,4"
    cells = REPORT.by_cell(pd.DataFrame([lucky, unlucky]))
    assert cells["rel_r_min_mean"].iloc[0] == pytest.approx(0.50)


def test_the_spread_sees_shot_luck_not_only_the_seed() -> None:
    """A method whose error depends on which points it got must show a spread.

    Three seeds that happen to draw the same measurements give a seed std of
    exactly zero however much the draws differ, because each system's draws
    were reduced by a median before the seeds were compared. That is what
    `nrtl_k` reported at k = 1.
    """
    rows = []
    for seed in (0, 1, 2):
        for draw, err in enumerate((0.10, 0.50)):
            row = _design("A", "m", "tfm_refit", seed=seed, draw=draw,
                          rel_r_min=err)
            rows.append(row)
            other = _design("B", "m", "tfm_refit", seed=seed, draw=draw,
                            rel_r_min=err)
            rows.append(other)
    cells = REPORT.by_cell(pd.DataFrame(rows))
    assert cells["rel_r_min_seed_std"].iloc[0] == pytest.approx(0.0), (
        "the seeds are identical by construction"
    )
    assert cells["rel_r_min_std"].iloc[0] > 0.1, (
        "but the two draws are not, and that is the luck being measured"
    )
    assert cells["n_systems_spread"].iloc[0] == 2


def test_the_common_column_is_the_same_systems_for_every_drawn_method() -> None:
    """The ladder's points must rest on one set of mixtures.

    TabDPT declines system C; without the common subset it is scored on the
    two easy ones and sits below TabPFN for declining the hard one.
    """
    rows = []
    for seed in (0, 1, 2):
        for name, err in (("A", 0.10), ("B", 0.90), ("C", 0.90)):
            for method, _ in REPORT.COMMON_OVER:
                path = "nrtl_k" if method == "practice" else "tfm_direct"
                ok = not (method == "tabdpt" and name == "C")
                rows.append(_design(name, method, path, k=1, seed=seed,
                                    rel_r_min=err, feasible=ok,
                                    reason=None if ok else "stepping_pinched"))
    cells = REPORT.by_cell(pd.DataFrame(rows))
    tabdpt = cells[cells["method"].eq("tabdpt")].iloc[0]
    tabpfn = cells[cells["method"].eq("tabpfn")].iloc[0]
    assert tabdpt["rel_r_min_mean"] < tabpfn["rel_r_min_mean"], (
        "its own feasible set is the easy two"
    )
    assert tabdpt["rel_r_min_mean"] == pytest.approx(0.50)
    assert tabpfn["rel_r_min_mean"] == pytest.approx(0.90)
    assert tabdpt["n_systems_common"] == tabpfn["n_systems_common"] == 2
    assert tabdpt["rel_r_min_common_mean"] == pytest.approx(
        tabpfn["rel_r_min_common_mean"]
    )


def test_headline_pairs_practice_on_the_methods_own_systems() -> None:
    """A method feasible only on the easy systems must not get an easy baseline.

    System C is given a much larger practice error, and the method declines it.
    If practice were aggregated over all systems the method would inherit that
    inflated baseline; paired, it does not.
    """
    rows = []
    for seed in (0, 1, 2):
        for s, practice_err in (("A", 0.10), ("B", 0.10), ("C", 0.90)):
            rows.append(_design(s, "unifac", "tfm_refit", seed=seed,
                                rel_r_min=practice_err))
            ok = s != "C"
            rows.append(_design(s, "picky", "tfm_refit", seed=seed, rel_r_min=0.08,
                                feasible=ok,
                                reason=None if ok else "stepping_pinched"))
    head = REPORT.headline(pd.DataFrame(rows))
    row = head[head["method"].eq("picky")].iloc[0]
    assert row["n_systems_paired"] == 2, "C must not be in the pairing"
    assert row["practice_rel_r_min"] == pytest.approx(0.10), (
        "practice must be scored on A and B only, not inflated by C"
    )


def test_headline_excludes_practice_and_the_floor_from_the_proposals() -> None:
    rows = _ladder(0.02, 0.20).to_dict("records")
    rows += [_design(s, "constant", "tfm_refit", rel_r_min=0.9)
             for s in ("A", "B", "C")]
    head = REPORT.headline(pd.DataFrame(rows))
    assert "unifac" not in set(head["method"])
    assert "constant" not in set(head["method"])


def test_crossover_requires_the_wins_to_continue() -> None:
    """A win at one rung followed by a loss is noise, not a crossover."""
    rows = []
    for k, err in ((0, 0.30), (1, 0.02), (2, 0.30)):
        for seed in (0, 1, 2):
            for s in ("A", "B"):
                rows.append(_design(s, "unifac", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=0.20))
                rows.append(_design(s, "m", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=err))
    head = REPORT.headline(pd.DataFrame(rows))
    cross = REPORT.crossover(head)
    assert cross["n_wins"].iloc[0] == 1
    assert cross["crossover_k"].iloc[0] is None or pd.isna(cross["crossover_k"].iloc[0])


def test_crossover_finds_the_first_rung_that_holds() -> None:
    rows = []
    for k, err in ((0, 0.30), (1, 0.02), (2, 0.02)):
        for seed in (0, 1, 2):
            for s in ("A", "B"):
                rows.append(_design(s, "unifac", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=0.20))
                rows.append(_design(s, "m", "tfm_refit", k=k, seed=seed,
                                    rel_r_min=err))
    cross = REPORT.crossover(REPORT.headline(pd.DataFrame(rows)))
    assert cross["crossover_k"].iloc[0] == 1


# --- the two paths, and the bookkeeping ------------------------------------- #


def test_refit_vs_direct_is_paired_on_the_same_prediction() -> None:
    """A ratio of separate medians would mix in one-path-only designs."""
    rows = []
    for s in ("A", "B", "C"):
        rows.append(_design(s, "m", "tfm_refit", rel_r_min=0.05))
        rows.append(_design(s, "m", "tfm_direct", rel_r_min=0.09))
    # A design where only the direct path survived must not enter the pairing.
    rows.append(_design("D", "m", "tfm_direct", rel_r_min=0.90))
    rows.append(_design("D", "m", "tfm_refit", feasible=False, reason="pinched"))
    out = REPORT.refit_vs_direct(pd.DataFrame(rows))
    assert out["n_paired"].iloc[0] == 3
    assert out["direct_minus_refit_median"].iloc[0] == pytest.approx(0.04)
    assert out["n_direct_worse"].iloc[0] == 3


def test_feasibility_reports_the_rate_and_the_reason() -> None:
    rows = [_design("A", "m", "tfm_refit"),
            _design("B", "m", "tfm_refit", feasible=False,
                    reason="azeotrope_inside_spec"),
            _design("C", "m", "tfm_refit", feasible=False,
                    reason="azeotrope_inside_spec")]
    out = REPORT.feasibility(pd.DataFrame(rows))
    assert out["infeasible_rate"].iloc[0] == pytest.approx(2 / 3)
    assert out["top_infeasible_reason"].iloc[0] == "azeotrope_inside_spec"


def test_feasibility_covers_methods_with_no_design_at_all() -> None:
    """A method that never succeeds must appear, not vanish from the table."""
    rows = [_design("A", "m", "tfm_refit", feasible=False, reason="pinched"),
            _design("B", "m", "tfm_refit", feasible=False, reason="pinched")]
    out = REPORT.feasibility(pd.DataFrame(rows))
    assert len(out) == 1
    assert out["n_feasible"].iloc[0] == 0
    assert out["infeasible_rate"].iloc[0] == pytest.approx(1.0)


def test_azeotrope_survives_an_all_zeotropic_cell() -> None:
    """122 of the 165 evaluable systems are zeotropic, so this is the common case."""
    rows = [_design(s, "m", "tfm_refit") for s in ("A", "B")]
    out = REPORT.azeotrope(pd.DataFrame(rows))
    assert len(out) == 1
    assert out["azeotrope_verdict"].iloc[0] == "both_zeotropic"
    assert "matched_shift_median" not in out.columns


def test_azeotrope_reports_the_shift_when_one_matched() -> None:
    rows = [_design("A", "m", "tfm_refit", verdict="matched"),
            _design("B", "m", "tfm_refit", verdict="missed")]
    frame = pd.DataFrame(rows)
    frame["d_x_azeotrope"] = [0.04, np.nan]
    out = REPORT.azeotrope(frame)
    matched = out[out["azeotrope_verdict"].eq("matched")]
    assert matched["matched_shift_median"].iloc[0] == pytest.approx(0.04)


def test_practice_is_a_method_not_a_per_system_oracle() -> None:
    """Practice must be the better *method* at a rung, never the better answer.

    Built so the two differ by construction: UNIFAC wins on A and the k-point
    fit wins on B, by the same margin. A per-system minimum would hand practice
    0.02 on both — a baseline no practitioner can deploy, because choosing per
    mixture requires already knowing the answer. Taking the better method whole
    gives 0.10 either way.
    """
    rows = []
    for seed in (0, 1, 2):
        rows += [
            _design("A", "unifac", "tfm_refit", seed=seed, rel_r_min=0.02),
            _design("A", "practice", "nrtl_k", seed=seed, rel_r_min=0.10),
            _design("B", "unifac", "tfm_refit", seed=seed, rel_r_min=0.10),
            _design("B", "practice", "nrtl_k", seed=seed, rel_r_min=0.02),
            _design("A", "m", "tfm_refit", seed=seed, rel_r_min=0.05),
            _design("B", "m", "tfm_refit", seed=seed, rel_r_min=0.05),
        ]
    head = REPORT.headline(pd.DataFrame(rows))
    row = head[head["method"].eq("m")].iloc[0]
    assert row["practice_rel_r_min"] == pytest.approx(0.06), (
        "a per-system oracle would give 0.02; the better method gives 0.06"
    )
    assert row["beats_practice"], "0.05 beats either deployable half's 0.06"


def test_headline_records_which_half_of_practice_was_the_baseline() -> None:
    rows = []
    for seed in (0, 1, 2):
        for s in ("A", "B"):
            rows += [
                _design(s, "unifac", "tfm_refit", seed=seed, rel_r_min=0.30),
                _design(s, "practice", "nrtl_k", seed=seed, rel_r_min=0.05),
                _design(s, "m", "tfm_refit", seed=seed, rel_r_min=0.10),
            ]
    head = REPORT.headline(pd.DataFrame(rows))
    assert head["practice_half"].iloc[0] == "practice/nrtl_k"
    assert head["practice_rel_r_min"].iloc[0] == pytest.approx(0.05)
