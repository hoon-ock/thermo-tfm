"""Tests for the S3.6 (RQ5) report.

S3.6 compares a learning curve against a baseline, so its failure modes are
curves that look like curves and are not:

* **rungs resting on different mixtures.** `CrossSystemTask` defaults to a
  k-dependent eligibility floor, which made k = 0 and k = 10 share 1 of 50
  query systems on D2. S2.6 measured 0.045 of MAE movement from a partition
  change alone, against a k effect of 0.021-0.146 -- so an unpaired ladder
  reports its own sampling noise with a plausible shape. The report must
  **refuse**, not warn.
* **a baseline that is only half there.** "Current practice" is UNIFAC *and*
  the k-point NRTL fit, and the fit is undefined at k = 0. Scoring against
  whichever single method happens to be present would make the comparison
  change meaning along the x-axis.
* **a pooled mean dressed as a per-system one.** Three recorded errors in this
  project came from that substitution; D1 systems carry 16 to several hundred
  query rows, so the two statistics disagree by construction.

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


def _report_module():
    path = REPO_ROOT / "experiments" / "report_learning_curves.py"
    spec = importlib.util.spec_from_file_location("report_learning_curves", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_learning_curves"] = module
    spec.loader.exec_module(module)
    return module


S36 = _report_module()


def _rows(dataset, run, method, seed, k, systems, *, y=0.0, pred=0.0, n_rows=4,
          pass_name=None):
    out = []
    for system in systems:
        for qi in range(n_rows):
            out.append(
                {
                    "dataset": dataset,
                    "run": run,
                    # Which pass, as a column. It used to be read out of the
                    # run name, and a name without `_base_` in it made the
                    # pairing check find no base pass at all.
                    "pass": pass_name or ("base" if "base" in run or
                                          "spread" in run else run),
                    "method": method,
                    "seed": seed,
                    "k": k,
                    "split": S36.DATASETS[dataset],
                    "task": f"xsys_pair_k{k}",
                    "system_id": system,
                    "query_index": qi,
                    "T_K": 300.0,
                    "x1": 0.5,
                    "y_true": y,
                    "pred_mean": pred,
                    "pred_std": 0.3,
                    "pred_lo90": pred - 0.5,
                    "pred_hi90": pred + 0.5,
                    "log_prob": -0.5,
                    "n_context": 1000,
                }
            )
    return out


# -- the pairing guard ------------------------------------------------------ #


def test_pairing_accepts_a_paired_ladder():
    rows = []
    for k in (0, 1, 2, 5):
        rows += _rows("d1", "d1_spread_n1000", "constant", 0, k, ["a", "b", "c"])
    pair = S36.pairing(pd.DataFrame(rows))
    assert pair["ladder_identical"].all()
    assert pair["passes_identical"].all()
    assert set(pair["ladder_n_shared"]) == {3}


def test_pairing_catches_a_resampled_ladder():
    """The exact failure the default eligibility floor produces."""
    rows = _rows("d1", "d1_spread_n1000", "constant", 0, 0, ["a", "b", "c"])
    rows += _rows("d1", "d1_spread_n1000", "constant", 0, 10, ["a", "d", "e"])
    pair = S36.pairing(pd.DataFrame(rows))
    assert not pair["ladder_identical"].any()
    assert set(pair["ladder_n_shared"]) == {1}


def test_pairing_catches_passes_that_saw_different_systems():
    """The base and S3.4 passes are separate runs; the proposal's curve is only
    readable against practice's if they queried the same mixtures."""
    rows = _rows("d1", "d1_spread_n1000", "constant", 0, 5, ["a", "b", "c"])
    rows += _rows("d1", "variant_thermo_d1_n1000", "constant", 0, 5, ["a", "b", "x"])
    pair = S36.pairing(pd.DataFrame(rows))
    assert not pair["passes_identical"].any()
    assert pair["n_passes"].iloc[0] == 2


def test_main_refuses_a_broken_ladder(tmp_path, monkeypatch):
    """Refuse, not warn: a plausible-looking wrong curve is the worst outcome."""
    rows = _rows("d1", "d1_spread_n1000", "constant", 0, 0, ["a", "b"])
    rows += _rows("d1", "d1_spread_n1000", "constant", 0, 5, ["a", "z"])
    frame = pd.DataFrame(rows)
    monkeypatch.setattr(S36, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(S36, "load", lambda: (frame, pd.DataFrame(), [], frame))
    with pytest.raises(SystemExit, match="not paired"):
        S36.main([])
    # The guard tables are still written, so the failure is diagnosable.
    assert (tmp_path / "s36_pairing.csv").exists()
    assert not (tmp_path / "s36_learning_curve.csv").exists()


# -- the statistic ---------------------------------------------------------- #


def test_median_over_systems_is_not_the_pooled_mean():
    """One large accurate system must not decide the comparison.

    Two systems: one with 2 rows and an error of 1.0, one with 98 rows and an
    error of 0.0. The pooled MAE is 0.02 and the median over systems is 0.5.
    Reporting the first as if it were the second is the error this project
    recorded three times.
    """
    rows = _rows("d1", "d1_spread_n1000", "m", 0, 0, ["small"], y=1.0, pred=0.0, n_rows=2)
    rows += _rows("d1", "d1_spread_n1000", "m", 0, 0, ["big"], y=0.0, pred=0.0, n_rows=98)
    per_seed = S36._per_seed(pd.DataFrame(rows))
    assert len(per_seed) == 1
    assert per_seed["pooled_mae"].iloc[0] == pytest.approx(0.02)
    assert per_seed["median_mae"].iloc[0] == pytest.approx(0.5)


# -- the baseline ----------------------------------------------------------- #


def _curve(entries):
    """`entries` is (k, method, median_mae, std)."""
    return pd.DataFrame(
        [
            {
                "dataset": "d1",
                "k": k,
                "method": m,
                "median_mae_mean": mae,
                "median_mae_std": std,
                "n_systems": 70.0,
            }
            for k, m, mae, std in entries
        ]
    )


def test_practice_is_the_better_of_its_two_halves():
    curve = _curve(
        [
            (5, "unifac", 0.10, 0.01),
            (5, "nrtl_fit_target", 0.06, 0.01),
            (5, "tabicl_thermo", 0.08, 0.01),
        ]
    )
    out = S36.vs_practice(curve)
    row = out[out["method"] == "tabicl_thermo"].iloc[0]
    assert row["practice"] == "nrtl_fit_target"
    assert row["practice_median_mae"] == pytest.approx(0.06)
    assert not row["beats_practice"], "0.08 does not beat 0.06"


def test_at_k_zero_practice_is_unifac_alone():
    """`nrtl_fit_target` is absent there by construction, not by accident."""
    curve = _curve([(0, "unifac", 0.11, 0.01), (0, "tabpfn", 0.09, 0.01)])
    out = S36.vs_practice(curve)
    row = out.iloc[0]
    assert row["practice"] == "unifac"
    assert row["beats_practice"]


def test_a_gap_inside_the_seed_scatter_does_not_count():
    curve = _curve(
        [(5, "unifac", 0.100, 0.040), (5, "tabpfn", 0.095, 0.002)]
    )
    row = S36.vs_practice(curve).iloc[0]
    assert row["beats_practice"], "the sign is a win"
    assert not row["clears_seed_scatter"], "0.005 against a 0.040 std is not"


def test_crossover_needs_a_sustained_win():
    """Stage 1's rule, kept so the two stages are comparable: a win at one k
    followed by a loss is noise."""
    versus = pd.DataFrame(
        [
            {"dataset": "d1", "method": "m", "k": k, "beats_practice": w,
             "clears_seed_scatter": w}
            for k, w in [(0, False), (1, True), (2, False), (5, True), (10, True)]
        ]
    )
    out = S36.crossover(versus).iloc[0]
    assert out["crossover_k"] == 5, "the k=1 win is followed by a loss"
    assert out["k_max_tested"] == 10


def test_crossover_is_none_when_it_never_wins():
    versus = pd.DataFrame(
        [
            {"dataset": "d1", "method": "m", "k": k, "beats_practice": False,
             "clears_seed_scatter": False}
            for k in (0, 1, 2, 5, 10)
        ]
    )
    out = S36.crossover(versus).iloc[0]
    assert out["crossover_k"] is None or pd.isna(out["crossover_k"])


def _versus(entries):
    """`entries` is (k, method, beats, clears)."""
    return pd.DataFrame(
        [
            {"dataset": "d1", "k": k, "method": m,
             "beats_practice": b, "clears_seed_scatter": c}
            for k, m, b, c in entries
        ]
    )


def test_headline_counts_only_wins_that_clear_scatter():
    """The sign column and the honest column must not be conflated."""
    versus = _versus(
        [
            (1, "tabpfn", True, False),   # a win inside the noise
            (2, "tabpfn", True, True),    # a win outside it
            (5, "tabpfn", False, True),   # a loss, clearly
        ]
    )
    cross = S36.crossover(versus)
    row = S36.headline(versus, cross).iloc[0]
    assert row["n_cells"] == 3
    assert row["n_beats_practice"] == 2
    assert row["n_beats_clearing_scatter"] == 1, "the k=1 win is inside the scatter"


def test_headline_marks_the_projects_own_proposals():
    versus = _versus(
        [(5, "tabicl_thermo", False, True), (5, "fb_three", False, True),
         (5, "tabpfn", True, True)]
    )
    out = S36.headline(versus, S36.crossover(versus)).set_index("method")
    assert out.loc["tabicl_thermo", "role"] == "proposed"
    assert out.loc["fb_three", "role"] == "proposed"
    assert out.loc["tabpfn", "role"] == "reference"


def test_variant_contrast_names_the_worst_of_three():
    curve = _curve(
        [
            (5, "tabicl", 0.016, 0.002),
            (5, "tabicl_general", 0.018, 0.002),
            (5, "tabicl_thermo", 0.029, 0.003),
        ]
    )
    row = S36.variant_contrast(curve).iloc[0]
    assert row["worst_of_three"] == "tabicl_thermo"
    assert row["thermo_is_worst"]
    assert row["thermo_minus_frozen"] == pytest.approx(0.013)
    assert row["thermo_minus_general"] == pytest.approx(0.011)
    assert row["general_minus_frozen"] == pytest.approx(0.002)
    assert row["control_is_behind_frozen"], "0.018 is behind 0.016"


def test_variant_contrast_drops_a_cell_missing_a_variant():
    """A three-way contrast with two columns is not a three-way contrast."""
    curve = _curve([(5, "tabicl", 0.016, 0.002), (5, "tabicl_thermo", 0.029, 0.003)])
    assert S36.variant_contrast(curve).empty


def test_the_figures_are_written_and_named_per_step(tmp_path, monkeypatch):
    """Both figures render from frames alone, and land under their own names.

    The naming matters for the reason `tests/test_pipeline.py` records: a
    report that writes a generically named figure overwrites another step's.
    """
    monkeypatch.setattr(S36, "FIGURE_DIR", tmp_path)
    curve = _curve(
        [
            (k, m, mae, 0.002)
            for k, row in {
                0: {"unifac": 0.059, "tabicl": 0.069, "tabicl_general": 0.073,
                    "tabicl_thermo": 0.079},
                2: {"unifac": 0.058, "nrtl_fit_target": 0.230, "tabicl": 0.030,
                    "tabicl_general": 0.036, "tabicl_thermo": 0.045},
            }.items()
            for m, mae in row.items()
        ]
    )
    versus = S36.vs_practice(curve)
    cross = S36.crossover(versus)
    trio = S36.variant_contrast(curve)

    a = S36.learning_curve_figure(curve, versus, cross)
    b = S36.variant_contrast_figure(trio, versus)
    assert a.name == "s36_learning_curves.png" and a.exists() and a.stat().st_size > 0
    assert b.name == "s36_variant_contrast.png" and b.exists() and b.stat().st_size > 0


def test_the_figures_are_skipped_rather_than_crashing_on_no_data(tmp_path, monkeypatch):
    """A partial rerun must not die in the plotting code after writing tables."""
    monkeypatch.setattr(S36, "FIGURE_DIR", tmp_path)
    empty = pd.DataFrame(columns=["dataset", "k", "method", "median_mae_mean",
                                  "median_mae_std", "n_systems"])
    assert S36.learning_curve_figure(empty, empty, empty) is None
    assert S36.variant_contrast_figure(
        pd.DataFrame(columns=["dataset", "k", "tabicl_frozen", "tabicl_general",
                              "tabicl_thermo", "thermo_is_worst",
                              "control_is_behind_frozen"]),
        empty,
    ) is None


def test_the_practice_envelope_the_figure_draws_is_the_table_column():
    """The figure must not recompute `min()`; it reads what the table decided.

    If these ever diverge, the picture and the number in the log disagree and
    only one of them is checkable.
    """
    curve = _curve(
        [(2, "unifac", 0.058, 0.005), (2, "nrtl_fit_target", 0.230, 0.013),
         (2, "tabicl", 0.030, 0.003)]
    )
    versus = S36.vs_practice(curve)
    env = versus.drop_duplicates("k")
    assert len(env) == 1
    assert env.iloc[0]["practice"] == "unifac"
    assert env.iloc[0]["practice_median_mae"] == pytest.approx(0.058)
    assert S36.PRACTICE_MARKER[env.iloc[0]["practice"]] == "+"


_SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
needs_d2 = pytest.mark.skipif(
    not (_SPLITS / "d2_brouwer.parquet").exists(),
    reason="D2 split not built; run experiments/build_d2.py",
)


@needs_d2
def test_ladder_eligibility_separates_the_two_floors():
    """The number that justifies stopping must be the k = 10 floor, not the run's.

    This test exists because the configs asserted the wrong one: they quoted
    the count above 10 rows -- the pool the ladder as run draws from -- in a
    sentence about the 15 rows k = 10 would need. The k = 10 pool is strictly
    smaller, and the table has to show both for the claim to be checkable.
    """
    elig = S36.ladder_eligibility()
    assert len(elig), "no splits found"
    for row in elig.itertuples():
        assert row.min_rows_run == row.k_max_run + 5
        assert row.n_eligible_for_k10 <= row.n_eligible_at_min_rows_run, (
            "a higher floor cannot admit more systems"
        )
    d2 = elig[elig["dataset"] == "d2"]
    if len(d2):
        r = d2.iloc[0]
        assert r["min_rows_run"] == 10 and r["min_rows_for_k10"] == 15
        assert r["n_eligible_for_k10"] < r["n_eligible_at_min_rows_run"], (
            "on D2 the two floors must differ; that difference is the reason "
            "the ladder stops at k = 5"
        )


def test_the_ladder_matches_what_the_configs_run():
    """The report's `KS` and the configs must not drift apart.

    `spread` carries the whole ladder; the drawn and one-sided rules have no
    k = 0 rung, because with no shots a rule cannot act and that cell would be
    the spread run's own numbers under another name. `reports.grid` attaches
    the shared k = 0 to every rule, marked `rule_applies` False.
    """
    import yaml

    for ds, ks in S36.KS.items():
        for rule in ("spread", "random", "onesided"):
            cfg = yaml.safe_load(
                (REPO_ROOT / "configs" / "eval" / f"{ds}_{rule}.yaml").read_text()
            )
            got = tuple(sorted(t["k"] for t in cfg["tasks"]))
            want = tuple(sorted(k for k in ks if rule == "spread" or k))
            assert got == want, \
                f"{ds}_{rule}: config runs {got}, report expects {want}"
            # And `min_rows` must exceed the largest k, or the ladder cannot be
            # paired at its top rung.
            floors = {t["min_rows"] for t in cfg["tasks"]}
            assert len(floors) == 1, \
                f"{ds}_{rule}: min_rows differs across the ladder: {floors}"
            assert floors.pop() > max(got)
