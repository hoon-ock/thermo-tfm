"""Tests for the S2.5a report's delta logic.

The headline is a difference of differences: each method's change across arms,
net of `constant`'s change. Two things can go silently wrong there -- forming
the delta after averaging seeds instead of within them, and failing to notice
that the arms were not paired in the first place -- and both would produce a
plausible number. Both are pinned here.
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
    path = REPO_ROOT / "experiments" / "archive" / "s25a_report.py"
    spec = importlib.util.spec_from_file_location("s25a_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s25a_report"] = module
    spec.loader.exec_module(module)
    return module


S25A = _report_module()

METRICS = ["bias", "mae", "slope", "sign_error_rate", "coverage_90"]


def _per_seed(rows):
    """`rows` is a list of (arm, method, seed, bias) with the rest filled in."""
    out = []
    for arm, method, seed, bias in rows:
        out.append(
            {
                "arm": arm,
                "band": "negative",
                "method": method,
                "seed": seed,
                "bias": bias,
                "mae": abs(bias),
                "slope": 0.5,
                "sign_error_rate": 0.1,
                "coverage_90": 0.9,
                "n_systems": 5,
                "n_rows": 50,
                "y_true_mean": -0.2,
            }
        )
    return pd.DataFrame(out)


def test_delta_is_formed_within_a_seed_before_averaging():
    """Averaging arms first and differencing after would hide seed structure.

    Here the natural arm is +0.4 then +0.2 and the balanced arm is +0.3 then
    +0.3. The per-seed deltas are -0.1 and +0.1, mean 0 with a real spread;
    differencing the means also gives 0 but with a std of 0, which would read
    as a precise null instead of an uninformative one.
    """
    per_seed = _per_seed(
        [
            ("natural", "tabpfn", 0, 0.4),
            ("natural", "tabpfn", 1, 0.2),
            ("balanced", "tabpfn", 0, 0.3),
            ("balanced", "tabpfn", 1, 0.3),
            ("natural", "constant", 0, 0.0),
            ("natural", "constant", 1, 0.0),
            ("balanced", "constant", 0, 0.0),
            ("balanced", "constant", 1, 0.0),
        ]
    )
    out = S25A.paired_delta(per_seed)
    row = out[(out["arm"] == "balanced") & (out["method"] == "tabpfn")].iloc[0]
    assert row["d_bias_mean"] == pytest.approx(0.0)
    assert row["d_bias_std"] == pytest.approx(np.std([-0.1, 0.1], ddof=1))
    assert row["d_bias_std"] > 0


def test_the_net_delta_subtracts_the_mean_shift_control():
    """A model that moved exactly as much as `constant` learned nothing."""
    per_seed = _per_seed(
        [
            ("natural", "tabpfn", 0, 0.30),
            ("balanced", "tabpfn", 0, 0.10),
            ("natural", "constant", 0, 0.40),
            ("balanced", "constant", 0, 0.20),
        ]
    )
    out = S25A.paired_delta(per_seed)
    row = out[(out["arm"] == "balanced") & (out["method"] == "tabpfn")].iloc[0]
    assert row["d_bias_mean"] == pytest.approx(-0.20)
    assert row["d_bias_constant_mean"] == pytest.approx(-0.20)
    # Same move as the floor: nothing attributable to in-context learning.
    assert row["d_bias_net_mean"] == pytest.approx(0.0)


def test_a_genuine_improvement_survives_the_control():
    per_seed = _per_seed(
        [
            ("natural", "tabpfn", 0, 0.30),
            ("balanced", "tabpfn", 0, 0.00),
            ("natural", "constant", 0, 0.40),
            ("balanced", "constant", 0, 0.30),
        ]
    )
    out = S25A.paired_delta(per_seed)
    row = out[(out["arm"] == "balanced") & (out["method"] == "tabpfn")].iloc[0]
    assert row["d_bias_net_mean"] == pytest.approx(-0.20)


def test_the_baseline_arm_has_a_zero_delta_by_construction():
    per_seed = _per_seed(
        [("natural", "tabpfn", 0, 0.3), ("natural", "constant", 0, 0.4)]
    )
    out = S25A.paired_delta(per_seed)
    row = out[(out["arm"] == "natural") & (out["method"] == "tabpfn")].iloc[0]
    assert row["d_bias_mean"] == pytest.approx(0.0)


def _preds(system_ids):
    """One row per arm, with the given query system for each."""
    tasks = [t for t, _ in S25A.ARMS]
    preds = pd.DataFrame(
        {
            "seed": [0] * len(tasks),
            "task": tasks,
            "method": ["tabpfn"] * len(tasks),
            "system_id": list(system_ids),
        }
    )
    preds["base_id"] = preds["system_id"]
    preds["arm"] = preds["task"].map(dict(S25A.ARMS))
    return preds


def test_unpaired_arms_raise_rather_than_being_reported():
    """If the arms scored different systems the whole comparison is void."""
    with pytest.raises(AssertionError, match="not\\s+paired"):
        S25A.query_pairing(_preds(["sysA", "sysB", "sysA"]))


def test_a_missing_arm_is_distinguished_from_an_unpaired_one():
    """An incomplete run and a broken pairing need different fixes."""
    preds = _preds(["sysA", "sysA", "sysA"])
    preds = preds[preds["arm"] != "neg_enriched"]
    with pytest.raises(AssertionError, match="incomplete"):
        S25A.query_pairing(preds)


def test_identical_arms_pass_the_pairing_check():
    out = S25A.query_pairing(_preds(["sysA", "sysA", "sysA"]))
    assert out["identical_to_natural"].all()


def test_an_unexpected_task_name_is_refused():
    """A renamed arm must fail loudly, not land in the table as NaN."""
    present = [
        r
        for r in S25A.RUNS
        if (REPO_ROOT / "results" / "eval" / r / "predictions.parquet").exists()
    ]
    if not present:
        pytest.skip("s25a runs absent")
    preds = S25A.load()
    assert set(preds["arm"].unique()) == {a for _, a in S25A.ARMS}
    assert preds["arm"].notna().all()


# -- the figures must not drift from the tables the log quotes ------------ #

TABLE_DIR = REPO_ROOT / "reports" / "tables"
_HAVE = (TABLE_DIR / "s25a_overall_accuracy.csv").exists()
needs_tables = pytest.mark.skipif(not _HAVE, reason="s25a tables not built")


@needs_tables
def test_relocation_panel_a_matches_its_sources():
    """Panel A carries the conclusion, so it must equal the committed tables.

    `s24b_report.py` has its own regression test because a figure was once
    built from the wrong row layout and then described wrongly in a log. This
    is the same guard: the deltas the panel plots are recomputed here from the
    CSVs the log quotes, and must agree.
    """
    bias = pd.read_csv(TABLE_DIR / "s25a_deviation_bias.csv")
    overall = pd.read_csv(TABLE_DIR / "s25a_overall_accuracy.csv")

    def band_delta(band):
        sub = bias[bias["band"] == band].set_index("method")
        return (
            sub[sub["arm"] == S25A.HEADLINE_ARM]["mae_mean"]
            - sub[sub["arm"] == S25A.BASELINE_ARM]["mae_mean"]
        )

    neg, pos = band_delta("negative"), band_delta("positive")
    ov = overall[overall["arm"] == S25A.HEADLINE_ARM].set_index("method")[
        "mae_vs_natural"
    ]
    tfms = ["tabpfn", "tabicl", "causilo", "tabdpt"]
    # The claim the panel exists to make: negative improves, positive worsens,
    # and the two cancel because 35 positive systems outweigh 8 negative ones.
    assert (neg[tfms] < 0).all(), "negative band did not improve"
    assert (pos[tfms] > 0).all(), "positive band did not regress"
    assert ov[tfms].between(0.0, 0.0101).all(), f"overall MAE moved: {ov[tfms]}"
    # And `unifac`, which never sees the context, must be flat in all three.
    assert abs(neg["unifac"]) < 1e-9
    assert abs(pos["unifac"]) < 1e-9
    assert abs(ov["unifac"]) < 1e-9


@needs_tables
def test_the_controls_sit_where_the_panels_assume():
    """Panel B's reference lines and Panel C's readability depend on this.

    If `constant` drifts off 1.0 or `unifac` off 0.0 the statistic is broken,
    not the drawing -- and the figure would then be actively misleading rather
    than merely wrong.
    """
    delta = pd.read_csv(TABLE_DIR / "s25a_paired_delta.csv")
    w = delta[
        (delta["arm"] == S25A.HEADLINE_ARM) & (delta["band"] == "negative")
    ].set_index("method")
    assert w.loc[S25A.MEAN_SHIFT_CONTROL, "context_mean_sensitivity_mean"] == pytest.approx(1.0, abs=1e-6)
    assert w.loc[S25A.INVARIANT_CONTROL, "context_mean_sensitivity_mean"] == pytest.approx(0.0, abs=1e-6)

    bias = pd.read_csv(TABLE_DIR / "s25a_deviation_bias.csv")
    for band in ("negative", "positive"):
        sub = bias[bias["band"] == band].set_index("method")
        d_slope = (
            sub[sub["arm"] == S25A.HEADLINE_ARM]["slope_mean"]
            - sub[sub["arm"] == S25A.BASELINE_ARM]["slope_mean"]
        )
        # A mean shift cannot move a slope; that is why panel C is readable.
        assert abs(d_slope[S25A.MEAN_SHIFT_CONTROL]) < 1e-6, band
        assert abs(d_slope[S25A.INVARIANT_CONTROL]) < 1e-6, band
