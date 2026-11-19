"""Tests for the regenerated S1.7a analysis.

The row this script backs is the subtlest of the four small-k explanations: a
correlation that looked like strong confirmation and turned out to be an
algebraic identity. The property that makes it an identity -- rarity being a
monotone transform of span, hence rank-identical to it -- is pinned here,
because it is the whole content of the refutation and it is easy to lose in a
refactor.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = REPO_ROOT / "reports" / "tables"


def _module():
    """Import ``experiments/archive/s17a_coverage.py``, which is a script, not a package."""
    path = REPO_ROOT / "experiments" / "archive" / "s17a_coverage.py"
    spec = importlib.util.spec_from_file_location("s17a_coverage", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s17a_coverage"] = module
    spec.loader.exec_module(module)
    return module


S17A = _module()

_HAVE_TABLES = (TABLE_DIR / "s17a_rarity.csv").exists()
needs_tables = pytest.mark.skipif(not _HAVE_TABLES, reason="s17a tables not built")


# --------------------------------------------------------------------------- #
# The confound, as an identity
# --------------------------------------------------------------------------- #


def _frame(spans, errors, prior_spans):
    real = pd.DataFrame({"system_id": [f"s{i}" for i in range(len(spans))], "span": spans})
    err = pd.DataFrame(
        {
            "system_id": real["system_id"],
            "thermo_mae": errors,
            "nrtl_fit_mae": errors,
        }
    )
    prior = pd.DataFrame({"model_name": ["nrtl"] * len(prior_spans), "span": prior_spans})
    return S17A.rarity_table(prior, real, err)


def test_rarity_is_rank_identical_to_span():
    """The refutation's core: a rank correlation against rarity IS one against span."""
    spans = [0.1, 0.5, 1.0, 2.0, 4.0]
    out = _frame(spans, errors=[0.01, 0.04, 0.09, 0.2, 0.5], prior_spans=np.linspace(0.05, 5.0, 500))

    assert (out["rarity"].rank().to_numpy() == out["span"].rank().to_numpy()).all()
    r_rarity = spearmanr(out["rarity"], out["thermo_mae"]).statistic
    r_span = spearmanr(out["span"], out["thermo_mae"]).statistic
    assert r_rarity == pytest.approx(r_span)


@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_error_proportional_to_span_gives_the_confound_and_no_real_signal():
    """If error is exactly proportional to span, the absolute correlation is +1
    and the span-normalised one carries no signal at all.

    Powers of two, so ``error / span`` is exactly 0.5 in binary floating point.
    With decimal spans the division leaves last-bit noise, and Spearman happily
    ranks it into a spurious r of about -0.49 out of nothing -- a caution worth
    keeping in mind about rank statistics on derived columns.
    """
    spans = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    out = _frame(spans, errors=0.5 * spans, prior_spans=np.linspace(0.05, 10.0, 500))
    assert len(set(out["thermo_mae_over_span"])) == 1, "ratio must be exactly constant"
    corr = S17A.correlations(out).set_index("metric")

    assert corr.loc["absolute MAE", "spearman_r"] == pytest.approx(1.0)
    # Normalised error is constant, so the rank correlation is undefined (NaN)
    # rather than positive -- there is no coverage penalty to find.
    assert np.isnan(corr.loc["span-normalised MAE", "spearman_r"])


def test_rarity_is_monotone_in_span():
    spans = [0.2, 0.9, 3.0]
    out = _frame(spans, errors=[0.01, 0.02, 0.03], prior_spans=np.linspace(0.05, 5.0, 500))
    assert out["rarity"].is_monotonic_increasing


def test_missing_predictions_raise_rather_than_dropping_a_system():
    real = pd.DataFrame({"system_id": ["a", "b"], "span": [1.0, 2.0]})
    err = pd.DataFrame({"system_id": ["a"], "thermo_mae": [0.1], "nrtl_fit_mae": [0.1]})
    prior = pd.DataFrame({"model_name": ["nrtl"] * 10, "span": np.linspace(0.1, 3.0, 10)})

    with pytest.raises(ValueError, match="'b'|\\['b'\\]"):
        S17A.rarity_table(prior, real, err)


# --------------------------------------------------------------------------- #
# Inputs and determinism
# --------------------------------------------------------------------------- #


def test_real_spans_counts_each_system_once():
    """Both component orderings are stored; 12 systems, not 24."""
    out = S17A.real_spans()
    assert len(out) == 12
    assert not out["system_id"].str.endswith(S17A.SWAPPED_SUFFIX).any()


def test_prior_draw_is_reproducible():
    """A fixed seed must give identical spans, or the artifact is not regenerable."""
    import yaml

    from thermotfm.generators.mixture_prior import mixture_from_config

    cfg = yaml.safe_load(S17A.PRIOR_CONFIG.read_text())

    def draw(n: int) -> list[float]:
        mixture = mixture_from_config(cfg)
        rng = np.random.default_rng(S17A.SEED)
        return [
            float(mixture.sample_table(rng, system_id=f"p{i}")["ln_gamma1"].pipe(S17A._span))
            for i in range(n)
        ]

    assert draw(5) == draw(5)


# --------------------------------------------------------------------------- #
# The committed artifacts carry the verdict
# --------------------------------------------------------------------------- #


@needs_tables
def test_committed_correlations_still_refute_the_hypothesis():
    corr = pd.read_csv(TABLE_DIR / "s17a_correlations.csv").set_index("metric")
    absolute = corr.loc["absolute MAE", "spearman_r"]
    normalised = corr.loc["span-normalised MAE", "spearman_r"]

    assert absolute > 0.8, "the confound itself failed to reproduce"
    assert normalised < 0.3, "the refutation no longer holds -- this is a finding, not a test bug"


@needs_tables
def test_committed_baseline_breakdown_points_the_refuting_way():
    """nrtl_fit's edge must be LARGER where NRTL did not generate the data."""
    d = pd.read_csv(TABLE_DIR / "s17a_baseline_by_generating_model.csv").set_index("model_name")
    # Lower ratio = bigger nrtl_fit advantage.
    assert d.loc["wilson", "median_ratio"] < d.loc["nrtl", "median_ratio"]
    assert bool(d.loc["wilson", "nrtl_fit_wins"]) is True
