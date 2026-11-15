"""The data-only figures claim things about the splits; check they are true.

`data_overview.py` draws no model, so its whole content is claims about the
measurements -- and three of those claims are load-bearing elsewhere in the
project: D1 has no composition axis, D3 has essentially none, and neither has
a second activity coefficient. Those are the stated reasons the consistency
work and the Gibbs-Duhem figures exist on D2 alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split

CSV = REPO_ROOT / "reports" / "tables" / "data" / "data_overview.csv"


@pytest.fixture(scope="module")
def overview() -> pd.DataFrame:
    if not CSV.exists():
        pytest.skip("run experiments/data_overview.py first")
    return pd.read_csv(CSV)


def test_every_counted_number_matches_the_split(overview):
    for _, row in overview.iterrows():
        df = load_split(row["split"])
        assert len(df) == row["n_rows"]
        assert df[schema.SYSTEM_ID].nunique() == row["n_systems"]
        assert int(np.isfinite(df["ln_gamma2"]).sum()) == row["n_rows_with_ln_gamma2"]
        assert df["x1"].nunique() == row["n_unique_x1"]
        assert np.isclose(df["ln_gamma1"].min(), row["ln_gamma1_min"])
        assert np.isclose(df["ln_gamma1"].max(), row["ln_gamma1_max"])


def test_the_axis_claim_each_caption_makes_is_the_one_the_data_supports(overview):
    """D1 and D3 get a temperature axis; only D2 can carry a Gibbs-Duhem pair."""
    by_split = overview.set_index("split")

    d1 = by_split.loc["d1_brouwer"]
    assert d1["axis"] == schema.T_K
    assert d1["n_unique_x1"] == 1, "D1's caption says x1 is 0 in every row"
    assert d1["n_rows_with_ln_gamma2"] == 0

    d3 = by_split.loc["d3_ilthermo"]
    assert d3["axis"] == schema.T_K
    assert d3["n_rows_with_ln_gamma2"] == 0
    # The caption prints this count and (b) excludes exactly these systems.
    assert 0 < d3["n_systems_moving_in_x1"] < 0.02 * d3["n_systems"]

    d2 = by_split.loc["d2_thermoml"]
    assert d2["axis"] == "x1"
    assert d2["n_rows_with_ln_gamma2"] == d2["n_rows"], \
        "D2's caption claims both coefficients on every row"


def test_the_replicate_clause_is_only_printed_where_it_applies(overview):
    """D1 and D3 pool literature sources; D2 does not, to three decimals.

    The clause explains why (b) joins condition-wise medians. Printing it on
    D2 would describe a 0.0006 effect as the reason for a design choice.
    """
    by_split = overview.set_index("split")
    assert by_split.loc["d1_brouwer", "replicate_range_p90"] >= 0.01
    assert by_split.loc["d3_ilthermo", "replicate_range_p90"] >= 0.01
    assert by_split.loc["d2_thermoml", "replicate_range_p90"] < 0.01
