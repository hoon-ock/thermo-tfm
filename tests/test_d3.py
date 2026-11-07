"""Tests for the D3 (ILThermo) loader.

The parser tests matter most and need no download: ILThermo emits its columns
in different orders across entries, so anything that reads by position would
silently transpose temperature and composition on part of the archive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d3_ilthermo as d3
from thermotfm.datasets import descriptors as desc
from thermotfm.tasks.featurize import FramingBFeaturizer

SMILES = {"AAA": "Cc1ccccc1", "BBB": "CC[n+]1ccn(C)c1.[Cl-]"}

split_required = pytest.mark.skipif(
    not (d3.SPLIT_DIR / f"{d3.SPLIT_NAME}.parquet").exists(),
    reason="D3 split not built; run experiments/s22_fetch_d3.py then s22_build_d3.py",
)


def _entry(dhead, data, *, names=("toluene", "1-ethyl-3-methylimidazolium chloride")):
    return {
        "dhead": dhead,
        "data": data,
        "components": [
            {"name": names[0], "idout": "AAA"},
            {"name": names[1], "idout": "BBB"},
        ],
        "ref": {"full": "Someone et al. (2020)"},
    }


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def test_column_order_does_not_change_the_parse() -> None:
    """The property this parser exists for.

    Two entries carrying identical measurements with their columns in
    different orders must produce identical rows.
    """
    a = _entry(
        [["Temperature, K", None], ["Mole fraction of toluene", "Liquid"],
         ["Activity coefficient of toluene", "Liquid"]],
        [[["300.0"], ["0.1"], ["2.5", "0.05"]]],
    )
    b = _entry(
        [["Activity coefficient of toluene", "Liquid"], ["Temperature, K", None],
         ["Mole fraction of toluene", "Liquid"]],
        [[["2.5", "0.05"], ["300.0"], ["0.1"]]],
    )
    fa, fb = d3.parse_entry(a, SMILES), d3.parse_entry(b, SMILES)
    assert fa is not None and fb is not None
    for col in (schema.T_K, schema.X1, schema.LN_GAMMA1, schema.NOISE_SIGMA):
        assert fa[col].to_numpy() == pytest.approx(fb[col].to_numpy())
    assert fa[schema.LN_GAMMA1].iloc[0] == pytest.approx(np.log(2.5))


def test_the_header_names_which_component_is_the_solute() -> None:
    """Component order in `components` does not track the measured species."""
    entry = _entry(
        [["Temperature, K", None],
         ["Mole fraction of 1-ethyl-3-methylimidazolium chloride", "Liquid"],
         ["Activity coefficient of 1-ethyl-3-methylimidazolium chloride", "Liquid"]],
        [[["300.0"], ["0.2"], ["1.5"]]],
    )
    frame = d3.parse_entry(entry, SMILES)
    assert frame is not None
    # comp1 is whichever species the header named, here the second component.
    assert frame[schema.COMP1].iloc[0] == SMILES["BBB"]
    assert frame[schema.COMP2].iloc[0] == SMILES["AAA"]


def test_activity_variant_converts_and_skips_infinite_dilution() -> None:
    """`gamma = a / x` is undefined at x = 0, so those rows must be dropped."""
    entry = _entry(
        [["Temperature, K", None], ["Mole fraction of toluene", "Liquid"],
         ["Activity of toluene", "Liquid"]],
        [[["300.0"], ["0.0"], ["0.0"]], [["300.0"], ["0.5"], ["0.25"]]],
    )
    frame = d3.parse_entry(entry, SMILES)
    assert frame is not None
    assert len(frame) == 1
    assert frame[schema.LN_GAMMA1].iloc[0] == pytest.approx(np.log(0.25 / 0.5))
    assert bool(frame["from_activity_variant"].iloc[0])


def test_uncertainty_propagates_to_ln_gamma() -> None:
    """sigma(ln gamma) = sigma(gamma) / gamma -- D3's one real noise estimate."""
    entry = _entry(
        [["Temperature, K", None], ["Mole fraction of toluene", "Liquid"],
         ["Activity coefficient of toluene", "Liquid"]],
        [[["300.0"], ["0.0"], ["4.0", "0.2"]]],
    )
    frame = d3.parse_entry(entry, SMILES)
    assert frame[schema.NOISE_SIGMA].iloc[0] == pytest.approx(0.2 / 4.0)


@pytest.mark.parametrize(
    "dhead",
    [
        [["Temperature, K", None], ["Density, kg/m3", None]],              # no target
        [["Activity coefficient of toluene", "Liquid"]],                   # no T or x
        [["Temperature, K", None], ["Mole fraction of toluene", "Liquid"],
         ["Activity coefficient of benzene", "Liquid"]],                   # names no component
    ],
)
def test_unusable_entries_return_none(dhead) -> None:
    assert d3.parse_entry(_entry(dhead, [[["300.0"], ["0.1"], ["2.0"]]]), SMILES) is None


def test_unknown_compound_id_is_skipped_not_guessed() -> None:
    entry = _entry(
        [["Temperature, K", None], ["Mole fraction of toluene", "Liquid"],
         ["Activity coefficient of toluene", "Liquid"]],
        [[["300.0"], ["0.1"], ["2.0"]]],
    )
    assert d3.parse_entry(entry, {"AAA": "Cc1ccccc1"}) is None


# --------------------------------------------------------------------------- #
# The built split
# --------------------------------------------------------------------------- #


@split_required
def test_schema_validates() -> None:
    schema.validate_table(d3.load(), allow_nan_targets=True)


@split_required
def test_no_swapping_and_no_second_activity_coefficient() -> None:
    """The ionic liquid is non-volatile, so its activity is never reported.

    A swapped row would carry a NaN target -- the same prohibition as D1, for a
    different reason, and the opposite of D2.
    """
    t = d3.load()
    assert not t[schema.SYSTEM_ID].str.endswith("_swapped").any()
    assert t[schema.LN_GAMMA2].isna().all()


@split_required
def test_the_dataset_actually_contains_ionic_liquids() -> None:
    """The entire point of D3, and the thing D1 and D2 turned out to lack."""
    t = d3.load()
    ils = t.loc[t["c2_family"] == "ionic_liquid", schema.COMP2].nunique()
    assert ils >= 50, f"only {ils} distinct ionic liquids"


@split_required
def test_distinct_ionic_liquids_is_a_union_not_a_sum() -> None:
    """`s22_datasets_comparison.csv` counted a salt twice if it appeared in both
    component positions, because the report added two `nunique()` values
    instead of unioning them. The committed table read 243 where the split
    holds 242, so the logs' "2 of 242" was right and the `reports/` artifact it
    should have been checkable against was wrong.

    Pinned here rather than in the report's own test because the invariant is
    about the data: a molecule is one molecule whichever column it lands in.
    """
    t = d3.load()
    base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")]
    as_union = len(
        set(base.loc[base["c2_family"] == "ionic_liquid", schema.COMP2])
        | set(base.loc[base["c1_family"] == "ionic_liquid", schema.COMP1])
    )
    as_sum = (
        base.loc[base["c2_family"] == "ionic_liquid", schema.COMP2].nunique()
        + base.loc[base["c1_family"] == "ionic_liquid", schema.COMP1].nunique()
    )
    assert as_union == 242
    assert as_sum == 243, "the old double-count; if this moves, so did the data"

    committed = REPO_ROOT / "reports" / "tables" / "s22_datasets_comparison.csv"
    if committed.exists():
        table = pd.read_csv(committed).set_index("dataset")
        assert int(table.loc["D3", "distinct_ionic_liquids"]) == as_union


@split_required
def test_noise_sigma_is_positive_everywhere() -> None:
    assert (d3.load()[schema.NOISE_SIGMA] > 0).all()


@split_required
def test_framing_b_transforms_d3_with_the_shared_featurizer() -> None:
    X, y = FramingBFeaturizer().transform(d3.load().head(200))
    assert X.shape == (200, 2 * len(desc.DESCRIPTOR_NAMES) + 2)
    assert np.isfinite(X).all() and np.isfinite(y).all()
