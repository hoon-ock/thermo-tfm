"""Tests for the D2 (ThermoML binary VLE) loader.

The assertions that matter are the ones separating D2 from D1. Component order
is a symmetry here and is *not* in D1, and getting that backwards in either
direction corrupts the split while leaving it perfectly loadable.
"""

from __future__ import annotations

import numpy as np
import pytest

from thermotfm import schema
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.datasets import descriptors as desc
from thermotfm.tasks.featurize import CrossSystemFeaturizer

split_required = pytest.mark.skipif(
    not (d2.SPLIT_DIR / f"{d2.SPLIT_NAME}.parquet").exists(),
    reason="D2 split not built; run experiments/build_d2.py",
)


@split_required
def test_schema_validates() -> None:
    schema.validate_table(d2.load(), allow_nan_targets=True)


@split_required
def test_both_orderings_are_stored() -> None:
    """Unlike D1: for VLE, (A,B) and (B,A) are one measurement relabelled.

    Storing both is what lets the Gibbs-Duhem metrics compare orderings.
    """
    t = d2.load()
    swapped = t[schema.SYSTEM_ID].str.endswith("_swapped")
    assert swapped.any(), "D2 must store swapped orderings"
    assert int(swapped.sum()) == int((~swapped).sum())


@split_required
def test_swapping_carries_the_descriptors_with_it() -> None:
    """The trap: swap_components predates Framing B and knows only the schema.

    Without the override, c1_*/c2_* would keep pointing at the pre-swap
    components and silently describe the wrong molecule -- a corruption that
    loads and trains perfectly well.
    """
    t = d2.load()
    base_id = t.loc[~t[schema.SYSTEM_ID].str.endswith("_swapped"), schema.SYSTEM_ID].iloc[0]
    base = t[t[schema.SYSTEM_ID] == base_id].iloc[0]
    sw = t[t[schema.SYSTEM_ID] == f"{base_id}_swapped"].iloc[0]

    assert sw[schema.COMP1] == base[schema.COMP2]
    assert sw[schema.COMP2] == base[schema.COMP1]
    for name in desc.DESCRIPTOR_NAMES:
        assert sw[f"c1_{name}"] == pytest.approx(base[f"c2_{name}"])
        assert sw[f"c2_{name}"] == pytest.approx(base[f"c1_{name}"])
    assert sw["c1_family"] == base["c2_family"]


@split_required
def test_one_system_per_mixture_regardless_of_arrival_order() -> None:
    """Two files depositing the same mixture in opposite orders must merge.

    Otherwise the archive yields two half-populated systems that each look too
    small to keep.
    """
    t = d2.load()
    base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")]
    pairs = base.groupby(schema.SYSTEM_ID)[[schema.COMP1, schema.COMP2]].first()
    keys = {frozenset(row) for row in pairs.to_numpy()}
    assert len(keys) == len(pairs), "a mixture appears under two system ids"


@split_required
def test_systems_are_large_enough_for_the_metrics_d2_exists_for() -> None:
    t = d2.load()
    base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")]
    sizes = base.groupby(schema.SYSTEM_ID).size()
    assert sizes.min() >= d2.MIN_POINTS_PER_SYSTEM
    spans = base.groupby(schema.SYSTEM_ID)[schema.X1].agg(lambda s: s.max() - s.min())
    assert spans.min() >= d2.MIN_X1_SPAN


@split_required
def test_components_are_smiles_not_names() -> None:
    """Descriptors are keyed on structure; archive free-text names are chaotic."""
    t = d2.load()
    from rdkit import Chem

    for smiles in t[schema.COMP1].unique()[:40]:
        assert Chem.MolFromSmiles(smiles) is not None, smiles


@split_required
def test_descriptors_are_complete() -> None:
    t = d2.load()
    assert not desc.missing_descriptor_rows(t).any()


@split_required
def test_framing_b_transforms_d2_with_the_same_featurizer_as_d1() -> None:
    """One featurizer, both datasets -- the point of the shared pipeline."""
    X, y = CrossSystemFeaturizer().transform(d2.load().head(300))
    assert X.shape == (300, CrossSystemFeaturizer().n_features)
    assert np.isfinite(X).all() and np.isfinite(y).all()


def test_system_id_is_orientation_independent() -> None:
    a = d2.Component("AAAAAAAAAAAAAA-X-N", "1-1-1", "CCO", "a")
    b = d2.Component("BBBBBBBBBBBBBB-X-N", "2-2-2", "CCC", "b")
    assert d2.system_id(a, b) == d2.system_id(b, a)


def test_resolve_needs_the_inchikey_prefix() -> None:
    """chemicals rejects a bare InChIKey; the loader must add `InChIKey=`."""
    pytest.importorskip("chemicals")
    resolved = d2.resolve("LFQSCWFLJHTTHZ-UHFFFAOYSA-N")  # ethanol
    assert resolved is not None
    assert resolved.cas == "64-17-5"
    assert resolved.smiles == "CCO"
    assert d2.resolve(None) is None
    assert d2.resolve("NOT-A-REAL-KEY") is None
