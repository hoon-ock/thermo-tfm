"""Tests for the D2 loader, the shared descriptor pipeline, and Framing B.

The three assertions that matter are about **data integrity**, not accuracy:
swapping must not happen, `ln_gamma2` must stay missing, and the descriptor
pipeline must be deterministic. Each guards a way the split could be wrong
while still loading and training perfectly well.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from thermotfm import schema
from thermotfm.datasets import d2_brouwer as d2
from thermotfm.datasets import descriptors as desc
from thermotfm.tasks.featurize import WithinSystemFeaturizer, CrossSystemFeaturizer

rdkit_required = pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None, reason="rdkit not installed"
)
split_required = pytest.mark.skipif(
    not (d2.SPLIT_DIR / f"{d2.SPLIT_NAME}.parquet").exists(),
    reason="D2 split not built; run experiments/build_d2.py",
)


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #


@rdkit_required
def test_descriptor_names_are_sorted_and_stable() -> None:
    """Feature order is part of the contract.

    A TFM attends over columns, so an order that drifted between fitting and
    querying would scramble the context without raising anything.
    """
    assert desc.DESCRIPTOR_NAMES == tuple(sorted(desc.DESCRIPTOR_NAMES))
    assert len(desc.DESCRIPTOR_NAMES) == len(set(desc.DESCRIPTOR_NAMES))
    assert len(desc.DESCRIPTOR_NAMES) >= 10, "plan Section 4 asks for 10-30 descriptors"
    assert len(desc.DESCRIPTOR_NAMES) <= 30


@rdkit_required
def test_describe_is_deterministic() -> None:
    a, b = desc.describe("CCO"), desc.describe("CCO")
    assert a is not None and b is not None
    assert a.values == b.values and a.family == b.family


@rdkit_required
def test_describe_rejects_unparsable_smiles() -> None:
    """A bad SMILES returns None rather than a row of NaN that loads fine."""
    assert desc.describe("not-a-molecule") is None


@rdkit_required
@pytest.mark.parametrize(
    "smiles",
    ["C[N+](=O)[O-]", "C1=CC=C(C=C1)[N+](=O)[O-]", "CCCCCCCCO[N+](=O)[O-]", "CC(C)N(=O)=O"],
)
def test_nitro_compounds_are_not_ionic_liquids(smiles: str) -> None:
    """The bug D3 exposed, pinned.

    The family test used to be the atom-level SMARTS ``[+1,+2,-1,-2]``, and a
    nitro group is a *neutral* functional group written with charge-separated
    nitrogen. Every molecule labelled ``ionic_liquid`` in D2 (14) and D1 (3)
    was a nitro compound; neither dataset held a single ionic liquid.
    """
    described = desc.describe(smiles)
    assert described is not None
    assert described.family == "nitro"


@rdkit_required
@pytest.mark.parametrize(
    "smiles", ["CC[n+]1ccn(C)c1.[Cl-]", "CCCCn1cc[n+](C)c1.[B-](F)(F)(F)F"]
)
def test_salts_are_ionic_liquids(smiles: str) -> None:
    assert desc.is_ionic_liquid(desc._canonical(smiles))
    assert desc.describe(smiles).family == "ionic_liquid"


@rdkit_required
@pytest.mark.parametrize(
    "smiles", ["CCO", "O", "c1ccccc1", "C[N+](=O)[O-]", "CC(=O)[O-]", "CC[NH3+]"]
)
def test_a_single_fragment_is_never_an_ionic_liquid(smiles: str) -> None:
    """Including charged ions: one fragment cannot be a salt.

    An ionic liquid needs both a cation and an anion. A lone acetate or
    ammonium ion is not one, and neither is any neutral molecule.
    """
    assert not desc.is_ionic_liquid(desc._canonical(smiles))


@rdkit_required
@pytest.mark.parametrize(
    "smiles, family",
    [
        ("O", "water"),          # before alcohol, which its hydroxyl would match
        ("CCO", "alcohol"),
        ("CCCCCC", "alkane"),
        ("c1ccccc1", "aromatic"),
        ("CC(=O)O", "carboxylic_acid"),  # before ester
        ("CC(=O)OC", "ester"),
        ("CC(=O)C", "ketone"),
        ("CCN", "amine"),
    ],
)
def test_family_assignment_respects_specificity_order(smiles: str, family: str) -> None:
    """The SMARTS list is ordered by specificity; these are the cases that prove it."""
    described = desc.describe(smiles)
    assert described is not None
    assert described.family == family


# --------------------------------------------------------------------------- #
# The D2 split
# --------------------------------------------------------------------------- #


@split_required
def test_split_matches_the_figures_the_research_plan_quotes() -> None:
    t = d2.load()
    assert len(t) == 20_870
    assert t[schema.SYSTEM_ID].nunique() == 6_416
    assert t[schema.COMP1].nunique() == 373
    assert t[schema.COMP2].nunique() == 349


@split_required
def test_temperature_was_converted_from_celsius() -> None:
    """Upstream reports Celsius; the plan quotes 250-556 K.

    This is the check that catches a forgotten conversion, which would
    otherwise look like a plausible dataset.
    """
    t = d2.load()
    assert 249.0 < t[schema.T_K].min() < 251.0
    assert 555.0 < t[schema.T_K].max() < 556.0


@split_required
def test_no_component_swapping() -> None:
    """At infinite dilution, swapping invents a measurement.

    gamma_inf of A in B and of B in A are different physical quantities, unlike
    the toy_real case where the two orderings are one measurement relabelled.
    """
    t = d2.load()
    assert not t[schema.SYSTEM_ID].str.endswith("_swapped").any()

    # Where both directions were measured they must be *separate* systems.
    pairs = set(zip(t[schema.COMP1], t[schema.COMP2], strict=True))
    both = [(a, b) for a, b in pairs if (b, a) in pairs and a != b]
    assert both, "expected some pairs measured in both directions"
    for a, b in both[:20]:
        assert d2.system_id(a, b) != d2.system_id(b, a)


@split_required
def test_ln_gamma2_is_missing_not_zero() -> None:
    """Storing the exact 0 would hand every both-component metric a free score."""
    t = d2.load()
    assert t[schema.LN_GAMMA2].isna().all()
    assert (t[schema.X1] == 0.0).all()


@split_required
def test_schema_validates_with_missing_targets() -> None:
    schema.validate_table(d2.load(), allow_nan_targets=True)


@split_required
def test_descriptors_are_complete() -> None:
    t = d2.load()
    cols = desc.descriptor_columns("c1") + desc.descriptor_columns("c2")
    assert set(cols) <= set(t.columns)
    assert not t[cols].isna().any().any()
    assert not desc.missing_descriptor_rows(t).any()


@split_required
def test_noise_sigma_is_positive_everywhere() -> None:
    """Systems with no repeats inherit the global median, never a zero.

    A zero would claim perfect precision and make NLL meaningless for them --
    the failure mode MEASUREMENT_SIGMA_FLOOR exists to prevent elsewhere.
    """
    t = d2.load()
    assert (t[schema.NOISE_SIGMA] > 0).all()


# --------------------------------------------------------------------------- #
# Framing B
# --------------------------------------------------------------------------- #


@rdkit_required
def test_framing_b_feature_layout() -> None:
    f = CrossSystemFeaturizer()
    names = f.feature_names
    assert names[: len(desc.DESCRIPTOR_NAMES)] == tuple(desc.descriptor_columns("c1"))
    assert names[-2:] == (schema.T_K, schema.X1)
    assert f.n_features == 2 * len(desc.DESCRIPTOR_NAMES) + 2


@rdkit_required
def test_framing_b_can_drop_conditions_for_an_ablation() -> None:
    f = CrossSystemFeaturizer(include_conditions=False)
    assert schema.T_K not in f.feature_names
    assert f.n_features == 2 * len(desc.DESCRIPTOR_NAMES)


@split_required
def test_framing_b_transform_produces_finite_arrays() -> None:
    t = d2.load().head(500)
    X, y = CrossSystemFeaturizer().transform(t)
    assert X.shape == (500, CrossSystemFeaturizer().n_features)
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()


def test_framing_a_still_works_unchanged() -> None:
    """Adding Framing B must not disturb the Stage 1 featurizer."""
    df = pd.DataFrame(
        {schema.T_K: [300.0, 310.0], schema.X1: [0.2, 0.8], schema.LN_GAMMA1: [0.1, 0.2]}
    )
    X, y = WithinSystemFeaturizer().transform(df)
    assert X.shape == (2, 2)
    assert np.allclose(y, [0.1, 0.2])


@split_required
def test_framing_b_rejects_a_table_without_descriptors() -> None:
    """A Framing A table must not silently featurize as Framing B."""
    bare = d2.load().head(5)[list(schema.REQUIRED_COLUMNS)]
    with pytest.raises(KeyError):
        CrossSystemFeaturizer().transform(bare)
