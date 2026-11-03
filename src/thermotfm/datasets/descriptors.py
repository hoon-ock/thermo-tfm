"""Molecular descriptors and chemical-family labels, shared by every dataset.

Framing B gives a TFM the two components' properties as columns, so that it can
generalise across systems rather than only within one. CLAUDE.md fixes the rule
this module exists to enforce: *the same descriptor set is used for every
dataset and every TFM*. A per-dataset descriptor list would make D1 and D2
results incomparable while looking like they were measured the same way.

Two deliberate restrictions:

* **Descriptors only, never fingerprints.** The plan asks for 10-30
  *physically meaningful* columns (Section 4). A Morgan fingerprint would
  predict better and explain nothing, and the project's claim is about a
  physical prior rather than about memorising structures.
* **Nothing fitted to data.** Every value here is computed from the molecular
  graph alone. Nothing is regressed on activity coefficients, so no descriptor
  can smuggle evaluation data into a model (CLAUDE.md, no data leakage).

Family labels come from SMARTS matching, for the leave-one-family-out splits in
plan Section 6.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

CACHE_DIR = REPO_ROOT / "data" / "processed"

#: Descriptor name -> how to compute it from an RDKit molecule.
#:
#: Chosen for physical interpretability and for covering the effects that drive
#: non-ideality in a mixture: size, polarity, hydrogen bonding, branching and
#: aromaticity. The names are RDKit's own, so a reader can look any of them up.
#: 20 columns per component, 40 per pair.
def _descriptor_functions() -> dict[str, object]:
    from rdkit.Chem import Crippen, Descriptors

    return {
        # Size and shape -- the entropic part of mixing.
        "MolWt": Descriptors.MolWt,
        "HeavyAtomCount": Descriptors.HeavyAtomCount,
        "LabuteASA": Descriptors.LabuteASA,
        "MolMR": Crippen.MolMR,
        "NumRotatableBonds": Descriptors.NumRotatableBonds,
        "FractionCSP3": Descriptors.FractionCSP3,
        "Chi0v": Descriptors.Chi0v,
        "Kappa2": Descriptors.Kappa2,
        "HallKierAlpha": Descriptors.HallKierAlpha,
        "BalabanJ": Descriptors.BalabanJ,
        "BertzCT": Descriptors.BertzCT,
        # Polarity and hydrogen bonding -- the enthalpic part.
        "TPSA": Descriptors.TPSA,
        "MolLogP": Crippen.MolLogP,
        "NumHDonors": Descriptors.NumHDonors,
        "NumHAcceptors": Descriptors.NumHAcceptors,
        "NHOHCount": Descriptors.NHOHCount,
        "NOCount": Descriptors.NOCount,
        "NumHeteroatoms": Descriptors.NumHeteroatoms,
        # Aromaticity and rings.
        "RingCount": Descriptors.RingCount,
        "NumAromaticRings": Descriptors.NumAromaticRings,
    }


#: Stable, sorted descriptor names. Order is part of the contract: the featurizer
#: builds its feature matrix from it, so it must not depend on dict iteration.
DESCRIPTOR_NAMES: tuple[str, ...] = tuple(sorted(_descriptor_functions()))

#: Chemical family -> SMARTS, tried **in order**; first match wins.
#:
#: Order encodes specificity, not preference: water before alcohol (it would
#: match a hydroxyl), acid before ester, nitro before the generic classes.
#: Molecules matching nothing are labelled ``"other"`` and counted, never
#: silently folded into a neighbouring family.
#:
#: Ionic liquids are **not** in this list. They were, as ``[+1,+2,-1,-2]``, and
#: that was wrong in a way nothing caught until D3 arrived: a nitro group is a
#: neutral functional group written with charge-separated nitrogen, so every
#: nitroalkane, nitroarene and nitrate ester matched it. All 14 molecules
#: labelled ``ionic_liquid`` in D1 and all 3 in D2 were nitro compounds, and
#: neither dataset contained a single ionic liquid. An ionic liquid is a
#: *salt* -- see :func:`is_ionic_liquid`, which tests for that directly.
FAMILY_SMARTS: tuple[tuple[str, str], ...] = (
    ("water", "[OX2H2]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    # Before amine: the generic amine pattern matches a nitro nitrogen, which
    # is how nitroalkanes would otherwise be labelled amines. These compounds
    # are also what the old ionic-liquid pattern was really matching.
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])][#6,#8]"),
    ("amine", "[NX3;H2,H1,H0;!$(NC=O);!$(N[a])]"),
    ("amide", "[CX3](=[OX1])[NX3]"),
    ("nitrile", "[NX1]#[CX2]"),
    ("ester", "[CX3](=O)[OX2H0][#6]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("alcohol", "[OX2H][CX4]"),
    ("phenol", "[OX2H][c]"),
    ("halocarbon", "[F,Cl,Br,I]"),
    ("sulfur", "[#16]"),
    ("aromatic", "c1ccccc1"),
    ("alkene", "[CX3]=[CX3]"),
    ("alkane", "[CX4]"),
)


@dataclass(frozen=True)
class DescriptorSet:
    """Descriptors and family for one molecule."""

    smiles: str
    values: dict[str, float]
    family: str


def _canonical(smiles: str):
    from rdkit import Chem, RDLogger

    # RDKit warns on every unusual valence; the caller gets ``None`` instead,
    # which is the signal that matters.
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles)


def is_ionic_liquid(mol) -> bool:
    """True when the molecule is a salt: separate ions of opposite charge.

    The property that actually defines an ionic liquid, and the one the old
    atom-level charge SMARTS did not test. A nitro group carries a formal ``+``
    on nitrogen and a ``-`` on oxygen *within one covalent fragment*, so it
    matched that pattern while being a neutral molecule; splitting into
    fragments and summing formal charges separates the two cases exactly.
    """
    from rdkit import Chem

    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(fragments) < 2:
        return False
    charges = [Chem.GetFormalCharge(f) for f in fragments]
    return any(c > 0 for c in charges) and any(c < 0 for c in charges)


def family_of(mol) -> str:
    """Chemical family: a salt test first, then :data:`FAMILY_SMARTS`, else ``"other"``."""
    from rdkit import Chem

    if is_ionic_liquid(mol):
        return "ionic_liquid"
    for name, smarts in FAMILY_SMARTS:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is not None and mol.HasSubstructMatch(pattern):
            return name
    return "other"


def describe(smiles: str) -> DescriptorSet | None:
    """Descriptors and family for one SMILES, or ``None`` if it will not parse."""
    mol = _canonical(smiles)
    if mol is None:
        return None
    functions = _descriptor_functions()
    values: dict[str, float] = {}
    for name in DESCRIPTOR_NAMES:
        try:
            values[name] = float(functions[name](mol))
        except Exception:
            # One descriptor failing must not lose the molecule; the NaN is
            # caught by the completeness check in the loader.
            values[name] = float("nan")
    return DescriptorSet(smiles=smiles, values=values, family=family_of(mol))


def describe_many(smiles: list[str], *, cache_name: str | None = None) -> pd.DataFrame:
    """Descriptor table indexed by SMILES, one row per unique input.

    Args:
        smiles: SMILES strings; duplicates are computed once.
        cache_name: if given, results are cached under ``data/processed`` so the
            same molecules are not recomputed across D1-D3, which overlap
            heavily in their component sets.

    Returns:
        A frame indexed by SMILES with :data:`DESCRIPTOR_NAMES` plus ``family``.
        A SMILES that will not parse is absent from the result rather than
        carried as a row of NaN.
    """
    unique = sorted(set(smiles))
    cache: dict[str, dict] = {}
    cache_path = CACHE_DIR / f"descriptors_{cache_name}.json" if cache_name else None
    if cache_path is not None and cache_path.exists():
        cache = json.loads(cache_path.read_text())

    rows = {}
    for s in unique:
        if s in cache:
            rows[s] = cache[s]
            continue
        described = describe(s)
        if described is None:
            continue
        rows[s] = {**described.values, "family": described.family}
        cache[s] = rows[s]

    if cache_path is not None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, sort_keys=True, indent=0))

    frame = pd.DataFrame.from_dict(rows, orient="index")
    if frame.empty:
        return pd.DataFrame(columns=[*DESCRIPTOR_NAMES, "family"])
    return frame[[*DESCRIPTOR_NAMES, "family"]].sort_index()


def descriptor_columns(prefix: str) -> list[str]:
    """Column names a component's descriptors take on a split table."""
    return [f"{prefix}_{name}" for name in DESCRIPTOR_NAMES]


def attach(
    df: pd.DataFrame,
    descriptors: pd.DataFrame,
    *,
    comp1_col: str,
    comp2_col: str,
) -> pd.DataFrame:
    """Join both components' descriptors and families onto a schema table.

    Columns are prefixed ``c1_``/``c2_`` and left as optional extras, so
    :func:`thermotfm.schema.validate_table` is unchanged by their presence.
    """
    out = df.copy()
    for prefix, key in (("c1", comp1_col), ("c2", comp2_col)):
        joined = descriptors.reindex(out[key].to_numpy())
        for name in DESCRIPTOR_NAMES:
            out[f"{prefix}_{name}"] = joined[name].to_numpy(dtype=float)
        out[f"{prefix}_family"] = joined["family"].to_numpy()
    return out


def missing_descriptor_rows(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of rows where either component failed to describe."""
    cols = descriptor_columns("c1") + descriptor_columns("c2")
    present = [c for c in cols if c in df.columns]
    return df[present].isna().any(axis=1).to_numpy()
