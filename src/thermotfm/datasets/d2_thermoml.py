"""D2: binary VLE from the NIST ThermoML archive, at finite composition.

The dataset the RQ1 consistency diagnosis depends on. D1 sits at the ``x1 -> 0``
limit, so pure-component limits, Gibbs-Duhem and slope oscillation are
*undefined* there; D2 carries whole composition curves, which is the only place
those metrics mean anything (see ``docs/data_cards/d1.md``).

This generalises the S1.5 ``toy_real`` extraction from 12 hand-picked systems to
**every** binary VLE system in the archive. The parsing, the sibling-block join
and the modified-Raoult conversion are reused unchanged from
:mod:`thermotfm.datasets.thermoml`; what is new is that components are no longer
drawn from a resolved target list, so every compound has to be identified from
its InChIKey on the fly.

Two differences from D1 that the loaders must not share:

* **Component order *is* a symmetry here.** A VLE measurement of (A, B) is the
  same measurement as (B, A) relabelled, so datasets arriving in either
  orientation are merged into one system, and both orderings are stored --
  which is what lets the Gibbs-Duhem metrics compare them. At infinite dilution
  this would be false, which is why ``d1_brouwer`` forbids it.
* **``noise_sigma`` stays 0.** D1 could estimate scatter from repeated
  literature values at the same condition. Here the scatter is already baked
  into the measurements and nothing synthetic was added, so the column keeps
  its original meaning, matching ``toy_real``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import descriptors as desc
from thermotfm.datasets.synthetic_splits import SPLIT_DIR
from thermotfm.datasets.thermoml.parse import join_vle_blocks, parse_file
from thermotfm.datasets.thermoml.vle_to_gamma import ConversionStats, vle_to_ln_gamma
from thermotfm.generators.base import swap_components

ARCHIVE_DIR = REPO_ROOT / "data" / "raw"
SPLIT_NAME = "d2_thermoml"
SOURCE_ID = "thermoml_2020_09_30"

#: Points a system needs to be kept.
#:
#: Eight is the floor for a Gibbs-Duhem estimate by finite differences (the
#: threshold S1.5's coverage figure already drew), and consistency is what D2
#: exists to measure. Lower would admit systems on which the headline metric
#: cannot be computed at all.
MIN_POINTS_PER_SYSTEM = 8

#: A system also needs to span enough composition for a curve to exist.
MIN_X1_SPAN = 0.3


@dataclass
class BuildReport:
    """What the sweep did, for the manifest and the data card."""

    n_files: int = 0
    n_files_unparseable: int = 0
    n_vle_datasets: int = 0
    n_pairs_seen: int = 0
    n_pairs_unresolvable: int = 0
    n_systems_kept: int = 0
    n_systems_too_few_points: int = 0
    n_systems_too_narrow: int = 0
    n_systems_no_descriptors: int = 0
    n_rows_base: int = 0
    n_rows_with_swapped: int = 0
    n_molecules: int = 0
    conversion: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Component:
    """A compound resolved far enough to be usable: CAS for Psat, SMILES for descriptors."""

    inchikey: str
    cas: str
    smiles: str
    name: str


@cache
def resolve(inchikey: str | None) -> Component | None:
    """InChIKey -> CAS and SMILES, or ``None`` if it cannot be identified.

    ThermoML carries only ``sStandardInChIKey``, but the saturation-pressure
    correlations are keyed by CAS and the descriptors need SMILES, so both have
    to be recovered. ``chemicals`` accepts an InChIKey **only** with the
    ``InChIKey=`` prefix; the bare key raises.
    """
    if not inchikey:
        return None
    import chemicals

    try:
        hit = chemicals.search_chemical(f"InChIKey={inchikey}")
    except Exception:
        return None
    if not hit.CASs or not hit.smiles:
        return None
    return Component(
        inchikey=inchikey, cas=hit.CASs, smiles=hit.smiles,
        name=hit.common_name or hit.iupac_name or inchikey,
    )


def system_id(a: Component, b: Component) -> str:
    """Stable id for a pair, independent of the orientation it arrived in.

    Keyed on InChIKey and sorted, so two files depositing the same mixture in
    opposite orders land in one system instead of two half-populated ones.
    """
    lo, hi = sorted((a.inchikey, b.inchikey))
    return f"{SOURCE_ID}::{lo}|{hi}"


def sweep_archive(
    archive_dir: Path | None = None, *, verbose: bool = True, limit: int | None = None
) -> tuple[pd.DataFrame, BuildReport]:
    """Convert every binary VLE system in the archive to the shared schema."""
    archive_dir = Path(archive_dir or ARCHIVE_DIR)
    report = BuildReport()
    collected: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
    components: dict[str, tuple[Component, Component]] = {}
    sources: dict[str, set[str]] = defaultdict(set)
    stats = ConversionStats()

    paths = sorted(archive_dir.glob("*/*.xml"))
    if limit:
        paths = paths[:limit]
    report.n_files = len(paths)

    for i, path in enumerate(paths):
        if verbose and i and i % 2000 == 0:
            print(f"  {i:,}/{len(paths):,} files, {len(collected):,} systems so far", flush=True)
        try:
            blocks = parse_file(path)
        except Exception:
            report.n_files_unparseable += 1
            continue

        for dataset in join_vle_blocks(blocks):
            report.n_vle_datasets += 1
            a = resolve(dataset.component1.inchikey)
            b = resolve(dataset.component2.inchikey)
            if a is None or b is None or a.inchikey == b.inchikey:
                report.n_pairs_unresolvable += 1
                continue

            sid = system_id(a, b)
            # Orient every dataset to the id's own component-1 convention, so
            # the two orientations of one mixture merge rather than compete.
            flip = a.inchikey != sorted((a.inchikey, b.inchikey))[0]
            first, second = (b, a) if flip else (a, b)
            x1 = 1.0 - np.asarray(dataset.x1) if flip else np.asarray(dataset.x1)
            y1 = 1.0 - np.asarray(dataset.y1) if flip else np.asarray(dataset.y1)

            converted = vle_to_ln_gamma(
                np.asarray(dataset.T_K), np.asarray(dataset.P_Pa), x1, y1,
                first.cas, second.cas, stats,
            )
            if converted["x1"].size:
                collected[sid].append(converted)
                components[sid] = (first, second)
                if dataset.doi:
                    sources[sid].add(dataset.doi)

    report.n_pairs_seen = len(collected)
    report.conversion = stats.as_dict()

    frames = []
    for sid, chunks in sorted(collected.items()):
        merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        if merged["x1"].size < MIN_POINTS_PER_SYSTEM:
            report.n_systems_too_few_points += 1
            continue
        if float(merged["x1"].max() - merged["x1"].min()) < MIN_X1_SPAN:
            report.n_systems_too_narrow += 1
            continue
        frames.append(_to_schema(sid, components[sid], merged, sorted(sources[sid])))

    if not frames:
        return schema.empty_table(), report

    table = pd.concat(frames, ignore_index=True)
    report.n_systems_kept = int(table[schema.SYSTEM_ID].nunique())
    report.n_rows_base = len(table)
    if verbose:
        print(f"  kept {report.n_systems_kept:,} systems, {report.n_rows_base:,} rows")
    return table, report


def _to_schema(
    sid: str, pair: tuple[Component, Component], data: dict[str, np.ndarray], dois: list[str]
) -> pd.DataFrame:
    """Pack one system's converted measurements into the shared schema."""
    first, second = pair
    order = np.lexsort((data["x1"], data["T_K"]))
    return pd.DataFrame(
        {
            schema.SYSTEM_ID: sid,
            # SMILES, not names: the descriptor pipeline is keyed on structure,
            # and the archive's free-text names are inconsistent between
            # depositors ("ethanol", "ethyl alcohol", "EtOH").
            schema.COMP1: first.smiles,
            schema.COMP2: second.smiles,
            schema.T_K: data["T_K"][order],
            schema.P_PA: data["P_Pa"][order],
            schema.X1: data["x1"][order],
            schema.LN_GAMMA1: data["ln_gamma1"][order],
            schema.LN_GAMMA2: data["ln_gamma2"][order],
            schema.MODEL_NAME: "experiment",
            schema.SOURCE: "; ".join(dois[:3]) + ("; ..." if len(dois) > 3 else ""),
            # Experimental scatter, not injected noise -- see the module docstring.
            schema.NOISE_SIGMA: 0.0,
            schema.Y1: data["y1"][order],
            "comp1_name": first.name,
            "comp2_name": second.name,
        }
    )


def build(archive_dir: Path | None = None, *, verbose: bool = True, limit: int | None = None):
    """Sweep, attach descriptors, and store both component orderings."""
    base, report = sweep_archive(archive_dir, verbose=verbose, limit=limit)
    if base.empty:
        return base, report

    molecules = sorted(set(base[schema.COMP1]) | set(base[schema.COMP2]))
    described = desc.describe_many(molecules, cache_name="d2")
    report.n_molecules = len(molecules)

    base = desc.attach(base, described, comp1_col=schema.COMP1, comp2_col=schema.COMP2)
    bad_systems = set(
        base.loc[desc.missing_descriptor_rows(base), schema.SYSTEM_ID].unique()
    )
    if bad_systems:
        report.n_systems_no_descriptors = len(bad_systems)
        base = base[~base[schema.SYSTEM_ID].isin(bad_systems)].reset_index(drop=True)
    report.n_systems_kept = int(base[schema.SYSTEM_ID].nunique())
    report.n_rows_base = len(base)

    # Component order is a relabelling for VLE, so both orientations are stored
    # -- the Gibbs-Duhem metrics compare them. (D1 must never do this.)
    frames = []
    for _, table in base.groupby(schema.SYSTEM_ID, sort=True):
        table = table.reset_index(drop=True)
        frames.append(table)
        frames.append(_swap_with_descriptors(table))
    out = schema.validate_table(pd.concat(frames, ignore_index=True), allow_nan_targets=True)
    report.n_rows_with_swapped = len(out)
    return out, report


def _swap_with_descriptors(table: pd.DataFrame) -> pd.DataFrame:
    """Swap components, carrying the descriptor columns across with them.

    :func:`~thermotfm.generators.base.swap_components` predates Framing B and
    knows only the schema columns, so the ``c1_*``/``c2_*`` blocks would keep
    pointing at the old components and silently describe the wrong molecule.
    """
    swapped = swap_components(table)
    for name in [*desc.DESCRIPTOR_NAMES, "family"]:
        c1, c2 = f"c1_{name}", f"c2_{name}"
        if c1 in table.columns:
            swapped[c1] = table[c2].to_numpy()
            swapped[c2] = table[c1].to_numpy()
    if "comp1_name" in table.columns:
        swapped["comp1_name"] = table["comp2_name"].to_numpy()
        swapped["comp2_name"] = table["comp1_name"].to_numpy()
    return swapped


def write_split(table: pd.DataFrame, report: BuildReport, *, split_dir: Path = SPLIT_DIR) -> Path:
    """Freeze the split and its manifest."""
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"{SPLIT_NAME}.parquet"
    table.to_parquet(path, index=False)
    (split_dir / f"{SPLIT_NAME}.manifest.json").write_text(
        json.dumps(
            {
                "split": SPLIT_NAME,
                "source": SOURCE_ID,
                "archive": "ThermoML.v2020-09-30.tgz",
                "min_points_per_system": MIN_POINTS_PER_SYSTEM,
                "min_x1_span": MIN_X1_SPAN,
                "n_descriptors_per_component": len(desc.DESCRIPTOR_NAMES),
                **report.as_dict(),
            },
            indent=2,
        )
    )
    return path


def load(split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Read the frozen split."""
    path = split_dir / f"{SPLIT_NAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with:\n    python experiments/s22_build_d2.py"
        )
    return pd.read_parquet(path)
