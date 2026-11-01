"""Build the toy-real split from the ThermoML archive.

Sweeps the extracted archive for the nine classic binary systems in
:data:`~thermotfm.datasets.thermoml.select.TARGET_SYSTEMS`, converts their VLE
measurements to ``ln gamma`` via modified Raoult's law, and writes the result
in the shared schema, exactly like the synthetic splits.

The output is a frozen split: built once, written to ``data/splits/``, reused
by every experiment (CLAUDE.md). Both component orderings are stored, as in
:mod:`~thermotfm.datasets.synthetic_splits`, so the Gibbs-Duhem metrics work
unchanged.

The one schema difference from the synthetic splits: ``P_Pa`` is populated
here, and ``y1`` is carried through as an optional column.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import SPLIT_DIR
from thermotfm.datasets.thermoml.parse import join_vle_blocks, parse_file
from thermotfm.datasets.thermoml.select import TargetSystem, match_system, target_systems
from thermotfm.datasets.thermoml.vle_to_gamma import ConversionStats, vle_to_ln_gamma
from thermotfm.generators.base import swap_components

ARCHIVE_DIR = REPO_ROOT / "data" / "raw"
SPLIT_NAME = "toy_real"

#: A system needs at least this many points to support the k-shot tasks
#: (k up to 10, plus a query set worth measuring on).
MIN_POINTS_PER_SYSTEM = 20


@dataclass
class SweepReport:
    """Everything the data card needs, including what was *not* found."""

    n_files_scanned: int = 0
    n_files_unparseable: int = 0
    n_vle_datasets: int = 0
    per_system: dict[str, dict[str, Any]] = field(default_factory=dict)
    systems_not_found: list[str] = field(default_factory=list)
    systems_too_few_points: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_files_scanned": self.n_files_scanned,
            "n_files_unparseable": self.n_files_unparseable,
            "n_vle_datasets_joined": self.n_vle_datasets,
            "per_system": self.per_system,
            "systems_not_found": self.systems_not_found,
            "systems_dropped_too_few_points": self.systems_too_few_points,
        }


def sweep_archive(
    archive_dir: Path | None = None, *, verbose: bool = True
) -> tuple[pd.DataFrame, SweepReport]:
    """Find, convert and assemble every target system in the archive.

    Returns:
        ``(dataframe, report)``. The frame is in the shared schema, base
        orderings only; the report records counts and every exclusion.
    """
    archive_dir = Path(archive_dir or ARCHIVE_DIR)
    report = SweepReport()
    collected: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
    sources: dict[str, set[str]] = defaultdict(set)
    stats: dict[str, ConversionStats] = defaultdict(ConversionStats)

    paths = sorted(archive_dir.glob("*/*.xml"))
    for path in paths:
        report.n_files_scanned += 1
        blocks = parse_file(path)
        if not blocks:
            report.n_files_unparseable += 1
            continue
        for dataset in join_vle_blocks(blocks):
            system = match_system(dataset.component1.inchikey, dataset.component2.inchikey)
            if system is None:
                continue
            report.n_vle_datasets += 1
            # match_system is unordered, so align the dataset to the target's
            # component-1 convention before converting.
            flip = dataset.component1.inchikey != system.inchikey1
            x1 = 1.0 - np.asarray(dataset.x1) if flip else np.asarray(dataset.x1)
            y1 = 1.0 - np.asarray(dataset.y1) if flip else np.asarray(dataset.y1)

            converted = vle_to_ln_gamma(
                np.asarray(dataset.T_K), np.asarray(dataset.P_Pa), x1, y1,
                system.cas1, system.cas2, stats[system.label],
            )
            if converted["x1"].size:
                collected[system.label].append(converted)
                if dataset.doi:
                    sources[system.label].add(dataset.doi)

    frames = []
    for system in target_systems():
        chunks = collected.get(system.label, [])
        n_points = sum(c["x1"].size for c in chunks)
        if not chunks:
            report.systems_not_found.append(system.label)
            continue
        if n_points < MIN_POINTS_PER_SYSTEM:
            report.systems_too_few_points.append(f"{system.label} ({n_points} points)")
            continue

        merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        frames.append(_to_schema(system, merged, sorted(sources[system.label])))
        report.per_system[system.label] = {
            "family": system.family,
            "cas": [system.cas1, system.cas2],
            "n_points": int(n_points),
            "n_source_publications": len(sources[system.label]),
            "dois": sorted(sources[system.label]),
            "T_K_range": [float(merged["T_K"].min()), float(merged["T_K"].max())],
            "P_Pa_range": [float(merged["P_Pa"].min()), float(merged["P_Pa"].max())],
            "x1_range": [float(merged["x1"].min()), float(merged["x1"].max())],
            "ln_gamma1_range": [
                float(merged["ln_gamma1"].min()), float(merged["ln_gamma1"].max())
            ],
            "conversion": stats[system.label].as_dict(),
        }
        if verbose:
            print(
                f"  {system.label:24s} {n_points:5d} points from "
                f"{len(sources[system.label]):3d} publications"
            )

    if not frames:
        return schema.empty_table(), report
    return pd.concat(frames, ignore_index=True), report


def _to_schema(
    system: TargetSystem, data: dict[str, np.ndarray], dois: list[str]
) -> pd.DataFrame:
    """Pack one system's converted measurements into the shared schema."""
    order = np.lexsort((data["x1"], data["T_K"]))
    df = pd.DataFrame(
        {
            schema.SYSTEM_ID: system.label,
            schema.COMP1: system.name1,
            schema.COMP2: system.name2,
            schema.T_K: data["T_K"][order],
            schema.P_PA: data["P_Pa"][order],
            schema.X1: data["x1"][order],
            schema.LN_GAMMA1: data["ln_gamma1"][order],
            schema.LN_GAMMA2: data["ln_gamma2"][order],
            schema.MODEL_NAME: "experiment",
            schema.SOURCE: "; ".join(dois[:3]) + ("; ..." if len(dois) > 3 else ""),
            # Experimental scatter, not an injected noise level. Set to 0 so the
            # column keeps its meaning: nothing synthetic was added here.
            schema.NOISE_SIGMA: 0.0,
            schema.Y1: data["y1"][order],
        }
    )
    return df


def build_split(archive_dir: Path | None = None, *, verbose: bool = True):
    """Build the toy-real split in both component orderings."""
    base, report = sweep_archive(archive_dir, verbose=verbose)
    if base.empty:
        return base, report
    frames = []
    for _, table in base.groupby(schema.SYSTEM_ID, sort=True):
        table = table.reset_index(drop=True)
        frames.append(table)
        frames.append(swap_components(table))
    return schema.validate_table(pd.concat(frames, ignore_index=True)), report


def write_split(archive_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Path]:
    """Build and write ``toy_real.parquet`` plus its manifest."""
    out_dir = Path(out_dir or SPLIT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, report = build_split(archive_dir)
    if df.empty:
        raise RuntimeError("no target systems found in the archive; nothing written")

    paths = {
        "parquet": out_dir / f"{SPLIT_NAME}.parquet",
        "manifest": out_dir / f"{SPLIT_NAME}.manifest.json",
    }
    df.to_parquet(paths["parquet"], index=False)
    manifest = {
        "name": SPLIT_NAME,
        "description": (
            "Binary VLE from the NIST ThermoML archive (v2020-09-30), converted to "
            "ln gamma by modified Raoult's law. Both component orderings stored."
        ),
        "archive": "ThermoML.v2020-09-30.tgz",
        "archive_sha256": "231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2",
        "n_systems_including_swapped": int(df[schema.SYSTEM_ID].nunique()),
        "rows": int(len(df)),
        **report.as_dict(),
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2))
    return paths
