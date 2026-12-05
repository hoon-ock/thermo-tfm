"""D2: infinite-dilution activity coefficients (Brouwer et al., 2021)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import descriptors as desc
from thermotfm.datasets.synthetic_splits import SPLIT_DIR

RAW_PATH = REPO_ROOT / "data" / "raw" / "Brouwer_2021.csv"
SPLIT_NAME = "d2_brouwer"
SOURCE_ID = "brouwer_2021"

#: Upstream reports temperature in degrees Celsius.
CELSIUS_TO_K = 273.15

#: Raw column names, kept here so a change upstream fails loudly in one place.
COL_SOLUTE = "Solute_SMILES"
COL_SOLVENT = "Solvent_SMILES"
COL_LN_GAMMA = "log-gamma"
COL_T = "T"


@dataclass
class BuildReport:
    """What the build did, for the data card and the manifest."""

    n_rows_raw: int = 0
    n_rows: int = 0
    n_systems: int = 0
    n_solutes: int = 0
    n_solvents: int = 0
    T_min_K: float = 0.0
    T_max_K: float = 0.0
    n_molecules: int = 0
    n_unparsable_smiles: int = 0
    n_dropped_missing_descriptors: int = 0
    n_replicate_groups: int = 0
    noise_sigma_median: float = 0.0
    n_systems_without_replicates: int = 0
    family_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def system_id(solute: str, solvent: str) -> str:
    """One system per ordered (solute, solvent) pair."""
    return f"{SOURCE_ID}::{solute}>>{solvent}"


def estimate_noise(raw: pd.DataFrame) -> tuple[pd.Series, float, int, int]:
    """Per-system measurement scatter, from repeated measurements.

    Returns:
        ``(sigma per system_id, global median, n usable replicate groups, n
        systems falling back)``.
    """
    keys = [COL_SOLUTE, COL_SOLVENT, COL_T]
    group_std = raw.groupby(keys)[COL_LN_GAMMA].std()
    # Zero scatter carries no information about precision; see above.
    group_std = group_std[group_std > 0.0]
    n_replicate_groups = int(len(group_std))
    global_median = float(group_std.dropna().median())

    per_system = (
        group_std.dropna()
        .reset_index()
        .assign(sid=lambda d: [system_id(a, b) for a, b in zip(d[COL_SOLUTE], d[COL_SOLVENT],
                                                               strict=True)])
        .groupby("sid")[COL_LN_GAMMA]
        .median()
    )
    all_systems = pd.Index(
        [system_id(a, b) for a, b in zip(raw[COL_SOLUTE], raw[COL_SOLVENT], strict=True)]
    ).unique()
    sigma = per_system.reindex(all_systems)
    n_fallback = int(sigma.isna().sum())
    return sigma.fillna(global_median), global_median, n_replicate_groups, n_fallback


def build(raw_path: Path = RAW_PATH) -> tuple[pd.DataFrame, BuildReport]:
    """Convert the raw CSV to the shared schema with descriptors attached."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Fetch it with:\n"
            " gh api repos/edgarsmdn/GH-GNN/contents/data/raw/Brouwer_2021.csv "
            "--jq '.download_url' | xargs curl -sL -o data/raw/Brouwer_2021.csv"
        )
    raw = pd.read_csv(raw_path)
    missing = [c for c in (COL_SOLUTE, COL_SOLVENT, COL_LN_GAMMA, COL_T) if c not in raw.columns]
    if missing:
        raise ValueError(f"{raw_path} is missing expected columns {missing}")

    report = BuildReport(n_rows_raw=len(raw))
    sigma, sigma_median, n_groups, n_fallback = estimate_noise(raw)
    report.n_replicate_groups = n_groups
    report.noise_sigma_median = round(sigma_median, 6)
    report.n_systems_without_replicates = n_fallback

    sids = [system_id(a, b) for a, b in zip(raw[COL_SOLUTE], raw[COL_SOLVENT], strict=True)]
    table = pd.DataFrame(
        {
            schema.SYSTEM_ID: sids,
            schema.COMP1: raw[COL_SOLUTE].to_numpy(),
            schema.COMP2: raw[COL_SOLVENT].to_numpy(),
            schema.T_K: raw[COL_T].to_numpy(dtype=float) + CELSIUS_TO_K,
            schema.P_PA: np.nan,
            # The x1 -> 0 limit: D2 is the infinite-dilution special case.
            schema.X1: 0.0,
            schema.LN_GAMMA1: raw[COL_LN_GAMMA].to_numpy(dtype=float),
            # Exactly 0 by thermodynamics, stored missing on purpose -- see the
            # module docstring.
            schema.LN_GAMMA2: np.nan,
            schema.MODEL_NAME: "experiment",
            schema.SOURCE: SOURCE_ID,
            schema.NOISE_SIGMA: sigma.reindex(sids).to_numpy(dtype=float),
        }
    )

    molecules = sorted(set(table[schema.COMP1]) | set(table[schema.COMP2]))
    described = desc.describe_many(molecules, cache_name="d2")
    report.n_molecules = len(molecules)
    report.n_unparsable_smiles = len(molecules) - len(described)

    table = desc.attach(table, described, comp1_col=schema.COMP1, comp2_col=schema.COMP2)
    bad = desc.missing_descriptor_rows(table)
    report.n_dropped_missing_descriptors = int(bad.sum())
    table = table[~bad].reset_index(drop=True)

    table = schema.validate_table(table, allow_nan_targets=True)

    report.n_rows = len(table)
    report.n_systems = int(table[schema.SYSTEM_ID].nunique())
    report.n_solutes = int(table[schema.COMP1].nunique())
    report.n_solvents = int(table[schema.COMP2].nunique())
    report.T_min_K = round(float(table[schema.T_K].min()), 2)
    report.T_max_K = round(float(table[schema.T_K].max()), 2)
    families = pd.concat([table["c1_family"], table["c2_family"]])
    report.family_counts = {k: int(v) for k, v in families.value_counts().items()}
    return table, report


def write_split(
    table: pd.DataFrame, report: BuildReport, *, split_dir: Path = SPLIT_DIR
) -> Path:
    """Freeze the split and its manifest. Built once, reused by every experiment."""
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"{SPLIT_NAME}.parquet"
    table.to_parquet(path, index=False)
    (split_dir / f"{SPLIT_NAME}.manifest.json").write_text(
        json.dumps(
            {
                "split": SPLIT_NAME,
                "source": SOURCE_ID,
                "raw_file": RAW_PATH.name,
                "n_descriptors_per_component": len(desc.DESCRIPTOR_NAMES),
                "descriptor_names": list(desc.DESCRIPTOR_NAMES),
                **report.to_dict(),
            },
            indent=2,
            sort_keys=False,
        )
    )
    return path


def load(split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Read the frozen split."""
    path = split_dir / f"{SPLIT_NAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with:\n python experiments/build_d2.py"
        )
    return pd.read_parquet(path)
