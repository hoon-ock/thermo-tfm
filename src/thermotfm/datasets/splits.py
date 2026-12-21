"""Frozen evaluation splits: where they live and how they are read."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT

SPLIT_DIR = REPO_ROOT / "data" / "splits"


def load_split(name: str, split_dir: Path | None = None) -> pd.DataFrame:
    """Load a frozen split by name, validating it against the shared schema."""
    path = Path(split_dir or SPLIT_DIR) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with experiments/build_d1.py, "
            "build_d2.py or build_d3.py."
        )
    return schema.validate_table(pd.read_parquet(path), allow_nan_targets=True)


def iter_systems(df: pd.DataFrame, *, base_only: bool = False):
    """Yield ``(system_id, table)`` pairs, optionally skipping swapped copies.

    Args:
        df: a split frame.
        base_only: if True, skip the ``*_swapped`` twins. Use this when a task
            should run once per physical system rather than once per ordering.
    """
    for system_id, table in df.groupby(schema.SYSTEM_ID, sort=True):
        if base_only and str(system_id).endswith("_swapped"):
            continue
        yield str(system_id), table.reset_index(drop=True)


def swapped_id(system_id: str) -> str:
    """Id of the component-swapped twin of ``system_id`` (an involution)."""
    return (
        system_id[: -len("_swapped")] if system_id.endswith("_swapped") else f"{system_id}_swapped"
    )
