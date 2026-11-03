"""D3: activity coefficients of molecular solutes in ionic liquids (ILThermo).

The plan's hard chemical-family OOD stress test (Section 6): ionic liquids are
poorly covered by UNIFAC and appear in neither D1 nor D2 -- which, after the
family-label fix this dataset prompted, is literally true rather than nearly so.

**D3 is structurally D1, not D2.** Around 90% of its points sit at ``x1 = 0``,
so like D1 it mostly has no composition axis and the consistency metrics stay
undefined. It does not broaden the RQ1 diagnosis; its value is unseen
chemistry. Anyone reading a blank consistency column here should read it the
same way as in ``d1_brouwer``.

Three things specific to this source:

* **There is no "Activity coefficient" property.** The relevant class is
  ``Activity`` (key ``OeGx``), inside which most entries report
  ``Activity coefficient of <solute>`` directly -- so ``ln gamma`` needs no
  Raoult's law and no ``Psat``, unlike D2. A minority report
  ``Activity of <solute>``, from which ``gamma = a / x`` only where ``x > 0``.
* **Column order varies between entries**, so every column is found by matching
  its header text. Reading by position would silently transpose temperature and
  composition on part of the archive.
* **Every value carries a reported uncertainty.** D3 gets a real per-point
  ``noise_sigma``, which neither D1 (replicate estimate) nor D2 (zero) has.

Like D1 and for a related but distinct reason, **component orderings are not
swapped**: the ionic liquid is non-volatile, so its activity is never reported
and ``ln_gamma2`` is missing. A swapped row would carry a NaN target. In D1 the
asymmetry is physical; here it is a missing measurement. ``d2_thermoml`` does
the opposite, and the three loaders must not be assumed to share behaviour.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets import descriptors as desc
from thermotfm.datasets.ilthermo import fetch
from thermotfm.datasets.synthetic_splits import SPLIT_DIR

SPLIT_NAME = "d3_ilthermo"
SOURCE_ID = "ilthermo_activity"

#: Header prefixes, matched case-insensitively against ``dhead`` labels.
GAMMA_PREFIX = "activity coefficient of "
ACTIVITY_PREFIX = "activity of "
MOLE_FRACTION_PREFIX = "mole fraction of "
TEMPERATURE_LABEL = "temperature, k"
PRESSURE_LABEL = "pressure, kpa"

KPA_TO_PA = 1000.0

#: Matches the toy/synthetic rejection bound, so no dataset in the project
#: carries activity coefficients the generators would have thrown away.
MAX_ABS_LN_GAMMA = 6.0

#: A system needs this many points to be worth keeping.
MIN_POINTS_PER_SYSTEM = 3


@dataclass
class BuildReport:
    n_entries: int = 0
    n_entries_unusable: int = 0
    n_rows_raw: int = 0
    n_rows: int = 0
    n_systems: int = 0
    n_solutes: int = 0
    n_ionic_liquids: int = 0
    n_molecules: int = 0
    n_missing_smiles: int = 0
    n_from_activity_variant: int = 0
    n_rows_infinite_dilution: int = 0
    dropped: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def as_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["dropped"] = dict(self.dropped)
        return out


def _smiles_table() -> dict[str, str]:
    """``idout`` -> SMILES, from the vendored ILThermo compound table."""
    table = pd.read_csv(fetch.compounds_path())
    return dict(zip(table["id"], table["smiles"], strict=True))


def _column_index(labels: list[str], prefix: str) -> int | None:
    for i, label in enumerate(labels):
        if label.startswith(prefix):
            return i
    return None


def _named_component(label: str, prefix: str) -> str:
    """The species a header names, e.g. ``"Activity coefficient of toluene"``."""
    return label[len(prefix):].strip()


def _cell(row: list, index: int) -> tuple[float, float | None]:
    """``(value, uncertainty)`` from one data cell. Uncertainty may be absent."""
    cell = row[index]
    value = float(cell[0])
    uncertainty = float(cell[1]) if len(cell) > 1 and cell[1] not in ("", None) else None
    return value, uncertainty


def parse_entry(entry: dict, smiles: dict[str, str]) -> pd.DataFrame | None:
    """One cached ILThermo entry -> schema rows, or ``None`` if unusable.

    Columns are located by header text, never by position: the service emits
    them in different orders across entries.
    """
    labels = [str(h[0]).strip().lower() for h in entry.get("dhead", [])]
    components = entry.get("components", [])
    if len(components) != 2 or not entry.get("data"):
        return None

    gamma_i = _column_index(labels, GAMMA_PREFIX)
    activity_i = _column_index(labels, ACTIVITY_PREFIX) if gamma_i is None else None
    target_i = gamma_i if gamma_i is not None else activity_i
    if target_i is None:
        return None
    is_gamma = gamma_i is not None
    prefix = GAMMA_PREFIX if is_gamma else ACTIVITY_PREFIX

    x_i = _column_index(labels, MOLE_FRACTION_PREFIX)
    t_i = _column_index(labels, TEMPERATURE_LABEL)
    p_i = _column_index(labels, PRESSURE_LABEL)
    if x_i is None or t_i is None:
        return None

    # The header names which component the measurement is about; component
    # order in `components` does not track it.
    solute_name = _named_component(labels[target_i], prefix)
    named = [c for c in components if str(c.get("name", "")).strip().lower() == solute_name]
    if len(named) != 1:
        return None
    solute = named[0]
    solvent = next(c for c in components if c is not solute)

    smiles1 = smiles.get(str(solute.get("idout")))
    smiles2 = smiles.get(str(solvent.get("idout")))
    if not smiles1 or not smiles2:
        return None

    rows = []
    for row in entry["data"]:
        try:
            value, uncertainty = _cell(row, target_i)
            x1, _ = _cell(row, x_i)
            T_K, _ = _cell(row, t_i)
        except (TypeError, ValueError, IndexError):
            continue
        if is_gamma:
            gamma = value
        else:
            # gamma = a / x is undefined at infinite dilution.
            if x1 <= 0.0:
                continue
            gamma = value / x1
        if not math.isfinite(gamma) or gamma <= 0.0:
            continue

        P_Pa = np.nan
        if p_i is not None:
            try:
                P_Pa = _cell(row, p_i)[0] * KPA_TO_PA
            except (TypeError, ValueError, IndexError):
                P_Pa = np.nan

        rows.append(
            {
                schema.T_K: T_K,
                schema.P_PA: P_Pa,
                schema.X1: x1,
                schema.LN_GAMMA1: math.log(gamma),
                # Relative uncertainty propagates to ln gamma as sigma / gamma.
                schema.NOISE_SIGMA: (uncertainty / gamma) if uncertainty else np.nan,
            }
        )
    if not rows:
        return None

    frame = pd.DataFrame(rows)
    frame[schema.COMP1] = smiles1
    frame[schema.COMP2] = smiles2
    frame[schema.SYSTEM_ID] = f"{SOURCE_ID}::{smiles1}>>{smiles2}"
    frame[schema.LN_GAMMA2] = np.nan
    frame[schema.MODEL_NAME] = "experiment"
    frame[schema.SOURCE] = str(entry.get("ref", {}).get("full", SOURCE_ID))[:120]
    frame["comp1_name"] = str(solute.get("name"))
    frame["comp2_name"] = str(solvent.get("name"))
    frame["from_activity_variant"] = not is_gamma
    return frame


def build(*, verbose: bool = True) -> tuple[pd.DataFrame, BuildReport]:
    """Read the cached entries and assemble the shared-schema table."""
    listing_path = fetch.CACHE_DIR / f"_search_{fetch.ACTIVITY_KEY}_n2.json"
    if not listing_path.exists():
        raise FileNotFoundError(
            f"{listing_path} not found. Download first:\n"
            "    python experiments/s22_fetch_d3.py"
        )
    listing = json.loads(listing_path.read_text())
    smiles = _smiles_table()
    report = BuildReport(n_entries=len(listing["res"]))

    frames = []
    for i, row in enumerate(listing["res"]):
        path = fetch.entry_path(row[0])
        if not path.exists():
            report.dropped["not_downloaded"] += 1
            continue
        try:
            parsed = parse_entry(json.loads(path.read_text()), smiles)
        except Exception:
            parsed = None
        if parsed is None:
            report.n_entries_unusable += 1
            continue
        frames.append(parsed)
        if verbose and i and i % 2000 == 0:
            print(f"  {i:,}/{report.n_entries:,} entries", flush=True)

    if not frames:
        return schema.empty_table(), report

    table = pd.concat(frames, ignore_index=True)
    report.n_rows_raw = len(table)
    report.n_from_activity_variant = int(table["from_activity_variant"].sum())

    extreme = table[schema.LN_GAMMA1].abs() > MAX_ABS_LN_GAMMA
    report.dropped["abs_ln_gamma_above_6"] = int(extreme.sum())
    table = table[~extreme]

    # Systems too small to be worth a context or a query.
    sizes = table.groupby(schema.SYSTEM_ID)[schema.X1].transform("size")
    report.dropped["system_below_min_points"] = int((sizes < MIN_POINTS_PER_SYSTEM).sum())
    table = table[sizes >= MIN_POINTS_PER_SYSTEM].reset_index(drop=True)

    molecules = sorted(set(table[schema.COMP1]) | set(table[schema.COMP2]))
    described = desc.describe_many(molecules, cache_name="d3")
    report.n_molecules = len(molecules)
    report.n_missing_smiles = len(molecules) - len(described)

    table = desc.attach(table, described, comp1_col=schema.COMP1, comp2_col=schema.COMP2)
    bad = desc.missing_descriptor_rows(table)
    report.dropped["missing_descriptors"] = int(bad.sum())
    table = table[~bad].reset_index(drop=True)

    # A missing uncertainty inherits the median rather than a zero, which would
    # claim perfect precision (the D1 lesson).
    sigma = table[schema.NOISE_SIGMA]
    median = float(sigma[sigma > 0].median()) if (sigma > 0).any() else 0.05
    table[schema.NOISE_SIGMA] = sigma.where(sigma > 0, median)

    table = schema.validate_table(table, allow_nan_targets=True)
    report.n_rows = len(table)
    report.n_systems = int(table[schema.SYSTEM_ID].nunique())
    report.n_solutes = int(table[schema.COMP1].nunique())
    report.n_ionic_liquids = int(
        table.loc[table["c2_family"] == "ionic_liquid", schema.COMP2].nunique()
    )
    report.n_rows_infinite_dilution = int((table[schema.X1] == 0.0).sum())
    return table, report


def write_split(table: pd.DataFrame, report: BuildReport, *, split_dir: Path = SPLIT_DIR) -> Path:
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"{SPLIT_NAME}.parquet"
    table.to_parquet(path, index=False)
    (split_dir / f"{SPLIT_NAME}.manifest.json").write_text(
        json.dumps(
            {
                "split": SPLIT_NAME,
                "source": SOURCE_ID,
                "property_key": fetch.ACTIVITY_KEY,
                "max_abs_ln_gamma": MAX_ABS_LN_GAMMA,
                "min_points_per_system": MIN_POINTS_PER_SYSTEM,
                "n_descriptors_per_component": len(desc.DESCRIPTOR_NAMES),
                **report.as_dict(),
            },
            indent=2,
        )
    )
    return path


def load(split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    path = split_dir / f"{SPLIT_NAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with:\n"
            "    python experiments/s22_fetch_d3.py && python experiments/s22_build_d3.py"
        )
    return pd.read_parquet(path)


#: Kept for the tests: the header-matching rules are the part most likely to
#: break if ILThermo changes its labels.
HEADER_PREFIXES = (GAMMA_PREFIX, ACTIVITY_PREFIX, MOLE_FRACTION_PREFIX)
