"""Where the raw data comes from, and whether what is on disk is that.

The curated tables under ``data/splits/`` are the reference: every result is
computed from them and they are tracked, so nothing here has to run to
reproduce a number. This module is for the reader who wants to check the
curation itself -- fetch the same raw files, rebuild, and compare.

Two of the three sources are fixed files and are pinned by SHA-256. The third,
ILThermo, is a live database with no versioned release; what was fetched is
recorded entry by entry (:data:`RECORDS_PATH`) so a later fetch can say what
changed, which is the most a live source allows.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from thermotfm.config import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw"
SPLIT_DIR = REPO_ROOT / "data" / "splits"

#: Generic on purpose: nothing about the machine or the user goes upstream.
USER_AGENT = "Mozilla/5.0 thermo-tfm"


class SourceMismatch(RuntimeError):
    """A raw file is not the one the curated table was built from."""


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str
    path: Path
    licence: str


#: D1. A versioned, immutable release of the archive.
THERMOML = Source(
    name="NIST ThermoML archive, release 2020-09-30",
    url="https://data.nist.gov/od/ds/mds2-2422/ThermoML.v2020-09-30.tgz",
    sha256="231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2",
    path=RAW_DIR / "ThermoML.v2020-09-30.tgz",
    licence="NIST public data (doi:10.18434/mds2-2422)",
)

#: D2. Brouwer et al. (2021) as curated for GH-GNN, at the commit that last
#: touched the file.
BROUWER = Source(
    name="Brouwer et al. (2021), GH-GNN curation",
    url=("https://raw.githubusercontent.com/edgarsmdn/GH-GNN/"
         "db1503ab32bd8b04deee09e3d2700f2f8c499a3c/data/raw/Brouwer_2021.csv"),
    sha256="14d18fe961d82bc63d7e01f467a5bba1154016aefaf8c5a7761fcb3ca68591ca",
    path=RAW_DIR / "Brouwer_2021.csv",
    licence="MIT (edgarsmdn/GH-GNN)",
)

#: D3's id -> SMILES table. Pinned to a commit: it was read from `main`, and
#: the repository has since moved organisations and the file has changed.
ILTHERMO_COMPOUNDS = Source(
    name="ILThermoPy compound table",
    url=("https://raw.githubusercontent.com/muCommons/ILThermoPy/"
         "c514975cbf3df5943566a90b0836f33c487c8779/src/ilthermopy/data/compounds.csv"),
    sha256="612f016abe38c417e00c31532e768ca5f997726082432928805930fb0bad54aa",
    path=RAW_DIR / "ilthermo" / "compounds.csv",
    licence="MIT (muCommons/ILThermoPy)",
)

#: One line per ILThermo entry D3 was built from: its id and the first 16 hex
#: digits of the SHA-256 of the cached JSON.
RECORDS_PATH = SPLIT_DIR / "d3_ilthermo.records.csv"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(source: Source) -> None:
    """Raise unless ``source.path`` is byte for byte the pinned file."""
    if not source.path.exists():
        raise FileNotFoundError(
            f"{source.path} not found. It is {source.name}; fetch it with the "
            "matching experiments/fetch_d*.py."
        )
    got = sha256_of(source.path)
    if got != source.sha256:
        raise SourceMismatch(
            f"{source.path.name} is not the file the curated table was built "
            f"from.\n  expected sha256 {source.sha256}\n  found    sha256 {got}\n"
            "Delete it and fetch again, or build with --allow-other-raw to "
            "curate a different release on purpose."
        )


def download(source: Source, *, verbose: bool = True) -> Path:
    """Fetch ``source`` unless the pinned file is already there, then verify."""
    if source.path.exists() and sha256_of(source.path) == source.sha256:
        if verbose:
            print(f"have {source.path.name} (sha256 matches)")
        return source.path
    source.path.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"fetching {source.url}")
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    partial = source.path.with_suffix(source.path.suffix + ".part")
    with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
    partial.replace(source.path)
    verify(source)
    if verbose:
        print(f"wrote {source.path} (sha256 matches)")
    return source.path


def extract_thermoml(*, verbose: bool = True) -> int:
    """Unpack the verified archive beside itself. Returns the XML file count."""
    verify(THERMOML)
    with tarfile.open(THERMOML.path) as archive:
        archive.extractall(RAW_DIR, filter="data")
    n = sum(1 for _ in RAW_DIR.glob("*/*.xml"))
    if verbose:
        print(f"extracted {n:,} XML files under {RAW_DIR}")
    return n


# -- the curated table against a rebuild ------------------------------------ #

def compare_to_committed(table: pd.DataFrame, split_name: str) -> list[str]:
    """Differences between a rebuilt table and the tracked one; empty if none.

    Compared as tables, not as files: the bytes of a parquet file depend on
    the pyarrow that wrote it, the contents do not.
    """
    path = SPLIT_DIR / f"{split_name}.parquet"
    if not path.exists():
        return [f"{path} is not there to compare against"]
    committed = pd.read_parquet(path)
    if list(committed.columns) != list(table.columns):
        gone = sorted(set(committed.columns) - set(table.columns))
        new = sorted(set(table.columns) - set(committed.columns))
        return [f"columns differ: only in the tracked table {gone}, only in the rebuild {new}"]
    if len(committed) != len(table):
        return [f"row count differs: tracked {len(committed):,}, rebuilt {len(table):,}"]
    problems = []
    rebuilt = table.reset_index(drop=True)
    for column in committed.columns:
        try:
            pd.testing.assert_series_equal(
                committed[column], rebuilt[column], check_exact=True, check_dtype=False
            )
        except AssertionError:
            problems.append(f"column {column!r} differs")
    return problems


def report_comparison(table: pd.DataFrame, split_name: str) -> None:
    """Print the verdict; exit non-zero on a difference."""
    problems = compare_to_committed(table, split_name)
    if problems:
        raise SystemExit(
            f"the rebuild is NOT the tracked {split_name}:\n  " + "\n  ".join(problems)
        )
    print(f"\nthe rebuild equals the tracked {split_name}: "
          f"{len(table):,} rows x {table.shape[1]} columns, every value identical")


# -- ILThermo: a live source, recorded rather than pinned ------------------- #

def ilthermo_records(cache_dir: Path) -> pd.DataFrame:
    """``setid, sha256_16`` for every cached entry, sorted by id."""
    rows = [
        {"setid": path.stem, "sha256_16": sha256_of(path)[:16]}
        for path in sorted(cache_dir.glob("*.json"))
        if not path.name.startswith("_")
    ]
    return pd.DataFrame(rows, columns=["setid", "sha256_16"])


def compare_ilthermo_records(cache_dir: Path) -> dict[str, int]:
    """How the cache differs from the entries D3 was built from."""
    recorded = pd.read_csv(RECORDS_PATH, dtype=str).set_index("setid")["sha256_16"]
    here = ilthermo_records(cache_dir).set_index("setid")["sha256_16"]
    shared = recorded.index.intersection(here.index)
    return {
        "recorded": len(recorded),
        "in_cache": len(here),
        "identical": int((recorded[shared] == here[shared]).sum()),
        "changed": int((recorded[shared] != here[shared]).sum()),
        "missing_from_cache": len(recorded.index.difference(here.index)),
        "new_in_cache": len(here.index.difference(recorded.index)),
    }
