"""Download ILThermo 2.0 entries once and cache them as raw JSON.

ILThermo has **no official API**. The service returns JSON from a handful of
endpoints that the community package ``ilthermopy`` (MIT) wraps, and whose
stability depends on NIST not changing its web front end. That makes a
live-querying build unreproducible by construction.

So the download is separated from the build: this module fetches each entry
once into ``data/raw/ilthermo/``, and :mod:`thermotfm.datasets.d3_ilthermo`
reads only that cache. The frozen split is then reproducible without the
network, which is the same contract the ThermoML ``.tgz`` gives D2.

Two things this must get right. The service returns **403 without a browser
User-Agent**, and ~10,700 sequential requests deserve a delay rather than a
flood -- so the download is polite and resumable, and re-running it costs
nothing for entries already on disk.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from thermotfm.config import REPO_ROOT

CACHE_DIR = REPO_ROOT / "data" / "raw" / "ilthermo"

BASE = "https://ilthermo.boulder.nist.gov/ILT2"
SEARCH_URL = f"{BASE}/ilsearch"
ENTRY_URL = f"{BASE}/ilset"

#: ILThermo property key for the ``Activity`` class.
#:
#: There is no "Activity coefficient" property in the database; this class is
#: where activity coefficients live, most entries reporting
#: ``Activity coefficient of <solute>`` directly.
ACTIVITY_KEY = "OeGx"

#: urllib's default agent gets a 403; the service wants a browser-like one.
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) thermo-tfm/0.1"

#: Seconds between requests. Courtesy, not a rate limit we were told about.
DELAY_S = 0.15


@dataclass
class FetchReport:
    n_entries: int = 0
    n_downloaded: int = 0
    n_cached: int = 0
    n_failed: int = 0


def _get(url: str, timeout: float = 60.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def search(prop_key: str = ACTIVITY_KEY, n_compounds: int = 2) -> dict:
    """The entry list for one property. Cached alongside the entries."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"_search_{prop_key}_n{n_compounds}.json"
    if path.exists():
        return json.loads(path.read_text())
    payload = _get(
        f"{SEARCH_URL}?cmp=&ncmp={n_compounds}&year=&auth=&keyw=&prp={prop_key}"
    )
    path.write_text(json.dumps(payload))
    return payload


#: SMILES for every ILThermo compound, by ``idout``.
#:
#: ILThermo itself publishes no structures -- an entry names its components and
#: gives a formula, neither of which the descriptor pipeline can use. This table
#: is the structure-resolution work ``ilthermopy`` did (MIT); it is vendored
#: into the cache rather than taken as a runtime dependency, so the build needs
#: no network and no third-party import.
COMPOUNDS_URL = (
    "https://raw.githubusercontent.com/IvanChernyshov/ILThermoPy/main/"
    "src/ilthermopy/data/compounds.csv"
)


def compounds_path() -> Path:
    return CACHE_DIR / "compounds.csv"


def fetch_compounds() -> Path:
    """Download the id -> SMILES table once."""
    path = compounds_path()
    if path.exists():
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(COMPOUNDS_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def entry_path(setid: str) -> Path:
    return CACHE_DIR / f"{setid}.json"


def download_all(
    prop_key: str = ACTIVITY_KEY, *, limit: int | None = None, verbose: bool = True
) -> FetchReport:
    """Fetch every entry for ``prop_key`` into the cache. Resumable."""
    fetch_compounds()
    listing = search(prop_key)
    rows = listing["res"][:limit] if limit else listing["res"]
    report = FetchReport(n_entries=len(rows))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(rows):
        setid = row[0]
        path = entry_path(setid)
        if path.exists():
            report.n_cached += 1
            continue
        try:
            path.write_text(json.dumps(_get(f"{ENTRY_URL}?set={setid}")))
            report.n_downloaded += 1
        except Exception as exc:  # noqa: BLE001 - a failed entry is recorded, not fatal
            report.n_failed += 1
            if verbose:
                print(f"  [fail] {setid}: {type(exc).__name__}", flush=True)
        time.sleep(DELAY_S)
        if verbose and i and i % 500 == 0:
            print(f"  {i:,}/{len(rows):,}  downloaded {report.n_downloaded:,}  "
                  f"cached {report.n_cached:,}  failed {report.n_failed:,}", flush=True)

    return report
