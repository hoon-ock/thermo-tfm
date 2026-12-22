"""Download the ILThermo records D3 is curated from.

    python experiments/fetch_d3.py            # about 10,700 requests, resumable
    python experiments/fetch_d3.py --check    # compare the cache with the record

ILThermo is a live database with no versioned release, so a fetch made later
can return entries that were added, corrected or withdrawn since D3 was
curated. ``--check`` says how many, against the entry-by-entry record in
``data/splits/d3_ilthermo.records.csv``. Not needed to reproduce a result: the
curated table is tracked at ``data/splits/d3_ilthermo.parquet``.
"""

from __future__ import annotations

import argparse

from thermotfm.datasets import sources
from thermotfm.datasets.ilthermo import fetch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--check", action="store_true",
                        help="download nothing; compare the cache with the record")
    parser.add_argument("--write-record", action="store_true",
                        help="record the cache as what D3 was built from (maintainers)")
    args = parser.parse_args()

    if args.write_record:
        records = sources.ilthermo_records(fetch.CACHE_DIR)
        records.to_csv(sources.RECORDS_PATH, index=False)
        print(f"{len(records):,} entries -> {sources.RECORDS_PATH}")
        return
    if args.check:
        sources.verify(sources.ILTHERMO_COMPOUNDS)
        diff = sources.compare_ilthermo_records(fetch.CACHE_DIR)
        for key, value in diff.items():
            print(f"{key:20s} {value:,}")
        same = diff["identical"] == diff["recorded"] == diff["in_cache"]
        print("\nthe cache is exactly what D3 was built from" if same else
              "\nthe cache DIFFERS from what D3 was built from; a rebuild may differ too")
        raise SystemExit(0 if same else 1)

    report = fetch.download_all(limit=args.limit)
    print(f"\nentries {report.n_entries:,}")
    print(f"downloaded {report.n_downloaded:,}")
    print(f"cached {report.n_cached:,}")
    print(f"failed {report.n_failed:,}")
    print(f"\ncache -> {fetch.CACHE_DIR}")


if __name__ == "__main__":
    main()
