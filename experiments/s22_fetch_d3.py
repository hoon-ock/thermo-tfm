"""S2.2c: download the ILThermo entries D3 is built from.

    python experiments/s22_fetch_d3.py            # all entries, resumable
    python experiments/s22_fetch_d3.py --limit 50

Separated from the build on purpose: ILThermo has no official API, so a
live-querying build would not be reproducible. This caches the raw JSON once
into data/raw/ilthermo/ (gitignored) and the build reads only that.
"""

from __future__ import annotations

import argparse

from thermotfm.datasets.ilthermo import fetch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    report = fetch.download_all(limit=args.limit)
    print(f"\nentries    {report.n_entries:,}")
    print(f"downloaded {report.n_downloaded:,}")
    print(f"cached     {report.n_cached:,}")
    print(f"failed     {report.n_failed:,}")
    print(f"\ncache -> {fetch.CACHE_DIR}")


if __name__ == "__main__":
    main()
