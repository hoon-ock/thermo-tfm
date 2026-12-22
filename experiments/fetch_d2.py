"""Download the infinite-dilution table D2 is curated from.

    python experiments/fetch_d2.py

One CSV, under 1 MB, checked against a pinned SHA-256. Not needed to reproduce
a result: the curated table is tracked at ``data/splits/d2_brouwer.parquet``.
"""

from __future__ import annotations

import argparse

from thermotfm.datasets import sources


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    sources.download(sources.BROUWER)


if __name__ == "__main__":
    main()
