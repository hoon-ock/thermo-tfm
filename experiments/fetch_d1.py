"""Download and unpack the ThermoML archive release D1 is curated from.

    python experiments/fetch_d1.py

About 190 MB to download and 4 GB unpacked. The file is checked against a
pinned SHA-256 before anything is extracted. Not needed to reproduce a result:
the curated table is tracked at ``data/splits/d1_thermoml.parquet``.
"""

from __future__ import annotations

import argparse

from thermotfm.datasets import sources


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    sources.download(sources.THERMOML)
    sources.extract_thermoml()


if __name__ == "__main__":
    main()
