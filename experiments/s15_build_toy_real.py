"""S1.5: build the toy-real split from the NIST ThermoML archive.

Prerequisite -- download and extract the archive into ``data/raw/``:

    curl -L -o data/raw/ThermoML.v2020-09-30.tgz \
      https://data.nist.gov/od/ds/mds2-2422/ThermoML.v2020-09-30.tgz
    cd data/raw && tar xzf ThermoML.v2020-09-30.tgz   # verify the .sha256 first

Then:

    python experiments/s15_build_toy_real.py

Writes ``data/splits/toy_real.parquet`` and its manifest, and prints the
per-system summary that the data card is built from.
"""

from __future__ import annotations

import argparse
import json
import time

from thermotfm.config import REPO_ROOT
from thermotfm.datasets.toy_real import ARCHIVE_DIR, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", default=str(ARCHIVE_DIR))
    args = parser.parse_args()

    print(f"ThermoML 아카이브 스윕: {args.archive_dir}")
    t0 = time.time()
    paths = write_split(args.archive_dir)
    manifest = json.loads(paths["manifest"].read_text())

    print(f"\n스캔한 파일 {manifest['n_files_scanned']:,}개 "
          f"(파싱 실패 {manifest['n_files_unparseable']}개), "
          f"VLE 데이터셋 {manifest['n_vle_datasets_joined']}개 결합")
    print(f"{manifest['rows']:,} 행 / {manifest['n_systems_including_swapped']} 계 "
          f"(교환본 포함) -> {paths['parquet'].relative_to(REPO_ROOT)}")

    if manifest["systems_not_found"]:
        print(f"\n[경고] 찾지 못한 계: {manifest['systems_not_found']}")
    if manifest["systems_dropped_too_few_points"]:
        print(f"[경고] 점이 부족해 제외: {manifest['systems_dropped_too_few_points']}")

    print(f"\n{time.time() - t0:.0f}초 소요")


if __name__ == "__main__":
    main()
