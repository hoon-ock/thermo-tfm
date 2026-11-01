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

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import SPLIT_DIR
from thermotfm.datasets.toy_real import ARCHIVE_DIR, SPLIT_NAME, write_split
from thermotfm.reports import figures
from thermotfm.reports import toy_real as toy_real_report

TABLE_DIR = REPO_ROOT / "reports" / "tables"


def write_report() -> None:
    """Build the S1.5 tables and figures from the saved split alone.

    Deliberately does not touch the 189 MB archive, so the report regenerates
    in seconds and from stored results only (plan Section 9).
    """
    df = pd.read_parquet(SPLIT_DIR / f"{SPLIT_NAME}.parquet")
    manifest = json.loads((SPLIT_DIR / f"{SPLIT_NAME}.manifest.json").read_text())

    summary = toy_real_report.summary_table(df, manifest)
    noise_floor = toy_real_report.consistency_noise_floor(df)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / "s15_toy_real_summary.csv", index=False)
    noise_floor.to_csv(TABLE_DIR / "s15_toy_real_consistency.csv", index=False)
    (TABLE_DIR / "s15_toy_real.md").write_text(
        toy_real_report.to_markdown(summary, noise_floor, manifest)
    )

    written = [
        figures.toy_real_curves(df, title="S1.5  Measured activity coefficients from ThermoML"),
        figures.toy_real_coverage(df, title="S1.5  Coverage of the toy-real split"),
    ]
    print(f"\ntables -> {(TABLE_DIR / 's15_toy_real.md').relative_to(REPO_ROOT)}")
    print("         s15_toy_real_summary.csv, s15_toy_real_consistency.csv")
    for path in written:
        print(f"figure -> {path.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", default=str(ARCHIVE_DIR))
    parser.add_argument(
        "--report-only", action="store_true",
        help="regenerate tables and figures from the saved split; do not re-sweep the archive",
    )
    args = parser.parse_args()

    if args.report_only:
        write_report()
        return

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

    write_report()
    print(f"\n{time.time() - t0:.0f}초 소요")


if __name__ == "__main__":
    main()
