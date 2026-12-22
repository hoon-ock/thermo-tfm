"""Build the frozen D1 split: binary low-pressure VLE from the ThermoML archive."""

from __future__ import annotations

import argparse

from thermotfm import schema
from thermotfm.datasets import d1_thermoml as d1
from thermotfm.datasets import sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only read N files")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; compare the rebuild with the tracked split")
    parser.add_argument("--allow-other-raw", action="store_true",
                        help="build from an archive other than the pinned release")
    args = parser.parse_args()

    if not args.allow_other_raw:
        sources.verify(sources.THERMOML)

    table, report = d1.build(limit=args.limit)
    if table.empty:
        raise SystemExit("no systems survived the sweep; nothing written")

    r = report
    print(f"\nfiles {r.n_files:,} ({r.n_files_unparseable:,} unparseable)")
    print(f"VLE datasets {r.n_vle_datasets:,}")
    print(f"pairs seen {r.n_pairs_seen:,} "
          f"({r.n_pairs_unresolvable:,} datasets with an unidentifiable component)")
    print(f"dropped {r.n_systems_too_few_points:,} too few points, "
          f"{r.n_systems_too_narrow:,} too narrow, "
          f"{r.n_systems_no_descriptors:,} no descriptors")
    print(f"kept {r.n_systems_kept:,} systems, {r.n_rows_base:,} rows")
    print(f"with swapped {r.n_rows_with_swapped:,} rows")
    print(f"molecules {r.n_molecules:,}")

    base = table[~table[schema.SYSTEM_ID].str.endswith("_swapped")]
    pts = base.groupby(schema.SYSTEM_ID).size()
    print(f"\npoints/system min {pts.min()} median {int(pts.median())} max {pts.max()}")
    print(f"temperature {base[schema.T_K].min():.1f} - {base[schema.T_K].max():.1f} K")
    print(f"x1 span {base[schema.X1].min():.3f} - {base[schema.X1].max():.3f}")

    if args.check:
        sources.report_comparison(table, d1.SPLIT_NAME)
        return
    path = d1.write_split(table, report)
    print(f"\nsplit -> {path}")


if __name__ == "__main__":
    main()
