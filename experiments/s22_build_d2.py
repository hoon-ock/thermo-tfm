"""S2.2b: build the frozen D2 split (ThermoML binary VLE).

    python experiments/s22_build_d2.py              # full archive (~11,900 files)
    python experiments/s22_build_d2.py --limit 500  # quick smoke

D2 is the dataset the RQ1 consistency diagnosis depends on: D1 sits at the
x1 -> 0 limit, where pure-component limits, Gibbs-Duhem and slope oscillation
are undefined. D2 carries whole composition curves.

Generalises the S1.5 toy_real extraction from 12 hand-picked systems to every
binary VLE system in the archive, reusing its parser, sibling-block join and
modified-Raoult conversion unchanged.
"""

from __future__ import annotations

import argparse

from thermotfm import schema
from thermotfm.datasets import d2_thermoml as d2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only read N files")
    args = parser.parse_args()

    table, report = d2.build(limit=args.limit)
    if table.empty:
        raise SystemExit("no systems survived the sweep; nothing written")

    r = report
    print(f"\nfiles            {r.n_files:,} ({r.n_files_unparseable:,} unparseable)")
    print(f"VLE datasets     {r.n_vle_datasets:,}")
    print(f"pairs seen       {r.n_pairs_seen:,} "
          f"({r.n_pairs_unresolvable:,} datasets with an unidentifiable component)")
    print(f"dropped          {r.n_systems_too_few_points:,} too few points, "
          f"{r.n_systems_too_narrow:,} too narrow, "
          f"{r.n_systems_no_descriptors:,} no descriptors")
    print(f"kept             {r.n_systems_kept:,} systems, {r.n_rows_base:,} rows")
    print(f"with swapped     {r.n_rows_with_swapped:,} rows")
    print(f"molecules        {r.n_molecules:,}")

    base = table[~table[schema.SYSTEM_ID].str.endswith("_swapped")]
    pts = base.groupby(schema.SYSTEM_ID).size()
    print(f"\npoints/system    min {pts.min()}  median {int(pts.median())}  max {pts.max()}")
    print(f"temperature      {base[schema.T_K].min():.1f} - {base[schema.T_K].max():.1f} K")
    print(f"x1 span          {base[schema.X1].min():.3f} - {base[schema.X1].max():.3f}")

    path = d2.write_split(table, report)
    print(f"\nsplit -> {path}")


if __name__ == "__main__":
    main()
