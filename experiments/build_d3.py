"""Build the frozen D3 split: ionic-liquid mixtures from ILThermo."""

from __future__ import annotations

import argparse

from thermotfm import schema
from thermotfm.datasets import d3_ilthermo as d3
from thermotfm.datasets import sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="write nothing; compare the rebuild with the tracked split")
    args = parser.parse_args()
    sources.verify(sources.ILTHERMO_COMPOUNDS)
    table, report = d3.build()
    if table.empty:
        raise SystemExit("no usable entries in the cache; run fetch_d3.py first")

    r = report
    print(f"\nentries {r.n_entries:,} ({r.n_entries_unusable:,} unusable)")
    print(f"rows {r.n_rows:,} (raw {r.n_rows_raw:,})")
    print(f"dropped {dict(r.dropped)}")
    print(f"systems {r.n_systems:,} ({r.n_solutes} solutes)")
    print(f"molecules {r.n_molecules:,} ({r.n_missing_smiles} without SMILES)")
    print(f"ionic liquids {r.n_ionic_liquids:,} distinct")
    print(f"activity variant {r.n_from_activity_variant:,} rows via gamma = a/x")
    frac = r.n_rows_infinite_dilution / max(r.n_rows, 1)
    print(f"infinite dilution {r.n_rows_infinite_dilution:,} rows ({frac:.1%}) at x1 = 0")
    print(f"temperature {table[schema.T_K].min():.1f} - {table[schema.T_K].max():.1f} K")
    print(f"ln gamma {table[schema.LN_GAMMA1].min():.2f} - "
          f"{table[schema.LN_GAMMA1].max():.2f}")

    if r.n_ionic_liquids == 0:
        raise SystemExit("D3 contains no ionic liquids; that is the whole point of it")

    if args.check:
        sources.report_comparison(table, d3.SPLIT_NAME)
        return
    path = d3.write_split(table, report)
    print(f"\nsplit -> {path}")


if __name__ == "__main__":
    main()
