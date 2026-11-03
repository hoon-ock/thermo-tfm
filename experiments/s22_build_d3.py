"""S2.2c: build the frozen D3 split (ILThermo activity coefficients).

    python experiments/s22_fetch_d3.py     # once; caches raw JSON
    python experiments/s22_build_d3.py     # reads only the cache

D3 is the plan's chemical-family stress test: molecular solutes in ionic
liquids, chemistry that appears in neither D1 nor D2.

Note what it is not. Around 90% of its points sit at x1 = 0, so like D1 it
mostly has no composition axis and the consistency metrics stay undefined.
The build prints that fraction so it cannot be overlooked.
"""

from __future__ import annotations

import argparse

from thermotfm import schema
from thermotfm.datasets import d3_ilthermo as d3


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    table, report = d3.build()
    if table.empty:
        raise SystemExit("no usable entries in the cache; run s22_fetch_d3.py first")

    r = report
    print(f"\nentries          {r.n_entries:,} ({r.n_entries_unusable:,} unusable)")
    print(f"rows             {r.n_rows:,} (raw {r.n_rows_raw:,})")
    print(f"dropped          {dict(r.dropped)}")
    print(f"systems          {r.n_systems:,}  ({r.n_solutes} solutes)")
    print(f"molecules        {r.n_molecules:,} ({r.n_missing_smiles} without SMILES)")
    print(f"ionic liquids    {r.n_ionic_liquids:,} distinct")
    print(f"activity variant {r.n_from_activity_variant:,} rows via gamma = a/x")
    frac = r.n_rows_infinite_dilution / max(r.n_rows, 1)
    print(f"infinite dilution {r.n_rows_infinite_dilution:,} rows ({frac:.1%}) at x1 = 0")
    print(f"temperature      {table[schema.T_K].min():.1f} - {table[schema.T_K].max():.1f} K")
    print(f"ln gamma         {table[schema.LN_GAMMA1].min():.2f} - "
          f"{table[schema.LN_GAMMA1].max():.2f}")

    if r.n_ionic_liquids == 0:
        raise SystemExit("D3 contains no ionic liquids; that is the whole point of it")

    path = d3.write_split(table, report)
    print(f"\nsplit -> {path}")


if __name__ == "__main__":
    main()
