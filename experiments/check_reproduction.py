"""Did regenerating a figure family change any number it had published?

    python experiments/check_reproduction.py balance gibbs_duhem

Run a report script, then run this. It compares every committed table in the
named families against the version now in the working tree and says, per
table, how far anything moved.

**The point is that "it reproduces" becomes a measurement.** A refactor that
repoints a script at different runs can be wrong in three ways that all look
like success: a column quietly disappears, a row set shrinks, or a value shifts
by more than arithmetic. Each is checked separately, because each fails
differently -- a missing column is a code bug, a shrunken row set is a coverage
bug, and a shifted value is a data bug.

Tolerances are the ones the project already uses for "same number, different
arithmetic": absolute 1e-9 and relative 1e-6. Floating-point reassociation and
a change of device both land far below that; anything above is a real change
and is listed.
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = Path(REPO_ROOT) / "reports" / "tables"
FAMILIES = ("balance", "data", "demo", "gibbs_duhem", "parity", "pxy")

ATOL = 1e-9
RTOL = 1e-6


def committed(path: Path) -> pd.DataFrame | None:
    """The version in HEAD, or None if the file is new."""
    rel = path.relative_to(REPO_ROOT)
    out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO_ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return pd.read_csv(io.StringIO(out.stdout))


def compare_table(path: Path) -> dict:
    """One row: what changed in this table, and by how much."""
    new = pd.read_csv(path)
    old = committed(path)
    rel = str(path.relative_to(TABLE_DIR))
    if old is None:
        return {"table": rel, "status": "new", "rows_old": 0, "rows_new": len(new)}

    lost = sorted(set(old.columns) - set(new.columns))
    gained = sorted(set(new.columns) - set(old.columns))
    shared = [c for c in old.columns if c in new.columns]
    num = [c for c in shared if pd.api.types.is_numeric_dtype(old[c])
           and pd.api.types.is_numeric_dtype(new[c])]

    worst, worst_abs, worst_col = 0.0, 0.0, ""
    nan_moved = 0
    if len(old) == len(new):
        # Column by column, so the name of the worst offender is never guessed
        # from a flattened index.
        for col in num:
            a = old[col].to_numpy(float)
            b = new[col].to_numpy(float)
            nan_moved += int((np.isfinite(a) != np.isfinite(b)).sum())
            ok = np.isfinite(a) & np.isfinite(b)
            if not ok.any():
                continue
            diff = np.abs(a[ok] - b[ok])
            over = diff > ATOL + RTOL * np.abs(b[ok])
            if not over.any():
                continue
            scaled = (diff / np.maximum(np.abs(b[ok]), 1e-300))[over].max()
            if scaled > worst:
                # Both scales, because neither is enough on its own: a 3e-6
                # absolute shift reads as 0.16% beside a value near zero, and
                # a 1% shift on a large number can be the real finding.
                worst, worst_abs, worst_col = float(scaled), float(diff[over].max()), col

    status = "same"
    if lost or gained:
        status = "columns changed"
    elif len(old) != len(new):
        status = "rows changed"
    elif nan_moved:
        status = "nan pattern changed"
    elif worst:
        status = "values changed"
    return {
        "table": rel, "status": status,
        "rows_old": len(old), "rows_new": len(new),
        "cols_lost": ",".join(lost), "cols_gained": ",".join(gained),
        "worst_rel_diff": worst, "worst_abs_diff": worst_abs,
        "worst_column": worst_col,
        "nan_cells_moved": nan_moved,
    }


def check(families: list[str]) -> pd.DataFrame:
    rows = []
    for fam in families:
        d = TABLE_DIR / fam
        if not d.exists():
            rows.append({"table": f"{fam}/", "status": "family missing"})
            continue
        for path in sorted(d.glob("*.csv")):
            rows.append({"family": fam, **compare_table(path)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # Validated below rather than by `choices`: with `nargs="*"` argparse
    # checks the empty list against the choices too, which made the
    # no-argument call -- the common one -- an invalid choice.
    ap.add_argument("families", nargs="*", metavar="FAMILY",
                    help=f"one or more of {', '.join(FAMILIES)}; "
                         "all of them by default")
    ap.add_argument("--out", default="reproduction.csv")
    args = ap.parse_args(argv)

    unknown = [f for f in args.families if f not in FAMILIES]
    if unknown:
        raise SystemExit(f"unknown families {unknown}; choose from "
                         f"{', '.join(FAMILIES)}")
    table = check(list(args.families or FAMILIES))
    if table.empty:
        raise SystemExit("no tables found; run the report scripts first")

    counts = table["status"].value_counts()
    print("\n".join(f"  {n:4d}  {s}" for s, n in counts.items()))
    moved = table[~table["status"].isin(("same", "new"))]
    if len(moved):
        print("\nchanged:")
        print(moved[["family", "table", "status", "rows_old", "rows_new",
                     "worst_rel_diff", "worst_abs_diff", "worst_column"]]
              .to_string(index=False))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / args.out
    table.to_csv(out, index=False)
    print(f"\nwrote {out}")
    if len(moved):
        print(f"\n{len(moved)} of {len(table)} tables differ from HEAD. "
              "A repoint that reproduces the analysis moves none of them "
              "beyond arithmetic.")


if __name__ == "__main__":
    main()
