"""Does a rerun reproduce a saved run, row for row?

    python experiments/check_rerun.py --rerun <dir> --saved results/eval/d2_spread_n1000

Both are run directories holding `predictions.parquet` (and `curves.parquet`
on D1). The rerun is compared with the saved run on the methods the rerun
carries: the same rows must be present, and the predictions are compared value
by value. A released model on a GPU is not bit-reproducible, so the answer is
a size -- the largest and the median difference per method, beside the size of
the prediction itself and the two runs' MAE -- not a yes or no.

A design-chain run directory (``results/process/<run>``) holds one
``grids_<method>.parquet`` per method instead; those are compared the same way,
on the rows of the saved grid that are in the paper's scope.

Writes ``reports/tables/rerun_agreement.csv``, one row per (run, artifact,
method), replacing the rows of the run being checked and keeping the rest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.process.scope import in_scope

OUT = REPO_ROOT / "reports" / "tables" / "rerun_agreement.csv"

#: Columns that identify a row, per artifact. Everything else that is a float
#: is a value to compare.
KEYS = {
    "predictions": ["method", "seed", "task", "system_id", "query_index"],
    "curves": None,  # every non-float column, plus the grid coordinates
    "grids": None,
}
#: The column whose difference is the headline, per artifact.
HEADLINE = {"predictions": "pred_mean", "curves": "ln_gamma1", "grids": "ln_gamma"}


def _keys(kind: str, frame: pd.DataFrame) -> list[str]:
    if KEYS[kind] is not None:
        return KEYS[kind]
    keys = [c for c in frame.columns
            if not pd.api.types.is_float_dtype(frame[c]) and c != "split"]
    return keys + [c for c in ("T_K", "x1") if c in frame.columns]


def _load(rerun: Path, saved: Path, kind: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if kind == "grids":
        paths = sorted(rerun.glob("grids_*.parquet"))
        if not paths:
            return None
        new = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        old = pd.concat([pd.read_parquet(saved / p.name) for p in paths], ignore_index=True)
        return in_scope(new), in_scope(old)
    a_path, b_path = rerun / f"{kind}.parquet", saved / f"{kind}.parquet"
    if not a_path.exists():
        return None
    return pd.read_parquet(a_path), pd.read_parquet(b_path)


def compare(rerun: Path, saved: Path, kind: str) -> list[dict]:
    loaded = _load(rerun, saved, kind)
    if loaded is None:
        return []
    new, old = loaded
    old = old[old["method"].isin(new["method"].unique())]
    keys = _keys(kind, new)
    values = [c for c in new.columns
              if pd.api.types.is_float_dtype(new[c]) and c not in keys and c in old.columns]
    merged = new.merge(old, on=keys, how="outer", suffixes=("_new", "_old"), indicator=True)
    rows = []
    for method, g in merged.groupby("method", sort=True):
        both = g[g["_merge"] == "both"]
        row = {
            "run": saved.name, "artifact": kind, "method": method,
            "n_rows_rerun": int((g["_merge"] != "right_only").sum()),
            "n_rows_saved": int((g["_merge"] != "left_only").sum()),
            "n_rows_matched": len(both),
            "same_rows": bool((g["_merge"] == "both").all()),
        }
        head = HEADLINE[kind]
        diff = (both[f"{head}_new"] - both[f"{head}_old"]).abs().to_numpy(float)
        row["headline_column"] = head
        row["max_abs_diff"] = float(np.nanmax(diff)) if len(diff) else np.nan
        row["median_abs_diff"] = float(np.nanmedian(diff)) if len(diff) else np.nan
        row["frac_identical"] = float(np.mean(diff == 0.0)) if len(diff) else np.nan
        row["frac_within_1e-4"] = float(np.mean(diff <= 1e-4)) if len(diff) else np.nan
        row["median_abs_value"] = float(np.nanmedian(both[f"{head}_old"].abs()))
        worst = {c: float(np.nanmax((both[f"{c}_new"] - both[f"{c}_old"]).abs()))
                 for c in values if both[f"{c}_new"].notna().any()}
        row["worst_column"] = max(worst, key=worst.get) if worst else ""
        row["worst_column_max_abs_diff"] = max(worst.values()) if worst else np.nan
        if kind == "predictions":
            row["mae_rerun"] = float((both["pred_mean_new"] - both["y_true_new"]).abs().mean())
            row["mae_saved"] = float((both["pred_mean_old"] - both["y_true_old"]).abs().mean())
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--name", default=None,
                        help="label for this comparison in the table; default the saved run's name")
    args = parser.parse_args()

    rows = [r for kind in KEYS for r in compare(args.rerun, args.saved, kind)]
    if not rows:
        raise SystemExit(f"nothing to compare in {args.rerun}")
    name = args.name or args.saved.name
    table = pd.DataFrame(rows).assign(run=name)
    if OUT.exists():
        kept = pd.read_csv(OUT)
        table = pd.concat([kept[kept["run"] != name], table], ignore_index=True)
    table = table.sort_values(["run", "artifact", "method"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    shown = table[table["run"] == name]
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3g}".format):
        print(shown.drop(columns=["run", "headline_column"]).to_string(index=False))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
