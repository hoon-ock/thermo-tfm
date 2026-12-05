"""S3.5 C5: S3.4's checkpoints where an exact curve exists.

    python experiments/archive/s35_c5_report.py

S3.4 reported the thermodynamic variant's curves as four times rougher than
the control's. What it could not report is rougher *than what*: real D1 has no
exact curve, so the consistency columns compared two models with no reference.

These splits store their generator parameters, so `run_consistency` emits a
`ground_truth` row -- the exact, noise-free curve on the same grid. Roughness
finally has a ceiling, and "rough" becomes "rougher than the right answer by
this much".

It also narrows S3.4's readings from outside. S3.4's thermodynamic prior held
all three equations, so every split here is a model form it saw: a deficit on
these cannot be model-form OOD.
"""

from __future__ import annotations

import json

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s35_c5"

VARIANTS = ("thermo", "general")
SPLITS = ("nrtl", "wilson", "uniquac", "three")
SEEDS = (0, 1, 2)

#: The generator's own curve, emitted by `run_consistency` when the split
#: carries parameters. The ceiling every other row is read against.
GROUND_TRUTH = "ground_truth"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    preds, cons, missing = [], [], []
    for variant in VARIANTS:
        for split in SPLITS:
            for seed in SEEDS:
                run = f"{PREFIX}_{variant}_{split}_s{seed}"
                path = EVAL_DIR / run / "predictions.parquet"
                if not path.exists():
                    missing.append(run)
                    continue
                config = json.loads((EVAL_DIR / run / "config.json").read_text())
                if config.get("max_systems") is not None:
                    raise SystemExit(f"{run} is a smoke run; delete it.")
                p = pd.read_parquet(path)
                p["variant"], p["split_key"] = variant, split
                p.loc[p["method"] == "tabicl_s34", "method"] = f"tabicl_{variant}"
                preds.append(p)
                cpath = EVAL_DIR / run / "consistency.parquet"
                if cpath.exists():
                    c = pd.read_parquet(cpath)
                    if len(c):
                        c["variant"], c["split_key"] = variant, split
                        c.loc[c["method"] == "tabicl_s34", "method"] = f"tabicl_{variant}"
                        cons.append(c)
    if not preds:
        raise SystemExit("no C5 results; run scripts/s35_c5.sbatch and rsync back.")
    if missing:
        print(f"WARNING: {len(missing)} of 24 cells absent")
    return (
        pd.concat(preds, ignore_index=True),
        pd.concat(cons, ignore_index=True) if cons else pd.DataFrame(),
    )


def accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    # One `constant` per cell; both variants' runs contain it.
    floor = predictions["method"] == "constant"
    drop = floor & (predictions["variant"] != VARIANTS[0])
    out = tables.accuracy_table(predictions[~drop])
    return out.sort_values(["split", "task", "mae_mean"]).reset_index(drop=True)


def consistency_vs_truth(cons: pd.DataFrame) -> pd.DataFrame:
    """Every consistency column beside the generator's own curve."""
    if cons.empty:
        return pd.DataFrame()
    rows = []
    for split, g in cons.groupby("split_key", sort=True):
        part = tables.consistency_table(g)
        part["split_key"] = split
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)

    cols = ["roughness_norm_mean", "slope_oscillation_mean",
            "gd_residual_norm_mean", "pure_limit_max_mean"]
    truth = (
        out[out["method"] == GROUND_TRUTH]
        .set_index("split_key")[cols]
        .to_dict("index")
    )
    for c in cols:
        out[f"{c}__over_truth"] = [
            None if sk not in truth or not truth[sk].get(c)
            else float(v) / float(truth[sk][c])
            for sk, v in zip(out["split_key"], out[c], strict=True)
        ]
    out["is_ground_truth"] = out["method"] == GROUND_TRUTH
    return out.sort_values(["split_key", "roughness_norm_mean"]).reset_index(drop=True)


def main() -> None:
    predictions, cons = load()
    print(f"loaded {len(predictions):,} rows, {len(cons):,} consistency rows")

    frames = {
        "accuracy": accuracy(predictions),
        "consistency_vs_truth": consistency_vs_truth(cons),
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if frame.empty:
            print(f"  [empty] {PREFIX}_{name}.csv not written")
            continue
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    cvt = frames["consistency_vs_truth"]
    if len(cvt) and GROUND_TRUTH not in set(cvt["method"]):
        print("\nNOTE: no ground_truth row; the split may not carry parameters.")


if __name__ == "__main__":
    main()
