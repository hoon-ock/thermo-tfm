"""Does the device change the answer? Compare two runs of the same cell.

    python experiments/check_device_agreement.py <run_a> <run_b>

Every published number in this project was produced on CPU. Moving inference
to a GPU is a speed decision only if the predictions agree; if they do not,
that is a finding about the models, not a detail of the hardware.

**The threshold is the seed scatter, not a tolerance someone picked.** Two
seeds of the same cell differ because the context pool and the held-out
partition are drawn differently, and that spread is the noise floor every
comparison in this project is read against. A device difference smaller than
it cannot change a conclusion; one larger than it can, whatever its absolute
size.

**The comparison is of a statistic, not of a row.** Each seed holds out a
different partition, so no query row is scored by every seed -- an attempt to
read the scatter row-wise finds nothing in common and returns NaN for all of
it. The first version of this script did exactly that and then printed
"agreement", which is a check that passes because it cannot measure. Both
sides are summarised per (method, seed) first, and the device shift in that
summary is read against its spread across seeds.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: The merge key. Verified unique in every run this project writes.
KEY = ["split", "task", "method", "seed", "system_id", "query_index"]

#: What a model actually returns. `y_true` is the data and must be identical;
#: it is compared too, because a difference there means the runs scored
#: different rows and nothing else in the table means anything.
COLUMNS = ["y_true", "pred_mean", "pred_std", "pred_lo90", "pred_hi90", "log_prob"]

#: A device difference this many times the seed scatter or more is reported as
#: material. One is the point where it is as large as the noise the project
#: already reads everything against.
MATERIAL_RATIO = 1.0


def _devices(run: str) -> str:
    import json

    path = EVAL_DIR / run / "config.json"
    if not path.exists():
        return "?"
    cfg = json.loads(path.read_text())
    got = sorted({m.get("device") for m in cfg.get("methods", []) if "device" in m})
    return ",".join(str(g) for g in got) or "none"


def _load(run: str) -> pd.DataFrame:
    path = EVAL_DIR / run / "predictions.parquet"
    if not path.exists():
        raise SystemExit(f"no predictions in {path.parent}")
    return pd.read_parquet(path)


def per_seed(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean absolute error of `column` against the measurement, per method and seed.

    The statistic every comparison in this project is read through. For
    `y_true` it is the mean of the data itself, which must be identical
    between two runs of the same cell.
    """
    f = frame.copy()
    f["stat"] = (np.abs(f[column] - f["y_true"]) if column != "y_true"
                 else f[column])
    return (f.groupby(["method", "seed"], as_index=False)["stat"].mean())


def compare(run_a: str, run_b: str) -> pd.DataFrame:
    """One row per predicted column: device difference against seed scatter."""
    a, b = _load(run_a), _load(run_b)
    for name, f in ((run_a, a), (run_b, b)):
        if f.duplicated(KEY).any():
            raise SystemExit(f"{name}: the merge key is not unique, so this "
                             "comparison would match a row against another row")
    merged = a[KEY + COLUMNS].merge(b[KEY + COLUMNS], on=KEY,
                                    suffixes=("_a", "_b"), how="inner")
    # How much of each side the comparison actually covers. A statistic read
    # off a partial overlap is not a comparison of the two runs.
    coverage = (len(merged) / len(a), len(merged) / len(b))
    if merged.empty:
        raise SystemExit(
            f"{run_a} and {run_b} share no rows, so they are not the same cell"
        )
    rows = []
    for col in COLUMNS:
        x = merged[f"{col}_a"].to_numpy(float)
        y = merged[f"{col}_b"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        rowwise = np.abs(x[ok] - y[ok])

        # The statistic, per method and seed, **on the rows both sides
        # scored**. Summarising each run whole would compare different
        # populations the moment the two differ in task list or filter --
        # which is exactly what a run of the same cell under a wider config
        # does.
        def side(suffix: str, col: str = col) -> pd.DataFrame:
            # `y_true` is itself one of the compared columns, so asking for it
            # twice would build a frame with two columns of one name.
            want = {f"{col}{suffix}": col}
            if col != "y_true":
                want[f"y_true{suffix}"] = "y_true"
            return merged[KEY + list(want)].rename(columns=want)

        sa, sb = per_seed(side("_a"), col), per_seed(side("_b"), col)
        both = sa.merge(sb, on=["method", "seed"], suffixes=("_a", "_b"))
        for method, g in both.groupby("method"):
            shift = float(np.mean(np.abs(g["stat_a"] - g["stat_b"])))
            scatter = (float(g["stat_a"].std(ddof=1)) if len(g) > 1 else np.nan)
            sel = merged["method"] == method
            d = np.abs(merged.loc[sel, f"{col}_a"].to_numpy(float)
                       - merged.loc[sel, f"{col}_b"].to_numpy(float))
            d = d[np.isfinite(d)]
            rows.append({
                "column": col,
                "method": method,
                "n_seeds": int(len(g)),
                "n_rows": int(sel.sum()),
                "covers_a": coverage[0],
                "covers_b": coverage[1],
                "stat_a": float(g["stat_a"].mean()),
                "stat_b": float(g["stat_b"].mean()),
                "device_shift": shift,
                "seed_scatter": scatter,
                # A deterministic method has zero seed scatter, and then any
                # movement at all is material -- there is no noise to hide in.
                # Only an unknown scatter (one seed) leaves the cell unjudged.
                "shift_over_scatter": (
                    np.nan if not np.isfinite(scatter)
                    else shift / scatter if scatter > 0
                    else (0.0 if shift == 0.0 else np.inf)
                ),
                "row_max_abs_diff": float(d.max()) if d.size else np.nan,
                "identical": bool(d.size and d.max() == 0.0),
            })
        del rowwise
    out = pd.DataFrame(rows)
    out["material"] = out["shift_over_scatter"] >= MATERIAL_RATIO
    out["judged"] = np.isfinite(out["shift_over_scatter"])
    out.insert(0, "run_b", run_b)
    out.insert(0, "run_a", run_a)
    out.insert(2, "device_a", _devices(run_a))
    out.insert(3, "device_b", _devices(run_b))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--out", default="device_agreement.csv",
                    help="file under reports/tables/ to write")
    args = ap.parse_args(argv)

    table = compare(args.run_a, args.run_b)
    print(f"\n-- {args.run_a} [{table['device_a'].iloc[0]}]  vs  "
          f"{args.run_b} [{table['device_b'].iloc[0]}]\n")
    show = table[table["column"] == "pred_mean"]
    print("mean absolute error of ln gamma, per method:\n")
    print(show[["method", "stat_a", "stat_b", "device_shift", "seed_scatter",
                "shift_over_scatter", "row_max_abs_diff", "material"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = pathlib.Path(TABLE_DIR) / args.out
    table.to_csv(path, index=False)
    print(f"\nwrote {path}  (every column, not only pred_mean)")

    truth = table[table["column"] == "y_true"]
    if len(truth) and not bool(truth["identical"].all()):
        raise SystemExit(
            "the two runs disagree about `y_true`, so they scored different "
            "rows and nothing else in this table is a device comparison"
        )
    unjudged = table[~table["judged"]]
    if len(unjudged):
        print(f"\nNOT JUDGED: {len(unjudged)} of {len(table)} cells have no "
              "seed scatter to read against -- one seed only. Absence of a "
              "yardstick is not agreement.")
    material = table[table["material"]]
    if len(material):
        worst = material.sort_values("shift_over_scatter", ascending=False)
        names = ", ".join(f"{r.column}/{r.method} ({r.shift_over_scatter:.1f}x)"
                          for r in worst.head(6).itertuples())
        print(f"\nMATERIAL: {names}. The device moves the statistic by at "
              "least the seed scatter, which is the noise every conclusion "
              "here is already read against.")
    elif table["judged"].all():
        print("\nAgreement: every judged cell moves by less than its seed scatter.")


if __name__ == "__main__":
    main()
