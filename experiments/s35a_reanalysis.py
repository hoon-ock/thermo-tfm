"""S3.5a: what the saved predictions already answer, at no cluster cost.

    python experiments/s35a_reanalysis.py

Three things fall out of files that already exist:

1. **Where in the condition range each model is worse.** `predictions.parquet`
   carries per-row `x1` and `T_K`, so every past run can be stratified by
   composition and temperature without re-running anything. This is *not* RQ3:
   in those runs the 1,000-row context pool spanned the whole range, so this
   measures "where is the model weak", not "can it extrapolate beyond its
   context". It is the cheap precursor that says whether the expensive version
   is worth running.

2. **Which chemical family each past run actually held out.** `family=None`
   draws `rng.choice(available)` per (seed, split) and the choice was recorded
   nowhere -- not in `config.json`, not in any table, not in any log. Because
   `_partition` is a pure function of `(df, rng)` and the runner's stream key
   is `task/<stream_key>/<split>`, the identities are recoverable exactly. The
   recovery is cross-checked against the system ids that actually appear in
   each run's predictions, so this is a measurement and not a reconstruction.

3. **Per-family error**, by joining the split's `c1_family`/`c2_family` back
   onto those predictions -- most of RQ3's "unseen chemical families" question,
   for free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.utils.seeding import rng_for

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s35a"

#: Runs whose predictions are on disk and whose task set includes a family
#: hold-out. Named explicitly: a glob would silently pick up smoke directories.
RUNS = (
    "s24_d1", "s24_d2", "s24_d3",
    "s33_ablation",
    *(f"s34_{arm}_{ds}_s{seed}"
      for arm in ("thermo", "general")
      for ds in ("d1", "d2", "d3")
      for seed in (0, 1, 2)),
)

#: Composition bins. Coarse on purpose: at finer resolution the per-cell counts
#: on D1 (one composition) and D3 go to zero and the table reads as structure.
X_BINS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


def _load(run: str) -> pd.DataFrame | None:
    path = EVAL_DIR / run / "predictions.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["run"] = run
    return df


def load_all() -> pd.DataFrame:
    frames = [f for f in (_load(r) for r in RUNS) if f is not None]
    if not frames:
        raise SystemExit(
            "no saved predictions found. This step reads results/eval/ only; "
            "rsync them back first."
        )
    missing = [r for r in RUNS if not (EVAL_DIR / r / "predictions.parquet").exists()]
    if missing:
        print(f"note: {len(missing)} of {len(RUNS)} runs absent: {', '.join(missing)}")
    return pd.concat(frames, ignore_index=True)


def condition_strata(preds: pd.DataFrame) -> pd.DataFrame:
    """MAE by composition and by temperature band, per (run, split, task, method).

    Temperature is banded by *within-split* quantiles rather than absolute
    kelvin, because D1, D2 and D3 occupy different windows and a shared
    absolute grid would put whole datasets in one bin.
    """
    df = preds.copy()
    df["abs_err"] = (df["pred_mean"] - df["y_true"]).abs()
    df["x_band"] = pd.cut(df["x1"], bins=list(X_BINS), include_lowest=True)
    df["T_band"] = (
        df.groupby("split")["T_K"]
        .transform(lambda s: pd.qcut(s, 4, labels=["T_q1", "T_q2", "T_q3", "T_q4"],
                                     duplicates="drop"))
    )

    out = []
    for axis, col in (("composition", "x_band"), ("temperature", "T_band")):
        g = (
            df.groupby(["run", "split", "task", "method", col], observed=True)
            .agg(mae=("abs_err", "mean"), n_points=("abs_err", "size"),
                 n_systems=("system_id", "nunique"))
            .reset_index()
            .rename(columns={col: "band"})
        )
        g["axis"] = axis
        g["band"] = g["band"].astype(str)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def family_holdout_identity(preds: pd.DataFrame) -> pd.DataFrame:
    """Replay the draw that chose each run's held-out family, and check it.

    The runner seeds `rng_for(seed, f"task/{stream_key}/{split}")` and the
    family branch of `_partition` consumes that stream for exactly one
    `rng.choice(available)`. Replaying it reproduces the choice; comparing the
    implied held-out system set against the ids actually present in the run's
    predictions proves the replay is the same draw rather than a plausible one.
    """
    rows = []
    family_tasks = preds[preds["task"].str.startswith("xsys_family")]
    for (run, split, task), g in family_tasks.groupby(["run", "split", "task"]):
        df = load_split(split)
        available = np.sort(
            pd.unique(pd.concat([df["c1_family"], df["c2_family"]]))
        )
        families = df.groupby(schema.SYSTEM_ID)[["c1_family", "c2_family"]].first()

        # Two candidate stream keys, because `stream_key` changed between runs:
        # it used to include `k` and now does not. Which one a run used is a
        # fact about when it ran, so try both and record which reproduces the
        # systems that are actually in the file rather than assuming either.
        candidates = {
            "current (k dropped)": CrossSystemTask(holdout="family").stream_key,
            "legacy (k in key)": task,
        }
        for seed, gs in g.groupby("seed"):
            seen = set(gs["system_id"])
            # Evaluate *both* candidates fully. Stopping at the first match
            # would let a large family swallow the 50 scored systems by
            # coincidence and report a key that was never used -- the same
            # unrecorded-choice problem this table exists to remove.
            consistent = []
            drawn = {}
            for label, key in candidates.items():
                rng = rng_for(int(seed), f"task/{key}/{split}")
                cand = str(rng.choice(available))
                touches = (families["c1_family"] == cand) | (families["c2_family"] == cand)
                cand_implied = set(families.index[touches])
                drawn[label] = (cand, cand_implied)
                if seen.issubset(cand_implied):
                    consistent.append(label)

            if len(consistent) == 1:
                key_label = consistent[0]
            elif len(consistent) > 1:
                names = {drawn[c][0] for c in consistent}
                # Both keys drew the same family: the attribution is ambiguous
                # about the key but not about the answer.
                key_label = "either (same family)" if len(names) == 1 else "ambiguous"
            else:
                key_label = "none"
            chosen, implied = drawn[consistent[0]] if consistent else drawn[
                next(iter(candidates))
            ]
            rows.append({
                "run": run, "split": split, "task": task, "seed": int(seed),
                "family_held_out": chosen,
                "stream_key_that_reproduces_it": key_label,
                "recovered": bool(consistent) and key_label != "ambiguous",
                "n_keys_consistent": len(consistent),
                "family_under_current_key": drawn["current (k dropped)"][0],
                "family_under_legacy_key": drawn["legacy (k in key)"][0],
                "n_systems_in_family": len(implied),
                "n_systems_scored": len(seen),
                "n_families_available": len(available),
            })
    return pd.DataFrame(rows)


def per_family_error(preds: pd.DataFrame) -> pd.DataFrame:
    """Error by the chemical family of each query system's components."""
    rows = []
    for split, g in preds.groupby("split"):
        df = load_split(split)
        fam = df.groupby(schema.SYSTEM_ID)[["c1_family", "c2_family"]].first()
        joined = g.join(fam, on="system_id")
        joined = joined.dropna(subset=["c1_family"])
        joined["abs_err"] = (joined["pred_mean"] - joined["y_true"]).abs()
        # One row per (family, side) is ambiguous for a binary system, so count
        # a system under *both* of its families and say so in the column name.
        for side in ("c1_family", "c2_family"):
            part = (
                joined.groupby(["run", "split", "task", "method", side], observed=True)
                .agg(mae=("abs_err", "mean"), n_points=("abs_err", "size"),
                     n_systems=("system_id", "nunique"))
                .reset_index()
                .rename(columns={side: "family"})
            )
            part["counted_as"] = side
            rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    preds = load_all()
    print(f"loaded {len(preds):,} prediction rows from "
          f"{preds['run'].nunique()} runs")

    frames = {
        "condition_strata": condition_strata(preds),
        "family_holdout_identity": family_holdout_identity(preds),
        "per_family_error": per_family_error(preds),
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if frame.empty:
            print(f"  [empty] {PREFIX}_{name}.csv not written")
            continue
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    ident = frames["family_holdout_identity"]
    if len(ident):
        bad = ident[~ident["recovered"]]
        if len(bad):
            print("\nNOT RECOVERED under either stream key:")
            print(bad.to_string(index=False))
        print("\nheld-out family per run, recovered from the seed:")
        for (run, split), g in ident.groupby(["run", "split"]):
            fams = ", ".join(f"s{r.seed}={r.family_held_out}" for r in g.itertuples())
            keys = set(g["stream_key_that_reproduces_it"])
            print(f"  {run:22s} {split:14s} {fams}   [{'; '.join(sorted(keys))}]")


if __name__ == "__main__":
    main()
