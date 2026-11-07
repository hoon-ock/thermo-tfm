"""S2.6 report: what a Gaussian process does in the setting Stage 2 used.

    python experiments/s26_report.py

The GP was excluded from S2.4 on cost and the decision stands (user,
2026-11-03; 114.21 s/system, 57.1 grid-hours against 12 for everything else).
What it left behind is a hole: plan Section 1's claim that *"flexible
data-driven models are neither consistent nor calibrated"* names the GP, and
after the 2026-11-06 correction the GP is one of only three Stage 1 methods
whose uncertainty is intrinsic enough to be compared at all -- yet every GP
number in this project comes from Framing A on 12 toy-real systems.

This reads one cell, run properly: D2, `pair` hold-out, k = 0, three seeds,
Framing B, 1,000-row cross-system context.

**Every method ran in that cell, and the pairing is the reason.**
`CrossSystemTask.stream_key` stopped including `k` after the S2.4 sweeps, so a
fresh run draws a different query sample than `s24_d2` did. A GP-only run
would have been cross-sample with the numbers it exists to be compared against
-- the UNIFAC confound S2.5 flagged and carried. So S2.6 re-ran the other seven
methods alongside, and `s26_vs_s24.csv` is the only place the two runs meet,
with `same_partition = False` on every row.

Two properties of this GP that make its columns mean something slightly
different from a TFM's, surfaced here rather than left to be discovered:

* ``GPRegressor`` hardcodes ``random_state=0`` and ``_simple_factory`` ignores
  the seed, so the GP's seed-to-seed spread is the *partition's* spread alone.
  A TFM's includes the model's own stochasticity. Reported as a column.
* ``run_consistency`` has no ``unavailable_out`` and never prints its local
  ``n_unavailable``, so a method that failed on every system would show up as a
  smaller table rather than as a failure. :func:`coverage_audit` turns that back
  into something that can be checked.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s26"

#: One run per seed, as S2.4b did, so an interrupted machine costs one seed.
RUNS = ("s26_gp_s0", "s26_gp_s1", "s26_gp_s2")

SPLIT = "d2_thermoml"
TASK = "xsys_pair_k0"
SUBJECT = "gp"

#: Max slope oscillation over ~8,900 analytic systems (S2.4b). Imported as a
#: literal here for the same reason S2.4b declares it: the two reports must not
#: be able to disagree about what "inside the band" means.
OSCILLATION_CEILING = 2.66

#: Gate G4's calibration band, inclusive at both ends.
BAND = (0.80, 0.95)

#: Methods whose predictive spread over seeds includes the model's own
#: stochasticity. `gp`, `constant` and `unifac` are deterministic given the
#: partition, so their seed std measures the split and nothing else.
SEED_VARIES_MODEL = {"tabpfn", "tabicl", "causilo", "tabdpt", "xgboost"}


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Concatenate the per-seed directories that exist, and say which are missing."""
    predictions, consistency, configs, missing = [], [], [], []
    for run in RUNS:
        run_dir = EVAL_DIR / run
        pred_path = run_dir / "predictions.parquet"
        if not pred_path.exists():
            missing.append(run)
            continue
        config = json.loads((run_dir / "config.json").read_text())
        # A `--max-systems N` smoke caps the *dataset*, which collapses the
        # cross-system context along with it -- the S2.6 smoke ran at 17 context
        # rows against the configured 1,000, on one query system. Those numbers
        # are meaningless here and the directory is indistinguishable from a
        # real one by name, so the refusal is on the saved config rather than on
        # the operator remembering to delete it.
        if config.get("max_systems") is not None:
            raise SystemExit(
                f"{run_dir.name} was run with max_systems="
                f"{config['max_systems']}, which shrinks the cross-system "
                "context and is a smoke test, not a result. Delete the "
                "directory and run the config without --max-systems."
            )
        predictions.append(pd.read_parquet(pred_path))
        cons_path = run_dir / "consistency.parquet"
        if cons_path.exists():
            frame = pd.read_parquet(cons_path)
            if len(frame):
                consistency.append(frame)
        configs.append(config)
    if not predictions:
        raise SystemExit(
            "no S2.6 results found. Run each seed:\n"
            + "\n".join(
                f"    python experiments/s14_eval.py --config configs/eval/{r}.yaml"
                for r in RUNS
            )
        )
    if missing:
        # Stated rather than silently averaged over fewer seeds.
        print(
            f"WARNING: {', '.join(missing)} missing; reporting "
            f"{len(predictions)} of {len(RUNS)} seeds"
        )
    return (
        pd.concat(predictions, ignore_index=True),
        pd.concat(consistency, ignore_index=True) if consistency else pd.DataFrame(),
        configs,
    )


# -- the guard this run exists to satisfy ----------------------------------- #


def pairing_check(predictions: pd.DataFrame) -> pd.DataFrame:
    """Did every method see the same query systems, within each seed?

    This is the whole reason the other seven methods were re-run. If it fails,
    the comparison is cross-sample and nothing else in this report means what
    it appears to mean -- so it is computed first and reported first.

    `unifac` is expected to serve fewer systems than the rest: it has no DDBST
    group assignment for some molecules and the runner records those cells in
    `unavailable.csv`. That is a property of the method, not a partition
    mismatch, so the check asks whether each method's systems are a *subset* of
    the common pool and reports the count, rather than demanding equality.
    """
    rows = []
    for seed, g in predictions.groupby("seed", sort=True):
        reference = set(g.loc[g["method"] == SUBJECT, "system_id"])
        for method, h in g.groupby("method", sort=True):
            systems = set(h["system_id"])
            rows.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "n_systems": len(systems),
                    "n_shared_with_subject": len(systems & reference),
                    "frac_shared": len(systems & reference) / max(len(systems), 1),
                    "is_subset_of_subject": systems <= reference,
                    "seed_varies_model": method in SEED_VARIES_MODEL,
                }
            )
    return pd.DataFrame(rows)


def coverage_audit(predictions: pd.DataFrame, consistency: pd.DataFrame) -> pd.DataFrame:
    """Did the consistency grid actually score every method on every system?

    `run_consistency` swallows per-system exceptions into a local counter it
    never prints, so a method that failed everywhere produces a short table
    rather than an error. The GP is the method most likely to hit that -- it is
    the one fitting a 42-length-scale ARD kernel to 1,000 rows -- so the shortfall
    is made explicit instead of being invisible in a row count.
    """
    if consistency.empty:
        return pd.DataFrame()
    expected = (
        consistency.groupby("seed")["system_id"].nunique().rename("n_systems_in_grid")
    )
    rows = []
    for (method, seed), g in consistency.groupby(["method", "seed"], sort=True):
        n_expected = int(expected.loc[seed])
        n_got = int(g["system_id"].nunique())
        rows.append(
            {
                "method": method,
                "seed": int(seed),
                "n_systems_scored": n_got,
                "n_systems_in_grid": n_expected,
                "complete": n_got == n_expected,
                "n_missing": n_expected - n_got,
            }
        )
    return pd.DataFrame(rows)


# -- the result ------------------------------------------------------------- #


def accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE, mean +/- std over seeds, with skill against the floor."""
    out = tables.accuracy_table(predictions)
    floor = out.loc[out["method"] == "constant", "mae_mean"]
    if len(floor):
        out["skill_vs_constant"] = 1.0 - out["mae_mean"] / float(floor.iloc[0])
    out["seed_varies_model"] = out["method"].isin(SEED_VARIES_MODEL)
    return out.sort_values("mae_mean").reset_index(drop=True)


def calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    """Coverage of the nominal 90% interval, with width beside it.

    Never coverage alone. The 2026-11-06 Stage 1 correction and S3.3 both land
    on the same point from opposite directions: a method can post high coverage
    by predicting little with very wide intervals, so the two columns are only
    readable together.
    """
    out = tables.calibration_table(predictions)
    out["in_g4_band"] = out["coverage_90_mean"].between(*BAND)
    out["seed_varies_model"] = out["method"].isin(SEED_VARIES_MODEL)
    return out.sort_values("method").reset_index(drop=True)


def consistency_rollup(consistency: pd.DataFrame) -> pd.DataFrame:
    """Median over systems within a seed, then mean +/- std across seeds.

    The corrected S2.1 statistic. Carries the collapse caveat as a column: three
    of these five are satisfied for free by a prediction that has stopped
    varying, which `constant`'s own row demonstrates in place.
    """
    if consistency.empty:
        return pd.DataFrame()
    out = tables.consistency_table(consistency)
    osc = out["slope_oscillation_mean"]
    out["inside_oscillation_ceiling"] = [
        None if pd.isna(v) else bool(v <= OSCILLATION_CEILING) for v in osc
    ]
    out["oscillation_ceiling"] = OSCILLATION_CEILING
    for column, trivial in (
        ("gd_residual_norm_mean", True),
        ("gd_integral_mismatch_norm_mean", True),
        ("roughness_norm_mean", True),
        ("pure_limit_max_mean", False),
        ("slope_oscillation_mean", False),
    ):
        out[f"{column}__trivial_if_collapsed"] = trivial
    return out.sort_values("gd_residual_norm_mean").reset_index(drop=True)


def oscillation_pass_rate(consistency: pd.DataFrame) -> pd.DataFrame:
    """Fraction of predicted curves inside the analytic band, per seed then across.

    The statistic S2.4b used, recomputed here so the GP can join a table it was
    never in. A mean oscillation hides the split that the pass rate shows.
    """
    if consistency.empty:
        return pd.DataFrame()
    df = consistency.dropna(subset=["slope_oscillation"]).copy()
    df["inside_band"] = df["slope_oscillation"] <= OSCILLATION_CEILING
    per_seed = (
        df.groupby(["split", "method", "seed"], sort=True)
        .agg(pass_rate=("inside_band", "mean"), n_systems=("inside_band", "size"))
        .reset_index()
    )
    return (
        per_seed.groupby(["split", "method"], sort=True)
        .agg(
            pass_rate_mean=("pass_rate", "mean"),
            pass_rate_std=("pass_rate", "std"),
            n_systems=("n_systems", "median"),
            n_seeds=("pass_rate", "size"),
        )
        .reset_index()
    )


def vs_s24(acc: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """S2.6 beside S2.4, with the warning that they are different samples.

    The only place the two runs meet. They measure the same statistic on the
    same task and dataset, and they are **not** a paired comparison: the query
    partition changed when `CrossSystemTask.stream_key` stopped including `k`.
    So `same_partition` is false on every row, by construction rather than by
    inspection, and the delta column is there to show the size of the
    run-to-run difference -- which is itself the useful number, since it bounds
    how much of any S2.4-versus-S2.6 gap could be sampling alone.
    """
    s24_acc = pd.read_csv(TABLE_DIR / "s24_accuracy.csv")
    s24_cal = pd.read_csv(TABLE_DIR / "s24_calibration.csv")
    cell = (s24_acc["split"] == SPLIT) & (s24_acc["task"] == TASK)
    s24 = s24_acc[cell][["method", "mae_mean"]].rename(columns={"mae_mean": "mae_s24"})
    cell_cal = (s24_cal["split"] == SPLIT) & (s24_cal["task"] == TASK)
    s24 = s24.merge(
        s24_cal[cell_cal][["method", "coverage_90_mean"]].rename(
            columns={"coverage_90_mean": "coverage_s24"}
        ),
        on="method",
        how="outer",
    )

    mine = acc[["method", "mae_mean"]].rename(columns={"mae_mean": "mae_s26"}).merge(
        cal[["method", "coverage_90_mean"]].rename(
            columns={"coverage_90_mean": "coverage_s26"}
        ),
        on="method",
        how="outer",
    )
    out = mine.merge(s24, on="method", how="outer")
    out["mae_delta"] = out["mae_s26"] - out["mae_s24"]
    out["coverage_delta"] = out["coverage_s26"] - out["coverage_s24"]
    # Not an oversight and not a flag to be cleared: the partitions differ by
    # construction, and any reader pooling these columns is making the mistake
    # this column exists to prevent.
    out["same_partition"] = False
    out["note"] = np.where(
        out["mae_s24"].isna(), "absent from S2.4 by decision", ""
    )
    return out.sort_values("method").reset_index(drop=True)


def _markdown(frames: dict[str, pd.DataFrame], configs: list[dict]) -> str:
    elapsed = sum(float(c.get("elapsed_seconds", 0.0)) for c in configs)
    parts = [
        f"# S2.6 — the GP baseline on D2 `{TASK}`\n",
        f"{len(configs)} seeds, {elapsed / 3600:.2f} h CPU total. "
        "Every method ran in the same cell so the comparison is paired; these "
        "rows are **not** poolable with S2.4's, whose partition differs.\n",
    ]
    titles = {
        "pairing_check": "Guard: did every method see the same systems?",
        "coverage_audit": "Guard: did the consistency grid score everything?",
        "accuracy": "Accuracy",
        "calibration": "Calibration, with width",
        "consistency": "Thermodynamic consistency",
        "oscillation_pass_rate": "Curve shape: fraction inside the 2.66 band",
        "vs_s24": "Beside S2.4 — different partition, read as two runs",
    }
    for name, title in titles.items():
        frame = frames.get(name)
        if frame is None or frame.empty:
            continue
        parts.append(f"\n## {title}\n\n{frame.to_markdown(index=False, floatfmt='.4f')}\n")
    return "\n".join(parts)


def main() -> None:
    predictions, consistency, configs = load_runs()
    acc, cal = accuracy(predictions), calibration(predictions)

    frames = {
        "pairing_check": pairing_check(predictions),
        "coverage_audit": coverage_audit(predictions, consistency),
        "accuracy": acc,
        "calibration": cal,
        "consistency": consistency_rollup(consistency),
        "oscillation_pass_rate": oscillation_pass_rate(consistency),
        "vs_s24": vs_s24(acc, cal),
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if frame.empty:
            print(f"  [empty] {PREFIX}_{name}.csv not written")
            continue
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    md = TABLE_DIR / f"{PREFIX}.md"
    md.write_text(_markdown(frames, configs))
    print(f"wrote {md.relative_to(REPO_ROOT)}")

    guard = frames["pairing_check"]
    if not guard["is_subset_of_subject"].all():
        print("\nGUARD FAILED: methods did not see the same query systems.")
        print(guard[~guard["is_subset_of_subject"]].to_string(index=False))
    audit = frames["coverage_audit"]
    if len(audit) and not audit["complete"].all():
        print("\nCONSISTENCY GRID INCOMPLETE (run_consistency fails silently):")
        print(audit[~audit["complete"]].to_string(index=False))


if __name__ == "__main__":
    main()
