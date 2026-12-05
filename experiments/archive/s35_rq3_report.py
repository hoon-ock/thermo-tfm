"""S3.5 RQ3: can a model predict outside the range its context covered?

    python experiments/archive/s35_rq3_report.py

The context pool is restricted to one side of a cutoff -- the lower half of
the composition range, or the cooler half of the temperatures -- and the query
lies beyond it. Only the *context* changes; every model here is frozen, so
nothing in this half of S3.5 involves a weight update.

**Coverage is reported first, and not as a formality.** D2 contributes about a
quarter of the systems D1 does on the temperature axis, because most of its
systems sit in a narrow window. A cell computed from 14 systems and a cell
computed from 50 must not be read as the same evidence, and the table says
which is which before any error appears.

**The cutoff is recomputed, not read.** The runs predate `tasks_resolved`, so
their `config.json` records the quantile that was asked for and not the kelvin
value it resolved to. `_partition` and the quantile are both pure functions of
`(frame, rng)`, so the value comes back from the seed -- and the recovery is
checked against the predictions themselves: every query row must lie beyond
it. A wrong replay fails loudly rather than producing a plausible axis.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.reports import tables
from thermotfm.tasks.condition_extrapolate import ConditionExtrapolationTask
from thermotfm.utils.seeding import rng_for

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s35_rq3"

DATASETS = {"d1": "d1_thermoml", "d2": "d2_brouwer", "d3": "d3_ilthermo"}
SEEDS = (0, 1, 2)

#: Composition extrapolation is defined only where there is a composition axis.
AXES_BY_DATASET = {"d1": ("x", "T"), "d2": ("T",), "d3": ("T",)}

#: The two continued-pretrained TabICLv2 variants, scored in separate runs
#: because `--model-path` applies to every `tabicl` method in a config. They
#: are still paired: the partition comes from the seed and the split.
TABICL_VARIANTS = ("thermo", "general")

#: Every rung the report knows about. k = 2 exists on D1 only.
RUNGS = (0, 2, 5)

#: Relabelled on load, so one column distinguishes them in the joined frame.
TABICL_METHOD = "tabicl_s34"


#: The k = 2 rung, added 2026-11-13, lives in its own runs so that re-running
#: it could not recompute the k = 0 and k = 5 numbers the S3.5 log quotes. It
#: is paired with them by construction -- `stream_key` drops k and `min_shot`
#: is 5 in both configs -- and `pairing()` measures that rather than assuming
#: it. D1 only: composition extrapolation needs a composition axis.
K2_PREFIX = "s35_rq3k2"
K2_DATASETS = ("d1",)


def runs() -> list[tuple[str, str, str | None, int | None]]:
    """``(run_name, dataset, variant, seed)``; variant is None for the frozen set."""
    out: list[tuple[str, str, str | None, int | None]] = [
        (f"{PREFIX}_{ds}", ds, None, None) for ds in DATASETS
    ]
    out += [
        (f"{PREFIX}_{v}_{ds}_s{seed}", ds, v, seed)
        for v in TABICL_VARIANTS
        for ds in DATASETS
        for seed in SEEDS
    ]
    out += [(f"{K2_PREFIX}_{ds}", ds, None, None) for ds in K2_DATASETS]
    out += [
        (f"{K2_PREFIX}_{v}_{ds}_s{seed}", ds, v, seed)
        for v in TABICL_VARIANTS
        for ds in K2_DATASETS
        for seed in SEEDS
    ]
    return out


def load() -> tuple[pd.DataFrame, list[dict]]:
    frames, configs, missing = [], [], []
    for run, ds, variant, _seed in runs():
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        config = json.loads((EVAL_DIR / run / "config.json").read_text())
        if config.get("max_systems") is not None:
            raise SystemExit(
                f"{run} ran with max_systems={config['max_systems']}, which "
                "shrinks the cross-system context. That is a smoke test."
            )
        frame = pd.read_parquet(path)
        frame["dataset"] = ds
        frame["run"] = run
        if variant is not None:
            # Both variants write the method as `tabicl_s34`; keep them apart.
            frame.loc[frame["method"] == TABICL_METHOD, "method"] = f"tabicl_{variant}"
        frames.append(frame)
        config["run"] = run
        configs.append(config)
    if not frames:
        raise SystemExit("no RQ3 results found; rsync results/eval/ back first.")
    if missing:
        # Refuse, do not warn. Run with only the k = 2 runs present, this
        # wrote every committed table from 7 of 28 runs -- three-seed,
        # three-rung tables replaced by a partial set of the same shape, which
        # a `git diff` catches only if someone looks. `report_learning_curves.py` and
        # `report_consistency.py` already raise here for the same reason.
        raise SystemExit(
            f"{len(missing)} of {len(runs())} runs absent, so every table "
            "would be written from a partial set:\n  "
            + "\n  ".join(missing)
            + "\nrsync the missing run directories back first."
        )
    joined = pd.concat(frames, ignore_index=True)
    # `constant` is scored in every run; keep one copy per cell. One frozen
    # run per prefix, not one overall: the k = 2 rung lives under its own
    # prefix, and keeping only `s35_rq3_{ds}` dropped its floor rows
    # entirely -- which made `pairing()`, whose instrument is `constant`,
    # report a two-rung ladder while three rungs were on disk.
    floor = joined["method"] == "constant"
    frozen_runs = {f"{pre}_{ds}" for pre in (PREFIX, K2_PREFIX) for ds in DATASETS}
    keep_floor = floor & joined["run"].isin(frozen_runs)
    return joined[~floor | keep_floor].reset_index(drop=True), configs


# -- the cutoff, recovered and then checked --------------------------------- #


def _task_for(axis: str, k: int) -> ConditionExtrapolationTask:
    kwargs = {"axis": axis, "k": k, "min_shot": 5}
    if axis == "T":
        kwargs["quantile"] = 0.5
    return ConditionExtrapolationTask(**kwargs)


def cutoffs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Replay each (dataset, axis, seed) cutoff and verify it against the data."""
    rows = []
    for ds, split in DATASETS.items():
        df = load_split(split)
        for axis in AXES_BY_DATASET[ds]:
            task = _task_for(axis, 0)
            for seed in SEEDS:
                rng = rng_for(seed, f"task/{task.stream_key}/{split}")
                base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
                if base.empty:
                    base = df
                train_ids, _held = task._partition(base, rng)
                train = base[base[schema.SYSTEM_ID].isin(train_ids)]
                cutoff = task._resolve_cutoff(train)

                got = predictions[
                    (predictions["dataset"] == ds)
                    & (predictions["task"].str.startswith(f"cond_{axis}_"))
                    & (predictions["seed"] == seed)
                ]
                column = "x1" if axis == "x" else "T_K"
                beyond = bool((got[column] > cutoff).all()) if len(got) else None
                rows.append(
                    {
                        "dataset": ds,
                        "axis": axis,
                        "seed": seed,
                        "cutoff": float(cutoff),
                        "n_query_rows": int(len(got)),
                        "every_query_row_beyond_cutoff": beyond,
                    }
                )
    return pd.DataFrame(rows)


def coverage(predictions: pd.DataFrame) -> pd.DataFrame:
    """How many systems each cell actually rests on."""
    out = (
        predictions.groupby(["dataset", "task", "seed"], sort=True)
        .agg(n_systems=("system_id", "nunique"), n_rows=("y_true", "size"),
             n_methods=("method", "nunique"))
        .reset_index()
    )
    return out


def pairing(predictions: pd.DataFrame) -> pd.DataFrame:
    """Do the rungs hold out the same systems? Every k delta is void if not.

    Covers whichever rungs are present, which since 2026-11-13 is k = 0, 2 and
    5 on D1 and the two ends elsewhere. The k = 2 rung is scored in a separate
    run, so this is the measurement that licenses comparing it with the other
    two rather than an assumption about `stream_key`.
    """
    rows = []
    base = predictions[predictions["method"] == "constant"]
    for (ds, seed), g in base.groupby(["dataset", "seed"], sort=True):
        for axis in AXES_BY_DATASET[ds]:
            per_k = {}
            for k in sorted(RUNGS):
                ids = set(g[g["task"] == f"cond_{axis}_pair_k{k}"]["system_id"])
                if ids:
                    per_k[k] = ids
            if not per_k:
                continue
            shared = set.intersection(*per_k.values())
            row = {"dataset": ds, "axis": axis, "seed": int(seed),
                   "n_rungs": len(per_k),
                   "rungs": "/".join(str(k) for k in sorted(per_k))}
            for k, ids in per_k.items():
                row[f"n_k{k}"] = len(ids)
            row["n_shared"] = len(shared)
            row["identical"] = all(ids == shared for ids in per_k.values())
            rows.append(row)
    return pd.DataFrame(rows)


# -- the result -------------------------------------------------------------- #


def accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    out = tables.accuracy_table(predictions)
    floor = (
        out[out["method"] == "constant"].set_index(["split", "task"])["mae_mean"].to_dict()
    )
    out["skill_vs_constant"] = [
        None if (s, t) not in floor else 1.0 - m / floor[(s, t)]
        for s, t, m in zip(out["split"], out["task"], out["mae_mean"], strict=True)
    ]
    return out.sort_values(["split", "task", "mae_mean"]).reset_index(drop=True)


def calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    out = tables.calibration_table(predictions)
    out["in_g4_band"] = out["coverage_90_mean"].between(0.80, 0.95)
    return out.sort_values(["split", "task", "method"]).reset_index(drop=True)


def kshot_delta(acc: pd.DataFrame) -> pd.DataFrame:
    """What target-system measurements buy, paired by construction.

    `mae_k0`, `mae_k5` and `delta` keep their names and values: the S3.5 log
    quotes them. `mae_k2` and `frac_realised_at_k2` were added 2026-11-13 and
    are blank wherever the middle rung was not run.

    **`frac_realised_at_k2` is the point of that rung.** F2 found that two
    measurements close 64-74% of the parity gap on D1 *by interpolation* --
    the shots are spread across composition and the query sits between them.
    Here every query row lies beyond the cutoff and the shots come from
    inside it. The fraction is unitless, so it survives the two regimes
    scoring different system populations, which they do: this run requires
    five in-region rows, S3.6's ladder requires sixteen rows in total.
    """
    rows = []
    for (split, method), g in acc.groupby(["split", "method"], sort=True):
        for axis in ("x", "T"):
            k0 = g[g["task"] == f"cond_{axis}_pair_k0"]
            k5 = g[g["task"] == f"cond_{axis}_pair_k5"]
            if k0.empty or k5.empty:
                continue
            k2 = g[g["task"] == f"cond_{axis}_pair_k2"]
            a, b = float(k0["mae_mean"].iloc[0]), float(k5["mae_mean"].iloc[0])
            mid = float(k2["mae_mean"].iloc[0]) if not k2.empty else None
            stds = [k0["mae_std"].iloc[0], k5["mae_std"].iloc[0]]
            if not k2.empty:
                stds.append(k2["mae_std"].iloc[0])
            row = {
                "split": split, "axis": axis, "method": method,
                "mae_k0": a, "mae_k2": mid, "mae_k5": b, "delta": b - a,
                "improves_with_k": b < a,
                "max_seed_std": float(max(stds)),
            }
            # The denominator has to be a real improvement, not a wobble.
            # `constant` moves 0.2989 -> 0.2972 between the ends and the
            # ratio comes out at 4.86; UNIFAC moves 0.005 and gets 0.90.
            # Requiring the k = 0 -> k = 5 gain to clear the seed scatter
            # drops exactly those two, which is the intent.
            row["frac_realised_at_k2"] = (
                (a - mid) / (a - b)
                if mid is not None and (a - b) > row["max_seed_std"]
                else None
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["delta_exceeds_seed_std"] = out["delta"].abs() > out["max_seed_std"]
    return out


def error_vs_distance(predictions: pd.DataFrame, cut: pd.DataFrame) -> pd.DataFrame:
    """Error against how far beyond the cutoff a query point lies.

    The same shape as RQ4's distance-versus-degradation, so the step tells one
    story. Distance is normalised per dataset and axis by the span actually
    available beyond the cutoff, because kelvin and mole fraction are not
    comparable and D2's temperature range is not D3's.
    """
    lookup = {(r.dataset, r.axis, r.seed): r.cutoff for r in cut.itertuples()}
    out = []
    for (ds, task, seed), g in predictions.groupby(["dataset", "task", "seed"], sort=True):
        axis = "x" if task.startswith("cond_x_") else "T"
        cutoff = lookup.get((ds, axis, int(seed)))
        if cutoff is None:
            continue
        column = "x1" if axis == "x" else "T_K"
        g = g.copy()
        raw = g[column].to_numpy(dtype=float) - cutoff
        span = float(np.nanmax(raw)) if np.isfinite(raw).any() else np.nan
        if not span or not np.isfinite(span):
            continue
        g["distance"] = raw / span          # 0 at the cutoff, 1 at the far edge
        g["abs_err"] = (g["pred_mean"] - g["y_true"]).abs()
        g["band"] = pd.cut(g["distance"], bins=[0, 0.25, 0.5, 0.75, 1.0],
                           include_lowest=True)
        part = (
            g.groupby(["method", "band"], observed=True)
            .agg(mae=("abs_err", "mean"), n_points=("abs_err", "size"))
            .reset_index()
        )
        part["dataset"], part["axis"], part["seed"] = ds, axis, int(seed)
        part["band"] = part["band"].astype(str)
        out.append(part)
    if not out:
        return pd.DataFrame()
    joined = pd.concat(out, ignore_index=True)
    return (
        joined.groupby(["dataset", "axis", "method", "band"], sort=True)
        .agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"),
             n_points=("n_points", "sum"), n_seeds=("mae", "size"))
        .reset_index()
    )


def availability() -> pd.DataFrame:
    """Systems a method refused, and why.

    UNIFAC needs group parameters; where a molecule has none it declines
    rather than guessing. Those systems leave its average, so its reported MAE
    is computed on the subset it can serve -- which is a favourable subset, and
    a comparison that does not say so is overstating it.
    """
    rows = []
    for run, ds, _variant, _seed in runs():
        path = EVAL_DIR / run / "unavailable.csv"
        if not path.exists() or path.stat().st_size <= 1:
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["dataset"] = ds
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["reason_class"] = out["reason"].str.split(":").str[0]
    return (
        out.groupby(["dataset", "method", "reason_class"], sort=True)
        .agg(n_cells=("system_id", "size"), n_systems=("system_id", "nunique"))
        .reset_index()
    )


def vs_unifac(acc: pd.DataFrame, cal: pd.DataFrame, avail: pd.DataFrame) -> pd.DataFrame:
    """Where each method belongs, as a table rather than an argument.

    The honest comparison needs four columns at once, because UNIFAC wins on
    one of them and loses on the rest: error without measurements, error with
    five, whether the interval responds to the data at all, and how many
    systems the method declined.
    """
    served = {
        (r.dataset, r.method): int(r.n_systems)
        for r in avail.itertuples()
    } if not avail.empty else {}

    rows = []
    for (split, method), g in acc.groupby(["split", "method"], sort=True):
        ds = next((d for d, s in DATASETS.items() if s == split), split)
        for axis in ("x", "T"):
            k0 = g[g["task"] == f"cond_{axis}_pair_k0"]
            k5 = g[g["task"] == f"cond_{axis}_pair_k5"]
            if k0.empty or k5.empty:
                continue
            c = cal[(cal["split"] == split)
                    & (cal["task"] == f"cond_{axis}_pair_k0")
                    & (cal["method"] == method)]
            rows.append({
                "dataset": ds,
                "axis": axis,
                "method": method,
                "mae_k0": float(k0["mae_mean"].iloc[0]),
                "mae_k5": float(k5["mae_mean"].iloc[0]),
                "uses_context": bool(
                    float(k5["mae_mean"].iloc[0]) < float(k0["mae_mean"].iloc[0]) - 1e-9
                ),
                "coverage_90_k0": float(c["coverage_90_mean"].iloc[0]) if len(c) else None,
                "interval_width_k0": float(c["interval_width_90_mean"].iloc[0]) if len(c) else None,
                "in_g4_band_k0": bool(c["in_g4_band"].iloc[0]) if len(c) else None,
                "n_systems_declined": served.get((ds, method), 0),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Does this method's interval respond to the task at all? A width that is
    # the same number in every cell is a hand-set sigma, not a calibration.
    #
    # Measured as a relative spread, **not** `nunique()`: UNIFAC's widths agree
    # to four decimals and differ in the last float bit, so counting distinct
    # values called a constant interval adaptive.
    span = out.groupby("method")["interval_width_k0"].agg(["min", "max"])
    rel = (span["max"] - span["min"]) / span["max"].where(span["max"] > 0)
    out["interval_width_rel_spread"] = out["method"].map(rel).round(6)
    out["interval_adapts"] = out["method"].map(rel > 0.01)
    return out.sort_values(["dataset", "axis", "mae_k5"]).reset_index(drop=True)


def main() -> None:
    predictions, configs = load()
    print(f"loaded {len(predictions):,} rows from {predictions['run'].nunique()} runs")

    cut = cutoffs(predictions)
    acc = accuracy(predictions)
    frames = {
        "coverage": coverage(predictions),
        "cutoffs": cut,
        "pairing": pairing(predictions),
        "accuracy": acc,
        "calibration": calibration(predictions),
        "kshot_delta": kshot_delta(acc),
        "error_vs_distance": error_vs_distance(predictions, cut),
    }
    frames["availability"] = availability()
    frames["vs_unifac"] = vs_unifac(acc, frames["calibration"], frames["availability"])

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if frame.empty:
            print(f"  [empty] {PREFIX}_{name}.csv not written")
            continue
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    bad = cut[cut["every_query_row_beyond_cutoff"] == False]  # noqa: E712
    if len(bad):
        print("\nGUARD FAILED: the replayed cutoff does not bound the query rows.")
        print(bad.to_string(index=False))
    pair = frames["pairing"]
    if len(pair) and not pair["identical"].all():
        print("\nGUARD FAILED: k=0 and k=5 queried different systems.")
        print(pair[~pair["identical"]].to_string(index=False))


if __name__ == "__main__":
    main()
