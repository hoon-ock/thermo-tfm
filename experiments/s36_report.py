"""S3.6 (RQ5): does the proposal beat current practice at k = 0, 1, 2, 5, 10?

    python experiments/s36_report.py

RQ5 as the plan poses it: *"With k = 0, 1, 2, 5, 10 measurements on the target
system, does it beat current practice (UNIFAC -> NRTL fitted to k points)?"*
Stage 1 answered it for one toy architecture in Framing A -- no below k ~ 10 --
and left it open for production models cross-system. This closes that.

Three things decide whether the answer means anything, and each gets a table
before any headline appears.

**1. The ladder has to be paired.** `CrossSystemTask` defaults to "eligible if
the system has more rows than k", so a larger k admits fewer systems and the
cap then samples a different set. Measured on these splits, k = 0 and k = 10
share **1 of 50** query systems on D1 and 27 of 50 on D2, while S2.6 measured
the MAE movement from a partition change alone at **0.045** -- the size of the
effect being looked for. The runs set `min_rows`, which fixes the floor across
the ladder; `s36_pairing.csv` checks that it worked, per (dataset, seed), and
this script **refuses to write a learning curve if it did not**. A ladder whose
rungs rest on different mixtures is not a learning curve.

**2. Coverage differs by a factor of three between datasets.** Measured on
these runs, D2 scores **50** systems per seed, D1 scores 14-23 and D3 34-42,
and D1/D3 stop at k = 5. A cell from 14 systems and a cell from 50 are not the
same evidence, and `s36_coverage.csv` says which is which first.

D2's 50 is the `n_query_systems` **cap** biting, not its eligible pool, which
is larger (the configs pre-measured 62-77) and is *not* recorded in any S3.6
artifact: the saved predictions carry no eligibility column, so `coverage()`
reports systems **scored**. On D1 and D3 the cap does not bind, so there the
two are the same number. Do not read D2's 50 as "50 of 50".

**3. "Practice" is two methods, and one of them is undefined at k = 0.**
UNIFAC needs no measurements and cannot use them -- S3.5 measured its k = 0 to
k = 5 delta at exactly +0.000 in every cell. `nrtl_fit_target` is the other
half and has nothing to fit at k = 0, where it refuses; the refusals are
counted in `s36_unavailable.csv` so that column reads as undefined by
construction rather than missing. The comparison therefore takes practice to be
**whichever half is better at that k**, which is the strongest form of the
baseline and the one a practitioner would actually get.

The statistic. Per-system MAE, median over systems, then mean +/- std over
seeds -- `median_mae`. A pooled row-weighted MAE is carried alongside as
`pooled_mae` for continuity with S2.4 and S3.5, but the headline is the median:
D2 systems range from 16 to several hundred rows, and pooling lets the largest
few decide the comparison. This is the distinction that produced three recorded
errors in this project when it was got wrong.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36"

DATASETS = {"d1": "d1_brouwer", "d2": "d2_thermoml", "d3": "d3_ilthermo"}
SEEDS = (0, 1, 2)

#: The ladder, per dataset. D1 and D3 stop at 5: reaching 10 needs systems with
#: more than 15 rows and only 190 of 6,416 (D1) and 382 of 8,881 (D3) have
#: them, which leaves 8-16 held-out systems per seed -- less evidence than the
#: seed scatter it would be read against.
KS = {"d1": (0, 1, 2, 5), "d2": (0, 1, 2, 5, 10), "d3": (0, 1, 2, 5)}

#: Current practice, as plan Section 2's RQ5 names it. `unifac` is the k = 0
#: half; `nrtl_fit_target` takes over once measurements exist.
PRACTICE = ("unifac", "nrtl_fit_target")

#: The project's own proposals, at two scales.
PROPOSED = ("tabicl_thermo", "fb_three")

#: Scored in separate runs because `--model-path` rewrites every tabicl-typed
#: method in a config. Still paired: the partition comes from the seed.
VARIANTS = ("thermo", "general")
VARIANT_METHOD = "tabicl_s34"


# -- loading ---------------------------------------------------------------- #


def runs() -> list[tuple[str, str, int, str | None]]:
    """``(run_name, dataset, seed, variant)``; variant is None for the base pass."""
    out = [(f"{PREFIX}_base_{ds}_s{s}", ds, s, None) for ds in DATASETS for s in SEEDS]
    out += [
        (f"{PREFIX}_s34_{v}_{ds}_s{s}", ds, s, v)
        for v in VARIANTS
        for ds in DATASETS
        for s in SEEDS
    ]
    return out


def load() -> tuple[pd.DataFrame, pd.DataFrame, list[dict], pd.DataFrame]:
    """``(predictions, refusals, configs, all_rows)``, joined across every run.

    `all_rows` keeps `constant` from all three passes, which `predictions`
    deduplicates. The pairing check needs those duplicates: `constant` in each
    pass is the instrument that shows whether the passes saw the same systems.
    """
    frames, refused, configs, missing = [], [], [], []
    for run, ds, seed, variant in runs():
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        config = json.loads((EVAL_DIR / run / "config.json").read_text())
        if config.get("max_systems") is not None:
            raise SystemExit(
                f"{run} ran with max_systems={config['max_systems']}, which caps "
                "the split before the hold-out and shrinks the context. That is "
                "a smoke test, not a result."
            )
        frame = pd.read_parquet(path)
        frame["dataset"], frame["run"] = ds, run
        if variant is not None:
            # Both variants write `tabicl_s34`; keep them apart.
            frame.loc[frame["method"] == VARIANT_METHOD, "method"] = f"tabicl_{variant}"
        frames.append(frame)

        # `unavailable.csv`, not parquet -- s14_eval.py writes this one as CSV.
        # It is empty-but-present when nothing was declined, which pandas reads
        # as an EmptyDataError rather than an empty frame.
        u = EVAL_DIR / run / "unavailable.csv"
        if u.exists() and u.stat().st_size > 1:
            du = pd.read_csv(u)
            if len(du):
                du["dataset"], du["run"] = ds, run
                refused.append(du)
        config["run"] = run
        configs.append(config)

    if not frames:
        raise SystemExit("no S3.6 results found; rsync results/eval/ back first.")
    if missing:
        print(f"WARNING: {len(missing)} of {len(runs())} runs absent: {', '.join(missing)}")

    joined = pd.concat(frames, ignore_index=True)
    joined["k"] = joined["task"].str.extract(r"_k(\d+)$", expand=False).astype(int)
    # `constant` rides in all three passes as the pairing check's instrument;
    # keep one copy per cell for the tables.
    floor = joined["method"] == "constant"
    keep = floor & joined["run"].str.contains("_base_")
    predictions = joined[~floor | keep].reset_index(drop=True)
    refusals = (
        pd.concat(refused, ignore_index=True) if refused else pd.DataFrame()
    )
    return predictions, refusals, configs, joined


# -- the guards, before anything else --------------------------------------- #


def coverage(predictions: pd.DataFrame) -> pd.DataFrame:
    """How many systems and rows each cell rests on."""
    out = (
        predictions.groupby(["dataset", "k", "seed"], sort=True)
        .agg(
            n_systems=("system_id", "nunique"),
            n_query_rows=("y_true", "size"),
            n_methods=("method", "nunique"),
        )
        .reset_index()
    )
    # What the task itself reported, which is the honest denominator: the cap
    # can bite below the eligible count, and a reader must not read
    # "70 systems" as "70 of 70".
    meta = (
        predictions.groupby(["dataset", "k", "seed"], sort=True)
        .agg(
            n_systems_held_out=("n_systems_held_out", "max"),
            n_systems_eligible=("n_systems_eligible_for_k", "max"),
        )
        .reset_index()
        if "n_systems_held_out" in predictions.columns
        else None
    )
    return out if meta is None else out.merge(meta, on=["dataset", "k", "seed"])


def pairing(all_rows: pd.DataFrame) -> pd.DataFrame:
    """Two things at once, both fatal if broken.

    ``ladder_identical``  within one pass, do all k rungs query the same
                          systems? This is what `min_rows` buys and what makes
                          a k-curve a curve rather than five samples.
    ``passes_identical``  do the base and the two S3.4 passes query the same
                          systems at that k? This is what lets the proposal's
                          curve be read against practice's.

    `constant` is the instrument: it is deterministic given a query set, so it
    is present in every pass at every k and nothing about it can differ except
    the sample.
    """
    rows = []
    base = all_rows[all_rows["method"] == "constant"]
    for (ds, seed), g in base.groupby(["dataset", "seed"], sort=True):
        by_k_pass = {
            (int(k), run): set(h["system_id"])
            for (k, run), h in g.groupby(["k", "run"], sort=True)
        }
        ks = sorted({k for k, _ in by_k_pass})
        passes = sorted({r for _, r in by_k_pass})
        for k in ks:
            at_k = [by_k_pass[(k, p)] for p in passes if (k, p) in by_k_pass]
            rows.append(
                {
                    "dataset": ds,
                    "seed": int(seed),
                    "k": k,
                    "n_passes": len(at_k),
                    "n_systems": len(at_k[0]) if at_k else 0,
                    "passes_identical": bool(at_k) and all(s == at_k[0] for s in at_k),
                }
            )
        # The ladder, judged on the base pass alone so a missing S3.4 run
        # cannot mask it.
        base_pass = next((p for p in passes if "_base_" in p), None)
        sets = [by_k_pass[(k, base_pass)] for k in ks if (k, base_pass) in by_k_pass]
        identical = bool(sets) and all(s == sets[0] for s in sets)
        for r in rows:
            if r["dataset"] == ds and r["seed"] == seed:
                r["ladder_identical"] = identical
                r["ladder_n_shared"] = len(set.intersection(*sets)) if sets else 0
    return pd.DataFrame(rows)


def refusals_table(predictions: pd.DataFrame, refusals: pd.DataFrame) -> pd.DataFrame:
    """Which (method, k) cells a method declined, and why.

    `nrtl_fit_target` at k = 0 is the designed case and must appear here rather
    than as a silent gap: there are no measurements on the target system, so
    there is nothing to fit, and UNIFAC is the k = 0 half of practice. UNIFAC's
    own declines -- no group parameters for a component -- are the other
    population, and S3.5 recorded 8 systems on D2 and 86 on D3.
    """
    served = (
        predictions.groupby(["dataset", "k", "method"], sort=True)["system_id"]
        .nunique()
        .rename("n_systems_served")
        .reset_index()
    )
    if refusals.empty:
        served["n_cells_declined"] = 0
        served["example_reason"] = ""
        return served
    r = refusals.copy()
    r["k"] = r["task"].str.extract(r"_k(\d+)$", expand=False).astype(int)
    agg = (
        r.groupby(["dataset", "k", "method"], sort=True)
        .agg(
            n_cells_declined=("system_id", "size"),
            n_systems_declined=("system_id", "nunique"),
            example_reason=("reason", "first"),
        )
        .reset_index()
    )
    return served.merge(agg, on=["dataset", "k", "method"], how="outer").fillna(
        {"n_systems_served": 0, "n_cells_declined": 0, "example_reason": ""}
    )


# -- the learning curve ----------------------------------------------------- #


def _per_seed(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, k, method, seed): the median-over-systems MAE and friends.

    The median over systems is the headline statistic. D2 systems carry 16 to
    several hundred query rows, so a row-weighted pool lets the largest few
    decide every comparison -- the error recorded three times in this project's
    working rules. `pooled_mae` is kept beside it for continuity with S2.4 and
    S3.5, which reported pooled.
    """
    rows = []
    group = ["dataset", "k", "method", "seed"]
    for keys, g in predictions.groupby(group, sort=True):
        per_system = g.groupby("system_id").apply(
            lambda h: pd.Series(
                {
                    "mae": float(np.mean(np.abs(h["y_true"] - h["pred_mean"]))),
                    "coverage_90": float(
                        np.mean(
                            (h["y_true"] >= h["pred_lo90"])
                            & (h["y_true"] <= h["pred_hi90"])
                        )
                    ),
                    "interval_width_90": float(
                        np.mean(h["pred_hi90"] - h["pred_lo90"])
                    ),
                }
            ),
            include_groups=False,
        )
        rows.append(
            {
                **dict(zip(group, keys, strict=True)),
                "n_systems": int(len(per_system)),
                "n_query_rows": int(len(g)),
                "median_mae": float(per_system["mae"].median()),
                "pooled_mae": float(np.mean(np.abs(g["y_true"] - g["pred_mean"]))),
                "median_coverage_90": float(per_system["coverage_90"].median()),
                "median_interval_width_90": float(
                    per_system["interval_width_90"].median()
                ),
                "nll": float(-np.mean(g["log_prob"])),
            }
        )
    return pd.DataFrame(rows)


def learning_curve(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std over seeds of every per-seed statistic."""
    metrics = [
        "median_mae",
        "pooled_mae",
        "median_coverage_90",
        "median_interval_width_90",
        "nll",
    ]
    agg = {m: ["mean", "std"] for m in metrics}
    agg["n_systems"] = ["mean"]
    out = per_seed.groupby(["dataset", "k", "method"], sort=True).agg(agg)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = per_seed.groupby(["dataset", "k", "method"], sort=True).size()
    return out.reset_index().rename(columns={"n_systems_mean": "n_systems"})


def vs_practice(curve: pd.DataFrame) -> pd.DataFrame:
    """The RQ5 answer: best proposal against the better half of practice.

    "Practice" is the **minimum** of UNIFAC and the k-point NRTL fit at that k,
    not an average and not one of them -- a practitioner uses whichever works,
    and taking the better of the two is the strongest form of the baseline. At
    k = 0 only UNIFAC is defined, which is the point.

    `clears_seed_scatter` is the honesty column. A gap smaller than the seed
    std of either side is not a result; S2.6 measured 0.045 of MAE movement
    from the partition alone, so this project's own data says a bare sign is
    not enough.
    """
    rows = []
    for (ds, k), g in curve.groupby(["dataset", "k"], sort=True):
        by = g.set_index("method")
        prac = [m for m in PRACTICE if m in by.index]
        if not prac:
            continue
        best_prac = min(prac, key=lambda m: by.loc[m, "median_mae_mean"])
        others = [m for m in by.index if m not in PRACTICE and m != "constant"]
        for method in sorted(others):
            delta = by.loc[method, "median_mae_mean"] - by.loc[best_prac, "median_mae_mean"]
            scatter = max(
                float(by.loc[method, "median_mae_std"] or 0.0),
                float(by.loc[best_prac, "median_mae_std"] or 0.0),
            )
            rows.append(
                {
                    "dataset": ds,
                    "k": int(k),
                    "method": method,
                    "practice": best_prac,
                    "practice_median_mae": float(by.loc[best_prac, "median_mae_mean"]),
                    "method_median_mae": float(by.loc[method, "median_mae_mean"]),
                    "delta": float(delta),
                    "beats_practice": bool(delta < 0),
                    "seed_scatter": scatter,
                    "clears_seed_scatter": bool(abs(delta) > scatter),
                    "n_systems": float(by.loc[method, "n_systems"]),
                }
            )
    return pd.DataFrame(rows)


def crossover(versus: pd.DataFrame) -> pd.DataFrame:
    """The smallest k from which a method beats practice and never loses again.

    Stage 1's `crossover_k` rule, kept so the two are comparable: a single win
    at one k followed by a loss is noise, not a crossover. ``None`` means the
    method never gets there inside the ladder this dataset supports.
    """
    rows = []
    for (ds, method), g in versus.groupby(["dataset", "method"], sort=True):
        g = g.sort_values("k")
        ks = g["k"].tolist()
        wins = g["beats_practice"].tolist()
        clears = g["clears_seed_scatter"].tolist()
        first = next(
            (ks[i] for i in range(len(ks)) if all(wins[i:])),
            None,
        )
        first_clear = next(
            (
                ks[i]
                for i in range(len(ks))
                if all(wins[i:]) and all(c for c in clears[i:])
            ),
            None,
        )
        rows.append(
            {
                "dataset": ds,
                "method": method,
                "crossover_k": first,
                "crossover_k_clearing_scatter": first_clear,
                "k_max_tested": max(ks),
            }
        )
    return pd.DataFrame(rows)


def headline(versus: pd.DataFrame, cross: pd.DataFrame) -> pd.DataFrame:
    """One row per method: how often it beat practice, and how often beyond noise.

    The counts the write-up quotes live here rather than being tallied by hand,
    which is this project's rule and the fix for three recorded errors.

    `n_cells` differs between methods only through where practice exists at
    all. D3 has no k = 0 row: UNIFAC resolves none of its 104 ionic-liquid
    systems and `nrtl_fit_target` has nothing to fit, so practice there is
    undefined by construction rather than merely bad.

    **`n_beats_clearing_scatter` is the column to read.** A bare sign is not a
    result -- S2.6 measured 0.045 of MAE movement from the partition alone.
    """
    rows = []
    for method, g in versus.groupby("method", sort=True):
        c = cross[cross["method"] == method]
        beats = g["beats_practice"].astype(bool)
        clears = g["clears_seed_scatter"].astype(bool)
        rows.append(
            {
                "method": method,
                "role": "proposed" if method in PROPOSED else "reference",
                "n_cells": int(len(g)),
                "n_beats_practice": int(beats.sum()),
                "n_beats_clearing_scatter": int((beats & clears).sum()),
                "n_datasets": int(c["dataset"].nunique()),
                "n_datasets_with_crossover": int(c["crossover_k"].notna().sum()),
                "n_datasets_with_crossover_clearing": int(
                    c["crossover_k_clearing_scatter"].notna().sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def variant_contrast(curve: pd.DataFrame) -> pd.DataFrame:
    """The three TabICL columns side by side: frozen, control, thermodynamic.

    This is the project's own question in one table. The two continued-
    pretrained variants differ from each other only in prior content, and from
    `tabicl` only in having been trained further at all -- so the three-way gap
    separates *the prior* from *more training* from *the released model*.
    S3.4 established the first two on its own hold-outs; this reads the same
    contrast off the k ladder, where practice is also in the frame.
    """
    trio_names = ("tabicl", "tabicl_general", "tabicl_thermo")
    rows = []
    for (ds, k), g in curve.groupby(["dataset", "k"], sort=True):
        by = g.set_index("method")["median_mae_mean"]
        if any(n not in by.index or pd.isna(by[n]) for n in trio_names):
            continue
        trio = {n: float(by[n]) for n in trio_names}
        worst = max(trio, key=lambda n: trio[n])
        rows.append(
            {
                "dataset": ds,
                "k": int(k),
                "tabicl_frozen": trio["tabicl"],
                "tabicl_general": trio["tabicl_general"],
                "tabicl_thermo": trio["tabicl_thermo"],
                "thermo_minus_frozen": trio["tabicl_thermo"] - trio["tabicl"],
                "thermo_minus_general": trio["tabicl_thermo"] - trio["tabicl_general"],
                # The control against the released model, which prices the
                # *recipe* rather than the prior: both variants took the same
                # 2,000 steps at batch 32 from the same checkpoint, and only
                # this column says whether taking them cost anything at all.
                "general_minus_frozen": trio["tabicl_general"] - trio["tabicl"],
                "control_is_behind_frozen": bool(
                    trio["tabicl_general"] > trio["tabicl"]
                ),
                "worst_of_three": worst,
                "thermo_is_worst": bool(worst == "tabicl_thermo"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    predictions, refusals, configs, all_rows = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    pair = pairing(all_rows)
    cov = coverage(predictions)
    pair.to_csv(TABLE_DIR / f"{PREFIX}_pairing.csv", index=False)
    cov.to_csv(TABLE_DIR / f"{PREFIX}_coverage.csv", index=False)
    refusals_table(predictions, refusals).to_csv(
        TABLE_DIR / f"{PREFIX}_unavailable.csv", index=False
    )

    print("-- pairing")
    bad_ladder = pair[~pair["ladder_identical"].astype(bool)]
    bad_pass = pair[~pair["passes_identical"].astype(bool)]
    print(
        f"  ladder identical across k: {len(pair) - len(bad_ladder)}/{len(pair)} cells; "
        f"passes identical at k: {len(pair) - len(bad_pass)}/{len(pair)}"
    )
    if len(bad_ladder):
        # Refuse rather than report. A ladder whose rungs rest on different
        # mixtures measures the partition, and S2.6 measured that at 0.045 --
        # the size of the k effect itself.
        print(bad_ladder.to_string(index=False))
        raise SystemExit(
            "the k ladder is not paired: the rungs above rest on different "
            "systems, so a learning curve built from them would measure the "
            "partition rather than k. Check `min_rows` in the configs."
        )
    if len(bad_pass):
        print(bad_pass.to_string(index=False))
        raise SystemExit(
            "the base and S3.4 passes queried different systems, so the "
            "proposal's curve cannot be read against practice's."
        )

    print("\n-- coverage (systems per seed)")
    for ds, g in cov.groupby("dataset"):
        print(
            f"  {ds}: k {sorted(g['k'].unique())} -> "
            f"{g['n_systems'].min()}-{g['n_systems'].max()} systems per seed"
        )

    per_seed = _per_seed(predictions)
    per_seed.to_csv(TABLE_DIR / f"{PREFIX}_per_seed.csv", index=False)
    curve = learning_curve(per_seed)
    curve.to_csv(TABLE_DIR / f"{PREFIX}_learning_curve.csv", index=False)

    versus = vs_practice(curve)
    versus.to_csv(TABLE_DIR / f"{PREFIX}_vs_practice.csv", index=False)
    cross = crossover(versus)
    cross.to_csv(TABLE_DIR / f"{PREFIX}_crossover.csv", index=False)
    head = headline(versus, cross)
    head.to_csv(TABLE_DIR / f"{PREFIX}_headline.csv", index=False)
    trio = variant_contrast(curve)
    trio.to_csv(TABLE_DIR / f"{PREFIX}_variant_contrast.csv", index=False)

    print("\n-- median MAE, D2")
    d2 = curve[curve["dataset"] == "d2"].pivot_table(
        index="method", columns="k", values="median_mae_mean"
    )
    print(d2.round(4).to_string())

    print("\n-- crossover against practice")
    print(cross.to_string(index=False))

    print("\n-- headline: cells beaten, out of cells where practice exists")
    print(head.to_string(index=False))

    print("\n-- the three TabICL columns (median MAE)")
    print(trio.to_string(index=False))

    print(f"\nwrote 9 tables to {TABLE_DIR}")
    print(f"configs read: {len(configs)}")


if __name__ == "__main__":
    main()
