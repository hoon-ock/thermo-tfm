"""S3.6 (RQ5): does the proposal beat current practice at k = 0, 1, 2, 5, 10?

    python experiments/report_learning_curves.py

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

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.reports import tables
from thermotfm.reports.figures import (FIGURE_DIR, PAPER_FIGURE_DIR,
                                       PAPER_TABLE_DIR, PARITY_FIGURE_DIR,
                                       PARITY_TABLE_DIR, _color, _style,
                                       parity_name)

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36"

DATASETS = {"d1": "d1_brouwer", "d2": "d2_thermoml", "d3": "d3_ilthermo"}
SEEDS = (0, 1, 2)

#: The ladder, per dataset. D1 and D3 stop at 5: reaching 10 needs systems with
#: more than 15 rows, and only **94 of 6,416** (D1) and **96 of 8,881** (D3)
#: have them, which leaves 8-16 held-out systems per seed -- less evidence than
#: the seed scatter it would be read against.
#:
#: **Corrected 2026-11-11.** This note, and the configs it came from, read
#: "190 of 6,416 and 382 of 8,881". Those are the counts above **10** rows --
#: the eligible pool for the ladder as actually run, where `min_rows` is 10 --
#: not the counts above 15 that k = 10 would need. The sentence attached the
#: right conclusion to the wrong threshold; measured, the k = 10 pool is
#: roughly half again smaller, so the decision is better supported than it was
#: written. `s36_ladder_eligibility.csv` now carries both columns.
KS = {"d1": (0, 1, 2, 5), "d2": (0, 1, 2, 5, 10), "d3": (0, 1, 2, 5)}

#: Rows a system needs for the k = 10 rung: k plus the query rows every rung
#: keeps, which is the `min_rows` D2 sets.
K10_MIN_ROWS = 15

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

        # `unavailable.csv`, not parquet -- run_inference.py writes this one as CSV.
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
        # Refuse rather than warn, for the reason report_consistency.py records: the
        # tables here are committed artifacts over 27 cells, and writing them
        # from a subset replaces three-seed statistics with fewer, silently.
        raise SystemExit(
            f"{len(missing)} of {len(runs())} runs are absent, so these tables "
            "would describe a subset while being named for the full sweep. "
            "rsync results/eval/ back first.\n"
            f"  missing: {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}"
        )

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


def ladder_eligibility() -> pd.DataFrame:
    """Why D1 and D3 stop at k = 5, measured from the frozen splits.

    Eligibility is "more rows than the floor", and the floor is `min_rows`.
    Two floors matter: the one the ladder actually ran at, and the 15 that
    k = 10 would require. The gap between them is the whole argument for
    stopping, and it was previously asserted in a config comment with the two
    numbers swapped -- so it is measured here instead, from the same frozen
    splits the runs used.
    """
    rows = []
    for ds, split in DATASETS.items():
        try:
            d = load_split(split)
        except FileNotFoundError:
            continue
        sizes = d.groupby(schema.SYSTEM_ID).size()
        floor = max(KS[ds]) + 5
        rows.append(
            {
                "dataset": ds,
                "split": split,
                "n_systems": int(len(sizes)),
                "k_max_run": int(max(KS[ds])),
                "min_rows_run": int(floor),
                "n_eligible_at_min_rows_run": int((sizes > floor).sum()),
                "min_rows_for_k10": K10_MIN_ROWS,
                "n_eligible_for_k10": int((sizes > K10_MIN_ROWS).sum()),
                "median_rows_per_system": int(sizes.median()),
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


# -- figures ---------------------------------------------------------------- #
#
# Step-specific plots live here rather than in `thermotfm.reports.figures`,
# which is the convention S3.4 set: the shared module carries the palette and
# the reusable shapes, a step carries the one picture that answers its own
# question.


DATASET_LABEL = {
    "d1": "D1 — infinite dilution (Brouwer)",
    "d2": "D2 — binary VLE (ThermoML)",
    "d3": "D3 — ionic liquids (ILThermo)",
}

#: Which half of practice is active, drawn as its own marker so the switch is
#: visible rather than inferred.
PRACTICE_MARKER = {"unifac": "+", "nrtl_fit_target": "X"}


def _save_fig(fig, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


#: F2's columns. The four released models, the parametric baseline a
#: practitioner would fit to the k points, and UNIFAC as the no-context
#: control. Ordered released-then-baselines so the eye reads the models first.
PAPER_PARITY_METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt",
                        "unifac", "nrtl_fit_target")

#: The two rungs F2 contrasts, and the split. D2 because it is the only
#: dataset with a composition axis, which is what a parity plot of ln gamma
#: against measurement is about.
PAPER_PARITY_TASKS = ("xsys_pair_k0", "xsys_pair_k2", "xsys_pair_k5")

#: The rungs the cross-dataset table reports. The two ends plus the middle,
#: i.e. the same rungs the grids draw, so the two can be read against each
#: other without a reader having to match rung sets.
PAPER_TABLE_TASKS = PAPER_PARITY_TASKS
PAPER_PARITY_SPLIT = "d2_thermoml"

#: Panel order for the summary axis, which covers all three datasets.
PAPER_SPLIT_ORDER = ("d1_brouwer", "d2_thermoml", "d3_ilthermo")


def _short_dataset(split: str) -> str:
    """``d2_thermoml`` -> ``D2``. `DATASET_LABEL` keys on the short id."""
    return split.split("_", 1)[0].upper()


def shrinkage(predictions: pd.DataFrame) -> pd.DataFrame:
    """Parity slopes on the paired ladder. One shared statistic -- see
    :func:`thermotfm.reports.tables.shrinkage_table`."""
    return tables.shrinkage_table(predictions, DATASET_LABEL)


#: Row order for the cross-dataset parity table: the released models first,
#: then this project's own two proposals, then the baselines. Grouped rather
#: than alphabetical because the table's content is a comparison between those
#: three groups.
PARITY_TABLE_METHODS = (
    "tabpfn", "tabicl", "causilo", "tabdpt",
    "tabicl_thermo", "tabicl_general", "fb_three",
    "unifac", "nrtl_fit_target", "xgboost", "constant",
)

#: What each row is, so the table does not need a legend.
PARITY_TABLE_GROUP = {
    "tabpfn": "released TFM", "tabicl": "released TFM",
    "causilo": "released TFM", "tabdpt": "released TFM",
    "tabicl_thermo": "ours: thermodynamic prior",
    "tabicl_general": "ours: matched control",
    "fb_three": "ours: toy TFM",
    "unifac": "practice", "nrtl_fit_target": "practice",
    "xgboost": "baseline", "constant": "baseline",
}


def parity_table(shrink: pd.DataFrame) -> pd.DataFrame:
    """Slope and R-squared for every method on D1, D2 and D3, at every rung.

    This replaces F2's lower panel (user, 2026-11-13). The panel could show
    one number per (method, dataset, rung) and had room for two rungs; a
    table shows **slope and R-squared together**, which is the pair the
    figure's own caption says must be read together -- a slope below 1 can be
    narrow predictions or noisy ones, and only the two side by side separate
    them.

    Long form, one row per (dataset, method, k). `to_markdown` renders the
    reading version; this is the one tests check against `s36_shrinkage.csv`.
    """
    rows = []
    for split in PAPER_SPLIT_ORDER:
        for method in PARITY_TABLE_METHODS:
            for task in PAPER_TABLE_TASKS:
                r = shrink[(shrink["split"] == split)
                           & (shrink["task"] == task)
                           & (shrink["method"] == method)]
                if not len(r):
                    continue
                rows.append({
                    "dataset": _short_dataset(split),
                    "split": split,
                    "group": PARITY_TABLE_GROUP.get(method, ""),
                    "method": method,
                    "k": int(task.rsplit("_k", 1)[-1]),
                    "slope": float(r["slope"].iloc[0]),
                    "r2": float(r["r2"].iloc[0]),
                    "dispersion_ratio": float(r["dispersion_ratio"].iloc[0]),
                    "n_rows": int(r["n_rows"].iloc[0]),
                })
    return pd.DataFrame(rows)


def parity_table_markdown(table: pd.DataFrame) -> str:
    """One block per rung; rows are methods, columns the three datasets.

    Cells are ``slope / R2``. A method absent from a dataset shows ``--``,
    which on D3 is UNIFAC declining every ionic liquid and at k = 0 is the
    k-point NRTL fit having nothing to fit -- both facts, not gaps.
    """
    out = ["# Parity slope and R-squared by dataset",
           "",
           "Predicted ln gamma regressed on measured ln gamma, per "
           "(dataset, method, k). Cells are `slope / R2`.",
           "Slope is how far the prediction moves when the truth moves; "
           "R-squared is how tightly it tracks. A slope",
           "below 1 can mean narrow predictions or noisy ones, so the two "
           "are only meaningful together.",
           "",
           "The clearest case is `nrtl_fit_target` on D2 at k = 2: slope "
           "0.79 reads as a respectable fit, and R2 0.18 says the panel is "
           "almost all scatter.",
           "Two parameters on two points. Slope alone would have passed it.",
           "",
           "`--` is UNIFAC on D3, which declines every ionic liquid. "
           "`nrtl_fit_target` has no k = 0 row at all, because a fit to the "
           "target's own",
           "points does not exist before there are any. Regenerate with "
           "`python experiments/report_learning_curves.py`.",
           ""]
    datasets = [d for d in table["dataset"].unique()]
    for k in sorted(table["k"].unique()):
        sub = table[table["k"] == k]
        out.append(f"## k = {k}" + (" measurements of the target mixture"
                                    if k else " (no measurement)"))
        out.append("")
        out.append("| method | what it is | " + " | ".join(datasets) + " |")
        out.append("|---|---|" + "---|" * len(datasets))
        for method in PARITY_TABLE_METHODS:
            r = sub[sub["method"] == method]
            if not len(r):
                continue
            cells = []
            for d in datasets:
                cell = r[r["dataset"] == d]
                cells.append(
                    f"{cell['slope'].iloc[0]:.2f} / {cell['r2'].iloc[0]:.2f}"
                    if len(cell) else "--"
                )
            group = PARITY_TABLE_GROUP.get(method, "")
            out.append(f"| `{method}` | {group} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


#: The random-shot twin of the D2 ladder. Separate run so that adding it
#: could not disturb the committed ladder tables; it is paired with them by
#: construction, which `shot_placement()` checks rather than assumes.
RANDOM_SHOT_RUNS = {"d1_brouwer": "s36r_d1", "d2_thermoml": "s36r_d2",
                    "d3_ilthermo": "s36r_d3"}
RANDOM_SHOT_RUN = RANDOM_SHOT_RUNS["d2_thermoml"]


def shot_placement(predictions: pd.DataFrame) -> pd.DataFrame:
    """T2: what F2's headline costs when the k measurements are not placed well.

    `_spread_positions` samples the k shots evenly over the system's
    condition range. That is the best case: with the shots spread, a query
    between them is interpolation, so "two measurements close 64-74% of the
    distance to parity" is conditioned on the two points being well chosen.
    Someone holding two measurements they did not choose has no such
    guarantee, and this is the same ladder with the shots drawn uniformly.

    Returns one row per (method, k) carrying slope, R-squared and pooled MAE
    under both rules, plus `gap_closed_*` -- the share of the distance from
    the k = 0 slope to parity that the rung closes, which is the statistic
    F2's title prints.
    """
    rdir = EVAL_DIR / RANDOM_SHOT_RUN / "predictions.parquet"
    if not rdir.exists():
        return pd.DataFrame()
    rand = pd.read_parquet(rdir)
    base = predictions[predictions["split"] == PAPER_PARITY_SPLIT]

    # Paired or the comparison is void: the rule is in the task name and not
    # in `stream_key`, so both runs must hold out the same systems.
    for k in (2, 5):
        for seed in sorted(base["seed"].unique()):
            a = set(base[(base["task"] == f"xsys_pair_k{k}")
                         & (base["seed"] == seed)]["system_id"])
            b = set(rand[(rand["task"] == f"xsys_pair_k{k}_random")
                         & (rand["seed"] == seed)]["system_id"])
            if a and b and a != b:
                raise SystemExit(
                    f"shot-placement comparison is not paired at k={k}, "
                    f"seed={seed}: {len(a & b)} of {len(a)} systems shared"
                )

    sh_s = tables.shrinkage_table(base)
    sh_r = tables.shrinkage_table(rand)
    ac_s = tables.accuracy_table(base)
    ac_r = tables.accuracy_table(rand)

    def pick(frame, task, method, col):
        r = frame[(frame["task"] == task) & (frame["method"] == method)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    rows = []
    for method in PARITY_TABLE_METHODS:
        s0 = pick(sh_s, "xsys_pair_k0", method, "slope")
        for k in (2, 5):
            spread_t, random_t = f"xsys_pair_k{k}", f"xsys_pair_k{k}_random"
            if random_t not in set(rand["task"]):
                continue
            row = {
                "method": method, "group": PARITY_TABLE_GROUP.get(method, ""),
                "k": k,
                "slope_spread": pick(sh_s, spread_t, method, "slope"),
                "slope_random": pick(sh_r, random_t, method, "slope"),
                "r2_spread": pick(sh_s, spread_t, method, "r2"),
                "r2_random": pick(sh_r, random_t, method, "r2"),
                "mae_spread": pick(ac_s, spread_t, method, "mae_mean"),
                "mae_random": pick(ac_r, random_t, method, "mae_mean"),
                "slope_k0": s0,
            }
            for rule in ("spread", "random"):
                sk = row[f"slope_{rule}"]
                row[f"gap_closed_{rule}"] = (
                    (sk - s0) / (1.0 - s0) if s0 == s0 and sk == sk and s0 < 1 else None
                )
            rows.append(row)
    return pd.DataFrame(rows)


def random_shot_predictions(predictions: pd.DataFrame,
                            split: str = PAPER_PARITY_SPLIT) -> pd.DataFrame:
    """The D2 ladder with k = 2 and k = 5 taken from the random-shot run.

    The k = 0 row comes from the spread run unchanged, because with no shots
    the two rules are the same task -- not an approximation, the same
    computation. The random tasks are renamed to the plain `xsys_pair_k*` so
    every downstream statistic keys on them exactly as it does for F2, and
    `shot_rule` records which run each row came from.
    """
    run = RANDOM_SHOT_RUNS.get(split)
    path = EVAL_DIR / run / "predictions.parquet" if run else None
    if path is None or not path.exists():
        return pd.DataFrame()
    rand = pd.read_parquet(path)
    rand = rand[rand["task"].str.endswith("_random")].copy()
    rand["shot_rule"] = "random"
    rand["task"] = rand["task"].str.removesuffix("_random")
    zero = predictions[(predictions["split"] == split)
                       & (predictions["task"] == PAPER_PARITY_TASKS[0])].copy()
    zero["shot_rule"] = "spread (k = 0 is rule-independent)"
    return pd.concat([zero, rand], ignore_index=True)


#: RQ3's composition-extrapolation runs. Already on disk: no new inference
#: is needed for a one-sided parity grid, because `cond_extrap_x` *is* one --
#: the k shots come from x1 <= 0.5 and every query row lies above it.
ONE_SIDED_RUNS = ("s35_rq3_d2", "s35_rq3k2_d2")


def one_sided_predictions(axis: str = "x",
                          split: str | None = None) -> pd.DataFrame:
    """RQ3's ``cond_{axis}_pair_k*`` rows, renamed onto the parity task names.

    No new inference: `cond_extrap_{x,T}` already draws every shot from one
    side of a cutoff and every query row from the other, which *is* a
    one-sided parity. Renaming the tasks lets the same grid draw them.

    A different population from the spread grid's, and the captions say so: these systems
    need five rows below the cutoff and at least one above, where F2's need
    sixteen rows in total.

    ``axis="x"`` exists on D2 alone -- D1 sits at x1 = 0 exactly and 57 of
    D3's 8,881 systems span more than 0.3 in composition. ``axis="T"`` is
    the axis all three datasets share.
    """
    frames = []
    for pre in ("s35_rq3", "s35_rq3k2"):
        for ds in ("d1", "d2", "d3"):
            path = EVAL_DIR / f"{pre}_{ds}" / "predictions.parquet"
            if path.exists():
                frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    prefix = f"cond_{axis}_pair_k"
    d = d[d["task"].str.startswith(prefix)].copy()
    if split is not None:
        d = d[d["split"] == split]
    if d.empty:
        return d
    d["shot_rule"] = ("one-sided (x1 <= 0.5)" if axis == "x"
                      else "one-sided (below the median temperature)")
    d["task"] = d["task"].str.replace(prefix, "xsys_pair_k", regex=False)
    return d


def paper_shrinkage_figure(
    predictions: pd.DataFrame,
    shrink: pd.DataFrame,
    *,
    split: str = PAPER_PARITY_SPLIT,
    name: str = "F2_shrinkage_parity",
    rule: str = "spread",
    contrast: pd.DataFrame | None = None,
    shrink_all: pd.DataFrame | None = None,
    task_names: tuple[str, ...] | None = None,
):
    """F2: the hedge at k = 0, and measurements undoing it.

    Called three times, once per dataset. D2 is F2 and carries the
    all-dataset summary axis; D1 and D3 do not, because
    repeating one panel three times teaches nobody anything. Everything else
    -- the method set, the axis range, the title -- is computed from the
    split, so the three figures cannot drift apart.

    **Why this is drawn from S3.6 and not from S2.4, where it started.**
    S2.4 seeded each task's random stream from a name containing k, so its
    `xsys_pair_k0` and `xsys_pair_k5` held out *different* systems -- 1 of 50
    shared. A figure whose whole content is a top-to-bottom contrast cannot
    rest on that. This run sets `min_rows: 15` at every rung and postdates the
    `stream_key` fix, so all five rungs hold out the identical 50 systems per
    seed (`s36_pairing.csv`), and the contrast is within-system.

    Two things follow that the S2.4 version could not have. **UNIFAC becomes a
    real control**: same systems at both rungs, so its near-flat 0.93 -> 0.94
    is the measurement of what changing the row set alone does to this
    statistic. And **the parametric baseline appears**: `nrtl_fit_target` is
    NRTL fitted to the k target points, which is what a practitioner does. It
    has no k = 0 panel because there is nothing to fit, and that panel says so
    rather than being left blank.

    The population is narrower than S2.4's and the caption says so: `min_rows`
    of 15 keeps the 1,416 D2 systems with more than 15 measurements, not all
    1,912. The targets are no harder there (`constant` scores 0.300 against
    S2.4's 0.304) but the models do better, so the k = 0 slope reads ~0.70
    where S2.4's unpaired draw read ~0.50.
    """
    rows = predictions[predictions.split == split]
    # Whichever rungs this frame actually has. The temperature grids on D1
    # and D3 start with two and gain the middle one when its run lands;
    # drawing a blank row would be worse than drawing two.
    task_names = task_names or tuple(
        t for t in PAPER_PARITY_TASKS if t in set(rows["task"])
    ) or PAPER_PARITY_TASKS
    # Filtered **within** the split: UNIFAC serves no ionic liquid, so on D3
    # it must be absent rather than drawn as an empty column.
    methods = [m for m in PAPER_PARITY_METHODS if m in set(rows.method)]
    if rows.empty or not methods:
        return None

    # One shared range for every panel: the comparison is between panels, so
    # a per-panel range would hide the thing being compared.
    finite = rows[np.isfinite(rows.y_true)]
    lo = float(np.nanpercentile(finite.y_true, 0.5)) - 0.2
    hi = float(np.nanpercentile(finite.y_true, 99.5)) + 0.2

    nrow = len(task_names)
    width = 2.45 * len(methods)
    # An explicit gridspec rather than `tight_layout`, which cannot reserve a
    # caption strip under a grid of square axes without opening a third of
    # the page as blank.
    fig = plt.figure(figsize=(width, 2.6 * nrow + 1.9))
    grid_gs = fig.add_gridspec(nrow, len(methods), top=0.925, bottom=0.355,
                               hspace=0.10, wspace=0.08)
    caption_y = 0.295
    axes = [[fig.add_subplot(grid_gs[r, c]) for c in range(len(methods))]
            for r in range(nrow)]
    record = []
    for r, task in enumerate(task_names):
        k = int(task.rsplit("_k", 1)[-1])
        for c, method in enumerate(methods):
            ax = axes[r][c]
            g = rows[(rows.task == task) & (rows.method == method)
                     & np.isfinite(rows.pred_mean) & np.isfinite(rows.y_true)]
            ax.plot([lo, hi], [lo, hi], color="k", lw=1.0, zorder=3)
            srow = shrink[(shrink["split"] == split)
                          & (shrink["task"] == task)
                          & (shrink["method"] == method)]
            slope = float(srow["slope"].iloc[0]) if len(srow) else float("nan")
            r2 = float(srow["r2"].iloc[0]) if len(srow) else float("nan")
            intercept = (float(srow["intercept"].iloc[0]) if len(srow)
                         else float("nan"))
            if len(g) >= 10:
                ax.hexbin(g.y_true, g.pred_mean, gridsize=28, mincnt=1,
                          bins="log", extent=(lo, hi, lo, hi), cmap="Blues",
                          linewidths=0)
                ax.plot([lo, hi],
                        [intercept + slope * lo, intercept + slope * hi],
                        color="#c0392b", lw=1.3, ls=(0, (4, 2)), zorder=4)
                ax.text(0.04, 0.95, f"slope {slope:.2f}\n$R^2$ {r2:.2f}",
                        transform=ax.transAxes, fontsize=8.5, va="top",
                        color="#333333", linespacing=1.3)
            elif method == "nrtl_fit_target" and k == 0:
                ax.text(0.5, 0.5, "nothing to fit\nwith no measurements",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=8.5, color="#888888", style="italic")
            record.append({
                "figure": name, "shot_rule": rule,
                "panel_row": r, "panel_col": c,
                "split": split, "task": task, "k": k,
                "method": method,
                "slope_printed": round(slope, 4),
                "r2": r2,
                "dispersion_ratio": (float(srow["dispersion_ratio"].iloc[0])
                                     if len(srow) else float("nan")),
                "n_rows_plotted": int(len(g)),
                "xlim_lo": round(lo, 4), "xlim_hi": round(hi, 4),
            })
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_aspect("equal"); ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(method, fontsize=9.5)
            if c == 0:
                head = ("no measurements" if k == 0
                        else f"{'two' if k == 2 else 'five'} measurements")
                ax.set_ylabel(head + "\n" + r"predicted $\ln\gamma$", fontsize=9)
            else:
                ax.set_yticklabels([])
            if r == len(task_names) - 1:
                ax.set_xlabel(r"measured $\ln\gamma$", fontsize=8.5)
            else:
                ax.set_xticklabels([])

    PARITY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PARITY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(record).to_csv(
        PARITY_TABLE_DIR / f"{name}_data.csv", index=False
    )
    grid = [r for r in record if r["panel_row"] >= 0]
    n0 = max((r["n_rows_plotted"] for r in grid if r["k"] == 0), default=0)
    n5 = max((r["n_rows_plotted"] for r in grid if r["k"] == 5), default=0)
    def _r2(split, task, method):
        row = shrink[(shrink["split"] == split) & (shrink["task"] == task)
                     & (shrink["method"] == method)]
        return float(row["r2"].iloc[0]) if len(row) else float("nan")

    nrtl_k2 = _r2(split, "xsys_pair_k2", "nrtl_fit_target")

    def _slope(task, method):
        return _slope_in(split, task, method)

    def _slope_in(sp, task, method):
        # This figure's own table first; `ref` only fills datasets it does
        # not carry, which is what the other-dataset contrast needs.
        row = shrink[(shrink["split"] == sp)
                     & (shrink["task"] == task) & (shrink["method"] == method)]
        if not len(row):
            row = ref[(ref["split"] == sp)
                      & (ref["task"] == task) & (ref["method"] == method)]
        return float(row["slope"].iloc[0]) if len(row) else float("nan")

    # `shrink` is this figure's own; `ref` is the full spread table and is
    # used **only** for the other-dataset comparison. Reading "here" values
    # off `ref` made the one-sided grid print UNIFAC's 0.93 when its own
    # panel says 0.29.
    ref = shrink if shrink_all is None else shrink_all

    def _disp(split, task, method):
        row = shrink[(shrink["split"] == split) & (shrink["task"] == task)
                     & (shrink["method"] == method)]
        if not len(row):
            row = ref[(ref["split"] == split) & (ref["task"] == task)
                      & (ref["method"] == method)]
        return float(row["dispersion_ratio"].iloc[0]) if len(row) else float("nan")

    # The cleanest proof that slope must not be read alone, and it is in the
    # figure already: the same method, the same statistic, two datasets, two
    # different phenomena.
    d2_u = _disp("d2_thermoml", PAPER_PARITY_TASKS[0], "unifac")
    d1_u = _disp("d1_brouwer", PAPER_PARITY_TASKS[0], "unifac")
    d2_s = _slope_in("d2_thermoml", PAPER_PARITY_TASKS[0], "unifac")
    d1_s = _slope_in("d1_brouwer", PAPER_PARITY_TASKS[0], "unifac")
    learned_disp = [_disp(split, PAPER_PARITY_TASKS[0], m)
                    for m in ("tabpfn", "tabicl", "causilo", "tabdpt")]
    learned_disp = [d for d in learned_disp if d == d]
    if "unifac" in methods:
        # Written from the dataset on the page, not always from D2's side:
        # on parity_d1_* "while on D1 its 0.62..." reads as someone else's
        # when D1 is exactly what the reader is looking at.
        # `here` is always this figure's own dataset. Hardcoding the pair as
        # D2-or-D1 made parity_d3_* print D1's UNIFAC as "here": 0.62 where
        # its own panel says 1.26.
        here = _short_dataset(split)
        there = "D1" if here != "D1" else "D2"
        there_split = "d1_brouwer" if there == "D1" else "d2_thermoml"
        here_s = _slope_in(split, PAPER_PARITY_TASKS[0], "unifac")
        here_u = _disp(split, PAPER_PARITY_TASKS[0], "unifac")
        there_s = _slope_in(there_split, PAPER_PARITY_TASKS[0], "unifac")
        there_u = _disp(there_split, PAPER_PARITY_TASKS[0], "unifac")
        def _read(d):
            if d > 1.08:
                return "over-wide, so the slope is scatter and then some"
            if d > 0.95:
                return "the right range, scatter only, not hedging"
            return "genuinely compressed"

        reading, other = _read(here_u), _read(there_u)
        # On D3 UNIFAC serves a handful of rows, so its slope is a statistic
        # about almost nothing and must not be read as a result.
        n_uni = len(rows[(rows["method"] == "unifac")
                         & (rows["task"] == task_names[0])])
        uni_note = (
            f"UNIFAC is drawn but serves only {n_uni} rows here -- it "
            "declines nearly every system on this dataset -- so its slope "
            f"of {here_s:.2f} is a statistic about almost nothing. "
            if n_uni and n_uni < 100 else
            f"Read them together: UNIFAC's {here_s:.2f} here comes with a "
            f"width ratio of {here_u:.3f} — {reading} — while on {there} its "
            f"{there_s:.2f} comes with {there_u:.3f}, {other}. "
        )
    else:
        uni_note = (
            "UNIFAC has no column here: it carries no groups for an ionic "
            "liquid and declines every system on this dataset. "
        )
    uni_note += (
        f"The models' width ratios on this dataset run "
        f"{min(learned_disp):.2f}-{max(learned_disp):.2f} at k = 0."
    )

    # Two of the four dip between k = 2 and k = 5 and recover by k = 10. It is
    # visible in the grid, so it is named here rather than left to be read as
    # a trend -- the ladder's own k = 10 rung, which this figure does not
    # draw, is what settles it.
    # A dip worth naming, not any decrease: on D3 every model moves by 0.01
    # or less between the rungs, which is rounding, and calling that "not
    # monotone" buries the real 0.08 on D2.
    ks = [int(t.rsplit("_k", 1)[-1]) for t in task_names]
    DIP = 0.02
    # Meaningless without a middle rung, and `_slope` would fall back to
    # another table and report a dip this grid does not contain.
    dippers = (
        [m for m in ("tabpfn", "tabicl", "causilo", "tabdpt")
         if _slope("xsys_pair_k2", m) - _slope("xsys_pair_k5", m) > DIP]
        if len(ks) > 2 else []
    )
    # k = 10 exists on D2 only; D1 and D3 stop at k = 5 by design.
    has_k10 = (
        rule == "spread" and bool(dippers)
        and all(_slope("xsys_pair_k10", m) == _slope("xsys_pair_k10", m)
                for m in dippers)
    )
    wobble_note = (
        ("Not monotone: "
         + " and ".join(
             f"{m} {_slope('xsys_pair_k2', m):.2f}\u2192"
             f"{_slope('xsys_pair_k5', m):.2f}"
             for m in dippers)
         + " from k = 2 to k = 5"
         + ((", both back at "
             + "/".join(f"{_slope('xsys_pair_k10', m):.2f}" for m in dippers)
             + " by k = 10, a rung this figure does not draw")
            if has_k10 else "")
         + ". Read the k = 5 column as scatter around parity, not as a "
           "decline.")
        if dippers else
        (f"No learned model's slope falls by more than {DIP:.2f} between "
         f"k = {ks[1]} and k = {ks[-1]}." if len(ks) > 2 else
         f"Only the k = {ks[0]} and k = {ks[-1]} rungs exist for this "
         "dataset; the middle one is not drawn.")
    )

    grid_rows = [r for r in record if r["panel_row"] >= 0]
    learned = {"tabpfn", "tabicl", "causilo", "tabdpt"}
    def _slopes(k):
        return [r["slope_printed"] for r in grid_rows
                if r["k"] == k and r["method"] in learned
                and r["slope_printed"] == r["slope_printed"]]

    s0, s2 = _slopes(ks[0]), _slopes(ks[1])
    # How much of the distance to parity the middle rung closes, computed
    # rather than asserted -- the first version of this title said "almost
    # all of the correction", and it is two-thirds. Paired **by method**: a
    # sorted zip pairs the lowest k = 0 slope with the lowest k = 2 slope,
    # which belong to different models, and printed 68-70% for a real
    # 64-74%.
    slope_by = {(r["k"], r["method"]): r["slope_printed"] for r in grid_rows
                if r["slope_printed"] == r["slope_printed"]}
    closed = [
        (slope_by[(ks[1], m)] - slope_by[(ks[0], m)])
        / (1.0 - slope_by[(ks[0], m)])
        for m in sorted(learned) if (ks[0], m) in slope_by and (ks[1], m) in slope_by
    ]
    label = _short_dataset(split)
    # The spread rule is the best case, so the headline has to say so.
    # `contrast` is T2, always computed from the **spread** run. Deriving it
    # from `predictions` put the random frame on both sides of the
    # comparison on the random grid, and the title printed one range twice.
    place = (contrast if contrast is not None else
             (shot_placement(predictions) if split == PAPER_PARITY_SPLIT
              else pd.DataFrame()))
    rnd = (place[(place["k"] == ks[1]) & place["method"].isin(learned)]
           if not place.empty else place)
    # On the spread grid this is the random comparison; on the random grid
    # grid, the contrast runs the other way and the column flips.
    other = "gap_closed_spread" if rule == "random" else "gap_closed_random"
    rnd_closed = rnd[other].dropna().tolist() if len(rnd) else []
    if rule == "one-sided-T":
        placement_note = (
            "THE K SHOTS HERE ALL COME FROM BELOW THE MEDIAN TEMPERATURE "
            "and every query row lies above it. SO DOES the 1,000-row "
            "cross-system context, which is why the k = 0 row differs from "
            "the spread grid's\neven though k = 0 has no shots at all: at "
            "k = 0 that pool is the whole context, and here it has never "
            "seen a temperature above the cutoff.\nThese are RQ3's "
            "`cond_extrap_T` runs. Composition extrapolation does not exist "
            "on D1 or D3 -- D1 sits at x1 = 0 and 57 of D3's 8,881 systems "
            "span more than 0.3 --\nso temperature is the axis all three "
            "datasets share; "
            f"{parity_name('d2_thermoml', 'onesided', 'composition')} is "
            "the composition version. "
            "`nrtl_fit_target` was not in that run, so it has no column.\n"
        )
    elif rule == "one-sided":
        placement_note = (
            "THE K SHOTS HERE ALL COME FROM x1 <= 0.5 and every query row "
            "lies above it. SO DOES the 1,000-row cross-system context, "
            "which is why the k = 0 row differs from the spread\ngrid's even "
            "though k = 0 has no shots: at k = 0 that pool is the whole "
            "context, and here it has never seen a composition above 0.5.\n"
            "These are RQ3's "
            "`cond_extrap_x` runs, so the population differs from the spread "
            "grid's: a "
            "system needs five rows below the cutoff and at least one above, "
            "where the spread grid asks for\nsixteen rows in total. The statistic and the "
            "three rungs are the same. `nrtl_fit_target` was not in that "
            "run, so it has no column here.\n"
        )
    elif rule == "random":
        placement_note = (
            "THE K SHOTS HERE ARE DRAWN UNIFORMLY, not placed. F2 spreads "
            "them evenly over each system's composition range, which makes a "
            "query between them interpolation and is\nthe best case; this is "
            "the same ladder, the same 50 systems per seed, with the two "
            "measurements chosen the way someone who already owns them "
            "has them. The k = 0 row is shared\nwith "
            f"{parity_name(split, 'spread')} because with no "
            "shots the two rules are the same computation. Side by side: "
            "paper/T2_shot_placement.csv.\n"
        )
    else:
        placement_note = (
            "The k shots here are spread evenly over each system's composition "
            "range, so a query between them is interpolation -- the best case. "
            "Drawn at random instead,\nthe same two measurements close only "
            f"{min(rnd_closed):.0%}-{max(rnd_closed):.0%} of the gap "
            f"({parity_name(split, 'random')}, paper/T2_shot_placement.csv, "
            "same 50 systems per seed). "
            "The k-point NRTL fit moves the other way: spreading two points "
            "to the ends of\nthe range is what gives it the R\u00b2 below, "
            "and a random pair does better.\n"
            if rnd_closed else ""
        )
    if min(s0) >= 0.90:
        # Nothing to correct: the sentence about measurements closing a gap
        # would be false here, so the title says what is actually on the page.
        others = [r["slope_printed"] for r in grid_rows
                  if r["k"] == ks[0] and r["method"] not in learned
                  and r["slope_printed"] == r["slope_printed"]]
        if not others:
            tail = ""
        elif len(others) == 1:
            one = [r["method"] for r in grid_rows
                   if r["k"] == ks[0] and r["method"] not in learned
                   and r["slope_printed"] == r["slope_printed"]][0]
            tail = f"; {one} sits at {others[0]:.2f}"
        else:
            tail = f"; the baselines sit at {min(others):.2f}-{max(others):.2f}"
        fig.suptitle(
            f"On {label} the models are at parity before any measurement: "
            f"slope {min(s0):.2f}-{max(s0):.2f} at k = 0{tail}",
            fontsize=11.5,
        )
    else:
        head = (
            f"On {label}, extrapolating above the measured temperatures, "
            f"{ks[1] if len(ks) > 1 else ks[-1]} measurements close "
            f"{min(closed):.0%}-{max(closed):.0%} of the distance to parity"
            if rule == "one-sided-T" else
            f"On {label}, extrapolating past the measured half, two "
            f"measurements close {min(closed):.0%}-{max(closed):.0%} of the "
            "distance to parity"
            if rule == "one-sided" else
            f"On {label}, two measurements drawn at random close "
            f"{min(closed):.0%}-{max(closed):.0%} of the distance to parity "
            f"— against {min(rnd_closed):.0%}-{max(rnd_closed):.0%} when "
            "they are spread (F2)"
            if rule == "random" and rnd_closed else
            f"On {label}, two measurements close {min(closed):.0%}-"
            f"{max(closed):.0%} of the distance to parity when they are well "
            f"placed, {min(rnd_closed):.0%}-{max(rnd_closed):.0%} when they "
            "are not"
            if rnd_closed else
            f"On {label}, two measurements close {min(closed):.0%}-"
            f"{max(closed):.0%} of the distance to parity: slope "
            f"{min(s0):.2f}-{max(s0):.2f} with none, "
            f"{min(s2):.2f}-{max(s2):.2f} with two"
        )
        fig.suptitle(head, fontsize=11.5)
    per_rung = ", ".join(
        f"k={k}: {max(r['n_rows_plotted'] for r in grid_rows if r['k'] == k):,}"
        for k in ks
    )
    DATASET_BLURB = {
        "d1_brouwer": "D1 (Brouwer et al. infinite-dilution activity "
                      "coefficients, curated by Winter et al.)",
        "d2_thermoml": "D2 (NIST ThermoML binary low-pressure VLE, our "
                       "curation)",
        "d3_ilthermo": "D3 (NIST ILThermo ionic-liquid mixtures, our "
                       "curation)",
    }
    rung_words = "/".join(str(k) for k in ks)
    # Provenance is per family: the one-sided grids are RQ3 runs, whose
    # pairing guard is a different file and whose system counts are its own.
    n_sys = int(round(rows["system_id"].nunique()
                      / max(rows["seed"].nunique(), 1)))
    pairing_src = ("s35_rq3_pairing.csv"
                   if rule in ("one-sided", "one-sided-T")
                   else "s36_pairing.csv")
    dataset_note = (
        f"Parity grid: {DATASET_BLURB.get(split, split)}, held-out pairs, "
        f"three seeds pooled ({per_rung} rows per model); ln gamma1 only. "
        f"All {nrow} rows are the same ~{n_sys} systems\nper seed "
        f"({pairing_src}), so the change down a column is the k = "
        f"{rung_words} measurements and not a change of sample."
    )
    base_cols = [m for m in methods if m in ("unifac", "nrtl_fit_target")]
    # Two parameters on two points is a real hazard, but it only *bites*
    # where the curve has shape to miss. On D1, where each target is one
    # ln gamma at infinite dilution, the same fit scores R2 0.98 -- so the
    # sentence is written from the number rather than asserted.
    k2_clause = (
        "\nand at k = 2 it is fitting two parameters to two points, which is "
        f"the R\u00b2 of {nrtl_k2:.2f} in that panel."
        if nrtl_k2 < 0.5 else
        f"\nIt fits two parameters to two points at k = 2 and still scores "
        f"R\u00b2 {nrtl_k2:.2f} here, which it does not on D2."
    )
    baseline_note = (
        "The right-hand column"
        + ("s are the baselines: UNIFAC reads no context at all, and "
           if len(base_cols) == 2 else " is the baseline: ")
        + "`nrtl_fit_target` is NRTL fitted to the k target points — so it "
          "has no k = 0 panel." + k2_clause
    ) if "nrtl_fit_target" in methods else ""
    summary_note = (
        "Slope and R\u00b2 for every method on all three datasets, side by "
        "side, are in paper/T1_parity_by_dataset.csv (and .md). "
        + ("`min_rows: 15` restricts D2 to the\n1,416 systems with more than "
           "15 measurements, which is why the k = 0 slope reads ~0.70 here "
           "and ~0.50 in S2.4's wider, unpaired draw. "
           if split == "d2_thermoml" and rule == "spread" else
           ("The other two datasets on this axis are "
            + " and ".join(
                parity_name(o, "onesided", "temperature")
                for o in PAPER_SPLIT_ORDER if o != split) + ".\n")
           if rule == "one-sided-T" else
           ("The other two datasets are "
            + " and ".join(parity_name(o, "spread")
                           for o in PAPER_SPLIT_ORDER if o != split) + ".\n")
           if split != "d2_thermoml" else
           f"The spread version of this grid is "
           f"{parity_name(split, 'spread')}.\n")
    )

    # Placed just under the legend and anchored at its top:    # Placed just under the legend and anchored at its top: a caption pinned
    # to y = 0 leaves a blank band that `bbox_inches="tight"` cannot crop,
    # because the emptiness is *between* artists rather than outside them.
    fig.text(
        0.5, caption_y, va="top",
        s="Each panel regresses predicted on measured ln gamma. SLOPE is "
        "how far the prediction moves when the truth moves; R\u00b2 is how "
        "tightly it tracks. A slope below 1 can mean narrow predictions or "
        "noisy ones —\nthe width alone is slope/sqrt(R\u00b2).\n"
        + placement_note
        + f"{uni_note}\n"
        f"{dataset_note}\n"
        f"{baseline_note}\n"
        f"{wobble_note}\n"
        f"{summary_note}"
        f"Every printed value: paper/{name}_data.csv.",
        ha="center", fontsize=7.4, color="#333333", linespacing=1.6,
    )
    path = PARITY_FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def learning_curve_figure(curve: pd.DataFrame, versus: pd.DataFrame, cross: pd.DataFrame):
    """The RQ5 picture: every method against the practice envelope, per dataset.

    Two things live in the geometry and not in the tables.

    **Where the crossover happens.** `s36_crossover.csv` gives one integer per
    (dataset, method); the curve shows how it is reached — on D2 the frozen
    TFMs almost touch practice at k = 1 and clear it at k = 2, which is a
    different claim from "crossover = 2".

    **The kink in practice.** Practice is `min(unifac, nrtl_fit_target)` at each
    k, so it is not one method's curve. Both halves are drawn thin and the
    envelope bold, which makes the D2 k = 2 spike — two NRTL parameters on
    exactly two points — the reason the envelope reverts to UNIFAC there,
    instead of a footnote explaining why one cell has a different baseline.

    Log y: D1 spans 0.07 to 1.5 and D2 0.011 to 0.22. A linear axis renders the
    methods that matter as one line at the bottom.
    """
    datasets = [d for d in ("d1", "d2", "d3") if d in set(curve["dataset"])]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 5.0),
                             squeeze=False)

    for ax, ds in zip(axes[0], datasets, strict=True):
        sub = curve[curve["dataset"] == ds]
        ks = sorted(sub["k"].unique())
        # The rungs are placed evenly, not at their numeric value. k = 0 cannot
        # go on a log axis at all, and on a linear one the 0-1-2 region where
        # every crossover happens collapses against the k = 10 rung. Even
        # spacing gives each rung the weight it has in the result.
        pos = {int(k): i for i, k in enumerate(ks)}
        vs_ds = versus[versus["dataset"] == ds].sort_values("k")

        # The envelope first, so every curve is read against it.
        env = vs_ds.drop_duplicates("k")
        if len(env):
            ax.plot([pos[int(k)] for k in env["k"]], env["practice_median_mae"],
                    color="#1a1a1a", lw=2.6, zorder=5, solid_capstyle="round")
            for r in env.itertuples():
                ax.plot(pos[int(r.k)], r.practice_median_mae,
                        marker=PRACTICE_MARKER.get(r.practice, "o"),
                        color="#1a1a1a", ms=9, mew=1.8, zorder=6)

        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("k")
            mae = m["median_mae_mean"].to_numpy()
            std = m["median_mae_std"].fillna(0.0).to_numpy()
            ls, marker = _style(method)
            # The two halves of practice are context for the envelope, not
            # competitors: thin, no marker clutter, no band.
            is_practice = method in PRACTICE
            x = [pos[int(k)] for k in m["k"]]
            ax.plot(x, mae, color=_color(method), label=method, ls=ls,
                    marker=marker, lw=1.0 if is_practice else 1.7,
                    ms=4.0 if is_practice else 5.5,
                    alpha=0.55 if is_practice else 1.0,
                    zorder=2 if is_practice else 3)
            if not is_practice:
                ax.fill_between(x, mae - std, mae + std, color=_color(method),
                                alpha=0.13, lw=0, zorder=1)

            # The crossover, at the point it happens, ringed.
            c = cross[(cross["dataset"] == ds) & (cross["method"] == method)]
            if len(c) and pd.notna(c.iloc[0]["crossover_k_clearing_scatter"]):
                kx = int(c.iloc[0]["crossover_k_clearing_scatter"])
                at = m[m["k"] == kx]
                if len(at):
                    ax.plot(pos[kx], float(at.iloc[0]["median_mae_mean"]), marker="o", ms=12,
                            markerfacecolor="none", markeredgecolor=_color(method),
                            markeredgewidth=1.6, zorder=4)

        ax.set_yscale("log")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(int(k)) for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        ax.set_xlabel("k measurements on the target system")
        ax.set_ylabel(r"median per-system MAE of $\ln\gamma$  (log)")
        ax.set_title(DATASET_LABEL.get(ds, ds), fontsize=10)
        ax.grid(alpha=0.22, which="both")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    handles = [
        plt.Line2D([], [], color="#1a1a1a", lw=2.6, label="practice = min(UNIFAC, k-point NRTL)"),
        plt.Line2D([], [], color="#1a1a1a", lw=0, marker="+", ms=9, mew=1.8,
                   label="   envelope held by UNIFAC"),
        plt.Line2D([], [], color="#1a1a1a", lw=0, marker="X", ms=9, mew=1.8,
                   label="   envelope held by the k-point fit"),
        plt.Line2D([], [], color="#777777", lw=0, marker="o", ms=12,
                   markerfacecolor="none", markeredgewidth=1.6,
                   label="crossover, clearing seed scatter"),
    ] + handles
    labels = [h.get_label() for h in handles]
    # Reserve the bottom of the canvas before placing anything in it: the first
    # version put the legend and the caption at hand-picked offsets and they
    # printed on top of each other.
    fig.tight_layout(rect=(0, 0.28, 1, 0.94))
    # Seven columns, not five: at five the fourteen entries take three rows and
    # the last one prints on the caption.
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=7,
               loc="upper center", bbox_to_anchor=(0.5, 0.26))
    fig.suptitle(
        "S3.6 — the frozen Tier 1 TFMs cross practice by k = 2; neither "
        "thermodynamic-prior model crosses it at all",
        fontsize=11.5, y=0.985,
    )
    fig.text(
        0.5, 0.015,
        "Rungs are evenly spaced, not to scale: k = 0 has no place on a log "
        "axis and on a linear one the k = 0-2 region, where every crossover "
        "happens, collapses against k = 10.\n"
        "Bands are +/- 1 std over three seeds. The ladder is paired within each "
        "seed (s36_pairing.csv), so movement along x is k and not the sample. "
        "D1 and D3 stop at k = 5 by design;\nD3 has no k = 0 point because "
        "UNIFAC declines all 104 of its systems and the k-point fit has nothing "
        "to fit.",
        ha="center", va="bottom", fontsize=7.8, color="#666666", linespacing=1.6,
    )
    return _save_fig(fig, "s36_learning_curves.png")


def variant_contrast_figure(trio: pd.DataFrame, versus: pd.DataFrame):
    """Frozen, control, thermodynamic -- the three columns, per dataset.

    The ordering is the result, so the figure draws the ordering: the gap
    between frozen and control prices the *recipe*, and the gap between control
    and thermodynamic prices the *prior*. Both are shaded, because a reader
    should be able to see which of the two is larger without subtracting.
    """
    datasets = [d for d in ("d1", "d2", "d3") if d in set(trio["dataset"])]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.9 * len(datasets), 4.7),
                             squeeze=False)

    for ax, ds in zip(axes[0], datasets, strict=True):
        g = trio[trio["dataset"] == ds].sort_values("k")
        ks = [int(k) for k in g["k"]]
        pos = {k: i for i, k in enumerate(ks)}
        x = list(range(len(ks)))

        ax.fill_between(x, g["tabicl_frozen"], g["tabicl_general"],
                        color=_color("tabicl_general"), alpha=0.30, lw=0,
                        label="cost of the recipe")
        ax.fill_between(x, g["tabicl_general"], g["tabicl_thermo"],
                        color=_color("tabicl_thermo"), alpha=0.30, lw=0,
                        label="cost of the prior, on top")

        for col, method, label in (
            ("tabicl_frozen", "tabicl", "frozen TabICLv2 (released)"),
            ("tabicl_general", "tabicl_general", "continued, general prior (control)"),
            ("tabicl_thermo", "tabicl_thermo", "continued, thermodynamic prior"),
        ):
            _, marker = _style(method)
            ax.plot(x, g[col], color=_color(method), marker=marker, lw=1.9, ms=6,
                    label=label, zorder=3)

        env = versus[versus["dataset"] == ds].drop_duplicates("k").sort_values("k")
        env = env[env["k"].astype(int).isin(pos)]
        if len(env):
            ax.plot([pos[int(k)] for k in env["k"]], env["practice_median_mae"],
                    color="#1a1a1a", lw=1.6, ls=(0, (4, 2)), zorder=2, label="practice")

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        ax.set_xlabel("k measurements on the target system")
        ax.set_ylabel(r"median per-system MAE of $\ln\gamma$  (log)")
        ax.set_title(DATASET_LABEL.get(ds, ds), fontsize=10)
        ax.grid(alpha=0.22, which="both")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    worst = int(trio["thermo_is_worst"].astype(bool).sum())
    behind = int(trio["control_is_behind_frozen"].astype(bool).sum())
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.25, 1, 0.93))
    # Six entries on one row, so the caption below it is never reached.
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=6,
               loc="upper center", bbox_to_anchor=(0.5, 0.225))
    fig.suptitle(
        f"S3.6 — the thermodynamic variant is worst of the three in {worst} of "
        f"{len(trio)} cells, and the control is behind the released model in {behind}",
        fontsize=11, y=0.98,
    )
    fig.text(
        0.5, 0.015,
        "Both continued-pretrained variants took the same 2,000 steps at batch 32 "
        "from the same checkpoint and differ only in prior content. So the band "
        "between the released model and the control\nis what the recipe cost, and "
        "the band above it, between the control and the thermodynamic variant, is "
        "what the prior cost on top. Dashed black is practice,\n"
        "min(UNIFAC, k-point NRTL). Rungs evenly spaced; see the learning-curve "
        "figure.",
        ha="center", va="bottom", fontsize=7.8, color="#666666", linespacing=1.6,
    )
    return _save_fig(fig, "s36_variant_contrast.png")


def main() -> None:
    predictions, refusals, configs, all_rows = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    pair = pairing(all_rows)
    cov = coverage(predictions)
    elig = ladder_eligibility()
    if len(elig):
        elig.to_csv(TABLE_DIR / f"{PREFIX}_ladder_eligibility.csv", index=False)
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

    if len(elig):
        print("\n-- why the ladder stops where it does")
        print(elig.to_string(index=False))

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

    shrink = shrinkage(predictions)
    shrink.to_csv(TABLE_DIR / f"{PREFIX}_shrinkage.csv", index=False)
    print("\n-- parity slope on the paired ladder (F2's source)")
    print(
        shrink[shrink["task"].isin(PAPER_PARITY_TASKS)
               & shrink["method"].isin(PAPER_PARITY_METHODS)]
        [["dataset", "task", "method", "slope", "r2", "n_rows"]]
        .to_string(index=False)
    )

    place_t2 = shot_placement(predictions)
    figs = [
        learning_curve_figure(curve, versus, cross),
        variant_contrast_figure(trio, versus),
        # D2 carries the all-dataset summary; D1 and D3 are the same grid on
        # their own data, so a reader can check that summary rather than
        # taking it on trust.
        paper_shrinkage_figure(predictions, shrink, contrast=place_t2,
                               name=parity_name("d2_thermoml", "spread")),
        paper_shrinkage_figure(predictions, shrink, split="d1_brouwer",
                               name=parity_name("d1_brouwer", "spread")),
        paper_shrinkage_figure(predictions, shrink, split="d3_ilthermo",
                               name=parity_name("d3_ilthermo", "spread")),
    ]
    # The random grid: the same D2 ladder with the shots drawn. Built
    # from a frame that stitches the random run's k = 2 and k = 5 onto the
    # shared k = 0, so every statistic is computed the same way F2's is.
    # Slope tables for the variants, which `s36_shrinkage.csv` does not
    # cover; without them the figures would print numbers that live
    # nowhere else.
    variant_shrink = []
    for ds in PAPER_SPLIT_ORDER:
        rnd_pred = random_shot_predictions(predictions, split=ds)
        if rnd_pred.empty:
            continue
        rsh = shrinkage(rnd_pred)
        figs.append(paper_shrinkage_figure(
            rnd_pred, rsh, split=ds,
            name=parity_name(ds, "random"), rule="random",
            contrast=place_t2, shrink_all=shrink,
        ))
        rv = rsh.copy()
        rv.insert(0, "shot_rule", "random")
        variant_shrink.append(rv)
    # The variants' slopes are not in `s36_shrinkage.csv`, which covers the
    # spread run only, so they get their own source table. Without it the
    # numbers printed on the two variants would exist nowhere but the figures.

    # The one-sided grid. No new inference -- RQ3's composition
    # extrapolation already puts the shots below x1 = 0.5 and every query row
    # above it, which is exactly a one-sided parity.
    one_pred = one_sided_predictions()
    if not one_pred.empty:
        figs.append(paper_shrinkage_figure(
            one_pred, shrinkage(one_pred),
            name=parity_name("d2_thermoml", "onesided", "composition"),
            rule="one-sided",
            contrast=place_t2, shrink_all=shrink,
        ))
        v = shrinkage(one_pred)
        v.insert(0, "shot_rule", "one-sided")
        variant_shrink.append(v)
    # The temperature axis, which unlike composition exists on all three.
    for ds in ("d1_brouwer", "d2_thermoml", "d3_ilthermo"):
        tpred = one_sided_predictions(axis="T", split=ds)
        if tpred.empty:
            continue
        tsh = shrinkage(tpred)
        figs.append(paper_shrinkage_figure(
            tpred, tsh, split=ds,
            name=parity_name(ds, "onesided", "temperature"),
            rule="one-sided-T", contrast=place_t2, shrink_all=shrink,
        ))
        tv = tsh.copy()
        tv.insert(0, "shot_rule", "one-sided-T")
        variant_shrink.append(tv)
    if variant_shrink:
        pd.concat(variant_shrink, ignore_index=True).to_csv(
            PAPER_TABLE_DIR / "T4_parity_variant_slopes.csv", index=False
        )

    # T1 replaces F2's old lower panel: the same cross-dataset comparison,
    # with R-squared beside each slope, which a scatter of markers could not
    # carry.
    place = place_t2
    if not place.empty:
        place.to_csv(PAPER_TABLE_DIR / "T2_shot_placement.csv", index=False)
        learned = [m for m in ("tabpfn", "tabicl", "causilo", "tabdpt")]
        sub = place[(place["k"] == 2) & place["method"].isin(learned)]
        print("\n-- T2: distance to parity closed at k = 2, by shot placement")
        print(sub[["method", "gap_closed_spread", "gap_closed_random",
                   "mae_spread", "mae_random"]].round(3).to_string(index=False))
    else:
        print(f"\n(no T2: {RANDOM_SHOT_RUN} absent)")

    ptab = parity_table(shrink)
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ptab.to_csv(PAPER_TABLE_DIR / "T1_parity_by_dataset.csv", index=False)
    (PAPER_TABLE_DIR / "T1_parity_by_dataset.md").write_text(
        parity_table_markdown(ptab)
    )
    print("\n-- T1: parity slope / R2 by dataset (k = 0)")
    print(
        ptab[ptab["k"] == 0]
        .pivot_table(index="method", columns="dataset", values="slope")
        .reindex([m for m in PARITY_TABLE_METHODS])
        .dropna(how="all")
        .round(3)
        .to_string()
    )
    figs = [f for f in figs if f is not None]

    print(f"\nwrote {10 + int(bool(len(elig)))} tables to {TABLE_DIR}")
    for f in figs:
        print(f"wrote figure {f}")
    print(f"configs read: {len(configs)}")


if __name__ == "__main__":
    main()
