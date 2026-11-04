"""S2.4 report: the Stage 2 benchmark, from saved predictions only.

    python experiments/s24_report.py                      # merges s24_d1/d2/d3
    python experiments/s24_report.py --runs s24_d2        # one dataset

The generic accuracy and calibration tables come from
:mod:`thermotfm.reports.tables` unchanged -- they already key on
(split, task, method), which is what Framing B produces. What this adds is the
three things specific to a cross-system benchmark:

**Hold-out difficulty.** `pair` keeps both components available in other
mixtures, `component` removes both, `family` removes a whole chemistry. Error
should rise along that order. If it does not, the axes are not measuring what
their names say.

**What k buys.** `pair_k0` against `pair_k5` is RQ5 asked cross-system: how
much do five measurements on the target mixture add on top of a thousand
measurements on other mixtures.

**What was unavailable.** UNIFAC has no DDBST groups for an ionic liquid, so
part of the grid is empty by chemistry rather than by failure. A benchmark that
silently averaged over the systems a method *could* serve would flatter it;
the count is reported beside every number.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: The benchmark runs one dataset at a time, so a laptop sleeping mid-sweep
#: costs one dataset rather than all three. The report merges them back.
DEFAULT_RUNS = ("s24_d1", "s24_d2", "s24_d3")

#: UNIFAC is taken from its own run, not from the per-dataset sweeps.
#:
#: The D1 and D2 sweeps ran before UNIFAC was taught where ``T_K`` and ``x1``
#: sit in a Framing B feature matrix, so their UNIFAC rows evaluate an
#: activity-coefficient model at a descriptor value and are discarded rather
#: than averaged in. ``s24_unifac`` re-runs it across all three datasets, which
#: costs seconds because UNIFAC ignores its context.
UNIFAC_RUN = "s24_unifac"
REPLACED_METHODS = ("unifac",)
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s24"

#: Hold-out axes in the order they should get harder.
HOLDOUT_ORDER = ("pair", "component", "family")

#: Below this log density the model has effectively ruled the truth out.
#:
#: Not an arbitrary cutoff: `QuantileDist` gives a near-degenerate quantile set
#: an exponential tail whose scale collapses, so the log density is unbounded
#: below. The magnitude past this point is an artefact of that convention; the
#: *fact* of it is a real statement about the model, so these rows are counted
#: rather than averaged.
OVERCONFIDENT_LOG_PROB = -1e6

DATASET_LABEL = {"d1_brouwer": "D1", "d2_thermoml": "D2", "d3_ilthermo": "D3"}


def _holdout(task: str) -> str:
    for name in HOLDOUT_ORDER:
        if f"xsys_{name}" in task:
            return name
    return "other"


def per_seed(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE, coverage and NLL per (split, task, method, seed)."""
    d = predictions.copy()
    d["ae"] = (d.y_true - d.pred_mean).abs()
    d["covered"] = ((d.y_true >= d.pred_lo90) & (d.y_true <= d.pred_hi90)).astype(float)
    return (
        d.groupby(["split", "task", "method", "seed"])
        .agg(
            mae=("ae", "mean"),
            coverage_90=("covered", "mean"),
            # Median, not mean. A model that assigns effectively zero density
            # to one truth destroys a mean NLL -- tabdpt reaches -9.4e12 on a
            # single D1 family-holdout row -- while saying nothing about its
            # typical calibration. The blow-ups are counted separately rather
            # than averaged away, because they are themselves a finding.
            nll_median=("log_prob", lambda s: float(-np.median(s))),
            n_overconfident=("log_prob", lambda s: int((s < OVERCONFIDENT_LOG_PROB).sum())),
            n_rows=("ae", "size"),
            n_systems=("system_id", "nunique"),
        )
        .reset_index()
    )


def holdout_difficulty(seeded: pd.DataFrame) -> pd.DataFrame:
    """MAE by hold-out axis, at k = 0, so the axes are compared like for like."""
    d = seeded[seeded.task.str.endswith("_k0")].copy()
    d["holdout"] = d.task.map(_holdout)
    d["dataset"] = d.split.map(DATASET_LABEL).fillna(d.split)
    out = (
        d.groupby(["dataset", "method", "holdout"])["mae"]
        .mean()
        .unstack("holdout")
        .reset_index()
    )
    present = [h for h in HOLDOUT_ORDER if h in out.columns]
    out = out[["dataset", "method", *present]]
    if {"pair", "family"} <= set(present):
        out["family_over_pair"] = (out["family"] / out["pair"]).round(3)
    return out.round(4)


def k_effect(seeded: pd.DataFrame) -> pd.DataFrame:
    """What five target measurements buy on top of a cross-system context."""
    d = seeded[seeded.task.str.startswith("xsys_pair_")].copy()
    d["dataset"] = d.split.map(DATASET_LABEL).fillna(d.split)
    d["k"] = d.task.str.extract(r"_k(\d+)$").astype(int)
    out = (
        d.groupby(["dataset", "method", "k"])["mae"].mean().unstack("k").reset_index()
    )
    if {0, 5} <= set(out.columns):
        out["k5_over_k0"] = (out[5] / out[0]).round(3)
    return out.round(4)


def availability(run_dir) -> pd.DataFrame:
    path = run_dir / "unavailable.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return pd.DataFrame(columns=["method", "split", "n_cells", "example_reason"])
    d = pd.read_csv(path)
    return (
        d.groupby(["method", "split"])
        .agg(n_cells=("system_id", "size"), example_reason=("reason", "first"))
        .reset_index()
    )


def to_markdown(
    seeded: pd.DataFrame, diff: pd.DataFrame, keff: pd.DataFrame, avail: pd.DataFrame
) -> str:
    lines = [
        "# S2.4 — Stage 2 benchmark",
        "",
        "Regenerated from saved predictions: `python experiments/s24_report.py`.",
        "",
        "**GP is absent by decision**, not by oversight: an exact GP costs 114 s per "
        "system against 12 s for the slowest TFM, 57 hours for this grid against 12 "
        "for everything else combined (`reports/tables/s23_cost.csv`). `nrtl_fit` is "
        "absent because fitting one NRTL parameter set across a context drawn from "
        "different binaries is a category error, not a baseline.",
        "",
        "## Hold-out difficulty (MAE at k = 0)",
        "",
        "`pair` keeps both components available in other mixtures, `component` "
        "removes both, `family` removes a whole chemistry. Error should rise along "
        "that order.",
        "",
        diff.to_markdown(index=False),
        "",
        "## What five target measurements buy",
        "",
        "`k5_over_k0` below 1 means five measurements on the target mixture helped, "
        "on top of a 1,000-row context drawn from other mixtures.",
        "",
        keff.to_markdown(index=False),
        "",
        "**On D1 and D3 the k = 5 rows are measured on larger systems than the "
        "k = 0 rows**, because a system needs more than k points to leave a query "
        "set (`reports/tables/s23_coverage.csv`). The comparison is not like for "
        "like there; on D2 it is.",
        "",
    ]
    if len(avail):
        lines += [
            "## Cells a method could not serve",
            "",
            avail.to_markdown(index=False),
            "",
            "Empty by chemistry, not by failure. Averaging only over the systems a "
            "method could serve would flatter it, so the counts sit beside the "
            "numbers.",
            "",
        ]
    over = (
        seeded.groupby(["split", "method"])["n_overconfident"].sum().unstack("split")
    )
    over = over.loc[(over.sum(axis=1) > 0)] if len(over) else over
    if len(over):
        lines += [
            "## Rows where a model ruled the truth out",
            "",
            f"Query points assigned a log density below {OVERCONFIDENT_LOG_PROB:.0e}, "
            "summed over seeds and tasks:",
            "",
            over.fillna(0).astype(int).to_markdown(),
            "",
            "All of them are on D1's **family** hold-out, the hardest axis. The "
            "worst is a true `ln gamma` of 8.26 predicted as −2.03 with a "
            "predictive std of **0.005** — an error of ten with near-certainty "
            "attached. The *magnitude* of the log density there is an artefact of "
            "how `QuantileDist` extends a degenerate quantile set, so NLL is "
            "reported as a median; the *existence* of these rows is not an "
            "artefact and is the reason they are counted.",
            "",
        ]
    lines += [
        "## Coverage of the grid",
        "",
        seeded.groupby(["split", "task"])
        .agg(methods=("method", "nunique"), systems=("n_systems", "max"),
             rows=("n_rows", "sum"))
        .reset_index()
        .to_markdown(index=False),
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=list(DEFAULT_RUNS))
    args = parser.parse_args()

    frames, avails, missing = [], [], []
    for run in args.runs:
        run_dir = EVAL_DIR / run
        path = run_dir / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        frame = pd.read_parquet(path)
        frame = frame[~frame.method.isin(REPLACED_METHODS)]
        frames.append(frame)
        avails.append(availability(run_dir))

    unifac_dir = EVAL_DIR / UNIFAC_RUN
    if (unifac_dir / "predictions.parquet").exists():
        frames.append(pd.read_parquet(unifac_dir / "predictions.parquet"))
        avails.append(availability(unifac_dir))
    else:
        print(f"  [absent] {UNIFAC_RUN} -- UNIFAC excluded from this report")
    if missing:
        # Named, not silently skipped: a merged table missing a dataset must
        # not look like a complete one.
        print(f"  [absent] {', '.join(missing)} -- not yet run")
    if not frames:
        raise SystemExit(
            "no predictions found. Run:\n"
            "    python experiments/s14_eval.py --config configs/eval/s24_d1.yaml"
        )
    predictions = pd.concat(frames, ignore_index=True)

    seeded = per_seed(predictions)
    diff = holdout_difficulty(seeded)
    keff = k_effect(seeded)
    avail = (
        pd.concat(avails, ignore_index=True) if avails else pd.DataFrame()
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tables.accuracy_table(predictions).to_csv(TABLE_DIR / f"{PREFIX}_accuracy.csv", index=False)
    tables.calibration_table(predictions).to_csv(
        TABLE_DIR / f"{PREFIX}_calibration.csv", index=False
    )
    seeded.to_csv(TABLE_DIR / f"{PREFIX}_per_seed.csv", index=False)
    diff.to_csv(TABLE_DIR / f"{PREFIX}_holdout_difficulty.csv", index=False)
    keff.to_csv(TABLE_DIR / f"{PREFIX}_k_effect.csv", index=False)
    avail.to_csv(TABLE_DIR / f"{PREFIX}_unavailable.csv", index=False)
    (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(seeded, diff, keff, avail))

    print(diff.to_string(index=False))
    print()
    print(keff.to_string(index=False))
    print(f"\ntables -> reports/tables/{PREFIX}*.csv, {PREFIX}.md")


if __name__ == "__main__":
    main()
