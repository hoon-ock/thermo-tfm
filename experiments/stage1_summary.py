"""Stage 1 cross-split rollup: the aggregates the synthesis report quotes.

    python experiments/stage1_summary.py

Stage 1 produced per-split tables (S1.4 synthetic, S1.6 toy-real) but never a
table that compares the two prior arms *across* splits. The Stage 1 synthesis
log needs exactly that: how often the thermodynamic arm beats the general arm,
by how much, how many tasks each method's 90% interval actually covers, and
which consistency columns the thermodynamic arm wins.

Those four aggregates were first computed interactively, which is precisely
what CLAUDE.md forbids for anything a log quotes: three separate errors in this
project came from hand-typed aggregates (``pooled`` in S1.7c, the S2.1
consistency table, the first S2.2a smoke table). So they are computed here, by
a script that **reads only committed CSVs under** ``reports/tables/`` -- no
model, no checkpoint, no generator, no split file. Every number in
``docs/log/2026-11-06-stage1-synthesis.md`` can be traced back to one of these.

Two statistics are easy to get subtly wrong, and both are pinned by tests:

* ``median_ratio`` is the **median over tasks of the per-task ratio**, never a
  ratio of pooled means. A pooled ratio is dominated by whichever task happens
  to have the largest errors, which is how the S2.1 table went wrong.
* ``slope_oscillation`` is **undefined** for a flat prediction (the ``constant``
  baseline): total variation of the first derivative divided by its range is
  0/0. It arrives as NaN and must stay NaN -- counting it as a pass was a real
  bug in ``s25_report.py``, where a flat line scored perfect consistency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: Gate G4 as written in the research plan: "90% intervals cover roughly 80-95%
#: of observations". Inclusive at both ends.
BAND_LOW = 0.80
BAND_HIGH = 0.95

#: The one consistency statistic with a universal bound: over ~8,900 random
#: analytic NRTL/Wilson/UNIQUAC systems the maximum was 2.66 and none exceeded
#: 3.0 (:mod:`thermotfm.eval.consistency`). Same value as s24b_report.py and
#: s25_report.py; a curve above it could not have come from a valid
#: excess-Gibbs-energy model.
OSCILLATION_CEILING = 2.66

#: Is a method's predictive uncertainty **intrinsic to its own formulation**,
#: or did this project attach one? Only intrinsic rows are comparable on
#: calibration: an attached interval measures our modelling choice, not the
#: method. Note that "derived from the data" is not the same as intrinsic -- a
#: residual plug-in is computed from data and is still one arbitrary choice
#: among several (bootstrap, delta method, Bayesian posterior).
UNCERTAINTY_SOURCE = {
    "toy_tfm_thermo": "intrinsic",   # the trained binned density IS the output
    "toy_tfm_general": "intrinsic",
    "gp": "intrinsic",               # posterior variance is what a GP is
    "nrtl_fit": "attached",          # residual plug-in; ignores parameter uncertainty
    "constant": "attached",          # context standard deviation
    "unifac": "attached",            # hand-set sigma = 0.2
}

#: Standard-normal quantile at 0.95, i.e. the half-width of a Gaussian 90%
#: central interval in units of sigma. Used only to invert a reported width
#: back into the sigma that produced it. That inversion is **exact** for the
#: four Gaussian methods and a **reading aid** for the toy TFMs, whose Riemann
#: interval need not be symmetric and which have no sigma parameter at all.
Z_90 = 1.6448536269514722

#: A method whose 90% interval width varies by no more than this across all
#: tasks is not predicting an uncertainty, it is reporting an assumed constant.
WIDTH_CONSTANT_TOL = 1e-9

#: The two pretrained arms. Identical architecture and compute; only the prior
#: differs, which is the whole point of the Stage 1 comparison.
THERMO_ARM = "toy_tfm_thermo"
GENERAL_ARM = "toy_tfm_general"

#: Consistency columns, all lower-is-better, in the order the report reads them.
CONSISTENCY_COLUMNS = (
    "pure_limit_max_mean",
    "gd_residual_norm_mean",
    "gd_integral_mismatch_norm_mean",
    "roughness_norm_mean",
    "slope_oscillation_mean",
)

#: Splits in increasing distance from the thermodynamic prior. The report reads
#: the rollup as a trend along this axis, so the order is part of the result.
SPLIT_ORDER = ("synth_id", "synth_ood_uniquac", "toy_real")

ACCURACY_SOURCES = (
    "s14_toy_synth_accuracy.csv",  # synth_id, synth_ood_uniquac
    "s16_toy_real_accuracy.csv",  # toy_real
)


def _read(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(REPO_ROOT)} is missing. This script only re-reads "
            "committed results; run the step that produces it first."
        )
    return pd.read_csv(path)


def accuracy_rollup() -> pd.DataFrame:
    """Per (split, task): the two arms' MAE and their ratio.

    ``ratio`` is ``general / thermo``, so above 1 means the thermodynamic prior
    helped. One row per task, which is the unit the median is taken over.
    """
    frames = [_read(name) for name in ACCURACY_SOURCES]
    acc = pd.concat(frames, ignore_index=True)
    arms = acc[acc["method"].isin([THERMO_ARM, GENERAL_ARM])]
    wide = arms.pivot_table(index=["split", "task"], columns="method", values="mae_mean")

    missing = [arm for arm in (THERMO_ARM, GENERAL_ARM) if arm not in wide.columns]
    if missing:
        raise ValueError(f"accuracy tables contain no rows for {missing}")

    out = wide.reset_index().rename(
        columns={THERMO_ARM: "mae_thermo", GENERAL_ARM: "mae_general"}
    )
    out["ratio_general_over_thermo"] = out["mae_general"] / out["mae_thermo"]
    out["thermo_wins"] = out["mae_thermo"] < out["mae_general"]
    out["split"] = pd.Categorical(out["split"], categories=SPLIT_ORDER, ordered=True)
    return out.sort_values(["split", "task"]).reset_index(drop=True)


def accuracy_by_split(rollup: pd.DataFrame) -> pd.DataFrame:
    """One row per split. ``median_ratio`` is a median over tasks, not pooled."""
    rows = []
    for split, group in rollup.groupby("split", observed=True, sort=True):
        lost = sorted(group.loc[~group["thermo_wins"], "task"])
        rows.append(
            {
                "split": split,
                "n_tasks": int(len(group)),
                "thermo_wins": int(group["thermo_wins"].sum()),
                "median_ratio": float(group["ratio_general_over_thermo"].median()),
                "min_ratio": float(group["ratio_general_over_thermo"].min()),
                "max_ratio": float(group["ratio_general_over_thermo"].max()),
                "lost_tasks": ";".join(lost),
            }
        )
    return pd.DataFrame(rows)


def calibration_band() -> pd.DataFrame:
    """Per method: coverage against the G4 band, **and interval width**.

    Counts are inclusive at both 0.80 and 0.95. ``misses`` records the task and
    its coverage, because *which direction* a method fails in is the result --
    an overconfident fit and an interval so wide it says nothing both sit
    outside the band and mean opposite things.

    Width is reported alongside coverage because **coverage alone is gameable**:
    any coverage target is reachable by widening the intervals until they say
    nothing. Two methods at the same coverage are not equally useful, and the
    narrower one is better calibrated in the only sense that matters. Medians
    are over the 8 tasks, matching the coverage convention -- not pooled.

    ``width_is_constant`` flags a method whose interval never responds to the
    data. That is not a calibration result but a property of an assumed sigma
    attached by the wrapper, and such a method must be read out of the
    calibration comparison rather than ranked in it.
    """
    cal = _read("s16_toy_real_calibration.csv")

    unclassified = sorted(set(cal["method"]) - set(UNCERTAINTY_SOURCE))
    if unclassified:
        raise ValueError(
            f"methods absent from UNCERTAINTY_SOURCE: {unclassified}. Classify a new "
            "baseline deliberately -- it must not default into the calibration ranking."
        )

    rows = []
    for method, group in cal.groupby("method", sort=True):
        cov = group["coverage_90_mean"]
        width = group["interval_width_90_mean"]
        in_band = (cov >= BAND_LOW) & (cov <= BAND_HIGH)
        misses = group.loc[~in_band].sort_values("task")
        rows.append(
            {
                "method": method,
                "uncertainty_source": UNCERTAINTY_SOURCE[method],
                "rankable": UNCERTAINTY_SOURCE[method] == "intrinsic",
                "n_tasks": int(len(group)),
                "n_in_band": int(in_band.sum()),
                "coverage_median": float(cov.median()),
                "coverage_min": float(cov.min()),
                "coverage_max": float(cov.max()),
                "width_median": float(width.median()),
                "width_min": float(width.min()),
                "width_max": float(width.max()),
                "width_is_constant": bool(float(width.max() - width.min()) <= WIDTH_CONSTANT_TOL),
                "misses": ";".join(
                    f"{t}={c:.3f}" for t, c in zip(misses["task"], misses["coverage_90_mean"])
                ),
            }
        )
    out = pd.DataFrame(rows)
    # Intrinsic rows first, so the CSV's own row order carries the distinction.
    return out.sort_values(
        ["rankable", "n_in_band", "method"], ascending=[False, False, True]
    ).reset_index(drop=True)


def consistency_rollup() -> pd.DataFrame:
    """toy-real consistency per method, with the two flags the report needs.

    ``thermo_better_than_general`` is counted over the columns where both arms
    have a finite score, so a NaN never silently becomes a win or a loss.
    """
    cons = _read("s16_toy_real_consistency.csv")
    columns = [c for c in CONSISTENCY_COLUMNS if c in cons.columns]
    if len(columns) != len(CONSISTENCY_COLUMNS):
        missing = set(CONSISTENCY_COLUMNS) - set(columns)
        raise ValueError(f"consistency table is missing {sorted(missing)}")

    indexed = cons.set_index("method")
    for arm in (THERMO_ARM, GENERAL_ARM):
        if arm not in indexed.index:
            raise ValueError(f"consistency table contains no row for {arm}")
    thermo = indexed.loc[THERMO_ARM, columns]
    general = indexed.loc[GENERAL_ARM, columns]

    comparable = thermo.notna() & general.notna()
    n_better = int((thermo[comparable] < general[comparable]).sum())

    out = cons[["method", *columns]].copy()
    # Lower is better on every column, so a strict "<" is the win test.
    out["thermo_better_than_general"] = [
        f"{n_better}/{int(comparable.sum())}" if m == THERMO_ARM else ""
        for m in out["method"]
    ]
    osc = out["slope_oscillation_mean"]
    # NaN stays NaN: a flat prediction has no slope range, so the statistic is
    # undefined rather than perfect.
    out["inside_oscillation_ceiling"] = np.where(
        osc.isna(), None, osc <= OSCILLATION_CEILING
    )
    out["oscillation_ceiling"] = OSCILLATION_CEILING
    return out.sort_values("gd_residual_norm_mean").reset_index(drop=True)


def interval_vs_error() -> pd.DataFrame:
    """Join accuracy to calibration: how big is each interval, in error units?

    No existing Stage 1 table puts these side by side, and the join is what
    makes coverage legible: coverage is very nearly a function of how large a
    method's interval is relative to its own typical error. A method whose
    half-width is barely above its MAE misses the error distribution's tail
    systematically, however reasonable the average looks.

    ``implied_sigma`` inverts the reported width back through
    :data:`Z_90`. Exact for the Gaussian baselines -- it recovers UNIFAC's
    assumed 0.2 on the nose -- and a reading aid only for the toy TFMs, which
    emit a binned density and have no sigma.

    Raises:
        ValueError: if either input has a ``(task, method)`` the other lacks.
            Silently dropping one is how a previous coverage table ended up
            comparing methods on disjoint samples.
    """
    acc = _read("s16_toy_real_accuracy.csv")[["task", "method", "mae_mean"]]
    cal = _read("s16_toy_real_calibration.csv")[
        ["task", "method", "interval_width_90_mean", "coverage_90_mean"]
    ]

    keys_acc = set(map(tuple, acc[["task", "method"]].to_numpy()))
    keys_cal = set(map(tuple, cal[["task", "method"]].to_numpy()))
    if keys_acc != keys_cal:
        only_acc = sorted(keys_acc - keys_cal)
        only_cal = sorted(keys_cal - keys_acc)
        raise ValueError(
            "accuracy and calibration tables disagree on (task, method): "
            f"accuracy-only={only_acc}, calibration-only={only_cal}"
        )

    out = acc.merge(cal, on=["task", "method"], how="inner").rename(
        columns={
            "mae_mean": "mae",
            "interval_width_90_mean": "interval_width_90",
            "coverage_90_mean": "coverage_90",
        }
    )
    out["half_width"] = out["interval_width_90"] / 2.0
    out["implied_sigma"] = out["half_width"] / Z_90
    # Per row, never from aggregated columns: a ratio of means is not the mean
    # of ratios and this column is read as a per-task statement.
    out["halfwidth_over_mae"] = out["half_width"] / out["mae"]
    return out.sort_values(["task", "halfwidth_over_mae"]).reset_index(drop=True)


def kshot_crossover() -> pd.DataFrame:
    """toy-real k-shot MAE per method, plus the thermo/nrtl_fit ratio per k.

    The crossover k -- the smallest k where the thermodynamic arm beats a
    k-point NRTL fit -- is gate G3's third criterion, so it is read off a
    committed table rather than asserted.
    """
    ks = _read("s16_toy_real_kshot.csv")
    wide = ks.pivot_table(index="k", columns="method", values="mae_mean")
    out = wide.reset_index()
    if THERMO_ARM in out.columns and "nrtl_fit" in out.columns:
        out["thermo_over_nrtl_fit"] = out[THERMO_ARM] / out["nrtl_fit"]
        out["thermo_beats_nrtl_fit"] = out[THERMO_ARM] < out["nrtl_fit"]
    return out


def _markdown(
    rollup: pd.DataFrame,
    by_split: pd.DataFrame,
    band: pd.DataFrame,
    cons: pd.DataFrame,
    ivse: pd.DataFrame,
    kshot: pd.DataFrame,
) -> str:
    lines = [
        "# Stage 1 rollup",
        "",
        "Cross-split aggregates for `docs/log/2026-11-06-stage1-synthesis.md`.",
        "Regenerated by `experiments/stage1_summary.py`, which reads only committed",
        "CSVs under `reports/tables/` -- no model, no checkpoint, no generator.",
        "",
        "`ratio_general_over_thermo` above 1 means the thermodynamic prior helped.",
        "",
        "## Accuracy by split",
        "",
        "`median_ratio` is the **median over tasks of the per-task ratio**, not a",
        "ratio of pooled means. Splits are ordered by distance from the prior.",
        "",
        by_split.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Accuracy per task",
        "",
        rollup.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Calibration: tasks inside the G4 band",
        "",
        f"Gate G4 asks that nominal 90% intervals cover {BAND_LOW:.2f}-{BAND_HIGH:.2f}",
        "of observations, inclusive. `misses` names the task and its coverage, because",
        "the direction of failure is the result: too narrow is overconfidence, too wide",
        "is an interval that says nothing.",
        "",
        "**Only `rankable` rows are comparable.** A method whose uncertainty was",
        "attached by its wrapper -- a residual plug-in, a context std, an assumed sigma --",
        "has a coverage that measures our modelling choice, not the method. Those rows",
        "are references, not competitors, and must not be ranked against the intrinsic",
        "ones.",
        "",
        "**Read coverage and width together.** Coverage alone is gameable -- any target",
        "is reachable by widening the intervals until they say nothing -- so two methods",
        "at equal coverage are not equally useful, and the narrower one is better",
        "calibrated in the only sense that matters. Widths are in `ln gamma` units.",
        "`width_is_constant` marks a method whose interval never responds to the data:",
        "that is an assumed sigma from its wrapper, not a calibration result, and such a",
        "method should be read out of the comparison rather than ranked in it.",
        "",
        band.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Consistency on toy-real",
        "",
        "Every column is lower-is-better. `slope_oscillation_mean` is NaN for a flat",
        f"prediction (undefined, not perfect); the ceiling is {OSCILLATION_CEILING}.",
        "",
        cons.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interval size in units of the method's own error",
        "",
        "Accuracy joined to calibration. `halfwidth_over_mae` is the column to read:",
        "coverage is very nearly a function of how large an interval is relative to the",
        "method's own typical error. `implied_sigma` inverts the width through the 0.95",
        "normal quantile -- exact for the Gaussian baselines (it recovers UNIFAC's",
        "assumed 0.2 exactly), a reading aid only for the toy TFMs, which emit a binned",
        "density and have no sigma parameter.",
        "",
        ivse.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## k-shot against a k-point NRTL fit",
        "",
        "`thermo_beats_nrtl_fit` True at the smallest k is gate G3's third criterion.",
        "",
        kshot.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    rollup = accuracy_rollup()
    by_split = accuracy_by_split(rollup)
    band = calibration_band()
    cons = consistency_rollup()
    ivse = interval_vs_error()
    kshot = kshot_crossover()

    written = []
    for frame, name in (
        (rollup, "stage1_accuracy_rollup.csv"),
        (by_split, "stage1_accuracy_by_split.csv"),
        (band, "stage1_calibration_band.csv"),
        (cons, "stage1_consistency_rollup.csv"),
        (ivse, "stage1_interval_vs_error.csv"),
        (kshot, "stage1_kshot_crossover.csv"),
    ):
        frame.to_csv(TABLE_DIR / name, index=False)
        written.append(TABLE_DIR / name)

    md = TABLE_DIR / "stage1_summary.md"
    md.write_text(_markdown(rollup, by_split, band, cons, ivse, kshot))
    written.append(md)

    for path in written:
        print(f"wrote {Path(path).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
