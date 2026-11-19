"""S3.3 report: which prior settings should S3.4 continue-pretrain TabICLv2 on?

    python experiments/archive/s33_report.py

Six toy-TFM arms, three seeds each, scored identically on D2 by
``configs/eval/s33_ablation.yaml``. Two knobs move and nothing else does:

    domain ratio   fb_ratio000 / 025 / 050 / 100   thermo_frac 0 -> 1
    model count    fb_nrtl (1) / fb_ratio100 (2) / fb_three (3)

``fb_ratio100`` is the hinge of both sweeps -- the ratio sweep's 100% arm *is*
the count sweep's two-model arm -- so it appears in both tables by design
rather than by duplication.

**The selection rule was fixed before the numbers were read** (user, 2026-11-06):
consistency and 90% interval coverage decide, ln gamma MAE breaks ties. That
ordering follows the reframed claim in plan Section 1, where consistency and
calibration are the prior's distinctive contribution and accuracy is secondary
with a stated regime. If accuracy disagrees with the primary, the disagreement
is reported, not resolved quietly.

**An eligibility stage comes first, and it is load-bearing.** A flat prediction
satisfies Gibbs-Duhem and smoothness *trivially* -- which is why ``constant``
scores ~0 on those columns, as ``tables.consistency_table`` records in its own
docstring. Ranking six arms on consistency alone would therefore hand the
decision to whichever arm had collapsed hardest toward the context mean. So an
arm must first earn its place on accuracy, and only then is it ranked on
consistency.

Three numbers in the saved artifacts must NOT be read, and the report either
renames or omits them so they cannot be read by accident:

* ``final_eval_loss`` is each arm's loss **on its own prior**
  (``s13_pretrain.py:113-121`` builds the validation prior from the same
  ``prior_cfg`` with only a disjoint seed). Its clean monotone fall with
  ``thermo_frac`` mostly says thermodynamic tables are more predictable than
  random-MLP ones. It is carried here under a column name that says so.
* ``rejection_rate`` was structurally 1.0 in every run: the Framing B accept
  counter was missing until 2026-11-06 (see the correction in the S3.2 log).
  The per-*reason* counts were always sound and are what this reports.
* ``n_thermo_tables`` counts table draw *attempts*, including resample retries,
  not accepted tables. It is used only as a denominator, named as one.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from thermotfm.config import REPO_ROOT, controlled_diff, load_config
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, _color, _style

EVAL_DIR = REPO_ROOT / "results" / "eval"
PRETRAIN_DIR = REPO_ROOT / "results" / "pretrain"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s33"

RUN = "s33_ablation"
SPLIT = "d2_thermoml"
TASK = "xsys_pair_k0"
SEEDS = (0, 1, 2)

#: The reference that every consistency column has to be read against.
CONSTANT = "constant"

#: The domain-ratio sweep, in dose order. The order is the x-axis, so it is
#: declared once here rather than sorted on later.
RATIO_ARMS = (
    ("fb_ratio000", 0.00),
    ("fb_ratio025", 0.25),
    ("fb_ratio050", 0.50),
    ("fb_ratio100", 1.00),
)

#: The model-count sweep, in increasing number of thermodynamic models.
COUNT_ARMS = (
    ("fb_nrtl", 1, "nrtl"),
    ("fb_ratio100", 2, "nrtl+wilson"),
    ("fb_three", 3, "nrtl+wilson+uniquac"),
)

ARMS = tuple(dict.fromkeys([a for a, _ in RATIO_ARMS] + [a for a, _, _ in COUNT_ARMS]))

#: Settings that are allowed to differ between two arms of a controlled sweep.
#: ``prior``/``prior_config``/``run_name`` are the intended difference; ``seed``
#: indexes the replicate; the last three are *outputs* written after training,
#: not settings, so they differ by construction.
ALLOWED_RUN_DIFFERENCES = {
    "run_name",
    "prior_config",
    "prior",
    "seed",
    "final_eval_loss",
    "total_train_seconds",
    "device_resolved",
    "_config_path",
}

#: Consistency columns the selection rule reads, lower-is-better.
SELECTION_CONSISTENCY = ("gd_residual_norm", "pure_limit_max")


def _script_module(stem: str):
    """Import a sibling experiment script; `experiments/` is not a package.

    The idiom is `s25a_report.py:70`'s. Used rather than a `sys.path` insert
    because that mutates global state on every call and resolves differently
    depending on the working directory.
    """
    # Pipeline scripts sit in `experiments/`, retired ones beside this file.
    path = REPO_ROOT / "experiments" / f"{stem}.py"
    if not path.exists():
        path = REPO_ROOT / "experiments" / "archive" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module
    spec.loader.exec_module(module)
    return module


def _s25_module():
    """Import `s25_report.py` for its gate constants; scripts are not a package.

    Imported rather than retyped so S3.3 and S2.5 quote the same band and the
    same oscillation ceiling. Copying two floats is how two logs come to
    disagree about what "in band" means.
    """
    return _script_module("s25_report")


S25 = _s25_module()
G4_BAND = S25.G4_BAND
OSCILLATION_CEILING = S25.OSCILLATION_CEILING


# -- loading ---------------------------------------------------------------- #


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions and consistency rows from the one evaluation run."""
    run_dir = EVAL_DIR / RUN
    pred_path, cons_path = run_dir / "predictions.parquet", run_dir / "consistency.parquet"
    if not pred_path.exists():
        raise SystemExit(
            f"{pred_path} is missing. Score the arms first:\n"
            f"    python experiments/run_inference.py --config configs/eval/{RUN}.yaml"
        )
    predictions = pd.read_parquet(pred_path)
    consistency = (
        pd.read_parquet(cons_path) if cons_path.exists() else pd.DataFrame()
    )
    if consistency.empty:
        print("WARNING: no consistency rows; the dense grid did not run.")
    seeds = sorted(predictions["seed"].unique())
    if len(seeds) < len(SEEDS):
        print(f"WARNING: {len(seeds)} of {len(SEEDS)} seeds present: {seeds}")
    return predictions, consistency


def _run_dirs() -> list[tuple[str, int]]:
    """``(arm, seed)`` for every checkpoint directory that completed."""
    out = []
    for arm in ARMS:
        for seed in SEEDS:
            if (PRETRAIN_DIR / f"{arm}_seed{seed}" / "COMPLETE").exists():
                out.append((arm, seed))
    return out


# -- guard ------------------------------------------------------------------ #


def controlled_check() -> pd.DataFrame:
    """Is this actually a controlled comparison? Checked twice, two ways.

    ``source=config_file`` replays `s13_pretrain.assert_controlled`'s check over
    the committed `configs/pretrain/fb_*.yaml`: every arm of the group must
    agree outside the prior. That is the check the sweep itself ran, and it is
    repeated because a config can be edited after a run.

    ``source=result_dir`` is the part nothing checked until now, and it is the
    one that matters for a *report*: the configs on disk today are not
    necessarily the configs these 18 checkpoints were trained under. So the
    saved `config.yaml` snapshots are diffed against each other instead.

    Stated first in the log for the reason the S2.5a log states its guards
    first: every number after it is void if it fails.
    """
    rows = []

    s13 = _script_module("s13_pretrain")
    ALLOWED_DIFFERENCES, sibling_arms = s13.ALLOWED_DIFFERENCES, s13.sibling_arms

    for arm in ARMS:
        path = REPO_ROOT / "configs" / "pretrain" / f"{arm}.yaml"
        siblings = sibling_arms(path)
        cfg = load_config(path)
        bad = {
            other.stem: sorted(
                controlled_diff(cfg, load_config(other), allowed=ALLOWED_DIFFERENCES)
            )
            for other in siblings
        }
        bad = {k: v for k, v in bad.items() if v}
        covers = (set(ARMS) - {arm}) <= {other.stem for other in siblings}
        rows.append(
            {
                "source": "config_file",
                "arm": arm,
                "seed": pd.NA,
                "n_siblings": len(siblings),
                "covers_the_ablation": covers,
                "differs_outside_prior": "; ".join(
                    f"{k}: {','.join(v)}" for k, v in bad.items()
                ),
                # Every S3.3 arm must be among this one's siblings, and none of
                # them may differ outside the prior. **Not** `len(siblings) ==
                # len(ARMS) - 1`: that said "the sibling group is exactly
                # S3.3", which was an accident of timing. S3.5 added four more
                # variants over the same `_base_fb.yaml`, so the group is
                # larger and the check correspondingly *stronger* -- every one
                # of them is also controlled against. A guard that fails
                # because the comparison widened is testing the calendar.
                "ok": bool(not bad and covers),
            }
        )

    runs = _run_dirs()
    if runs:
        ref_arm, ref_seed = runs[0]
        ref = yaml.safe_load(
            (PRETRAIN_DIR / f"{ref_arm}_seed{ref_seed}" / "config.yaml").read_text()
        )
        for arm, seed in runs:
            got = yaml.safe_load(
                (PRETRAIN_DIR / f"{arm}_seed{seed}" / "config.yaml").read_text()
            )
            keys = (set(ref) | set(got)) - ALLOWED_RUN_DIFFERENCES
            differing = sorted(k for k in keys if ref.get(k) != got.get(k))
            rows.append(
                {
                    "source": "result_dir",
                    "arm": arm,
                    "seed": seed,
                    "n_siblings": len(runs) - 1,
                    "differs_outside_prior": ",".join(differing),
                    "ok": not differing,
                }
            )
    return pd.DataFrame(rows)


# -- provenance ------------------------------------------------------------- #


def pretrain_cost() -> pd.DataFrame:
    """Steps, wall clock and the own-prior validation loss, per arm.

    ``final_eval_loss_on_own_prior`` is named that way on purpose. Each arm's
    validation batches come from its *own* prior, so the column ranks nothing:
    it falls monotonically with ``thermo_frac`` largely because thermodynamic
    tables are more predictable than random-MLP ones. It is provenance for what
    the cluster did, and the cross-arm answer lives in the D2 tables.
    """
    rows = []
    for arm, seed in _run_dirs():
        d = PRETRAIN_DIR / f"{arm}_seed{seed}"
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        hist = json.loads((d / "history.json").read_text())
        n_steps = len(hist["steps"])
        rows.append(
            {
                "arm": arm,
                "seed": seed,
                "n_steps": n_steps,
                "batch_size": cfg["pretrain"]["batch_size"],
                "seconds": cfg["total_train_seconds"],
                "seconds_per_step": cfg["total_train_seconds"] / n_steps,
                "final_eval_loss_on_own_prior": cfg["final_eval_loss"],
            }
        )
    per_run = pd.DataFrame(rows)
    out = (
        per_run.groupby("arm", sort=False)
        .agg(
            n_seeds=("seed", "size"),
            n_steps=("n_steps", "max"),
            batch_size=("batch_size", "max"),
            hours_mean=("seconds", lambda s: s.mean() / 3600),
            seconds_per_step_mean=("seconds_per_step", "mean"),
            final_eval_loss_on_own_prior_mean=("final_eval_loss_on_own_prior", "mean"),
            final_eval_loss_on_own_prior_std=("final_eval_loss_on_own_prior", "std"),
        )
        .reset_index()
    )
    out["loss_comparable_across_arms"] = False
    out["total_cpu_hours"] = per_run["seconds"].sum() / 3600
    return out.set_index("arm").loc[list(ARMS)].reset_index()


def prior_rejections() -> pd.DataFrame:
    """Per-reason generation rejections, normalised by thermo table attempts.

    The accept-side counter was missing when these runs were made, so
    ``rejection_rate`` in the saved ``prior_stats.json`` is structurally 1.0 and
    is not read here. The per-reason counts are unaffected, and the one
    denominator that *is* recorded is ``n_thermo_tables`` -- which counts table
    draw attempts including resample retries, so the normalised column is named
    for what it is rather than for a per-system rate nobody recorded.

    ``thermo_frac_realised`` is computed from the two ``MixedPrior`` counters
    and is therefore correct; it is the check that each arm drew the mixture it
    asked for.
    """
    rows = []
    for arm, seed in _run_dirs():
        stats = json.loads(
            (PRETRAIN_DIR / f"{arm}_seed{seed}" / "prior_stats.json").read_text()
        )
        reasons = stats.get("thermo", {}).get("generation_stats", {}).get("reasons", {})
        attempts = stats.get("n_thermo_tables", 0)
        rows.append(
            {
                "arm": arm,
                "seed": seed,
                "thermo_frac_requested": stats.get("thermo_frac_requested"),
                "thermo_frac_realised": stats.get("thermo_frac_realised"),
                "thermo_table_attempts": attempts,
                "rejected_systems": sum(reasons.values()),
                "degenerate": reasons.get("degenerate", 0),
                "ln_gamma_out_of_range": reasons.get("ln_gamma_out_of_range", 0),
            }
        )
    per_run = pd.DataFrame(rows)
    out = (
        per_run.groupby("arm", sort=False)
        .agg(
            n_seeds=("seed", "size"),
            thermo_frac_requested=("thermo_frac_requested", "max"),
            thermo_frac_realised_mean=("thermo_frac_realised", "mean"),
            thermo_table_attempts_mean=("thermo_table_attempts", "mean"),
            rejected_systems_mean=("rejected_systems", "mean"),
            degenerate_mean=("degenerate", "mean"),
            ln_gamma_out_of_range_mean=("ln_gamma_out_of_range", "mean"),
        )
        .reset_index()
    )
    out["rejections_per_thermo_table_attempt"] = np.where(
        out["thermo_table_attempts_mean"] > 0,
        out["rejected_systems_mean"] / out["thermo_table_attempts_mean"].replace(0, np.nan),
        np.nan,
    )
    out["accept_counter_valid_in_these_runs"] = False
    return out.set_index("arm").loc[list(ARMS)].reset_index()


# -- the two sweeps --------------------------------------------------------- #


def prediction_spread(predictions: pd.DataFrame) -> pd.DataFrame:
    """How much does each arm's prediction actually vary within a system?

    The consistency columns cannot answer this and will mislead if asked: a
    prediction that has collapsed toward the context mean satisfies
    Gibbs-Duhem and smoothness *because* it stopped varying, and scores better
    than any arm that is genuinely predicting. "Collapsed" therefore has to be
    measured rather than inferred from a suspiciously good residual.

    Measured on the scored queries themselves -- std of ``pred_mean`` within a
    system, median over systems inside a seed, then mean +/- std across seeds,
    the same order every other table here uses. ``constant`` predicts one value
    per system and so sits at exactly 0 by construction; it is the floor this
    column is read against, and the ground truth is the ceiling.
    """
    rows = []
    for (method, seed, system), g in predictions.groupby(
        ["method", "seed", "system_id"], sort=True
    ):
        rows.append(
            {
                "method": method,
                "seed": seed,
                "system_id": system,
                "pred_spread": float(g["pred_mean"].std(ddof=0)),
                "truth_spread": float(g["y_true"].std(ddof=0)),
            }
        )
    per_system = pd.DataFrame(rows)
    per_seed = (
        per_system.groupby(["method", "seed"], sort=True)[["pred_spread", "truth_spread"]]
        .median()
        .reset_index()
    )
    out = tables._summarise(per_seed, ["pred_spread", "truth_spread"], ["method"])
    truth = out["truth_spread_mean"].max()
    out["pred_spread_over_truth"] = out["pred_spread_mean"] / truth
    return out


def _arm_metrics(predictions: pd.DataFrame, consistency: pd.DataFrame) -> pd.DataFrame:
    """One row per method: accuracy, calibration and consistency side by side.

    The three come from `thermotfm.reports.tables`, so each is the statistic the
    project already settled on -- in particular `consistency_table` is the
    median over systems within a seed, then mean +/- std across seeds, which is
    the corrected form of the statistic the S2.1 table got wrong.

    `consistency.parquet` carries no `task` column, so the consistency frame
    keys on (split, method) while accuracy keys on (split, task, method). S3.3
    has exactly one task, so the join drops `task` rather than pivoting it.
    """
    acc = tables.accuracy_table(predictions)
    cal = tables.calibration_table(predictions)
    merged = acc.merge(cal, on=["split", "task", "method", "n_seeds"], how="outer")
    if not consistency.empty:
        cons = tables.consistency_table(consistency)
        merged = merged.merge(
            cons.drop(columns=["n_seeds"]), on=["split", "method"], how="left"
        )
    merged = merged.merge(
        prediction_spread(predictions).drop(columns=["n_seeds"]), on="method", how="left"
    )
    merged["coverage_in_g4_band"] = merged["coverage_90_mean"].between(*G4_BAND)
    if "slope_oscillation_mean" in merged:
        merged["oscillation_below_ceiling"] = (
            merged["slope_oscillation_mean"] <= OSCILLATION_CEILING
        )
    return merged


REPORT_COLUMNS = [
    "mae_mean",
    "pred_spread_mean",
    "pred_spread_over_truth",
    "truth_spread_mean",
    "mae_std",
    "rmse_mean",
    "coverage_90_mean",
    "coverage_90_std",
    "coverage_in_g4_band",
    "interval_width_90_mean",
    "nll_median_mean",
    "gd_residual_norm_mean",
    "gd_integral_mismatch_norm_mean",
    "pure_limit_max_mean",
    "roughness_norm_mean",
    "slope_oscillation_mean",
    "oscillation_below_ceiling",
]


def _sweep(metrics: pd.DataFrame, knob: pd.DataFrame) -> pd.DataFrame:
    """Attach a sweep's knob column to the per-arm metrics, in dose order."""
    cols = [c for c in REPORT_COLUMNS if c in metrics.columns]
    out = knob.merge(
        metrics[["method", *cols]].rename(columns={"method": "arm"}), on="arm", how="left"
    )
    reference = metrics[metrics["method"] == CONSTANT]
    if not reference.empty:
        ref = reference.iloc[0]
        for col in ("mae_mean", "gd_residual_norm_mean", "pure_limit_max_mean"):
            if col in ref:
                out[f"constant_{col}"] = ref[col]
    return out


def domain_ratio(metrics: pd.DataFrame) -> pd.DataFrame:
    """The dose-response axis: thermo_frac 0.00 -> 1.00 at a fixed model set."""
    knob = pd.DataFrame(RATIO_ARMS, columns=["arm", "thermo_frac"])
    return _sweep(metrics, knob)


def model_count(metrics: pd.DataFrame) -> pd.DataFrame:
    """One, two or three thermodynamic models at thermo_frac 1.00."""
    knob = pd.DataFrame(COUNT_ARMS, columns=["arm", "n_models", "models"])
    return _sweep(metrics, knob)


# -- the pre-registered decision -------------------------------------------- #


def arm_selection(metrics: pd.DataFrame) -> pd.DataFrame:
    """Apply the rule fixed before the numbers were read, and show the working.

    Stage 1, eligibility. An arm must beat ``constant`` on MAE and sit within
    one pooled seed-std of the best arm's MAE. Without this the rule would be
    gameable by collapse: a flat predictor scores near-perfect Gibbs-Duhem and
    smoothness precisely *because* it has stopped predicting, so consistency
    alone would select the arm that had learned least.

    Stage 2, ranking among the eligible: coverage inside the G4 band first,
    then oscillation below the S2.4b ceiling, then the mean rank over
    ``gd_residual_norm`` and ``pure_limit_max``, with MAE as the tiebreak.

    Every intermediate is a column, so the choice can be audited rather than
    taken on trust -- and so a reader can see whether accuracy and consistency
    agreed, which the log has to state either way.
    """
    df = metrics[metrics["method"].isin(ARMS)].copy()
    df = df.rename(columns={"method": "arm"})

    ref = metrics[metrics["method"] == CONSTANT]
    constant_mae = float(ref["mae_mean"].iloc[0]) if not ref.empty else np.inf

    best_mae = float(df["mae_mean"].min())
    # pandas std is ddof=1, so a single seed gives NaN for every arm. Left as
    # NaN the comparison below is NaN -> False everywhere, and the rule would
    # rule out all six arms and select nothing -- silently, since an empty
    # selection looks like a decision not yet made rather than a bug. A
    # single-seed run has no measurable scatter, so the tolerance is zero, and
    # `pooled_seed_std_mae` records which of the two happened.
    pooled_std = float(np.nan_to_num(df["mae_std"].mean(), nan=0.0))
    df["beats_constant"] = df["mae_mean"] < constant_mae
    df["within_seed_scatter_of_best"] = df["mae_mean"] <= best_mae + pooled_std
    df["eligible"] = df["beats_constant"] & df["within_seed_scatter_of_best"]
    df["ineligible_because"] = np.where(
        df["eligible"],
        "",
        np.where(
            ~df["beats_constant"],
            "does not beat constant on MAE",
            f"MAE above best + pooled seed std ({best_mae:.4f} + {pooled_std:.4f})",
        ),
    )

    present = [c for c in SELECTION_CONSISTENCY if f"{c}_mean" in df.columns]
    if present:
        df["consistency_rank"] = (
            pd.concat([df[f"{c}_mean"].rank() for c in present], axis=1).mean(axis=1)
        )
    else:
        df["consistency_rank"] = np.nan

    order = df.sort_values(
        by=[
            "eligible",
            "coverage_in_g4_band",
            "oscillation_below_ceiling"
            if "oscillation_below_ceiling" in df
            else "eligible",
            "consistency_rank",
            "mae_mean",
        ],
        ascending=[False, False, False, True, True],
    )
    order["selection_order"] = range(1, len(order) + 1)
    order["selected"] = False
    eligible = order[order["eligible"]]
    if len(eligible):
        order.loc[eligible.index[0], "selected"] = True

    # Recorded whether or not they agree, because the rule says the
    # disagreement is reported rather than resolved.
    order["accuracy_best_arm"] = df.loc[df["mae_mean"].idxmin(), "arm"]
    order["primary_selected_arm"] = (
        order.loc[order["selected"], "arm"].iloc[0] if order["selected"].any() else ""
    )
    order["accuracy_and_primary_agree"] = (
        order["accuracy_best_arm"] == order["primary_selected_arm"]
    )
    # A "disagreement" between the two rules is only interesting if the
    # accuracy gap behind it is larger than the seed scatter, so the gap is a
    # column rather than something a reader has to subtract by hand.
    order["mae_gap_to_accuracy_best"] = order["mae_mean"] - best_mae
    order["mae_gap_exceeds_seed_std"] = (
        order["mae_gap_to_accuracy_best"] > order["mae_std"].fillna(0.0)
    )
    order["pooled_seed_std_mae"] = pooled_std
    order["constant_mae_mean"] = constant_mae

    keep = [
        "arm",
        "selection_order",
        "selected",
        "eligible",
        "ineligible_because",
        "mae_mean",
        "mae_std",
        "mae_gap_to_accuracy_best",
        "mae_gap_exceeds_seed_std",
        "beats_constant",
        "within_seed_scatter_of_best",
        "coverage_90_mean",
        "coverage_in_g4_band",
        "consistency_rank",
        *[f"{c}_mean" for c in present],
        "accuracy_best_arm",
        "primary_selected_arm",
        "accuracy_and_primary_agree",
        "pooled_seed_std_mae",
        "constant_mae_mean",
    ]
    if "oscillation_below_ceiling" in order:
        keep.insert(keep.index("consistency_rank"), "oscillation_below_ceiling")
    return order[[c for c in keep if c in order.columns]].reset_index(drop=True)


# -- figure ----------------------------------------------------------------- #


def ratio_response_figure(ratio: pd.DataFrame, counts: pd.DataFrame):
    """Dose-response along thermo_frac, with the model-count arms beside it.

    Three panels because the decision rule reads three things, and a reader
    should see whether they point the same way: accuracy, Gibbs-Duhem residual,
    and coverage against the G4 band.
    """
    # Spread comes BEFORE the Gibbs-Duhem panel on purpose. Read alone, that
    # panel says the two lowest-thermo arms are the most consistent -- and they
    # are, in the sense that a horizontal line satisfies Gibbs-Duhem exactly.
    # The spread panel is what stops a reader drawing the conclusion the
    # eligibility guard exists to block, so it has to be seen first.
    panels = [
        ("mae_mean", "mae_std", "ln gamma MAE", False, False),
        ("pred_spread_mean", "pred_spread_std", "prediction spread within a system",
         False, True),
        ("gd_residual_norm_mean", None, "Gibbs-Duhem residual (norm.)", False, False),
        ("coverage_90_mean", "coverage_90_std", "90% interval coverage", True, False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.0))
    for ax, (col, err, label, band, truth_line) in zip(axes, panels):
        if col not in ratio:
            continue
        ax.plot(
            ratio["thermo_frac"], ratio[col], color="#444444", lw=1.0, zorder=1,
        )
        for _, row in ratio.iterrows():
            ls, marker = _style(row["arm"])
            ax.errorbar(
                row["thermo_frac"],
                row[col],
                yerr=row[err] if err and not pd.isna(row.get(err)) else None,
                color=_color(row["arm"]),
                marker=marker,
                ms=8,
                capsize=3,
                lw=0,
                elinewidth=1.2,
                label=row["arm"],
                zorder=3,
            )
        # The count arms are not points on this axis; they sit at thermo_frac 1
        # by construction, so they are drawn as open markers to the right of it
        # rather than implying a trend they are not part of.
        for i, (_, row) in enumerate(counts.iterrows()):
            if row["arm"] in set(ratio["arm"]) or col not in row:
                continue
            ax.plot(
                1.08 + 0.06 * i,
                row[col],
                marker=_style(row["arm"])[1],
                color=_color(row["arm"]),
                mfc="none",
                ms=8,
                lw=0,
                label=f"{row['arm']} ({row['n_models']} model"
                      f"{'s' if row['n_models'] != 1 else ''}, thermo_frac 1)",
                zorder=3,
            )
        if truth_line and "truth_spread_mean" in ratio:
            ax.axhline(
                ratio["truth_spread_mean"].iloc[0], color="#000000", ls="--", lw=1.0,
                zorder=0,
            )
            ax.text(
                0.02, 0.92, "measured data", fontsize=7, color="#000000",
                transform=ax.transAxes,
            )
            ax.text(
                0.02, 0.06, "flat prediction", fontsize=7, color="#9a9a9a",
                transform=ax.transAxes,
            )
        if band:
            ax.axhspan(*G4_BAND, color="#52514e", alpha=0.10, zorder=0)
            ax.text(
                0.02, G4_BAND[1] + 0.01, "G4 band", fontsize=7, color="#52514e",
                transform=ax.get_yaxis_transform(),
            )
        if "constant_" + col in ratio:
            ax.axhline(
                ratio["constant_" + col].iloc[0], color="#9a9a9a", ls=":", lw=1.2,
                zorder=0,
            )
        # The count arms all sit AT thermo_frac 1; they are offset to the right
        # only so they do not overplot. The divider says so, because without it
        # an open marker at x = 1.14 reads as a ratio above 1.
        ax.axvline(1.04, color="#cccccc", lw=0.8, zorder=0)
        ax.set_xlabel("thermo_frac")
        ax.set_ylabel(label)
        ax.set_xticks([0.0, 0.25, 0.5, 1.0])
        ax.set_xlim(-0.08, 1.30)
    handles, labels = axes[0].get_legend_handles_labels()
    seen: dict[str, object] = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    fig.legend(
        seen.values(), seen.keys(), loc="lower center", ncol=6, frameon=False,
        fontsize=8, bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        "S3.3 prior ablation on D2 (xsys_pair_k0, 3 seeds); dotted line = constant. "
        "Panel 2 is why panel 3 cannot be read on its own: a flat prediction "
        "satisfies Gibbs-Duhem exactly.",
        fontsize=9,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{PREFIX}_ratio_response.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# -- entry point ------------------------------------------------------------ #


def markdown(metrics: pd.DataFrame, ratio: pd.DataFrame, counts: pd.DataFrame,
             selection: pd.DataFrame) -> str:
    """The human-readable summary, built from the same frames as the CSVs."""
    acc_like = metrics.copy()
    parts = [
        f"# S3.3 prior ablations ({RUN}, {SPLIT}, {TASK})\n",
        "Six arms, two knobs, three seeds. Selection rule fixed in advance:\n"
        "consistency and coverage decide, MAE breaks ties.\n",
    ]
    for metric, title, lower in (
        ("mae", "Accuracy (ln gamma MAE)", True),
        ("coverage_90", "90% interval coverage", False),
        ("gd_residual_norm", "Gibbs-Duhem residual (normalised)", True),
        ("pure_limit_max", "Pure-component limit violation", True),
    ):
        if f"{metric}_mean" in acc_like:
            parts.append(
                tables.to_markdown(
                    tables.format_mean_std(acc_like, metric, lower_is_better=lower),
                    title,
                )
            )
    parts.append("### Domain ratio\n\n" + ratio.to_markdown(index=False) + "\n")
    parts.append("### Model count\n\n" + counts.to_markdown(index=False) + "\n")
    parts.append("### Selection\n\n" + selection.to_markdown(index=False) + "\n")
    return "\n".join(parts)


def main() -> None:
    predictions, consistency = load()
    metrics = _arm_metrics(predictions, consistency)
    ratio = domain_ratio(metrics)
    counts = model_count(metrics)
    selection = arm_selection(metrics)

    frames = {
        "controlled_check": controlled_check(),
        "accuracy": tables.accuracy_table(predictions),
        "calibration": tables.calibration_table(predictions),
        "consistency": tables.consistency_table(consistency) if not consistency.empty
        else pd.DataFrame(),
        "domain_ratio": ratio,
        "model_count": counts,
        "prediction_spread": prediction_spread(predictions),
        "prior_rejections": prior_rejections(),
        "arm_selection": selection,
        "pretrain_cost": pretrain_cost(),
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
    md.write_text(markdown(metrics, ratio, counts, selection))
    print(f"wrote {md.relative_to(REPO_ROOT)}")

    fig = ratio_response_figure(ratio, counts)
    print(f"wrote {fig.relative_to(REPO_ROOT)}")

    guard = frames["controlled_check"]
    if not guard["ok"].all():
        print("\nGUARD FAILED: the arms are not a controlled comparison.")
        print(guard[~guard["ok"]].to_string(index=False))
    chosen = selection[selection["selected"]]
    if len(chosen):
        row = chosen.iloc[0]
        print(f"\nselected arm (pre-registered rule): {row['arm']}")
        print(f"  accuracy-best arm: {row['accuracy_best_arm']}"
              f"   agree: {bool(row['accuracy_and_primary_agree'])}")


if __name__ == "__main__":
    main()
