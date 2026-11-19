"""S3.4 report: does the thermodynamic prior beat a matched general prior at scale?

    python experiments/archive/s34_report.py

Stage 1 answered this for a toy TFM we pretrained ourselves. S3.4 asks it of a
production architecture -- TabICLv2 continued-pretrained from the released
checkpoint -- with the one comparison that makes the answer attributable to the
prior: two arms from the same checkpoint, the same number of steps, the same
table shapes, differing only in prior content.

Three things this report refuses to leave implicit, each because the first S3.4
run showed what happens when it is left implicit:

* **Which prior each checkpoint learned.** The first run trained the thermo arm
  on the placeholder two-model prior and nothing in its artifacts said so
  (reports/tables/s34_prior_provenance.csv, and the fix in
  `s34_make_prior.py`). :func:`provenance` reads the resolved config back out of
  the prior directory, so the claim "this is S3.3's answer" is a table row.
* **Whether the two arms were scored on the same systems.** S2.6 measured
  run-to-run MAE movement from partition alone at 0.045, larger than the entire
  spread among four frozen TFMs, so an unpaired arm comparison is not a
  comparison. :func:`arm_pairing_check` checks it from the `constant` rows,
  which are the partition and nothing else.
* **Whether either arm is still predicting.** S3.3 found a general prior at 42
  features collapses to a constant on cross-system D2, and three of the five
  consistency metrics are satisfied for free by collapse. A coverage or
  Gibbs-Duhem win by a flat line is not a win.

Consistency is reported on D2 only. D1 and D3 sit at x1 -> 0 and have no
composition curve to score; S2.4 sets `dense_grid: null` there for the same
reason, and reporting zeros would read as passes.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, _color, _style

EVAL_DIR = REPO_ROOT / "results" / "eval"
PRIOR_DIR = REPO_ROOT / "results" / "s34_prior"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s34"

ARMS = ("thermo", "general")
DATASETS = {"d1": "d1_brouwer", "d2": "d2_thermoml", "d3": "d3_ilthermo"}
SEEDS = (0, 1, 2)

#: The arm's method name in the saved predictions, from configs/eval/s34_*.yaml.
METHOD = {arm: f"tabicl_{arm}" for arm in ARMS}

#: Only D2 carries both activity coefficients on a dense grid.
DENSE_DATASET = "d2"

#: Max slope oscillation over ~8,900 analytic systems (S2.4b). A literal here
#: for the reason S2.4b and S2.6 both give: the reports must not be able to
#: disagree about what "inside the band" means.
OSCILLATION_CEILING = 2.66

#: Gate G4's calibration band, inclusive at both ends.
BAND = (0.80, 0.95)


def runs() -> list[tuple[str, str, str, int]]:
    """``(run_name, arm, dataset, seed)`` for the 18 cells of the sweep."""
    return [
        (f"s34_{arm}_{ds}_s{seed}", arm, ds, seed)
        for arm in ARMS
        for ds in DATASETS
        for seed in SEEDS
    ]


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Concatenate the per-cell directories that exist, and say which are missing."""
    predictions, consistency, configs, missing = [], [], [], []
    for run, arm, ds, seed in runs():
        run_dir = EVAL_DIR / run
        pred_path = run_dir / "predictions.parquet"
        if not pred_path.exists():
            missing.append(run)
            continue
        config = json.loads((run_dir / "config.json").read_text())
        # A `--max-systems N` smoke caps the *dataset*, which collapses the
        # cross-system context with it. Such a directory is indistinguishable
        # from a real one by name, so the refusal is on the saved config.
        if config.get("max_systems") is not None:
            raise SystemExit(
                f"{run} was run with max_systems={config['max_systems']}, which "
                "shrinks the cross-system context and is a smoke test, not a "
                "result. Delete the directory and run it without --max-systems."
            )
        config["arm"], config["dataset"], config["seed"] = arm, ds, seed
        configs.append(config)

        frame = pd.read_parquet(pred_path)
        frame["arm"], frame["dataset"], frame["run"] = arm, ds, run
        predictions.append(frame)

        cons_path = run_dir / "consistency.parquet"
        if cons_path.exists():
            cons = pd.read_parquet(cons_path)
            if len(cons):
                cons["arm"], cons["dataset"], cons["run"] = arm, ds, run
                consistency.append(cons)

    if not predictions:
        raise SystemExit(
            "no S3.4 results found. On the cluster:\n"
            "    sbatch scripts/s34_eval.sbatch\n"
            "then rsync results/eval/ back."
        )
    if missing:
        # Stated rather than silently averaged over fewer cells.
        print(f"WARNING: {len(missing)} of 18 cells missing: {', '.join(missing)}")
    return (
        pd.concat(predictions, ignore_index=True),
        pd.concat(consistency, ignore_index=True) if consistency else pd.DataFrame(),
        configs,
    )


# -- what the first run could not tell anyone -------------------------------- #


#: Byte-identification of prior directories, written on the cluster by
#: `experiments/archive/s34_verify_prior.py` because the 13 GB of batch files it reads
#: stay there. The fallback evidence for any directory written before
#: `s34_make_prior.py` started recording the resolved config.
PROVENANCE_CSV = TABLE_DIR / "s34_prior_provenance.csv"


def _byte_identified() -> dict[tuple[str, int], dict]:
    """`{(arm, seed): row}` for directories identified by regenerating a batch.

    The general arm's prior predates the provenance fix, so its `_slice_*.json`
    carries only a path. Rather than leave those rows blank -- which would read
    as a defect in a run that is actually evidenced -- the second route is
    merged in and labelled.
    """
    if not PROVENANCE_CSV.exists():
        return {}
    frame = pd.read_csv(PROVENANCE_CSV)
    frame = frame[frame["exact_match"] == 1]
    out: dict[tuple[str, int], dict] = {}
    if "reference_mtime_utc" in frame.columns:
        # A prior directory is addressed by name, so it can be regenerated in
        # place and this file can hold rows about two different generations of
        # it. The reference file's own mtime is what distinguishes them; the
        # newest wins, because that is the prior on disk now.
        frame = frame.sort_values("reference_mtime_utc")
    for r in frame.itertuples():
        key = (str(r.arm), int(r.seed))
        # Several configs can carry the same knobs and so match the same bytes;
        # any of them states the same prior. Later rows overwrite earlier ones.
        out[key] = {
            "matched_config": r.candidate_config,
            "thermo_frac": r.thermo_frac,
            "weights": r.weights,
        }
    return out


def provenance() -> pd.DataFrame:
    """The prior each arm-seed actually trained on, from the artifacts.

    Two routes, because the question has two kinds of answer here.
    `s34_make_prior.py` now writes the resolved config into `_slice_*.json`, so
    a directory written after that fix states its own prior. For one written
    before it -- the general arm's -- the evidence is a byte-identification:
    regenerate `batch_000000.pt` under each candidate config and see which one
    reproduces the file (`experiments/archive/s34_verify_prior.py`). That is how the
    placeholder prior in the first S3.4 run was found, and it is the stronger
    of the two routes: it reads the data rather than a sidecar.
    """
    byte = _byte_identified()
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            path = PRIOR_DIR / f"{arm}_s{seed}" / "_slice_000000.json"
            meta = json.loads(path.read_text()) if path.exists() else {}
            resolved = meta.get("prior_config_resolved")
            thermo = (resolved or {}).get("thermo") or {}
            weights = thermo.get("weights") or {}
            row = {
                "arm": arm,
                "seed": seed,
                "slice_json": "present" if path.exists() else "missing",
                "prior_config": meta.get("prior_config"),
                "resolved_recorded": resolved is not None,
                "thermo_frac": (resolved or {}).get("thermo_frac"),
                "weights": ";".join(f"{k}={v}" for k, v in sorted(weights.items())),
                "n_models": len(weights) if weights else None,
                "steps_total": meta.get("steps_total"),
                "batch_size": meta.get("batch_size"),
                "evidence": "slice_json" if resolved is not None else None,
            }
            fallback = byte.get((arm, seed))
            if resolved is None and fallback is not None:
                row.update(
                    {
                        "thermo_frac": fallback["thermo_frac"],
                        "weights": fallback["weights"],
                        "n_models": len(
                            [w for w in str(fallback["weights"]).split(";") if w]
                        )
                        or None,
                        "matched_config": fallback["matched_config"],
                        "evidence": "byte_identified",
                    }
                )
            elif resolved is not None:
                row["matched_config"] = meta.get("prior_config")
            rows.append(row)
    out = pd.DataFrame(rows)
    # A thermo_frac of 0 means the weights column is inert; say so rather than
    # letting a reader take `nrtl=0.5;wilson=0.5` on a control row at face value.
    out["weights_apply"] = [
        None if pd.isna(f) else bool(float(f) > 0) for f in out["thermo_frac"]
    ]
    return out


def arm_pairing_check(predictions: pd.DataFrame) -> pd.DataFrame:
    """Were the two arms scored on the same query points, cell by cell?

    Checked on `constant`, which has no model and is therefore the partition
    and nothing else. If its predictions differ between arms, the arms were
    scored on different samples and no delta between them means anything.
    """
    base = predictions[predictions["method"] == "constant"]
    rows = []
    for (split, task, seed), g in base.groupby(["split", "task", "seed"], sort=True):
        by_arm = {arm: sub for arm, sub in g.groupby("arm")}
        if set(by_arm) != set(ARMS):
            rows.append(
                {
                    "split": split, "task": task, "seed": int(seed),
                    "arms_present": ";".join(sorted(by_arm)),
                    "identical_points": None, "identical_targets": None,
                    "n_points_thermo": len(by_arm.get("thermo", [])),
                    "n_points_general": len(by_arm.get("general", [])),
                }
            )
            continue
        key = ["system_id", "query_index"]
        a = by_arm["thermo"].sort_values(key).reset_index(drop=True)
        b = by_arm["general"].sort_values(key).reset_index(drop=True)
        same_points = len(a) == len(b) and a[key].equals(b[key])
        rows.append(
            {
                "split": split, "task": task, "seed": int(seed),
                "arms_present": "general;thermo",
                "identical_points": bool(same_points),
                "identical_targets": bool(
                    same_points and a["y_true"].equals(b["y_true"])
                ),
                "n_points_thermo": len(a),
                "n_points_general": len(b),
            }
        )
    return pd.DataFrame(rows)


def _script_module(stem: str):
    """Import a sibling experiment script; `experiments/` is not a package."""
    # Pipeline scripts sit in `experiments/`, retired ones beside this file.
    path = REPO_ROOT / "experiments" / f"{stem}.py"
    if not path.exists():
        path = REPO_ROOT / "experiments" / "archive" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module
    spec.loader.exec_module(module)
    return module


def prediction_spread(predictions: pd.DataFrame) -> pd.DataFrame:
    """Is each arm predicting, or has it stopped varying?

    Imported from `s33_report.py` rather than rewritten, so the S3.3 collapse
    diagnosis and this one are the same statistic. S3.3 is the reason it is
    here: at 42 features a general prior collapsed to a constant, and its
    Gibbs-Duhem residual was then the *best* in the table.
    """
    return _script_module("s33_report").prediction_spread(predictions)


def coverage_audit(consistency: pd.DataFrame) -> pd.DataFrame:
    """Did the consistency grid score every method on every system?

    `run_consistency` swallows per-system exceptions into a counter it never
    prints, so a method that failed everywhere yields a short table rather than
    an error.
    """
    if consistency.empty:
        return pd.DataFrame()
    expected = consistency.groupby(["run", "seed"])["system_id"].nunique()
    rows = []
    for (run, method, seed), g in consistency.groupby(
        ["run", "method", "seed"], sort=True
    ):
        n_expected = int(expected.loc[(run, seed)])
        n_got = int(g["system_id"].nunique())
        rows.append(
            {
                "run": run, "method": method, "seed": int(seed),
                "n_systems_scored": n_got, "n_systems_in_grid": n_expected,
                "complete": n_got == n_expected, "n_missing": n_expected - n_got,
            }
        )
    return pd.DataFrame(rows)


# -- the result -------------------------------------------------------------- #


def _dedup_floor(predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of `constant` per cell.

    Both arms' configs include the floor, so it is scored twice per
    (split, task, seed). The copies are identical when
    :func:`arm_pairing_check` passes, and pooling them would double its weight
    in nothing while making `n_seeds` read as six.
    """
    floor = predictions["method"] == "constant"
    drop = floor & (predictions["arm"] != ARMS[0])
    return predictions[~drop].copy()


def accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE, mean +/- std over seeds, with skill against the floor."""
    out = tables.accuracy_table(_dedup_floor(predictions))
    floor = (
        out[out["method"] == "constant"]
        .set_index(["split", "task"])["mae_mean"]
        .to_dict()
    )
    out["skill_vs_constant"] = [
        None if (s, t) not in floor else 1.0 - m / floor[(s, t)]
        for s, t, m in zip(out["split"], out["task"], out["mae_mean"], strict=True)
    ]
    return out.sort_values(["split", "task", "mae_mean"]).reset_index(drop=True)


def calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    """Coverage of the nominal 90% interval, with width beside it.

    Never coverage alone: a method can post high coverage by predicting little
    with very wide intervals, which is exactly what S3.3's collapsed arms did.
    """
    out = tables.calibration_table(_dedup_floor(predictions))
    out["in_g4_band"] = out["coverage_90_mean"].between(*BAND)
    return out.sort_values(["split", "task", "method"]).reset_index(drop=True)


def consistency_rollup(consistency: pd.DataFrame) -> pd.DataFrame:
    """Median over systems within a seed, then mean +/- std across seeds.

    Carries the collapse caveat as a column: three of these five are satisfied
    for free by a prediction that has stopped varying.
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

    A mean oscillation hides the split that the pass rate shows; S2.4b and S2.6
    both report it this way.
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


def arm_contrast(acc: pd.DataFrame, cal: pd.DataFrame,
                 pairing: pd.DataFrame) -> pd.DataFrame:
    """The headline: thermo against general, in each (dataset, hold-out) cell.

    One row per cell, with the floor beside the two arms so a delta can be read
    against how much there was to win. `paired` comes from
    :func:`arm_pairing_check` rather than from the assumption that two runs with
    the same seed drew the same sample.
    """
    acc_idx = acc.set_index(["split", "task", "method"])
    cal_idx = cal.set_index(["split", "task", "method"])
    paired = {
        (r.split, r.task, int(r.seed)): r.identical_targets
        for r in pairing.itertuples()
    }
    rows = []
    for (split, task), _ in acc.groupby(["split", "task"], sort=True):
        cell = {"split": split, "task": task}
        for arm in ARMS:
            m = METHOD[arm]
            if (split, task, m) not in acc_idx.index:
                continue
            cell[f"mae_{arm}"] = float(acc_idx.loc[(split, task, m), "mae_mean"])
            cell[f"mae_std_{arm}"] = float(acc_idx.loc[(split, task, m), "mae_std"])
            cell[f"coverage_{arm}"] = float(
                cal_idx.loc[(split, task, m), "coverage_90_mean"]
            )
            cell[f"width_{arm}"] = float(
                cal_idx.loc[(split, task, m), "interval_width_90_mean"]
            )
            cell[f"nll_{arm}"] = float(cal_idx.loc[(split, task, m), "nll_mean"])
            cell[f"in_band_{arm}"] = bool(cal_idx.loc[(split, task, m), "in_g4_band"])
        if (split, task, "constant") in acc_idx.index:
            cell["mae_constant"] = float(acc_idx.loc[(split, task, "constant"), "mae_mean"])
        if "mae_thermo" in cell and "mae_general" in cell:
            cell["mae_delta"] = cell["mae_thermo"] - cell["mae_general"]
            cell["thermo_wins_mae"] = cell["mae_delta"] < 0
            # Is the gap bigger than the noise it would have to clear?
            spread = max(cell["mae_std_thermo"], cell["mae_std_general"])
            cell["delta_exceeds_seed_std"] = abs(cell["mae_delta"]) > spread
            cell["coverage_delta"] = cell["coverage_thermo"] - cell["coverage_general"]
            cell["width_ratio_thermo_over_general"] = (
                cell["width_thermo"] / cell["width_general"]
            )
            # NLL scores sharpness and coverage together, which is the whole
            # point here: the thermo arm can cover more simply by predicting
            # less, and NLL does not reward that.
            cell["nll_delta"] = cell["nll_thermo"] - cell["nll_general"]
            cell["thermo_wins_nll"] = cell["nll_delta"] < 0
        seeds = [v for (s, t, _), v in paired.items() if (s, t) == (split, task)]
        cell["paired"] = bool(seeds) and all(bool(v) for v in seeds)
        cell["n_seeds_paired"] = sum(1 for v in seeds if v)
        rows.append(cell)
    return pd.DataFrame(rows)


def headline(contrast: pd.DataFrame) -> pd.DataFrame:
    """Count the cells, so a log never has to count them at a terminal.

    `CLAUDE.md` requires every number quoted in `docs/log/` to exist first in a
    committed file, and three recorded errors in this project came from
    breaking it. "11 of 12" is such a number.
    """
    if contrast.empty or "mae_delta" not in contrast.columns:
        return pd.DataFrame()
    d = contrast.dropna(subset=["mae_delta"])
    rows = [
        ("cells", len(d), "cells (dataset x hold-out) with both arms"),
        ("cells_paired", int(d["paired"].sum()),
         "cells where the arms shared every query point"),
        ("thermo_wins_mae", int(d["thermo_wins_mae"].sum()),
         "cells where the thermodynamic prior has lower MAE"),
        ("thermo_wins_mae_beyond_seed_std",
         int((d["thermo_wins_mae"] & d["delta_exceeds_seed_std"]).sum()),
         "of those; gap exceeds the larger seed std"),
        ("general_wins_mae_beyond_seed_std",
         int((~d["thermo_wins_mae"] & d["delta_exceeds_seed_std"]).sum()),
         "cells where the control wins by more than the larger seed std"),
        ("thermo_wins_nll", int(d["thermo_wins_nll"].sum()),
         "cells where the thermodynamic prior has lower NLL"),
        ("thermo_covers_more", int((d["coverage_delta"] > 0).sum()),
         "cells where the thermodynamic prior's 90% interval covers more"),
        ("thermo_intervals_wider", int((d["width_ratio_thermo_over_general"] > 1).sum()),
         "cells where it is also wider"),
        ("thermo_in_g4_band", int(d["in_band_thermo"].sum()),
         "cells where the thermodynamic prior is inside the 0.80-0.95 band"),
        ("general_in_g4_band", int(d["in_band_general"].sum()),
         "cells where the control is"),
    ]
    out = pd.DataFrame(rows, columns=["statistic", "value", "meaning"])
    extra = pd.DataFrame(
        [
            ("median_width_ratio", round(float(d["width_ratio_thermo_over_general"].median()), 4),
             "median thermo/general 90% interval width"),
            ("max_width_ratio", round(float(d["width_ratio_thermo_over_general"].max()), 4),
             "widest cell"),
            ("median_mae_delta", round(float(d["mae_delta"].median()), 4),
             "median thermo minus general MAE; positive is worse"),
        ],
        columns=["statistic", "value", "meaning"],
    )
    return pd.concat([out, extra], ignore_index=True)


def _s24_systems(dataset: str, task: str) -> dict[int, set] | None:
    """`{seed: set(system_id)}` for `constant` in the matching S2.4 run."""
    path = EVAL_DIR / f"s24_{dataset}" / "predictions.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df = df[
        (df["method"] == "constant")
        & (df["task"] == task)
        & (df["split"] == DATASETS[dataset])
    ]
    if df.empty:
        return None
    return {int(s): set(g["system_id"]) for s, g in df.groupby("seed")}


def partition_match(predictions: pd.DataFrame) -> pd.DataFrame:
    """Does this run share S2.4's query systems, cell by cell?

    Measured, not assumed. S2.6 found S2.4's partition differs from a later
    run's on the same task because `CrossSystemTask.stream_key` stopped
    including `k`, and that difference moved MAE by more than the spread among
    four frozen TFMs. Whether the frozen-TabICL reference in
    :func:`vs_s24` is a paired comparison depends on this table.
    """
    base = predictions[(predictions["method"] == "constant")]
    rows = []
    for (dataset, task), g in base.groupby(["dataset", "task"], sort=True):
        theirs = _s24_systems(dataset, task)
        if theirs is None:
            continue
        mine = {int(s): set(sub["system_id"]) for s, sub in g.groupby("seed")}
        for seed in sorted(set(mine) & set(theirs)):
            a, b = mine[seed], theirs[seed]
            rows.append(
                {
                    "dataset": dataset, "task": task, "seed": seed,
                    "n_here": len(a), "n_there": len(b), "n_shared": len(a & b),
                    "identical": a == b,
                }
            )
    return pd.DataFrame(rows)


def vs_s24(acc: pd.DataFrame, cal: pd.DataFrame,
           match: pd.DataFrame) -> pd.DataFrame:
    """Both arms beside the frozen TabICL row Stage 2 measured.

    The reference that says whether continued pretraining helped at all, from
    the committed S2.4 tables rather than from a re-run. `same_partition` is
    carried per cell from :func:`partition_match`; where it is False these are
    two runs on different samples, not a paired delta.
    """
    s24_acc = pd.read_csv(TABLE_DIR / "s24_accuracy.csv")
    s24_cal = pd.read_csv(TABLE_DIR / "s24_calibration.csv")
    frozen = s24_acc[s24_acc["method"] == "tabicl"].merge(
        s24_cal[s24_cal["method"] == "tabicl"][
            ["split", "task", "method", "coverage_90_mean", "interval_width_90_mean"]
        ],
        on=["split", "task", "method"],
    )
    if frozen.empty:
        return pd.DataFrame()

    paired = {
        (DATASETS[r.dataset], r.task): bool(r.identical)
        for r in match.itertuples()
    }
    here = acc[acc["method"].isin(METHOD.values())].merge(
        cal[["split", "task", "method", "coverage_90_mean", "interval_width_90_mean"]],
        on=["split", "task", "method"],
    )
    here["run"] = "s34"
    frozen = frozen.assign(run="s24 (frozen)")
    out = pd.concat(
        [
            here[["split", "task", "method", "run", "mae_mean", "mae_std",
                  "coverage_90_mean", "interval_width_90_mean"]],
            frozen[["split", "task", "method", "run", "mae_mean", "mae_std",
                    "coverage_90_mean", "interval_width_90_mean"]],
        ],
        ignore_index=True,
    )
    out["same_partition_as_s24"] = [
        paired.get((s, t)) for s, t in zip(out["split"], out["task"], strict=True)
    ]
    return out.sort_values(["split", "task", "mae_mean"]).reset_index(drop=True)


def cost(configs: list[dict]) -> pd.DataFrame:
    """What the evaluation cost, from each cell's saved config."""
    rows = [
        {
            "run": c.get("run_name", "?"),
            "arm": c.get("arm"),
            "dataset": c.get("dataset"),
            "seeds_run": ";".join(str(s) for s in c.get("seeds_run", [])),
            "model_path": next(
                (m.get("model_path") for m in c.get("methods", []) if m.get("model_path")),
                None,
            ),
            "elapsed_seconds": float(c.get("elapsed_seconds", 0.0)),
            "elapsed_hours": float(c.get("elapsed_seconds", 0.0)) / 3600,
        }
        for c in configs
    ]
    out = pd.DataFrame(rows)
    if not out.empty:
        out["total_hours"] = out["elapsed_hours"].sum()
    return out


def checkpoint_match(cost_table: pd.DataFrame) -> pd.DataFrame:
    """Did each cell score the checkpoint its name claims?

    `--model-path` is passed by the sbatch and recorded in `config.json`, so a
    mis-wired array is visible here rather than in a result nobody can explain.
    """
    if cost_table.empty:
        return pd.DataFrame()
    rows = []
    for r in cost_table.itertuples():
        want = f"s34_ckpt/{r.arm}_s{r.seeds_run}/"
        rows.append(
            {
                "run": r.run,
                "model_path": r.model_path,
                "expected_fragment": want,
                "matches": bool(r.model_path and want in str(r.model_path)),
            }
        )
    return pd.DataFrame(rows)


# -- figure ----------------------------------------------------------------- #


#: Hold-outs in the order S2.4 lists them, which is also easiest-to-hardest.
TASK_ORDER = ("xsys_pair_k5", "xsys_pair_k0", "xsys_component_k0", "xsys_family_k0")

TASK_LABEL = {
    "xsys_pair_k5": "pair, k=5",
    "xsys_pair_k0": "pair, k=0",
    "xsys_component_k0": "unseen component",
    "xsys_family_k0": "unseen family",
}


def _save_fig(fig, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def arm_contrast_figure(contrast: pd.DataFrame, vs: pd.DataFrame):
    """One row per cell: where the control lands, where the thermo arm lands.

    A paired plot rather than two bar groups, because the question is not what
    either arm scores -- it is whether the prior moved the same cell, and in
    which direction. The arrow carries that; the floor and the frozen model
    carry how much there was to move.

    Twelve cells across three datasets whose target scales differ by an order
    of magnitude (D1's `constant` floor is ~1.8 against D2's ~0.3), so the axis
    is logarithmic. A linear axis would render D2 and D3 as a smudge at the
    left edge.
    """
    if contrast.empty or "mae_thermo" not in contrast.columns:
        return None
    frozen = {}
    if not vs.empty:
        for r in vs[vs["run"] == "s24 (frozen)"].itertuples():
            frozen[(r.split, r.task)] = float(r.mae_mean)

    cells = []
    for ds, split in DATASETS.items():
        rows = contrast[contrast["split"] == split]
        for task in TASK_ORDER:
            row = rows[rows["task"] == task]
            if len(row):
                cells.append((ds, task, row.iloc[0]))
    if not cells:
        return None

    height = 0.45 * len(cells) + 1.8
    fig, ax = plt.subplots(figsize=(8.2, height))
    ylabels = []
    for i, (ds, task, row) in enumerate(cells):
        y = len(cells) - 1 - i
        ylabels.append((y, f"{ds.upper()}  ·  {TASK_LABEL.get(task, task)}"))
        g, t = float(row["mae_general"]), float(row["mae_thermo"])

        # The move, drawn as the move.
        ax.annotate(
            "", xy=(t, y), xytext=(g, y),
            arrowprops={"arrowstyle": "-|>", "color": "#777777",
                        "linewidth": 1.1, "shrinkA": 3.5, "shrinkB": 3.5},
        )
        for value, method in ((g, "tabicl_general"), (t, "tabicl_thermo")):
            _, marker = _style(method)
            raw = row.get(f"mae_std_{method.split('_')[-1]}")
            # NaN is truthy, so `or 0.0` would have let it through to errorbar.
            std = float(raw) if pd.notna(raw) else 0.0
            ax.errorbar(
                value, y, xerr=std, fmt=marker, color=_color(method),
                markersize=7, elinewidth=1.0, capsize=2.5, zorder=3,
            )
        if "mae_constant" in row and pd.notna(row["mae_constant"]):
            ax.plot(float(row["mae_constant"]), y, marker="|", markersize=11,
                    color=_color("constant"), zorder=2)
        if (row["split"], task) in frozen:
            ax.plot(frozen[(row["split"], task)], y, marker="d", markersize=6,
                    markerfacecolor="none", markeredgecolor=_color("tabicl"),
                    markeredgewidth=1.2, zorder=2)

    ax.set_yticks([y for y, _ in ylabels])
    ax.set_yticklabels([lab for _, lab in ylabels], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("ln γ MAE  (log scale, lower is better)")
    ax.set_ylim(-0.8, len(cells) - 0.2)
    ax.grid(axis="x", alpha=0.25, which="both")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [
        plt.Line2D([], [], color=_color("tabicl_general"), marker=_style("tabicl_general")[1],
                   linestyle="none", markersize=7, label="general prior (control)"),
        plt.Line2D([], [], color=_color("tabicl_thermo"), marker=_style("tabicl_thermo")[1],
                   linestyle="none", markersize=7, label="thermodynamic prior"),
        plt.Line2D([], [], color=_color("constant"), marker="|", linestyle="none",
                   markersize=11, label="constant floor"),
        plt.Line2D([], [], color=_color("tabicl"), marker="d", linestyle="none",
                   markerfacecolor="none", markersize=6, label="frozen TabICL (S2.4)"),
    ]
    # Below the axes, not inside it: at `lower right` the legend sat on top of
    # the D3 rows, which are three of the twelve results.
    ax.legend(handles=handles, frameon=False, fontsize=8.5, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.115))
    worse = sum(1 for _, _, r in cells if float(r["mae_thermo"]) > float(r["mae_general"]))
    ax.set_title(
        f"S3.4 — the thermodynamic prior raised error in {worse} of {len(cells)} "
        "cells against a matched control",
        fontsize=10, loc="left", pad=10,
    )
    # The frozen marker comes from a different run, so it is a reference, not a
    # paired comparison; `s34_partition_match.csv` says whether the samples met.
    ax.text(0.0, -0.195,
             "Arrows run control -> thermodynamic prior; rightward is worse. "
             "Bars are +/- 1 seed std. The two arms share their query points in "
             "every cell (s34_arm_pairing.csv), so the arrow is paired; frozen "
             "TabICL is from S2.4 and shares a median of 1 system in 50 "
             "(s34_partition_match.csv), so it is a reference, not a delta.",
            transform=ax.transAxes, fontsize=7.5, color="#666666",
            va="top", wrap=True)
    return _save_fig(fig, "s34_arm_contrast.png")


def _markdown(frames: dict[str, pd.DataFrame], configs: list[dict]) -> str:
    elapsed = sum(float(c.get("elapsed_seconds", 0.0)) for c in configs)
    parts = [
        "# S3.4 — the thermodynamic prior on TabICLv2\n",
        f"{len(configs)} of 18 cells, {elapsed / 3600:.2f} h CPU total. "
        "Two arms from the same released checkpoint and the same number of "
        "steps, differing only in prior content; D1–D3 × four hold-outs × "
        "three seeds. Consistency is D2 only.\n",
    ]
    titles = {
        "headline": "The result, counted",
        "provenance": "Which prior each checkpoint learned",
        "checkpoint_match": "Guard: did each cell score the checkpoint it names?",
        "arm_pairing": "Guard: were both arms scored on the same points?",
        "prediction_spread": "Guard: is each arm still predicting?",
        "coverage_audit": "Guard: did the consistency grid score everything?",
        "arm_contrast": "The headline: thermo against general, cell by cell",
        "accuracy": "Accuracy",
        "calibration": "Calibration, with width",
        "consistency": "Thermodynamic consistency (D2)",
        "oscillation_pass_rate": "Curve shape: fraction inside the 2.66 band (D2)",
        "partition_match": "Does this run share S2.4's query systems?",
        "vs_s24": "Beside the frozen TabICL row Stage 2 measured",
        "cost": "What the evaluation cost",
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
    pairing = arm_pairing_check(predictions)
    match = partition_match(predictions)
    cost_table = cost(configs)

    frames = {
        "provenance": provenance(),
        "cost": cost_table,
        "checkpoint_match": checkpoint_match(cost_table),
        "arm_pairing": pairing,
        "prediction_spread": prediction_spread(predictions),
        "coverage_audit": coverage_audit(consistency),
        "accuracy": acc,
        "calibration": cal,
        "consistency": consistency_rollup(consistency),
        "oscillation_pass_rate": oscillation_pass_rate(consistency),
        "arm_contrast": arm_contrast(acc, cal, pairing),
        "headline": pd.DataFrame(),  # filled below; it reads arm_contrast
        "partition_match": match,
        "vs_s24": vs_s24(acc, cal, match),
    }

    frames["headline"] = headline(frames["arm_contrast"])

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

    path = arm_contrast_figure(frames["arm_contrast"], frames["vs_s24"])
    if path is not None:
        print(f"wrote {path.relative_to(REPO_ROOT)}")

    # Guards speak up rather than leaving a reader to notice a False column.
    prov = frames["provenance"]
    if len(prov) and "evidence" in prov:
        # Either route is evidence; neither route is not.
        unevidenced = prov[prov["evidence"].isna()]
        if len(unevidenced):
            print("\nPROVENANCE MISSING -- these weights cannot be attributed "
                  "to a prior:")
            print(unevidenced.to_string(index=False))
    ckpt = frames["checkpoint_match"]
    if len(ckpt) and not ckpt["matches"].all():
        print("\nGUARD FAILED: a cell scored a checkpoint it does not name.")
        print(ckpt[~ckpt["matches"]].to_string(index=False))
    pair = frames["arm_pairing"]
    if len(pair) and not pair["identical_targets"].fillna(False).all():
        print("\nGUARD FAILED: the arms were not scored on the same points.")
        print(pair[~pair["identical_targets"].fillna(False)].to_string(index=False))
    audit = frames["coverage_audit"]
    if len(audit) and not audit["complete"].all():
        print("\nCONSISTENCY GRID INCOMPLETE (run_consistency fails silently):")
        print(audit[~audit["complete"]].to_string(index=False))


if __name__ == "__main__":
    main()
