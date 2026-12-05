"""S2.6 report: what a Gaussian process does in the setting Stage 2 used.

    python experiments/archive/s26_report.py

The GP was excluded from S2.4 on cost and the decision stands (user,
2026-11-03; 114.21 s/system, 57.1 grid-hours against 12 for everything else).
What it left behind is a hole: plan Section 1's claim that *"flexible
data-driven models are neither consistent nor calibrated"* names the GP, and
after the 2026-11-06 correction the GP is one of only three Stage 1 methods
whose uncertainty is intrinsic enough to be compared at all -- yet every GP
number in this project comes from Framing A on 12 toy-real systems.

This reads one cell, run properly: D1, `pair` hold-out, k = 0, three seeds,
Framing B, 1,000-row cross-system context.

**Every method ran in that cell, and the pairing is the reason.**
`CrossSystemTask.stream_key` stopped including `k` after the S2.4 sweeps, so a
fresh run draws a different query sample than `s24_d1` did. A GP-only run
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

import importlib.util
import json
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, _color, _style

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s26"

#: One run per seed, as S2.4b did, so an interrupted machine costs one seed.
RUNS = ("s26_gp_s0", "s26_gp_s1", "s26_gp_s2")

SPLIT = "d1_thermoml"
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
                f"    python experiments/run_inference.py --config configs/eval/{r}.yaml"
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


def availability() -> pd.DataFrame:
    """Which systems a method could not serve, and why it says it could not.

    `pairing_check` explains UNIFAC's shortfall by pointing at `unavailable.csv`,
    which until now the report never opened -- so the explanation was a comment,
    not a check. Shaped like `s24_report.py::availability`.
    """
    rows = []
    for run in RUNS:
        path = EVAL_DIR / run / "unavailable.csv"
        if not path.exists() or path.stat().st_size <= 1:
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["run"] = run
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["reason_class"] = out["reason"].str.split(":").str[0]
    return (
        out.groupby(["method", "reason_class"], sort=True)
        .agg(n_cells=("system_id", "size"), example_reason=("reason", "first"))
        .reset_index()
    )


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
    """Is a method predicting, or has it stopped varying?

    Imported from `s33_report.py` rather than rewritten, so the S2.6 and S3.3
    spread columns are the same statistic and can sit in one table. S3.3 built
    it because three of the five consistency metrics are satisfied for free by
    collapse; here it is what stops the GP's 99% oscillation pass rate from
    being read as smoothness when it might have been flatness.
    """
    return _script_module("s33_report").prediction_spread(predictions)


def cost(configs: list[dict]) -> pd.DataFrame:
    """What the run actually cost, from each seed's saved config.

    The headline the plan under-estimated by a third: 20.5 h predicted from a
    local smoke, against what the cluster spent. Per-method and per-system
    rates live only in `logs/slurm-s26-*.out` and are marked as such wherever
    they are quoted.
    """
    rows = [
        {
            "run": c.get("run_name", "?"),
            "seeds_run": ";".join(str(s) for s in c.get("seeds_run", [])),
            "elapsed_seconds": float(c.get("elapsed_seconds", 0.0)),
            "elapsed_hours": float(c.get("elapsed_seconds", 0.0)) / 3600,
            "max_systems_consistency": c.get("max_systems_consistency"),
        }
        for c in configs
    ]
    out = pd.DataFrame(rows)
    out["total_hours"] = out["elapsed_hours"].sum()
    return out


def partition_match() -> pd.DataFrame:
    """Which other runs drew the same query systems as this one?

    Not a formality. `s26_vs_s24.csv` asserts the partitions differ and
    :func:`vs_s33` asserts they match; both claims are checkable from the saved
    predictions, and a claim about sampling that is asserted rather than
    measured is how the UNIFAC cross-sample confound survived three logs.

    Compares the `constant` rows, which are the partition and nothing else --
    that method has no model to vary.
    """
    mine = _subject_systems(EVAL_DIR / RUNS[0], multi=RUNS)
    rows = []
    for other, label in ((EVAL_DIR / "s33_ablation", "s33_ablation"),
                         (EVAL_DIR / "s24_d1", "s24_d1")):
        theirs = _subject_systems(other)
        if theirs is None:
            continue
        for seed in sorted(set(mine) & set(theirs)):
            a, b = mine[seed], theirs[seed]
            rows.append(
                {
                    "other_run": label,
                    "seed": seed,
                    "n_here": len(a),
                    "n_there": len(b),
                    "n_shared": len(a & b),
                    "identical": a == b,
                }
            )
    return pd.DataFrame(rows)


def _subject_systems(run_dir, multi=None) -> dict[int, set] | None:
    """`{seed: set(system_id)}` for `constant`, the method that is pure partition."""
    frames = []
    for run in (multi or [run_dir.name]):
        path = (EVAL_DIR / run if multi else run_dir) / "predictions.parquet"
        if not path.exists():
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["method"] == "constant") & (df["task"] == TASK) & (df["split"] == SPLIT)]
    if df.empty:
        return None
    return {int(s): set(g["system_id"]) for s, g in df.groupby("seed")}


def vs_s33(acc: pd.DataFrame, cal: pd.DataFrame, cons: pd.DataFrame,
           match: pd.DataFrame) -> pd.DataFrame:
    """S2.6's eight methods beside S3.3's prior arms, on the same systems.

    **This comparison was forbidden until this run measured that it is not.**
    The Stage 2 synthesis says of the toy thermo-prior arm and the frozen TFMs:
    *"different runs, code versions and partitions ... That is not a comparison
    and must not be quoted as one."* The partition half of that is now checked
    and false -- S2.6 and S3.3 drew the identical 50 query systems in every
    seed, because both ran after `CrossSystemTask.stream_key` stopped including
    `k`. What still separates them is model scale and training regime, which is
    a narrower and more honest caveat than "different samples".

    Emitted only when `partition_match` confirms it, so the table cannot
    outlive the fact that licenses it.
    """
    s33 = match[(match["other_run"] == "s33_ablation") & match["identical"]]
    if s33.empty:
        return pd.DataFrame()

    here = acc[["method", "mae_mean", "mae_std"]].merge(
        cal[["method", "coverage_90_mean", "interval_width_90_mean"]], on="method"
    )
    if not cons.empty:
        here = here.merge(
            cons[["method", "gd_residual_norm_mean", "pure_limit_max_mean",
                  "slope_oscillation_mean"]],
            on="method", how="left",
        )
    here["run"] = "s26_gp"

    there = pd.read_csv(TABLE_DIR / "s33_accuracy.csv")[["method", "mae_mean", "mae_std"]]
    there = there.merge(
        pd.read_csv(TABLE_DIR / "s33_calibration.csv")[
            ["method", "coverage_90_mean", "interval_width_90_mean"]
        ],
        on="method",
    ).merge(
        pd.read_csv(TABLE_DIR / "s33_consistency.csv")[
            ["method", "gd_residual_norm_mean", "pure_limit_max_mean",
             "slope_oscillation_mean"]
        ],
        on="method", how="left",
    )
    there["run"] = "s33_ablation"
    # `constant` is in both by construction and is the proof the join is sound:
    # it must come out identical, because it is the partition and nothing else.
    out = pd.concat([here, there], ignore_index=True)
    out["same_partition"] = True
    return out.sort_values(["mae_mean"]).reset_index(drop=True)


# -- figures ---------------------------------------------------------------- #


def _marker_kw(method: str, open_face: bool = False) -> dict:
    """Marker styling that does not erase unfilled glyphs.

    A white edge separates a filled mark from the grid, but `unifac`'s glyph is
    `+` and `nrtl_fit`'s is `x` -- for those the edge *is* the mark, so a white
    edge paints them out. The first version of this figure lost UNIFAC
    entirely: its label was placed and its marker was not there.
    """
    from matplotlib.lines import Line2D

    marker = _style(method)[1]
    colour = _color(method)
    filled = marker in Line2D.filled_markers
    if not filled:
        return dict(marker=marker, color=colour, markeredgecolor=colour,
                    markeredgewidth=1.8)
    if open_face:
        return dict(marker=marker, color=colour, markerfacecolor="none",
                    markeredgecolor=colour, markeredgewidth=1.6)
    return dict(marker=marker, color=colour, markerfacecolor=colour,
                markeredgecolor="white", markeredgewidth=0.8)


def _place_labels(ax, points):
    """Label points without letting the labels collide.

    `points` is a list of `(x, y, text)` in data coordinates. Each label is
    tried at eight positions around its mark and takes the first that overlaps
    neither an already-placed label nor another mark. Done in axes-fraction
    space so the log y-axis does not distort the spacing.

    Labels rather than a legend because colour is not carrying identity here.
    Run through the palette validator, the subsets these two figures draw do
    not clear the categorical checks: `tabicl` and `causilo` sit at dE 13.2 to
    *normal* vision, under the floor of 15, and the thirteen-series set below
    fails lightness and chroma outright. Thirteen hues is past what hue alone
    separates. The marks keep their project colours so a method looks the same
    here as in every other figure, and the text is what identifies it.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    log_y = ax.get_yscale() == "log"

    def to_frac(x, y):
        import numpy as _np
        fx = (x - x0) / (x1 - x0)
        fy = ((_np.log10(y) - _np.log10(y0)) / (_np.log10(y1) - _np.log10(y0))
              if log_y else (y - y0) / (y1 - y0))
        return fx, fy

    marks = [to_frac(x, y) for x, y, _ in points]
    placed, out = [], []
    offsets = [(0.018, 0.0), (-0.018, 0.0), (0.014, 0.035), (0.014, -0.035),
               (-0.014, 0.035), (-0.014, -0.035), (0.0, 0.045), (0.0, -0.045)]
    for (fx, fy), (_, _, text) in zip(marks, points):
        w, h = 0.0115 * len(text), 0.030
        best = None
        for dx, dy in offsets:
            cx = fx + dx + (w / 2 if dx >= 0 else -w / 2)
            cy = fy + dy
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                   for b in placed):
                continue
            if any(box[0] < mx < box[2] and box[1] < my < box[3]
                   for mx, my in marks):
                continue
            if not (0 <= box[0] and box[2] <= 1 and 0 <= box[1] and box[3] <= 1):
                continue
            best = (dx, dy, box)
            break
        if best is None:
            best = (offsets[0][0], offsets[0][1],
                    (fx, fy - 0.015, fx + w, fy + 0.015))
        dx, dy, box = best
        placed.append(box)
        out.append(
            ax.annotate(
                text, (fx + dx, fy + dy), xycoords="axes fraction",
                fontsize=7.5, color="#333333",
                ha="left" if dx >= 0 else "right", va="center",
            )
        )
    return out


def _pad_log_axis(ax, values, pad=0.35):
    """Give a log axis room so no mark sits on the frame.

    UNIFAC is four decades below every learned method on both of these axes,
    and matplotlib's autoscale put its marker exactly on the spine where only
    its label was visible.
    """
    import numpy as _np
    lo, hi = float(min(values)), float(max(values))
    span = _np.log10(hi) - _np.log10(lo)
    ax.set_ylim(10 ** (_np.log10(lo) - pad * span * 0.12),
                10 ** (_np.log10(hi) + pad * span * 0.12))


def dissociation_figure(cons: pd.DataFrame, rate: pd.DataFrame):
    """Smoothness against coupling — the thing the tables do not show at a glance.

    The GP is the best learned method in this project on curve shape and nearly
    the worst on Gibbs-Duhem, and those two facts live in different columns of
    different tables. On one pair of axes the dissociation is the picture:
    right is smooth, down is consistent, and only the parametric model reaches
    the bottom-right.
    """
    df = cons.merge(rate[["method", "pass_rate_mean"]], on="method", how="inner")
    df = df.dropna(subset=["pass_rate_mean", "gd_residual_norm_mean"])
    if df.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for _, r in df.iterrows():
        ax.plot(
            r["pass_rate_mean"], r["gd_residual_norm_mean"],
            ms=11, lw=0, zorder=3, **_marker_kw(r["method"]),
        )
    ax.set_yscale("log")
    ax.set_xlim(-0.12, 1.16)
    _pad_log_axis(ax, df["gd_residual_norm_mean"])
    ax.set_xlabel("fraction of curves inside the 2.66 oscillation ceiling  \u2192  smoother")
    ax.set_ylabel("Gibbs\u2013Duhem residual (normalised)  \u2192  down is more consistent")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    _place_labels(ax, list(zip(df["pass_rate_mean"], df["gd_residual_norm_mean"],
                               df["method"])))

    # The gap is the result, so it is drawn rather than left to be inferred.
    learned = df[df["method"] != "unifac"]["gd_residual_norm_mean"].min()
    ref = float(df.loc[df["method"] == "unifac", "gd_residual_norm_mean"].iloc[0])
    ax.annotate(
        "", xy=(1.08, ref), xytext=(1.08, learned),
        arrowprops=dict(arrowstyle="<->", color="#8a8a8a", lw=1.0),
    )
    ax.text(1.10, (ref * learned) ** 0.5, f"{learned / ref:,.0f}\u00d7",
            fontsize=8, color="#52514e", rotation=90, va="center")

    ax.text(
        0.015, 0.035,
        "`constant` is absent by necessity: its oscillation is undefined and its GD"
        + " residual is 3.0e-14." + "\n"
        + "A flat prediction satisfies Gibbs\u2013Duhem exactly, so neither axis is a"
        + " ranking on its own.",
        transform=ax.transAxes, fontsize=7, color="#52514e", va="bottom",
    )
    ax.set_title(
        "S2.6 \u00b7 smoothness is not consistency"
        + "\n" + "D1 xsys_pair_k0, 3 seeds, the same 50 systems for every method",
        fontsize=10,
    )
    fig.tight_layout()
    return _save_fig(fig, f"{PREFIX}_consistency_dissociation.png")


#: Points that sit on top of each other at this scale get one label between
#: them. Labelling all thirteen produced illegible overlap, and these groups
#: are genuinely coincident -- the four TFMs span 0.0033 in MAE, and the three
#: collapsed rows span 0.0011.
LANDSCAPE_GROUPS = (
    (("tabpfn", "tabicl", "tabdpt", "causilo"), "4 frozen TFMs"),
    (("constant", "fb_ratio000", "fb_ratio025"), "constant + the 2 collapsed arms"),
)


def landscape_figure(joint: pd.DataFrame):
    """S2.6 and S3.3 on the same systems — the comparison that was forbidden.

    Accuracy against the one consistency column a collapsed predictor cannot
    fake. Lower-left is better on both. Filled marks are this run, open marks
    are S3.3's prior arms; `constant` is drawn once because it is identical in
    both runs, which is the evidence that the two share a partition.
    """
    if joint.empty or "pure_limit_max_mean" not in joint.columns:
        return None
    df = joint.dropna(subset=["mae_mean", "pure_limit_max_mean"]).copy()
    df = df.drop_duplicates(subset=["method"], keep="first")

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for _, r in df.iterrows():
        ax.plot(
            r["mae_mean"], r["pure_limit_max_mean"], ms=11, lw=0, zorder=3,
            **_marker_kw(r["method"], open_face=r["run"] == "s33_ablation"),
        )
    ax.set_yscale("log")
    _pad_log_axis(ax, df["pure_limit_max_mean"])
    span = df["mae_mean"].max() - df["mae_mean"].min()
    ax.set_xlim(df["mae_mean"].min() - 0.10 * span, df["mae_mean"].max() + 0.16 * span)
    ax.set_xlabel("ln \u03b3 MAE  \u2192  left is more accurate")
    ax.set_ylabel("pure-component limit violation  \u2192  down is more consistent")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)

    grouped = {m for members, _ in LANDSCAPE_GROUPS for m in members}
    points = [(r["mae_mean"], r["pure_limit_max_mean"], r["method"])
              for _, r in df.iterrows() if r["method"] not in grouped]
    for members, label in LANDSCAPE_GROUPS:
        sub = df[df["method"].isin(members)]
        if len(sub):
            points.append((sub["mae_mean"].mean(), sub["pure_limit_max_mean"].mean(),
                           label))
    _place_labels(ax, points)

    ax.plot([], [], "o", color="#52514e", label="S2.6 (this run)")
    ax.plot([], [], "o", color="#52514e", mfc="none", label="S3.3 prior arms")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.text(
        0.015, 0.97,
        "Same 50 query systems in every seed, verified in s26_partition_match.csv."
        + "\n"
        + "`pure_limit_max` because it is one of only two consistency columns a"
        + " collapsed prediction cannot satisfy for free.",
        transform=ax.transAxes, fontsize=7, color="#52514e", va="top",
    )
    ax.set_title(
        "S2.6 + S3.3 on identical systems \u00b7 scale and training regime still differ",
        fontsize=10,
    )
    fig.tight_layout()
    return _save_fig(fig, f"{PREFIX}_vs_s33_landscape.png")


def coverage_width_figure(cal: pd.DataFrame):
    """Coverage against interval width — the pair this project keeps saying to read together.

    Every recent log insists on it: the 2026-11-06 Stage 1 correction turns on
    reading width beside coverage, S3.3 found a collapsed arm posting 0.951
    coverage at width 1.77, and the Stage 2 synthesis notes that `constant`
    holds the most in-band cells of any method. No figure in the project draws
    the two together. The five calibration figures that exist -- four from
    `figures.coverage_plot` and `s24_calibration.png` -- plot coverage alone.

    This is the S2.6 instance of it. The shaded band is gate G4, and the point
    is the vertical spread *inside* it: eight methods all pass, at interval
    widths differing by more than 3x. Coverage is the x-axis; whether it means
    anything is the y-axis.
    """
    df = cal.dropna(subset=["coverage_90_mean", "interval_width_90_mean"]).copy()
    if df.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.axvspan(*BAND, color="#52514e", alpha=0.08, zorder=0)
    ax.axvline(0.90, color="#8a8a8a", ls="--", lw=1.0, zorder=1)
    for _, r in df.iterrows():
        ax.errorbar(
            r["coverage_90_mean"], r["interval_width_90_mean"],
            xerr=r.get("coverage_90_std", 0.0) or 0.0,
            ms=11, lw=0, elinewidth=1.0, ecolor=_color(r["method"]), capsize=2,
            zorder=3, **_marker_kw(r["method"]),
        )
    # Limits before labels, always. `_place_labels` resolves to axes-fraction
    # coordinates at call time, so changing a limit afterwards leaves every
    # label pinned where the old scale put it -- which is how the first draft
    # of this figure ended up with `gp` floating a third of a panel below its
    # own marker.
    ax.set_ylim(0, df["interval_width_90_mean"].max() * 1.18)
    _place_labels(ax, list(zip(df["coverage_90_mean"], df["interval_width_90_mean"],
                               df["method"])))

    floor = df.loc[df["method"] == "constant", "interval_width_90_mean"]
    if len(floor):
        ax.axhline(float(floor.iloc[0]), color="#9a9a9a", ls=":", lw=1.2, zorder=1)
        ax.text(
            0.015, float(floor.iloc[0]), "`constant`: in band, and this wide",
            fontsize=7, color="#52514e", va="bottom", transform=ax.get_yaxis_transform(),
        )

    ax.set_xlabel("observed coverage of the nominal 90% interval (shaded = gate G4)")
    ax.set_ylabel("mean 90% interval width  " + chr(0x2192) + "  down is sharper")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(
        0.015, 0.965,
        "All eight methods are inside the band, at widths spanning 3.3x."
        + "\n"
        + "Coverage says whether an interval is honest; width says whether it is"
        + " worth having.",
        transform=ax.transAxes, fontsize=7, color="#52514e", va="top",
    )
    ax.set_title(
        "S2.6 " + chr(0x00b7) + " coverage alone cannot rank a predictive distribution",
        fontsize=10,
    )
    fig.tight_layout()
    return _save_fig(fig, f"{PREFIX}_coverage_vs_width.png")


def _save_fig(fig, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _markdown(frames: dict[str, pd.DataFrame], configs: list[dict]) -> str:
    elapsed = sum(float(c.get("elapsed_seconds", 0.0)) for c in configs)
    parts = [
        f"# S2.6 — the GP baseline on D1 `{TASK}`\n",
        f"{len(configs)} seeds, {elapsed / 3600:.2f} h CPU total. "
        "Every method ran in the same cell so the comparison is paired; these "
        "rows are **not** poolable with S2.4's, whose partition differs.\n",
    ]
    titles = {
        "cost": "What the run cost",
        "pairing_check": "Guard: did every method see the same systems?",
        "prediction_spread": "Guard: is each method still predicting?",
        "coverage_audit": "Guard: did the consistency grid score everything?",
        "accuracy": "Accuracy",
        "calibration": "Calibration, with width",
        "consistency": "Thermodynamic consistency",
        "oscillation_pass_rate": "Curve shape: fraction inside the 2.66 band",
        "availability": "What UNIFAC could not serve, and why",
        "partition_match": "Which runs share this one's query systems",
        "vs_s24": "Beside S2.4 — different partition, read as two runs",
        "vs_s33": "Beside S3.3 — same partition, a comparison that is now allowed",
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

    cons = consistency_rollup(consistency)
    match = partition_match()
    frames = {
        "cost": cost(configs),
        "pairing_check": pairing_check(predictions),
        "prediction_spread": prediction_spread(predictions),
        "coverage_audit": coverage_audit(predictions, consistency),
        "availability": availability(),
        "partition_match": match,
        "accuracy": acc,
        "calibration": cal,
        "consistency": cons,
        "oscillation_pass_rate": oscillation_pass_rate(consistency),
        "vs_s24": vs_s24(acc, cal),
        "vs_s33": vs_s33(acc, cal, cons, match),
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

    for path in (
        dissociation_figure(frames["consistency"], frames["oscillation_pass_rate"]),
        coverage_width_figure(frames["calibration"]),
        landscape_figure(frames["vs_s33"]),
    ):
        if path is not None:
            print(f"wrote {path.relative_to(REPO_ROOT)}")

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
