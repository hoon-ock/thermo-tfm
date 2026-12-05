"""S2.5 report: the Stage 2 RQ1 diagnosis, from saved results only.

    python experiments/archive/s25_report.py                      # merges s24_d1/d2/d3 + s24b
    python experiments/archive/s25_report.py --runs s24_d1        # one dataset

S2.4 measured accuracy and calibration; S2.4b measured consistency. Neither
answered RQ1's second clause -- *do different architectures fail in different
ways?* -- and neither tested the hypothesis the S2.4b log handed forward: that
every TFM gets negative-deviation systems wrong, sign included.

This script adds four things and recomputes nothing that is already committed:

**Deviation-class bias.** The headline. A signed residual per deviation band,
because MAE cannot separate shrinkage from scatter and a signed mean can. On
the un-normalised consistency columns too, because the normalised ones divide
by a curve's span and negative-deviation systems have small spans -- the exact
shape of the S2.1 bug CLAUDE.md names.

**Component-order symmetry.** RQ1 names four constraints and this one has no
committed number anywhere in the project. It passes; an honest diagnosis has
to contain the checks that passed.

**Where RQ1 can be asked at all.** D2 and 96.8% of D3 sit at ``x1 = 0``, where
the composition-axis constraints are *undefined rather than passed*. That
distinction is a committed table here, not a sentence in four data cards.

**What separates and what does not.** Three seeds cannot order every pair of
architectures. The pairs that clear twice their pooled seed std are named; the
rest are reported as unseparated rather than ranked.

Three partition confounds are carried by user decision (2026-11-05) rather
than fixed by a re-run, so each gets a number in ``s25_overlap_audit.csv``.
See ``STREAM_KEY_NOTE``.
"""

from __future__ import annotations

import argparse
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR, _color

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s25"

DEFAULT_RUNS = ("s24_d1", "s24_d2", "s24_d3")
S24B_RUNS = ("s24b_s0", "s24b_s1", "s24b_s2")

#: UNIFAC comes from its own run, as in S2.4. The D2/D1 sweeps ran before
#: UNIFAC was taught where ``T_K`` and ``x1`` sit in a Framing B feature
#: matrix, so their UNIFAC rows evaluate an activity-coefficient model at a
#: descriptor value. 12,110 such rows sit in ``s24_d1`` and 493 in ``s24_d2``,
#: so dropping them is load-bearing rather than tidy.
UNIFAC_RUN = "s24_unifac"
REPLACED_METHODS = ("unifac",)

#: The reference method whose query systems define "the sweep's sample".
#: Every method inside one run is scored on identical instances (see
#: ``runner.run_predictions``: the task stream is independent of the method),
#: so any sweep method would do.
REFERENCE_METHOD = "tabpfn"

#: One threshold, used twice: to band a system by its non-ideality, and to
#: exclude near-zero truths from the sign test. Two constants would eventually
#: disagree with each other.
BAND_THRESHOLD = 0.05
SIGN_THRESHOLD = BAND_THRESHOLD

#: A gap must clear this many pooled seed stds to count as separated.
SEPARATION_K = 2.0

#: Largest slope oscillation an exact thermodynamic model produces, measured on
#: ~8,900 random NRTL/Wilson/UNIQUAC systems (see ``eval.consistency``).
OSCILLATION_CEILING = 2.66

#: Stage 1's gate G4 band, pre-registered and so not invented here.
G4_BAND = (0.80, 0.95)

DATASET_LABEL = {"d1_thermoml": "D1", "d2_brouwer": "D2", "d3_ilthermo": "D3"}
BANDS = ("negative", "near_ideal", "positive")
HEADLINE_TASK = "xsys_pair_k0"
CURE_TASK = "xsys_pair_k5"

STREAM_KEY_NOTE = (
    "The three S2.4 sweeps ran 2026-11-04 00:11-06:30. Commit 519d59a "
    "('fix a partition confound', 14:49) changed CrossSystemTask.stream_key to "
    "drop k, so held-out systems are drawn from one stream per (holdout, split, "
    "seed). The UNIFAC re-run (14:52) and all three S2.4b consistency runs "
    "(17:14+) postdate that commit; the sweeps do not. Hence three confounds: "
    "pair_k0 and pair_k5 hold out different systems within the sweeps, UNIFAC "
    "is scored on a near-disjoint sample from the TFMs, and the S2.4b "
    "consistency systems barely intersect the S2.4 query systems. Carried by "
    "user decision 2026-11-05 rather than fixed by a re-run; no committed "
    "number changes, only what may be compared with what."
)

#: Architecture labels, with provenance, because guessing one would be exactly
#: the kind of confident causal story this project keeps having to retract.
#: Anything not stated in a citable project document is ``unverified``.
ARCHITECTURE = {
    "tabpfn": (
        "prior_fitted_transformer",
        "RESEARCH_PLAN.md S5/S9 (TabPFN, Prior Labs; PFN-style)",
    ),
    "tabicl": (
        "column_then_row_transformer",
        "RESEARCH_PLAN.md S5 ('TabICL's column-then-row design')",
    ),
    "causilo": (
        "column_then_row_transformer",
        "RESEARCH_PLAN.md S5 + docs/log/2026-11-01-s20-env-smoke.md "
        "('Causilo follows TabICL's column-then-row design')",
    ),
    "tabdpt": (
        "unverified",
        "RESEARCH_PLAN.md S5 states only its pretraining data (real tables), "
        "which is not an architecture claim",
    ),
    "xgboost": ("gradient_boosted_trees", "xgboost package; not a TFM"),
    "unifac": (
        "parametric_group_contribution",
        "RESEARCH_PLAN.md S8 baselines (modified UNIFAC, Dortmund)",
    ),
    "constant": (
        "predict_context_mean",
        "src/thermotfm/models: control, not a model under evaluation",
    ),
}


# -- loading ------------------------------------------------------------- #


def load_predictions(runs: tuple[str, ...]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge the dataset sweeps, sourcing UNIFAC from its own run.

    Returns the frame and a per-dataset count of ``_swapped`` suffixes
    stripped, which is 0 on every file today -- recorded so that a future run
    emitting both orderings is visible rather than assumed.
    """
    frames = []
    for run in runs:
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            print(f"WARNING: {path} missing, skipping {run}")
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        raise SystemExit("no prediction files found")
    preds = pd.concat(frames, ignore_index=True)
    preds = preds[~preds["method"].isin(REPLACED_METHODS)]

    unifac_path = EVAL_DIR / UNIFAC_RUN / "predictions.parquet"
    if unifac_path.exists():
        unifac = pd.read_parquet(unifac_path)
        unifac = unifac[unifac["split"].isin(preds["split"].unique())]
        preds = pd.concat([preds, unifac], ignore_index=True)
    else:
        print(f"WARNING: {unifac_path} missing; UNIFAC absent from the report")

    preds["dataset"] = preds["split"].map(DATASET_LABEL)
    swapped = preds["system_id"].str.endswith("_swapped")
    stripped = {
        ds: int(swapped[preds["dataset"] == ds].sum())
        for ds in sorted(preds["dataset"].dropna().unique())
    }
    preds["ordering"] = np.where(swapped, "swapped", "base")
    preds["base_id"] = preds["system_id"].str.removesuffix("_swapped")
    return preds, stripped


def load_consistency() -> tuple[pd.DataFrame, list[dict]]:
    """The S2.4b per-curve consistency rows, with their configs."""
    frames, configs = [], []
    for run in S24B_RUNS:
        path = EVAL_DIR / run / "consistency.parquet"
        if not path.exists():
            print(f"WARNING: {path} missing, skipping {run}")
            continue
        frames.append(pd.read_parquet(path))
        cfg = EVAL_DIR / run / "config.json"
        if cfg.exists():
            configs.append(json.loads(cfg.read_text()))
    if not frames:
        return pd.DataFrame(), configs
    cons = pd.concat(frames, ignore_index=True)
    cons["base_id"] = cons["system_id"].str.removesuffix("_swapped")
    cons["dataset"] = cons["split"].map(DATASET_LABEL)
    return cons, configs


def system_bands() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(bands, ge_over_rt)`` keyed on ``base_id``.

    D1 uses the committed ``deviation`` label of ``s22_d1_systems.csv``
    verbatim; its threshold lives in the D1 builder and a second definition
    here would eventually disagree with the first.

    D2 and D3 have no such label, so they are banded on ``ln gamma`` at
    +/-``BAND_THRESHOLD``. **That is a different physical quantity** -- ln gamma
    at infinite dilution, not a composition-averaged ``GE/RT`` -- so the D2 and
    D3 arms are a directional control, not a replication of the D1 number.
    """
    rows = []
    d1 = pd.read_csv(TABLE_DIR / "s22_d1_systems.csv")
    rows.append(
        pd.DataFrame(
            {
                "base_id": d1["system_id"],
                "band": d1["deviation"],
                "band_basis": "committed deviation label (mean GE/RT)",
                "band_value": d1["mean_GE_over_RT"],
            }
        )
    )
    d2 = pd.read_csv(TABLE_DIR / "s22_d2_systems.csv")
    mid = (d2["ln_gamma_min"] + d2["ln_gamma_max"]) / 2.0
    rows.append(
        pd.DataFrame(
            {
                "base_id": d2["system_id"],
                "band": _band(mid),
                "band_basis": "mid-range ln gamma at infinite dilution",
                "band_value": mid,
            }
        )
    )
    d3 = pd.read_csv(TABLE_DIR / "s22_d3_systems.csv")
    rows.append(
        pd.DataFrame(
            {
                "base_id": d3["system_id"],
                "band": _band(d3["ln_gamma_mean"]),
                "band_basis": "mean ln gamma (96.8% infinite dilution)",
                "band_value": d3["ln_gamma_mean"],
            }
        )
    )
    bands = pd.concat(rows, ignore_index=True)
    ge = d1.set_index("system_id")["mean_GE_over_RT"]
    return bands, ge


def _band(value: pd.Series) -> pd.Series:
    out = pd.Series("near_ideal", index=value.index, dtype=object)
    out[value > BAND_THRESHOLD] = "positive"
    out[value < -BAND_THRESHOLD] = "negative"
    return out


# -- 1. deviation-class bias --------------------------------------------- #

BIAS_METRICS = [
    "bias",
    "mae",
    "bias_frac_of_mae",
    "bias_over_constant",
    "slope",
    "sign_error_rate",
    "coverage_90",
]


def _band_statistics(g: pd.DataFrame) -> dict[str, float]:
    """One cell's statistics, pooling over systems and query rows."""
    y = g["y_true"].to_numpy(dtype=float)
    p = g["pred_mean"].to_numpy(dtype=float)
    lo = g["pred_lo90"].to_numpy(dtype=float)
    hi = g["pred_hi90"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p, lo, hi = y[ok], p[ok], lo[ok], hi[ok]
    if y.size == 0:
        return {}
    resid = p - y
    bias = float(np.mean(resid))
    mae = float(np.mean(np.abs(resid)))
    # Needs two distinct truths to have a slope at all.
    slope = float(np.polyfit(y, p, 1)[0]) if np.unique(y).size >= 2 else np.nan
    # Without the threshold the sign test is dominated by truths at +0.002 and
    # measures noise rather than a sign error.
    tested = np.abs(y) >= SIGN_THRESHOLD
    sign_rate = (
        float(np.mean(np.sign(p[tested]) != np.sign(y[tested])))
        if tested.any()
        else np.nan
    )
    return {
        "bias": bias,
        "mae": mae,
        "bias_frac_of_mae": abs(bias) / mae if mae > 0 else np.nan,
        "slope": slope,
        "sign_error_rate": sign_rate,
        "coverage_90": float(np.mean((y >= lo) & (y <= hi))),
        "y_true_mean": float(np.mean(y)),
        "n_rows": int(y.size),
        "n_rows_signtest": int(tested.sum()),
        "n_systems": int(g["base_id"].nunique()),
    }


def deviation_bias(
    preds: pd.DataFrame, bands: pd.DataFrame, matched: dict[tuple[str, str], bool]
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Signed residual per deviation band, per seed then across seeds.

    ``bias_over_constant`` is joined **inside** the per-seed frame, never as a
    ratio of two across-seed means, and is left NaN where the ``constant``
    floor is itself below ``SIGN_THRESHOLD`` (the near-zero-denominator guard
    ``s24b_report.framing_comparison`` uses) or where the method is scored on a
    different sample than ``constant``, which would make the ratio compare two
    populations.
    """
    joined = preds.merge(bands[["base_id", "band"]], on="base_id", how="left")
    n_unmatched = int(joined["band"].isna().sum())
    if n_unmatched:
        missing = sorted(joined.loc[joined["band"].isna(), "base_id"].unique())[:3]
        raise AssertionError(
            f"{n_unmatched} prediction rows have no band; first ids: {missing}. "
            "A NaN band would be dropped silently from a groupby mean."
        )

    rows = []
    keys = ["split", "dataset", "task", "band", "method", "seed"]
    for key, g in joined.groupby(keys, sort=True):
        stats = _band_statistics(g)
        if not stats:
            continue
        rows.append(dict(zip(keys, key)) | stats)
    per_seed = pd.DataFrame(rows)

    floor = per_seed[per_seed["method"] == "constant"][
        ["split", "task", "band", "seed", "bias"]
    ].rename(columns={"bias": "bias_constant"})
    per_seed = per_seed.merge(floor, on=["split", "task", "band", "seed"], how="left")
    per_seed["sample_matched"] = [
        matched.get((row.split, row.method), True) for row in per_seed.itertuples()
    ]
    usable = (
        per_seed["bias_constant"].abs() >= SIGN_THRESHOLD
    ) & per_seed["sample_matched"]
    per_seed["bias_over_constant"] = np.where(
        usable, per_seed["bias"] / per_seed["bias_constant"], np.nan
    )

    group = ["split", "dataset", "task", "band", "method"]
    summary = tables._summarise(per_seed, BIAS_METRICS, group)
    counts = (
        per_seed.groupby(group, sort=True)
        .agg(
            n_systems_mean=("n_systems", "mean"),
            n_systems_min=("n_systems", "min"),
            n_rows_mean=("n_rows", "mean"),
            n_rows_signtest_mean=("n_rows_signtest", "mean"),
            y_true_mean_mean=("y_true_mean", "mean"),
            sample_matched=("sample_matched", "all"),
        )
        .reset_index()
    )
    out = summary.merge(counts, on=group, how="left")
    order = pd.CategoricalDtype(BANDS, ordered=True)
    out["band"] = out["band"].astype(order)
    out = out.sort_values(["dataset", "task", "band", "method"]).reset_index(drop=True)
    return out, per_seed, n_unmatched


# -- 2. consistency by deviation band ------------------------------------ #

#: Both the normalised metrics and the un-normalised ones they derive from.
#: ``_scale()`` divides by a curve's peak-to-peak span, and negative-deviation
#: and near-ideal systems have small spans -- so a band gap on a normalised
#: column can be the denominator rather than the physics. Reporting only the
#: normalised column is the shape of the S2.1 bug CLAUDE.md names.
CONSISTENCY_BY_BAND = [
    "pure_limit_max",
    "gd_residual",
    "gd_residual_norm",
    "gd_integral_mismatch",
    "gd_integral_mismatch_norm",
    "roughness",
    "roughness_norm",
    "slope_oscillation",
]


def consistency_by_deviation(
    cons: pd.DataFrame, bands: pd.DataFrame, ge: pd.Series
) -> pd.DataFrame:
    """Consistency metrics per band: median over systems, then over seeds."""
    if cons.empty:
        return pd.DataFrame()
    df = cons.merge(bands[["base_id", "band"]], on="base_id", how="left")
    if df["band"].isna().any():
        raise AssertionError("consistency rows with no band")
    # A flat curve has no slope to oscillate, so `constant` has no oscillation
    # score at all. Counting NaN as a failure would hand it a 0.00 pass rate
    # and read as "the flat baseline violates curve shape", which inverts what
    # the column says: it violates `pure_limit_max` instead, by 20x anyone
    # else. Undefined stays undefined here as it does on D2 and D3.
    df["passes_oscillation"] = np.where(
        df["slope_oscillation"].isna(),
        np.nan,
        (df["slope_oscillation"] <= OSCILLATION_CEILING).astype(float),
    )
    per_seed = (
        df.groupby(["split", "band", "method", "seed"], sort=True)[CONSISTENCY_BY_BAND]
        .median()
        .reset_index()
    )
    extras = (
        df.groupby(["split", "band", "method", "seed"], sort=True)
        .agg(
            oscillation_pass_rate=("passes_oscillation", "mean"),
            n_systems=("base_id", "nunique"),
        )
        .reset_index()
    )
    per_seed = per_seed.merge(extras, on=["split", "band", "method", "seed"])
    group = ["split", "band", "method"]
    out = tables._summarise(
        per_seed, CONSISTENCY_BY_BAND + ["oscillation_pass_rate"], group
    )
    counts = (
        per_seed.groupby(group, sort=True)
        .agg(n_systems_mean=("n_systems", "mean"), n_systems_min=("n_systems", "min"))
        .reset_index()
    )
    out = out.merge(counts, on=group, how="left")
    band_ge = (
        df.assign(ge=df["base_id"].map(ge))
        .groupby(["split", "band"], sort=True)["ge"]
        .median()
        .rename("ge_over_rt_median")
        .reset_index()
    )
    out = out.merge(band_ge, on=["split", "band"], how="left")
    order = pd.CategoricalDtype(BANDS, ordered=True)
    out["band"] = out["band"].astype(order)
    return out.sort_values(["split", "band", "method"]).reset_index(drop=True)


# -- 3. component-order symmetry ----------------------------------------- #


def order_symmetry(cons: pd.DataFrame) -> pd.DataFrame:
    """The one component-order check Framing B supports.

    ``eval.consistency`` notes that in Framing A the two orderings of a system
    are different tables with different targets, so there is no pure relabeling
    to be invariant to and a naive "predict both and difference them" metric
    would compare two physical quantities. The paired dense grid gives a check
    that is well posed: ``pure_limit_1`` and ``pure_limit_2`` come from two
    independent model calls -- the swapped twin is fitted separately and queried
    at ``1 - x1`` -- and *both* must vanish. Their signed difference says
    whether a model treats ``x1`` as privileged.

    This is reported as a constraint RQ1 names and the project had never
    measured. It passes, and a diagnosis that omitted the passing checks would
    be a worse diagnosis.
    """
    if cons.empty:
        return pd.DataFrame()
    df = cons.copy()
    df["signed_asymmetry"] = df["pure_limit_1"] - df["pure_limit_2"]
    df["abs_asymmetry"] = df["signed_asymmetry"].abs()
    metrics = [
        "pure_limit_1",
        "pure_limit_2",
        "signed_asymmetry",
        "abs_asymmetry",
        "pure_limit_max",
    ]
    per_seed = (
        df.groupby(["split", "method", "seed"], sort=True)[metrics]
        .median()
        .reset_index()
    )
    counts = (
        df.groupby(["split", "method", "seed"], sort=True)
        .agg(n_systems=("base_id", "nunique"))
        .reset_index()
    )
    per_seed = per_seed.merge(counts, on=["split", "method", "seed"])
    out = tables._summarise(per_seed, metrics, ["split", "method"])
    out = out.merge(
        per_seed.groupby(["split", "method"], sort=True)
        .agg(n_systems_mean=("n_systems", "mean"))
        .reset_index(),
        on=["split", "method"],
    )
    out["asymmetry_over_limit_mean"] = (
        out["signed_asymmetry_mean"].abs() / out["pure_limit_max_mean"]
    )
    return out


# -- 4. the overlap audit ------------------------------------------------- #


def _systems(preds: pd.DataFrame, dataset: str, task: str, method: str, seed: int) -> set:
    m = (
        (preds["dataset"] == dataset)
        & (preds["task"] == task)
        & (preds["method"] == method)
        & (preds["seed"] == seed)
    )
    return set(preds.loc[m, "base_id"])


def overlap_audit(
    preds: pd.DataFrame,
    cons: pd.DataFrame,
    stripped: dict[str, int],
    n_unmatched: int,
) -> tuple[pd.DataFrame, dict[tuple[str, str], bool]]:
    """Numbers behind the three partition confounds, and the matched map.

    Every claim the log makes about these confounds is a claim about a number,
    so under CLAUDE.md it needs a committed one. ``n_unmatched_metadata`` must
    be 0 and is asserted upstream, so a future split rename fails loudly
    instead of producing NaN bands that vanish from a mean.
    """
    rows = []
    datasets = sorted(preds["dataset"].dropna().unique())
    seeds = sorted(preds["seed"].unique())
    for dataset in datasets:
        for seed in seeds:
            a = _systems(preds, dataset, HEADLINE_TASK, REFERENCE_METHOD, seed)
            b = _systems(preds, dataset, CURE_TASK, REFERENCE_METHOD, seed)
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "task": f"{HEADLINE_TASK} vs {CURE_TASK}",
                    "comparison": "pair_k0_vs_pair_k5",
                    "n_set_a": len(a),
                    "n_set_b": len(b),
                    "n_overlap": len(a & b),
                }
            )
            for task in sorted(preds["task"].unique()):
                a = _systems(preds, dataset, task, REFERENCE_METHOD, seed)
                b = _systems(preds, dataset, task, "unifac", seed)
                if not a or not b:
                    continue
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "task": task,
                        "comparison": "tfm_vs_unifac_query_set",
                        "n_set_a": len(a),
                        "n_set_b": len(b),
                        "n_overlap": len(a & b),
                    }
                )
    if not cons.empty:
        for dataset in sorted(cons["dataset"].dropna().unique()):
            for seed in sorted(cons["seed"].unique()):
                a = set(
                    cons.loc[
                        (cons["dataset"] == dataset)
                        & (cons["seed"] == seed)
                        & (cons["method"] == REFERENCE_METHOD),
                        "base_id",
                    ]
                )
                b = _systems(preds, dataset, HEADLINE_TASK, REFERENCE_METHOD, seed)
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "task": HEADLINE_TASK,
                        "comparison": "consistency_vs_query_set",
                        "n_set_a": len(a),
                        "n_set_b": len(b),
                        "n_overlap": len(a & b),
                    }
                )
    audit = pd.DataFrame(rows)
    audit["n_swapped_rows_stripped"] = audit["dataset"].map(stripped).fillna(0).astype(int)
    audit["n_unmatched_metadata"] = n_unmatched

    # A method is "sample matched" when it is scored on the reference method's
    # own query systems. Everything inside a sweep is, by construction; UNIFAC
    # came from a separate run drawn after the stream_key fix and is not.
    matched: dict[tuple[str, str], bool] = {}
    for split, dataset in preds[["split", "dataset"]].drop_duplicates().itertuples(
        index=False
    ):
        for method in sorted(preds.loc[preds["split"] == split, "method"].unique()):
            same = True
            for seed in seeds:
                ref = _systems(preds, dataset, HEADLINE_TASK, REFERENCE_METHOD, seed)
                own = _systems(preds, dataset, HEADLINE_TASK, method, seed)
                if not own or not ref:
                    continue
                # A method that cannot serve part of the sample is a subset of
                # it, which is a coverage gap rather than a different sample.
                if not own <= ref:
                    same = False
            matched[(split, method)] = same
    return audit, matched


# -- 5. where RQ1 can be asked ------------------------------------------- #

#: Status per (constraint, dataset), with the reason. A documented decision
#: table, not an inference: ``undefined`` means the metric has no definition on
#: that dataset's geometry, which is categorically different from a method
#: having been measured and passed.
_UNDEFINED_X1 = (
    "needs a composition curve; this dataset sits at x1 = 0, so the metric is "
    "undefined rather than passed"
)
COVERAGE_STATUS = {
    ("accuracy", "D2"): ("measured", ""),
    ("accuracy", "D1"): ("measured", ""),
    ("accuracy", "D3"): ("measured", ""),
    ("calibration", "D2"): ("measured", ""),
    ("calibration", "D1"): ("measured", ""),
    ("calibration", "D3"): ("measured", ""),
    ("shrinkage_fidelity", "D2"): ("measured", ""),
    ("shrinkage_fidelity", "D1"): ("measured", ""),
    ("shrinkage_fidelity", "D3"): ("measured", ""),
    ("deviation_class_bias", "D2"): (
        "measured",
        "banded on ln gamma at infinite dilution, a different quantity from "
        "D1's mean GE/RT: a directional control, not a replication",
    ),
    ("deviation_class_bias", "D1"): (
        "measured",
        "banded on the committed mean GE/RT deviation label",
    ),
    ("deviation_class_bias", "D3"): (
        "measured",
        "banded on mean ln gamma, 96.8% of it at infinite dilution: a "
        "directional control, not a replication",
    ),
    ("pure_component_limits", "D2"): ("undefined", _UNDEFINED_X1),
    ("pure_component_limits", "D1"): ("measured", ""),
    ("pure_component_limits", "D3"): ("undefined", _UNDEFINED_X1),
    ("gibbs_duhem", "D2"): ("undefined", _UNDEFINED_X1),
    ("gibbs_duhem", "D1"): ("measured", ""),
    ("gibbs_duhem", "D3"): ("undefined", _UNDEFINED_X1),
    ("curve_shape_oscillation", "D2"): ("undefined", _UNDEFINED_X1),
    ("curve_shape_oscillation", "D1"): ("measured", ""),
    ("curve_shape_oscillation", "D3"): ("undefined", _UNDEFINED_X1),
    ("component_order_symmetry", "D2"): (
        "undefined",
        "component order is not a symmetry at infinite dilution (see the D2 "
        "data card); swapping the pair changes the measured quantity",
    ),
    ("component_order_symmetry", "D1"): (
        "measured",
        "via the paired dense grid's two independent pure-component anchors",
    ),
    ("component_order_symmetry", "D3"): (
        "not_measured",
        "D3 stores no swapped orderings -- a missing measurement, not physics",
    ),
}

#: Which committed artifact carries each constraint.
COVERAGE_ARTIFACT = {
    "accuracy": "s24_accuracy.csv",
    "calibration": "s24_calibration.csv",
    "shrinkage_fidelity": "s24_shrinkage.csv",
    "deviation_class_bias": "s25_deviation_bias.csv",
    "pure_component_limits": "s24b_consistency.csv, s25_consistency_by_deviation.csv",
    "gibbs_duhem": "s24b_consistency.csv, s25_consistency_by_deviation.csv",
    "curve_shape_oscillation": "s24b_oscillation_pass_rate.csv",
    "component_order_symmetry": "s25_order_symmetry.csv",
}

_COMPOSITION_CONSTRAINTS = (
    "pure_component_limits",
    "gibbs_duhem",
    "curve_shape_oscillation",
    "component_order_symmetry",
)


def rq1_coverage(preds: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    """The ``undefined`` versus ``measured`` matrix, as an artifact.

    ``n_systems_eligible`` beside ``n_systems_scored`` is what turns the
    40-of-96 cluster sample from prose into a number.
    """
    comp = pd.read_csv(TABLE_DIR / "s22_datasets_comparison.csv").set_index("dataset")
    rows = []
    for (constraint, dataset), (status, reason) in COVERAGE_STATUS.items():
        if dataset not in comp.index:
            continue
        if constraint in _COMPOSITION_CONSTRAINTS:
            eligible = int(comp.loc[dataset, "systems_gibbs_duhem"])
            scored = 0
            if not cons.empty:
                sub = cons[
                    (cons["dataset"] == dataset)
                    & (cons["method"] == REFERENCE_METHOD)
                ]
                scored = (
                    int(sub.groupby("seed")["base_id"].nunique().max())
                    if not sub.empty
                    else 0
                )
        else:
            eligible = int(comp.loc[dataset, "systems"])
            # The reference method's own systems. Pooling methods would union
            # UNIFAC's disjoint sample into the count (92 instead of 50 on D2).
            sub = preds[
                (preds["dataset"] == dataset)
                & (preds["task"] == HEADLINE_TASK)
                & (preds["method"] == REFERENCE_METHOD)
            ]
            scored = (
                int(sub.groupby("seed")["base_id"].nunique().max())
                if not sub.empty
                else 0
            )
        rows.append(
            {
                "constraint": constraint,
                "dataset": dataset,
                "status": status,
                "n_systems_eligible": eligible,
                "n_systems_scored": scored if status == "measured" else 0,
                "frac_infinite_dilution": float(
                    comp.loc[dataset, "frac_infinite_dilution"]
                ),
                "measurable_reason": reason,
                "artifact": COVERAGE_ARTIFACT[constraint] if status == "measured" else "",
            }
        )
    out = pd.DataFrame(rows).sort_values(["constraint", "dataset"]).reset_index(drop=True)
    bad = out[(out["status"] == "measured") & (out["n_systems_scored"] == 0)]
    if not bad.empty:
        raise AssertionError(f"measured with nothing scored:\n{bad}")
    return out


# -- 6. what three seeds can and cannot separate ------------------------- #

SEPARATION_METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "xgboost", "unifac")


def _per_seed_slope(preds: pd.DataFrame, dataset: str, task: str) -> pd.DataFrame:
    """``pred_mean ~ a + b y_true`` per (method, seed).

    Deliberately *not* the committed ``s24_shrinkage.csv`` slope, which pools
    seeds. A pooled number has no spread, and spread is the whole question
    here; the two are close but are different statistics and are never mixed.
    """
    sub = preds[(preds["dataset"] == dataset) & (preds["task"] == task)]
    rows = []
    for (method, seed), g in sub.groupby(["method", "seed"], sort=True):
        y = g["y_true"].to_numpy(dtype=float)
        p = g["pred_mean"].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(p)
        if np.unique(y[ok]).size < 2:
            continue
        rows.append(
            {
                "method": method,
                "seed": seed,
                "value": float(np.polyfit(y[ok], p[ok], 1)[0]),
            }
        )
    return pd.DataFrame(rows)


def architecture_separation(
    preds: pd.DataFrame, cons: pd.DataFrame, bias_per_seed: pd.DataFrame
) -> pd.DataFrame:
    """Which per-architecture orderings three seeds actually support.

    RQ1 asks whether architectures fail *differently*, and this is where
    overclaiming happens: the S2.4b log already notes that TabICL's pass-rate
    std of 0.24 leaves its ordering against TabDPT unestablished. This makes
    that a number for every pair on every axis rather than a remark about one.
    """
    axes: dict[str, pd.DataFrame] = {}
    if not cons.empty:
        d1 = cons[cons["dataset"] == "D1"].copy()
        d1["passes"] = (d1["slope_oscillation"] <= OSCILLATION_CEILING).astype(float)
        axes["oscillation_pass_rate_d1"] = (
            d1.groupby(["method", "seed"], sort=True)["passes"]
            .mean()
            .rename("value")
            .reset_index()
        )
        axes["gd_residual_norm_d1"] = (
            d1.groupby(["method", "seed"], sort=True)["gd_residual_norm"]
            .median()
            .rename("value")
            .reset_index()
        )
    neg = bias_per_seed[
        (bias_per_seed["dataset"] == "D1")
        & (bias_per_seed["task"] == HEADLINE_TASK)
        & (bias_per_seed["band"] == "negative")
    ]
    if not neg.empty:
        axes["neg_band_bias_d1_pair_k0"] = neg[["method", "seed", "bias"]].rename(
            columns={"bias": "value"}
        )
    slope = _per_seed_slope(preds, "D1", HEADLINE_TASK)
    if not slope.empty:
        axes["shrinkage_slope_d1_pair_k0"] = slope

    rows = []
    for axis, frame in axes.items():
        stats = (
            frame[frame["method"].isin(SEPARATION_METHODS)]
            .groupby("method", sort=True)["value"]
            .agg(["mean", "std", "size"])
        )
        for a, b in itertools.combinations(sorted(stats.index), 2):
            sa, sb = stats.loc[a], stats.loc[b]
            pooled = float(np.sqrt((np.nan_to_num(sa["std"]) ** 2 + np.nan_to_num(sb["std"]) ** 2) / 2.0))
            gap = float(abs(sa["mean"] - sb["mean"]))
            rows.append(
                {
                    "axis": axis,
                    "method_a": a,
                    "method_b": b,
                    "value_a": float(sa["mean"]),
                    "value_b": float(sb["mean"]),
                    "gap": gap,
                    "pooled_std": pooled,
                    # No spread to measure against: `separated` still falls
                    # out of `gap > 0`, but a ratio of inf would read as
                    # overwhelming evidence when it is three identical seeds.
                    "gap_over_pooled_std": gap / pooled if pooled > 0 else np.nan,
                    "n_seeds_min": int(min(sa["size"], sb["size"])),
                    "separated": bool(gap > SEPARATION_K * pooled),
                }
            )
    return pd.DataFrame(rows)


# -- 7. the per-architecture fingerprint --------------------------------- #


def _cell(frame: pd.DataFrame, column: str, **where) -> float:
    m = pd.Series(True, index=frame.index)
    for key, value in where.items():
        m &= frame[key] == value
    hit = frame.loc[m, column]
    return float(hit.iloc[0]) if len(hit) else np.nan


def _cell_any(frame: pd.DataFrame, column: str, **where):
    m = pd.Series(True, index=frame.index)
    for key, value in where.items():
        m &= frame[key] == value
    hit = frame.loc[m, column]
    return hit.iloc[0] if len(hit) else False


def failure_fingerprint(
    bias: pd.DataFrame, order: pd.DataFrame, per_seed_bias: pd.DataFrame
) -> pd.DataFrame:
    """One row per method, every diagnostic axis beside the others.

    **A view, not a recomputation.** Every column except the ``neg_band_*`` and
    ``order_*`` ones is read from an already-committed ``s24*``/``s24b*`` table
    rather than recomputed from the parquets, so this table cannot drift from
    the ones it summarises (``tests/test_s25_report.py`` pins that). The
    precedent is ``s24b_report.framing_comparison``, which reads
    ``s21_toy_real_frozen_consistency.csv`` the same way.

    There is deliberately **no verdict column**. A verdict encodes judgement
    and belongs in the log, where it can be argued with. The one exception is
    ``coverage_in_g4_band``, whose threshold was pre-registered as Stage 1's
    gate G4 and is not being invented here.
    """
    acc = pd.read_csv(TABLE_DIR / "s24_accuracy.csv")
    cal = pd.read_csv(TABLE_DIR / "s24_calibration.csv")
    shr = pd.read_csv(TABLE_DIR / "s24_shrinkage.csv")
    psd = pd.read_csv(TABLE_DIR / "s24_per_seed.csv")
    cons = pd.read_csv(TABLE_DIR / "s24b_consistency.csv")
    osc = pd.read_csv(TABLE_DIR / "s24b_oscillation_pass_rate.csv")
    fab = pd.read_csv(TABLE_DIR / "s24b_framing_a_vs_b.csv")
    unav = pd.read_csv(TABLE_DIR / "s24_unavailable.csv")

    d1, d1task = "d1_thermoml", HEADLINE_TASK
    constant_mae = _cell(acc, "mae_mean", split=d1, task=d1task, method="constant")

    rows = []
    for method in sorted(set(acc["method"]) | set(cons["method"])):
        family, source = ARCHITECTURE.get(method, ("unverified", ""))
        mae = _cell(acc, "mae_mean", split=d1, task=d1task, method=method)
        cov = _cell(cal, "coverage_90_mean", split=d1, task=d1task, method=method)
        neg = {
            ds: _cell(
                bias, "bias_mean", dataset=ds, task=HEADLINE_TASK,
                band="negative", method=method,
            )
            for ds in ("D1", "D2", "D3")
        }
        rows.append(
            {
                "method": method,
                "architecture_family": family,
                "architecture_source": source,
                "mae_d1_pair_k0": mae,
                "skill_vs_constant_d1_pair_k0": mae / constant_mae
                if constant_mae
                else np.nan,
                "shrinkage_slope_d1_pair_k0": _cell(
                    shr, "slope", split=d1, task=d1task, method=method
                ),
                "shrinkage_slope_d1_pair_k5": _cell(
                    shr, "slope", split=d1, task=CURE_TASK, method=method
                ),
                "coverage_90_d1_mean": cov,
                "coverage_in_g4_band": bool(G4_BAND[0] <= cov <= G4_BAND[1])
                if np.isfinite(cov)
                else False,
                "n_overconfident_total": int(
                    psd.loc[psd["method"] == method, "n_overconfident"].sum()
                ),
                "oscillation_pass_rate_d1_mean": _cell(
                    osc, "pass_rate_mean", split=d1, method=method
                ),
                "oscillation_pass_rate_d1_std": _cell(
                    osc, "pass_rate_std", split=d1, method=method
                ),
                "gd_residual_norm_d1_mean": _cell(
                    cons, "gd_residual_norm_mean", split=d1, method=method
                ),
                "pure_limit_max_d1_mean": _cell(
                    cons, "pure_limit_max_mean", split=d1, method=method
                ),
                "roughness_norm_d1_mean": _cell(
                    cons, "roughness_norm_mean", split=d1, method=method
                ),
                "framing_b_over_a_oscillation": _cell(
                    fab, "ratio_b_over_a", metric="slope_oscillation", method=method
                ),
                "order_signed_asymmetry_d1": _cell(
                    order, "signed_asymmetry_mean", split=d1, method=method
                )
                if not order.empty
                else np.nan,
                "neg_band_bias_d2": neg["D2"],
                "neg_band_bias_d1": neg["D1"],
                "neg_band_bias_d3": neg["D3"],
                "neg_band_bias_over_constant_d1": _cell(
                    bias, "bias_over_constant_mean", dataset="D1",
                    task=HEADLINE_TASK, band="negative", method=method,
                ),
                "neg_band_sign_error_rate_d1": _cell(
                    bias, "sign_error_rate_mean", dataset="D1",
                    task=HEADLINE_TASK, band="negative", method=method,
                ),
                "systems_unservable": int(
                    unav.loc[unav["method"] == method, "n_cells"].sum()
                ),
                "sample_matched_d1": bool(
                    _cell_any(bias, "sample_matched", dataset="D1",
                              task=HEADLINE_TASK, band="negative", method=method)
                ),
            }
        )
    return pd.DataFrame(rows)


# -- figures -------------------------------------------------------------- #

#: ``(column, label, reference, scale)``. Each panel gets its own x scale and
#: its own reference line. Deliberately **not** a heatmap: one colour scale
#: across incommensurable units invites a reader to build an "overall score"
#: out of a pass rate, a residual norm and a slope, which has no meaning.
FINGERPRINT_PANELS = (
    ("oscillation_pass_rate_d1_mean", "curves inside the\nattainable band", 1.0, "linear"),
    ("gd_residual_norm_d1_mean", "Gibbs-Duhem residual\n(normalised)", None, "log"),
    ("pure_limit_max_d1_mean", "pure-component\nlimit violation", None, "log"),
    ("shrinkage_slope_d1_pair_k0", "parity slope,\nD1 pair k=0", 1.0, "linear"),
    ("neg_band_bias_d1", "signed bias, D1\nnegative band", 0.0, "linear"),
    ("coverage_90_d1_mean", "90% interval\ncoverage", 0.90, "linear"),
)


def fingerprint_figure(fp: pd.DataFrame) -> None:
    """Six axes, one panel each, methods on a shared y.

    A twenty-column table cannot be read as a pattern -- nobody scans TabPFN's
    row against TabICL's across twenty numbers -- and "architectures fail in
    different ways" is precisely a claim about a pattern across columns.

    ``constant`` is drawn on purpose. It scores perfectly on two consistency
    columns by predicting nothing, which makes "a method can buy any single
    consistency column" visible rather than asserted.
    """
    order = [m for m in fp["method"] if m in ARCHITECTURE]
    order = sorted(order, key=lambda m: (m == "constant", m == "unifac", m))
    y = {m: i for i, m in enumerate(order)}
    fig, axes = plt.subplots(
        1, len(FINGERPRINT_PANELS), figsize=(16, 3.2), sharey=True
    )
    for ax, (column, label, ref, scale) in zip(axes, FINGERPRINT_PANELS):
        for method in order:
            row = fp[fp["method"] == method]
            if row.empty:
                continue
            value = float(row[column].iloc[0])
            if not np.isfinite(value) or (scale == "log" and value <= 0):
                continue
            ax.scatter(
                value, y[method], s=70, color=_color(method),
                edgecolor="white", linewidth=0.8, zorder=3,
            )
        if column == "gd_residual_norm_d1_mean":
            ref = float(fp.loc[fp["method"] == "unifac", column].iloc[0])
        if ref is not None and np.isfinite(ref) and (scale != "log" or ref > 0):
            ax.axvline(ref, color="#52514e", linestyle=":", linewidth=1.2, zorder=1)
        if column == "coverage_90_d1_mean":
            ax.axvspan(*G4_BAND, color="#52514e", alpha=0.08, zorder=0)
            # Widen past the band, or the shading fills the panel and reads as
            # background rather than as the gate it is.
            ax.set_xlim(G4_BAND[0] - 0.03, G4_BAND[1] + 0.03)
        ax.set_xscale(scale)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="x", alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=9)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle(
        "Per-architecture failure fingerprint on D1 "
        "(dotted line: the reference each axis is read against)",
        fontsize=10,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{PREFIX}_failure_fingerprint.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


#: Offset per band within a method's row, so three bands share one y slot --
#: the same trick ``s24_report`` uses to put three datasets on one row.
BAND_OFFSET = {"negative": 0.26, "near_ideal": 0.0, "positive": -0.26}
BAND_MARKER = {"negative": "v", "near_ideal": "o", "positive": "^"}


def deviation_figure(bias: pd.DataFrame) -> None:
    """Signed bias per band, three datasets.

    The finding is a shape -- bias near zero on the positive band, large and
    positive on the negative band, intermediate near ideality -- and the shape
    repeats on three datasets with a different magnitude relative to the
    ``constant`` floor. That is 63 numbers in the CSV and two looks here.
    """
    sub = bias[bias["task"] == HEADLINE_TASK]
    datasets = [d for d in ("D1", "D2", "D3") if d in set(sub["dataset"])]
    methods = sorted(
        set(sub["method"]), key=lambda m: (m == "constant", m == "unifac", m)
    )
    y = {m: i for i, m in enumerate(methods)}
    fig, axes = plt.subplots(1, len(datasets), figsize=(13, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        d = sub[sub["dataset"] == dataset]
        for band in BANDS:
            rows = d[d["band"] == band]
            for row in rows.itertuples():
                if not np.isfinite(row.bias_mean):
                    continue
                ax.errorbar(
                    row.bias_mean,
                    y[row.method] + BAND_OFFSET[band],
                    xerr=0 if not np.isfinite(row.bias_std) else row.bias_std,
                    fmt=BAND_MARKER[band],
                    color=_color(row.method),
                    markersize=6,
                    elinewidth=1.0,
                    capsize=2,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    zorder=3,
                )
        ax.axvline(0.0, color="#52514e", linewidth=1.2, zorder=1)
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("mean signed residual (pred - truth)", fontsize=9)
        ax.grid(axis="x", alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels(methods, fontsize=9)
    axes[0].set_ylim(-0.7, len(methods) - 0.3)
    handles = [
        plt.Line2D([], [], marker=BAND_MARKER[b], color="#52514e", linestyle="",
                   markersize=6, label=b)
        for b in BANDS
    ]
    # Below the axes, not "best": on D3 the data reaches both edges and any
    # in-panel placement covers a point.
    axes[-1].legend(
        handles=handles, fontsize=8, title="deviation band", title_fontsize=8,
        loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
    )
    fig.suptitle(
        f"Signed bias by deviation band, {HEADLINE_TASK} "
        "(bars: std over 3 seeds; zero is unbiased)",
        fontsize=10,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{PREFIX}_deviation_bias.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# -- markdown ------------------------------------------------------------- #

MIN_SEEDS = 2


def to_markdown(
    bias: pd.DataFrame,
    cons_band: pd.DataFrame,
    order: pd.DataFrame,
    coverage: pd.DataFrame,
    fp: pd.DataFrame,
    sep: pd.DataFrame,
    audit: pd.DataFrame,
) -> str:
    """The narrative tables, with the power disclosure inside them."""
    out = ["# S2.5 — RQ1 diagnosis tables", ""]
    out += ["All numbers here come from saved results only. Partition note:", "", f"> {STREAM_KEY_NOTE}", ""]

    out += ["## Deviation-class bias, D1 `xsys_pair_k0`", ""]
    out += [
        "`n_min` is the smallest number of held-out systems any seed "
        "contributed, printed here rather than in a footnote because it is "
        "small enough to change how the bias should be read.",
        "",
    ]
    head = bias[
        (bias["dataset"] == "D1")
        & (bias["task"] == HEADLINE_TASK)
        & (bias["n_seeds"] >= MIN_SEEDS)
    ]
    out.append("| method | band | bias | mae | bias/mae | bias/constant | slope | sign err | cov90 | truth mean | n_min | seeds |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in head.itertuples():
        out.append(
            f"| `{r.method}` | {r.band} | {r.bias_mean:+.3f} ± {r.bias_std:.3f} "
            f"| {r.mae_mean:.3f} | {r.bias_frac_of_mae_mean:.2f} "
            f"| {'' if not np.isfinite(r.bias_over_constant_mean) else f'{r.bias_over_constant_mean:.2f}'} "
            f"| {r.slope_mean:.2f} "
            f"| {'' if not np.isfinite(r.sign_error_rate_mean) else f'{r.sign_error_rate_mean:.2f}'} "
            f"| {r.coverage_90_mean:.2f} | {r.y_true_mean_mean:+.3f} "
            f"| {int(r.n_systems_min)} | {int(r.n_seeds)} |"
        )
    out.append("")

    thin = bias[(bias["n_seeds"] < MIN_SEEDS)]
    out += ["### Cells with fewer than two seeds", ""]
    if thin.empty:
        out += ["None.", ""]
    else:
        out.append("| dataset | task | band | method | seeds | n_systems |")
        out.append("|---|---|---|---|---|---|")
        for r in thin.itertuples():
            out.append(
                f"| {r.dataset} | {r.task} | {r.band} | `{r.method}` "
                f"| {int(r.n_seeds)} | {int(r.n_systems_min)} |"
            )
        out += ["", "These have no seed spread and are excluded from the table above.", ""]

    out += ["## Do five measurements cure the bias?", ""]
    out += [
        "`constant` ignores `k`, so its own ratio is the pure sample effect: "
        f"`{HEADLINE_TASK}` and `{CURE_TASK}` hold out different systems inside "
        "the sweeps (confound 1). The cure must be read against it, never alone.",
        "",
    ]
    k0 = bias[(bias["dataset"] == "D1") & (bias["task"] == HEADLINE_TASK) & (bias["band"] == "negative")]
    k5 = bias[(bias["dataset"] == "D1") & (bias["task"] == CURE_TASK) & (bias["band"] == "negative")]
    merged = k0.merge(k5, on="method", suffixes=("_k0", "_k5"))
    out.append("| method | bias k=0 | bias k=5 | k5/k0 |")
    out.append("|---|---|---|---|")
    for r in merged.itertuples():
        ratio = (
            r.bias_mean_k5 / r.bias_mean_k0 if abs(r.bias_mean_k0) >= SIGN_THRESHOLD else np.nan
        )
        out.append(
            f"| `{r.method}` | {r.bias_mean_k0:+.3f} | {r.bias_mean_k5:+.3f} "
            f"| {'' if not np.isfinite(ratio) else f'{ratio:+.2f}'} |"
        )
    out.append("")

    out += ["## Consistency by deviation band, D1", ""]
    out += [
        "Both columns are shown on purpose. `gd_residual_norm` divides by a "
        "curve's peak-to-peak span, and negative-deviation and near-ideal "
        "systems have small spans, so a band gap there can be the denominator "
        "rather than the physics. `pure_limit_max` has no span denominator.",
        "",
    ]
    out.append("| method | band | pure_limit_max | gd_residual | gd_residual_norm | oscillation | pass rate | n_min |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in cons_band.itertuples():
        out.append(
            f"| `{r.method}` | {r.band} | {r.pure_limit_max_mean:.2e} "
            f"| {r.gd_residual_mean:.2e} | {r.gd_residual_norm_mean:.2e} "
            f"| {r.slope_oscillation_mean:.2f} | {r.oscillation_pass_rate_mean:.2f} "
            f"| {int(r.n_systems_min)} |"
        )
    out.append("")

    out += ["## Component-order symmetry, D1", ""]
    out += [
        "The two pure-component anchors come from two independent model calls "
        "on the two orderings and both must vanish. A signed difference says "
        "whether `x1` is treated as privileged.",
        "",
    ]
    out.append("| method | pure_limit_1 | pure_limit_2 | signed asymmetry | abs asymmetry | n_systems |")
    out.append("|---|---|---|---|---|---|")
    for r in order.itertuples():
        out.append(
            f"| `{r.method}` | {r.pure_limit_1_mean:.2e} | {r.pure_limit_2_mean:.2e} "
            f"| {r.signed_asymmetry_mean:+.2e} | {r.abs_asymmetry_mean:.2e} "
            f"| {r.n_systems_mean:.0f} |"
        )
    out.append("")

    out += ["## Where RQ1 can be asked at all", ""]
    out += ["**A metric that is undefined on a dataset is not a metric that dataset passed.**", ""]
    out.append("| constraint | D1 | D2 | D3 |")
    out.append("|---|---|---|---|")
    for constraint in sorted(coverage["constraint"].unique()):
        cells = []
        for ds in ("D1", "D2", "D3"):
            row = coverage[(coverage["constraint"] == constraint) & (coverage["dataset"] == ds)]
            if row.empty:
                cells.append("—")
                continue
            status = row["status"].iloc[0]
            if status == "measured":
                cells.append(f"measured ({int(row['n_systems_scored'].iloc[0])}/{int(row['n_systems_eligible'].iloc[0])})")
            else:
                cells.append(f"**{status}**")
        out.append(f"| `{constraint}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    out.append("")

    out += ["## What three seeds separate", ""]
    out += [
        f"`separated` means the gap exceeds {SEPARATION_K:g}x the pooled "
        "seed std. An unseparated pair is not a tie -- it is an ordering this "
        "run cannot establish.",
        "",
    ]
    for axis in sorted(sep["axis"].unique()):
        s = sep[sep["axis"] == axis]
        yes = s[s["separated"]]
        no = s[~s["separated"]]
        out.append(
            f"* **{axis}** — separated {len(yes)} of {len(s)} pairs. "
            + (
                "Unseparated: "
                + ", ".join(f"`{r.method_a}`/`{r.method_b}`" for r in no.itertuples())
                if len(no)
                else "all pairs separated."
            )
        )
    out.append("")

    out += ["## The three partition confounds", ""]
    out.append("| comparison | dataset | median overlap | of sets sized |")
    out.append("|---|---|---|---|")
    for comparison in sorted(audit["comparison"].unique()):
        for dataset in sorted(audit.loc[audit["comparison"] == comparison, "dataset"].unique()):
            a = audit[(audit["comparison"] == comparison) & (audit["dataset"] == dataset)]
            out.append(
                f"| `{comparison}` | {dataset} | {a['n_overlap'].median():.0f} "
                f"| {a['n_set_a'].median():.0f} / {a['n_set_b'].median():.0f} |"
            )
    out.append("")
    out += [
        f"Swapped orderings stripped before the metadata join: "
        f"{int(audit['n_swapped_rows_stripped'].max())}. "
        "**Both orderings were not scored in Framing B** -- the query rows are "
        "all base ordering, so no result here averages over the pair.",
        "",
    ]

    out += ["## Fingerprint", ""]
    cols = [
        "method", "architecture_family", "mae_d1_pair_k0",
        "shrinkage_slope_d1_pair_k0", "oscillation_pass_rate_d1_mean",
        "gd_residual_norm_d1_mean", "coverage_90_d1_mean",
        "n_overconfident_total", "neg_band_bias_d1",
    ]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "---|" * len(cols))
    for r in fp.itertuples():
        out.append(
            f"| `{r.method}` | {r.architecture_family} | {r.mae_d1_pair_k0:.3f} "
            f"| {r.shrinkage_slope_d1_pair_k0:.2f} "
            f"| {r.oscillation_pass_rate_d1_mean:.2f} "
            f"| {r.gd_residual_norm_d1_mean:.2e} | {r.coverage_90_d1_mean:.2f} "
            f"| {r.n_overconfident_total} | {r.neg_band_bias_d1:+.3f} |"
        )
    out.append("")
    return "\n".join(out)


# -- main ----------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=list(DEFAULT_RUNS))
    args = parser.parse_args()

    preds, stripped = load_predictions(tuple(args.runs))
    cons, _configs = load_consistency()
    bands, ge = system_bands()

    audit, matched = overlap_audit(preds, cons, stripped, 0)
    bias, bias_per_seed, n_unmatched = deviation_bias(preds, bands, matched)
    audit["n_unmatched_metadata"] = n_unmatched

    cons_band = consistency_by_deviation(cons, bands, ge)
    order = order_symmetry(cons)
    coverage = rq1_coverage(preds, cons)
    sep = architecture_separation(preds, cons, bias_per_seed)
    fp = failure_fingerprint(bias, order, bias_per_seed)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    written = {
        "deviation_bias": bias,
        "consistency_by_deviation": cons_band,
        "order_symmetry": order,
        "rq1_coverage": coverage,
        "failure_fingerprint": fp,
        "overlap_audit": audit,
        "architecture_separation": sep,
    }
    for name, frame in written.items():
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    md = TABLE_DIR / f"{PREFIX}.md"
    md.write_text(to_markdown(bias, cons_band, order, coverage, fp, sep, audit))
    print(f"wrote {md.relative_to(REPO_ROOT)}")

    fingerprint_figure(fp)
    print(f"wrote reports/figures/{PREFIX}_failure_fingerprint.png")
    deviation_figure(bias)
    print(f"wrote reports/figures/{PREFIX}_deviation_bias.png")


if __name__ == "__main__":
    main()
