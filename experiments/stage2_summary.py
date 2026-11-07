"""Stage 2 synthesis tables: the RQ1 answer, rolled across D1, D2 and D3.

    python experiments/stage2_summary.py

Stage 2 ran ten steps and left 56 committed tables, but no single view of what
RQ1 asked and what came back. The per-step reports each answer their own
question on their own dataset; S2.5 is the closest thing to a diagnosis but
leads with D2, because D2 is where the consistency metrics are *definable*, and
it predates S2.5a's mechanism result. This script builds the four aggregates
that have no committed artifact.

Like ``experiments/stage1_summary.py`` it **introduces no new measurement**: it
re-reads committed CSVs under ``reports/tables/`` and never touches
``results/``, a checkpoint, a split or a model. ``_read`` is the only file seam,
and it fails loudly rather than skipping, because a silently absent input would
turn a missing step into a smaller table rather than an error.

Three things in the Stage 1 template are deliberately **not** carried over, and
the reasons are the interesting part of the Stage 2 design:

* **No arm ratio.** Stage 1's headline statistic divides the general arm's error
  by the thermo arm's. Stage 2 has no matched pair -- there is no Tier 2 arm --
  so the normaliser is *skill against* ``constant``, the predict-the-mean floor.
  Porting ``ratio_general_over_thermo`` would be a category error.
* **No distance-from-prior split order.** D1, D2 and D3 are different domains,
  not increasing distance from one prior. Rolling them into a single trend
  would read a domain difference as a generalisation trend. The ordered axis
  here is hold-out severity, ``pair -> component -> family``.
* **Seeds cannot be ignored.** Stage 1 reads only ``*_mean``, which is tolerable
  at five seeds comparing two arms. At three seeds comparing seven methods it
  would manufacture rankings, so every ordering claim here goes through
  ``gap > 2 x pooled seed std`` and the tables emit ``separated`` booleans
  rather than ranks.

One further rule, learned in S3.3 and applied here retroactively: a consistency
column may not be read on its own. A flat prediction satisfies Gibbs-Duhem and
smoothness *trivially*, which is why ``constant`` scores ~3e-14 on the first and
is the worst method in the table on pure-component limits. The consistency
rollup carries that as a column rather than leaving it to a footnote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "stage2"

#: Gate G4, inclusive at both ends -- the same band Stage 1 used.
BAND_LOW, BAND_HIGH = 0.80, 0.95

#: Max slope oscillation over ~8,900 analytic NRTL/Wilson/UNIQUAC systems
#: (S2.4b). A curve above it is not merely rough, it is outside what the
#: thermodynamic models themselves produce.
OSCILLATION_CEILING = 2.66

#: `separated` means the gap exceeds this many pooled seed standard deviations.
#: Matches `s25_architecture_separation.csv`, which is re-read rather than
#: recomputed so the two cannot drift.
SEPARATION_K = 2.0

#: Inverts a reported 90% interval width back to a sigma.
Z_90 = 1.6448536269514722

#: The project applies this floor to every predictive distribution that passes
#: through `models/frozen/base.py` or `baselines/xgboost_quantile.py`, so no
#: method may claim to be more certain than the measurement precision. Reported
#: beside the narrowest observed width so a reader can see whether it binds --
#: the Stage 1 correction is precedent that a project-applied uncertainty
#: choice gets stated rather than left in the source.
MEASUREMENT_SIGMA_FLOOR = 5e-3

DATASET_OF = {"d1_brouwer": "D1", "d2_thermoml": "D2", "d3_ilthermo": "D3"}

#: The four frozen TFMs -- the subject of RQ1. `xgboost` is a machine-learning
#: baseline and `constant`/`unifac` are the two reference floors, so none of the
#: three belongs in a "what do the TFMs do" range.
TFMS = ("causilo", "tabdpt", "tabicl", "tabpfn")
CONSTANT, UNIFAC = "constant", "unifac"

#: Hold-out severity, in the order error is expected to rise. The order is part
#: of the result: `s24_report.py` states the test as "error should rise along
#: that order; if it does not, the axes are not measuring what their names say."
HOLDOUT_ORDER = ("pair", "component", "family")

#: Is a method's predictive uncertainty intrinsic to its own formulation, or did
#: this project attach one? Same question Stage 1 asked, same fail-closed
#: treatment -- a new baseline must be classified deliberately rather than
#: defaulting into the ranking. Six wrappers are still deferred (Mitra, TabFM,
#: HANNA, GH-GNN, SPT-NRTL, matrix completion), so this guard has more work
#: ahead of it than behind it.
UNCERTAINTY_SOURCE = {
    "tabpfn": "intrinsic",    # the model's own quantile head
    "tabicl": "intrinsic",
    "causilo": "intrinsic",
    "tabdpt": "intrinsic",
    "xgboost": "intrinsic",   # quantile objectives are what this estimator fits
    # Absent from every S2.4 table by the cost decision, so this entry never
    # fires today -- it is here so that folding S2.6's cell in later cannot trip
    # the fail-closed check below. The posterior variance is what a GP is.
    "gp": "intrinsic",
    "constant": "attached",   # the context standard deviation
    "unifac": "attached",     # a hand-set sigma = 0.2, identical on every row
}

#: Methods whose intervals pass through `widened_to_floor`.
FLOORED = {"tabpfn", "tabicl", "causilo", "tabdpt", "xgboost"}

WIDTH_CONSTANT_TOL = 1e-9

CONSISTENCY_COLUMNS = (
    "pure_limit_max_mean",
    "gd_residual_norm_mean",
    "gd_integral_mismatch_norm_mean",
    "roughness_norm_mean",
    "slope_oscillation_mean",
)

#: Which consistency columns a collapsed predictor satisfies for free. Measured,
#: not asserted: the evidence is `constant`'s own row, and S3.3 showed the same
#: three going to ~0 for a general-prior arm whose predictions varied by 4e-09.
COLLAPSE_TRIVIAL = {
    "gd_residual_norm_mean": True,
    "gd_integral_mismatch_norm_mean": True,
    "roughness_norm_mean": True,
    "pure_limit_max_mean": False,     # a constant cannot sit at both pure limits
    "slope_oscillation_mean": False,  # a flat curve plus jitter oscillates constantly
}


def _read(name: str) -> pd.DataFrame:
    """Read one committed table, or say which step has not been run.

    The single file seam, so the whole script is testable by patching it, and
    so a missing input is an error rather than a quietly smaller table.
    """
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(REPO_ROOT)} is missing. This script only "
            "re-reads committed results; run the step that produces it first."
        )
    return pd.read_csv(path)


def _dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a `dataset` column (D1/D2/D3) from a `split` column."""
    out = frame.copy()
    out["dataset"] = out["split"].map(DATASET_OF)
    unknown = out.loc[out["dataset"].isna(), "split"].unique()
    if len(unknown):
        raise ValueError(f"unknown split(s) {sorted(unknown)}; extend DATASET_OF")
    return out


# -- what the three datasets are -------------------------------------------- #

#: What each dataset is and why it is in the study. Prose, not measurement --
#: the numbers beside it in `stage2_datasets.csv` all come from committed
#: tables. Kept here so the description and the statistics cannot drift apart
#: into two documents that disagree.
DATASET_ROLE = {
    "D1": {
        "name": "Brouwer et al. (2021), curated by Winter et al. (2022)",
        "property": "ln gamma-infinity: activity coefficient at infinite dilution",
        "geometry": "one solute dissolved to vanishing concentration in one solvent",
        "role": "cross-system generalisation and temperature extrapolation",
        "limitation": "entirely at x1 = 0, so every composition-curve constraint is undefined",
    },
    "D2": {
        "name": "NIST ThermoML archive, own curation",
        "property": "ln gamma1 and ln gamma2 across composition, via modified Raoult's law",
        "geometry": "whole composition curves for binary vapour-liquid equilibrium",
        "role": "the RQ1 consistency diagnosis; the only dataset that carries it",
        "limitation": "302 molecules, and UNIFAC's parameters were regressed on data including these systems",
    },
    "D3": {
        "name": "NIST ILThermo 2.0, property class Activity",
        "property": "ln gamma for solutes in ionic liquids",
        "geometry": "96.8% at x1 = 0; structurally D1, not D2",
        "role": "unseen-chemistry stress test; ionic liquids appear in neither D1 nor D2",
        "limitation": "the 20 RDKit descriptors were chosen for ordinary organics",
    },
}


def datasets() -> pd.DataFrame:
    """One row per dataset: what it is, how big, and what it can be asked.

    Assembled from the three S2.2 characterisations rather than restated, so
    the synthesis cannot describe a dataset the committed tables disagree with.
    `n_supports_gibbs_duhem` is the column that does the real work here: it is
    956 for D2 and 0 for the other two, which is the whole reason the RQ1
    diagnosis rests on one dataset.
    """
    comp = _read("s22_datasets_comparison.csv").set_index("dataset")
    d1 = _read("s22_d1_summary.csv").iloc[0]
    d2 = _read("s22_d2_summary.csv").iloc[0]
    d3 = _read("s22_d3_systems.csv")

    spans = {
        "D1": (float(d1["T_min_K"]), float(d1["T_max_K"]),
               float(d1["points_per_system_median"]), int(d1["n_families"])),
        "D2": (float(d2["T_min_K"]), float(d2["T_max_K"]),
               float(d2["points_per_system_median"]), int(d2["n_families"])),
        # Union over both components, which is how `s22_report_d1.py` and
        # `s22_report_d2.py` define their own `n_families`. Counting D3's
        # solutes alone would silently mean something different in one row of
        # a three-row comparison.
        "D3": (float(d3["T_min_K"].min()), float(d3["T_max_K"].max()),
               float(d3["n_points"].median()),
               len(set(d3["solute_family"]) | set(d3["solvent_family"]))),
    }

    rows = []
    for name, role in DATASET_ROLE.items():
        if name not in comp.index:
            continue
        c = comp.loc[name]
        t_min, t_max, pts, families = spans[name]
        rows.append(
            {
                "dataset": name,
                **role,
                "n_systems": int(c["systems"]),
                "n_rows": int(c["rows"]),
                "n_molecules": int(c["molecules"]),
                "n_chemical_families": families,
                "T_min_K": t_min,
                "T_max_K": t_max,
                "points_per_system_median": pts,
                "frac_infinite_dilution": float(c["frac_infinite_dilution"]),
                "n_supports_gibbs_duhem": int(c["systems_gibbs_duhem"]),
                "n_supports_within_system_kshot": int(c["systems_kshot"]),
                "distinct_ionic_liquids": int(c["distinct_ionic_liquids"]),
                "noise_sigma_median": float(c["noise_sigma_median"]),
            }
        )
    return pd.DataFrame(rows)


# -- accuracy --------------------------------------------------------------- #


def accuracy_rollup() -> pd.DataFrame:
    """Per cell: error, the predict-the-mean floor, and the skill between them.

    ``skill_vs_constant = 1 - mae / mae_constant``. Positive means the method
    beat the floor; 0 means it *is* the floor. This replaces Stage 1's arm
    ratio, which has no Stage 2 analogue, and it is the statistic
    `s25_failure_fingerprint.csv` already uses for D2.
    """
    acc = _dataset(_read("s24_accuracy.csv"))
    floor = (
        acc[acc["method"] == CONSTANT]
        .set_index(["dataset", "task"])["mae_mean"]
        .rename("mae_constant")
    )
    if floor.empty:
        raise ValueError(f"no {CONSTANT!r} rows in s24_accuracy.csv; it is the floor")
    out = acc.merge(floor, left_on=["dataset", "task"], right_index=True, how="left")
    out["skill_vs_constant"] = 1.0 - out["mae_mean"] / out["mae_constant"]
    out["beats_constant"] = out["mae_mean"] < out["mae_constant"]
    cols = [
        "dataset", "task", "method", "mae_mean", "mae_std",
        "mae_constant", "skill_vs_constant", "beats_constant", "n_seeds",
    ]
    return out[cols].sort_values(["dataset", "task", "method"]).reset_index(drop=True)


def accuracy_by_method(rollup: pd.DataFrame) -> pd.DataFrame:
    """Median **over cells** of the per-cell skill, never a pooled ratio.

    The per-cell ratio is formed first and only then aggregated. A ratio of
    means is not the mean of ratios, and the one time this project pooled first
    it inflated a published number by 80% (the `pooled` statistic in S1.7c).
    """
    rows = []
    for method, g in rollup.groupby("method", sort=True):
        lost = g.loc[~g["beats_constant"]].apply(
            lambda r: f"{r['dataset']}/{r['task']}", axis=1
        )
        rows.append(
            {
                "method": method,
                "n_cells": int(len(g)),
                "n_beats_constant": int(g["beats_constant"].sum()),
                "median_skill": float(g["skill_vs_constant"].median()),
                "min_skill": float(g["skill_vs_constant"].min()),
                "max_skill": float(g["skill_vs_constant"].max()),
                "lost_cells": ";".join(sorted(lost)),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("median_skill", ascending=False)
        .reset_index(drop=True)
    )


def holdout_severity() -> pd.DataFrame:
    """Does error rise along pair -> component -> family, as the names claim?

    Re-read from `s24_holdout_difficulty.csv` rather than recomputed, with the
    monotonicity made explicit. A method that does not rise is not necessarily
    broken -- D2's `pair` and `component` hold-outs are nearly equally hard --
    but the axis is then not measuring what its name says, and that belongs in
    a column rather than in a reader's head.
    """
    diff = _read("s24_holdout_difficulty.csv")
    missing = [c for c in HOLDOUT_ORDER if c not in diff.columns]
    if missing:
        raise ValueError(f"s24_holdout_difficulty.csv lacks {missing}")
    out = diff.copy()
    values = out[list(HOLDOUT_ORDER)].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        diffs = np.diff(values, axis=1)
    # NaN (an unservable cell) makes monotonicity undefined, not False.
    out["monotone_in_holdout"] = [
        None if np.isnan(row).any() else bool((row >= 0).all()) for row in diffs
    ]
    out["holdout_order"] = " -> ".join(HOLDOUT_ORDER)
    return out.sort_values(["dataset", "method"]).reset_index(drop=True)


# -- calibration ------------------------------------------------------------ #


def calibration_band() -> pd.DataFrame:
    """Coverage against gate G4, with width beside it -- never coverage alone.

    Coverage on its own cannot be ranked. A method can post 0.95 by predicting
    almost nothing with very wide intervals, which is exactly what the
    general-prior arm did in S3.3 (0.951 at width 1.77, NLL worse than
    `constant`'s), and what the shrinkage finding says the frozen TFMs are
    partly doing on D2 at k = 0. So every coverage figure here is emitted with
    `width_median`, and `misses` names each out-of-band cell *with its
    coverage*, so the direction of the failure survives aggregation.

    Medians are over the twelve (dataset, task) cells, not pooled over rows.
    """
    cal = _dataset(_read("s24_calibration.csv"))
    per_seed = _dataset(_read("s24_per_seed.csv"))

    unclassified = sorted(set(cal["method"]) - set(UNCERTAINTY_SOURCE))
    if unclassified:
        raise ValueError(
            f"methods absent from UNCERTAINTY_SOURCE: {unclassified}. Classify a "
            "new baseline deliberately -- it must not default into the "
            "calibration ranking."
        )

    overconfident = (
        per_seed.groupby("method")["n_overconfident"].sum()
        if "n_overconfident" in per_seed.columns
        else pd.Series(dtype=float)
    )

    rows = []
    for method, g in cal.groupby("method", sort=True):
        cov, width = g["coverage_90_mean"], g["interval_width_90_mean"]
        in_band = cov.between(BAND_LOW, BAND_HIGH)
        misses = [
            f"{r['dataset']}/{r['task']}={r['coverage_90_mean']:.3f}"
            for _, r in g.loc[~in_band].sort_values(["dataset", "task"]).iterrows()
        ]
        source = UNCERTAINTY_SOURCE[method]
        rows.append(
            {
                "method": method,
                "uncertainty_source": source,
                "rankable": source == "intrinsic",
                "sigma_floor_applied": method in FLOORED,
                "n_cells": int(len(g)),
                "n_in_band": int(in_band.sum()),
                "coverage_median": float(cov.median()),
                "coverage_min": float(cov.min()),
                "coverage_max": float(cov.max()),
                "width_median": float(width.median()),
                "width_min": float(width.min()),
                "width_max": float(width.max()),
                "width_is_constant": bool(width.max() - width.min() < WIDTH_CONSTANT_TOL),
                "implied_sigma_median": float(width.median() / (2 * Z_90)),
                "n_overconfident": int(overconfident.get(method, 0)),
                "misses": ";".join(misses),
            }
        )
    out = pd.DataFrame(rows)
    out["sigma_floor_implied_width"] = 2 * Z_90 * MEASUREMENT_SIGMA_FLOOR
    out["sigma_floor_binds"] = out["sigma_floor_applied"] & (
        out["width_min"] <= out["sigma_floor_implied_width"] * (1 + 1e-9)
    )
    return out.sort_values(
        ["rankable", "n_in_band", "method"], ascending=[False, False, True]
    ).reset_index(drop=True)


# -- consistency ------------------------------------------------------------ #


def consistency_rollup() -> pd.DataFrame:
    """D2 only, because D1 and D3 sit at x1 = 0 where these are undefined.

    Carries `oscillation_pass_rate` beside the mean, since the pass rate is the
    statistic that separates the architectures and a mean hides it, and marks
    per column whether a collapsed predictor would satisfy it for free. That
    last column is why `constant` is in the table at all: it is the worked
    example, not a competitor.
    """
    cons = _read("s24b_consistency.csv")
    rate = _read("s24b_oscillation_pass_rate.csv")
    missing = [c for c in CONSISTENCY_COLUMNS if c not in cons.columns]
    if missing:
        raise ValueError(f"s24b_consistency.csv lacks {missing}")

    out = cons.merge(
        rate[["split", "method", "pass_rate_mean", "pass_rate_std", "n_systems"]],
        on=["split", "method"],
        how="left",
    )
    osc = out["slope_oscillation_mean"]
    # Tri-state: a flat prediction has no oscillation to measure, and NaN must
    # not read as a pass.
    out["inside_oscillation_ceiling"] = [
        None if pd.isna(v) else bool(v <= OSCILLATION_CEILING) for v in osc
    ]
    out["oscillation_ceiling"] = OSCILLATION_CEILING

    reference = out.loc[out["method"] == CONSTANT]
    for col, trivial in COLLAPSE_TRIVIAL.items():
        out[f"{col}__trivial_if_collapsed"] = trivial
        if not reference.empty:
            out[f"{col}__constant_value"] = float(reference[col].iloc[0])
    return out.sort_values("gd_residual_norm_mean").reset_index(drop=True)


# -- what three seeds can and cannot order ---------------------------------- #


def separation() -> pd.DataFrame:
    """How many method pairs three seeds actually separate, per axis.

    Re-read from `s25_architecture_separation.csv` so the threshold cannot
    drift from the one S2.5 used. The unseparated pairs are named in full: with
    15 pairs per axis and only 3 seeds, which comparisons are *not* available
    is as much a result as which are, and it is the reason this synthesis
    reports no ordering of the four TFMs on bias or shrinkage.
    """
    sep = _read("s25_architecture_separation.csv")
    rows = []
    for axis, g in sep.groupby("axis", sort=True):
        unsep = g.loc[~g["separated"].astype(bool)]
        named = [
            f"{r['method_a']}-{r['method_b']}={r['gap_over_pooled_std']:.2f}s"
            for _, r in unsep.sort_values("gap_over_pooled_std").iterrows()
        ]
        rows.append(
            {
                "axis": axis,
                "n_pairs": int(len(g)),
                "n_separated": int(g["separated"].astype(bool).sum()),
                "frac_separated": float(g["separated"].astype(bool).mean()),
                "n_seeds_min": int(g["n_seeds_min"].min()),
                "separation_threshold_sigma": SEPARATION_K,
                "closest_unseparated": named[0] if named else "",
                "unseparated_pairs": ";".join(named),
            }
        )
    return pd.DataFrame(rows).sort_values("frac_separated", ascending=False).reset_index(
        drop=True
    )


# -- the cross-stage table -------------------------------------------------- #


def shrinkage_rollup() -> pd.DataFrame:
    """How much of the signal each method tracks, measured three ways.

    Three estimates of the same quantity, from three runs:

    * ``one_minus_slope`` -- observational, from S2.4's parity fit on D2
      ``xsys_pair_k0`` (`s24_shrinkage.csv`).
    * ``w_context_sensitivity`` -- causal, from S2.5a's paired manipulation of
      the context's deviation-class mix (`s25a_paired_delta.csv`). `constant`
      is 1.000 by construction and `unifac` 0.000, which is what makes the
      scale readable.
    * ``s33_spread_over_truth`` -- Stage 3's controlled version of the same
      question on the same task, where the *prior* is the only variable
      (`s33_prediction_spread.csv`).

    **They are not a paired comparison and the table says so per row.** The
    three come from different runs, different code versions and different
    partitions; the S3.3 rows are a 368k-parameter model trained from scratch,
    not a frozen production TFM. What they share is a direction and a
    mechanism: a method that tracks none of the signal emits the context mean.
    `comparable_with_s24` marks which rows may be read against each other.
    """
    shrink = _dataset(_read("s24_shrinkage.csv"))
    d2_k0 = shrink[(shrink["dataset"] == "D2") & (shrink["task"] == "xsys_pair_k0")]
    d2_k5 = shrink[(shrink["dataset"] == "D2") & (shrink["task"] == "xsys_pair_k5")]

    rows = []
    for _, r in d2_k0.sort_values("method").iterrows():
        k5 = d2_k5.loc[d2_k5["method"] == r["method"], "slope"]
        rows.append(
            {
                "source": "s24_shrinkage",
                "method": r["method"],
                "slope_k0": float(r["slope"]),
                "slope_k5": float(k5.iloc[0]) if len(k5) else np.nan,
                "one_minus_slope_k0": 1.0 - float(r["slope"]),
                "w_context_sensitivity": np.nan,
                "w_std": np.nan,
                "s33_spread_over_truth": np.nan,
                "comparable_with_s24": True,
            }
        )
    out = pd.DataFrame(rows)

    delta = _read("s25a_paired_delta.csv")
    causal = delta[(delta["arm"] == "balanced") & (delta["band"] == "negative")]
    w = causal.set_index("method")["context_mean_sensitivity_mean"]
    w_std = causal.set_index("method")["context_mean_sensitivity_std"]
    out["w_context_sensitivity"] = out["method"].map(w)
    out["w_std"] = out["method"].map(w_std)
    out["w_minus_one_minus_slope"] = (
        out["w_context_sensitivity"] - out["one_minus_slope_k0"]
    ).abs()

    # One column every row can be read on, pointing the same way: 1.0 means the
    # method reproduces all of the signal, 0.0 means it emits a constant. The
    # two source statistics point in opposite directions (`one_minus_slope` is
    # the fraction *shrunk away*), and a reader scanning the table should not
    # have to hold that in their head.
    out["signal_tracked"] = out["slope_k0"]

    spread = _read("s33_prediction_spread.csv").set_index("method")
    for method in ("fb_ratio000", "fb_ratio100", "fb_three"):
        if method not in spread.index:
            continue
        out.loc[len(out)] = {
            "source": "s33_prediction_spread",
            "method": method,
            "slope_k0": np.nan,
            "slope_k5": np.nan,
            "one_minus_slope_k0": np.nan,
            "w_context_sensitivity": np.nan,
            "w_std": np.nan,
            "w_minus_one_minus_slope": np.nan,
            "s33_spread_over_truth": float(spread.loc[method, "pred_spread_over_truth"]),
            "signal_tracked": float(spread.loc[method, "pred_spread_over_truth"]),
            # A different statistic, run and code version. Direction and
            # mechanism match; the numbers are not paired with S2.4's.
            "comparable_with_s24": False,
        }
    return out.reset_index(drop=True)


# -- the headline ledger ---------------------------------------------------- #

#: One rule per constraint, with its threshold inline, so the CSV carries its
#: own justification instead of a verdict a reader has to take on trust. Each
#: rule restates something a Stage 2 log already asserts; none is invented here.
VERDICT_RULES = {
    "gibbs_duhem": "failed if the worst TFM exceeds the parametric reference 1000x",
    "pure_component_limits": "passed if every TFM is below the constant floor",
    "curve_shape_oscillation": "split if the TFM pass-rate range is at least 0.5",
    "component_order_symmetry": "passed if every TFM asymmetry is below 1e-3",
    "accuracy": "reported, not graded: skill against constant is in stage2_accuracy_*",
    "calibration": "passed if every TFM's mean coverage is inside the G4 band",
    "shrinkage_fidelity": "failed if any TFM parity slope is below 0.75",
    "deviation_class_bias": "failed if every TFM bias exceeds a quarter of the constant floor",
}


def rq1_verdict() -> pd.DataFrame:
    """Constraint x dataset: can RQ1 be asked here, and what did it answer?

    The coverage half comes from `s25_rq1_coverage.csv` and is authoritative:
    a constraint that is `undefined` on a dataset has **not** been passed there,
    and no amount of downstream aggregation may turn a blank into a tick. The
    verdict half applies one stated rule per constraint, carried in the
    `verdict_rule` column so the CSV argues for itself.

    Rows whose `measurable_reason` calls them a directional control -- D1 and
    D3's deviation bands, which are banded on a different quantity from D2's --
    are marked `control_only` rather than graded.
    """
    cover = _read("s25_rq1_coverage.csv")
    evidence = _constraint_evidence()

    rows = []
    for _, r in cover.iterrows():
        key = (r["constraint"], r["dataset"])
        ev = evidence.get(key, {})
        reason = str(r.get("measurable_reason", ""))
        if r["status"] != "measured":
            verdict = str(r["status"])
        elif "directional control" in reason:
            verdict = "control_only"
        else:
            verdict = ev.get("verdict", "reported")
        rows.append(
            {
                "constraint": r["constraint"],
                "dataset": r["dataset"],
                "status": r["status"],
                "verdict": verdict,
                "verdict_rule": VERDICT_RULES.get(r["constraint"], ""),
                "tfm_min": ev.get("tfm_min", np.nan),
                "tfm_max": ev.get("tfm_max", np.nan),
                "reference_method": ev.get("reference_method", ""),
                "reference_value": ev.get("reference_value", np.nan),
                "tfm_worst_over_reference": ev.get("ratio", np.nan),
                "n_systems_scored": r.get("n_systems_scored", np.nan),
                "artifact": r.get("artifact", ""),
            }
        )
    return pd.DataFrame(rows).sort_values(["constraint", "dataset"]).reset_index(drop=True)


def _tfm_range(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    sub = frame[frame["method"].isin(TFMS)][column].astype(float)
    return (float(sub.min()), float(sub.max())) if len(sub) else (np.nan, np.nan)


def _constraint_evidence() -> dict[tuple[str, str], dict]:
    """The numbers behind each verdict, keyed by (constraint, dataset)."""
    out: dict[tuple[str, str], dict] = {}

    cons = _read("s24b_consistency.csv")
    lo, hi = _tfm_range(cons, "gd_residual_norm_mean")
    ref = float(cons.loc[cons["method"] == UNIFAC, "gd_residual_norm_mean"].iloc[0])
    out[("gibbs_duhem", "D2")] = {
        "tfm_min": lo, "tfm_max": hi, "reference_method": UNIFAC,
        "reference_value": ref, "ratio": hi / ref,
        "verdict": "failed" if hi / ref >= 1000 else "passed",
    }

    lo, hi = _tfm_range(cons, "pure_limit_max_mean")
    ref = float(cons.loc[cons["method"] == CONSTANT, "pure_limit_max_mean"].iloc[0])
    out[("pure_component_limits", "D2")] = {
        "tfm_min": lo, "tfm_max": hi, "reference_method": CONSTANT,
        "reference_value": ref, "ratio": hi / ref,
        "verdict": "passed" if hi < ref else "failed",
    }

    rate = _read("s24b_oscillation_pass_rate.csv")
    lo, hi = _tfm_range(rate, "pass_rate_mean")
    ref = float(rate.loc[rate["method"] == UNIFAC, "pass_rate_mean"].iloc[0])
    out[("curve_shape_oscillation", "D2")] = {
        "tfm_min": lo, "tfm_max": hi, "reference_method": UNIFAC,
        "reference_value": ref, "ratio": hi / ref if ref else np.nan,
        "verdict": "split_by_architecture" if (hi - lo) >= 0.5 else "uniform",
    }

    sym = _read("s25_order_symmetry.csv")
    sym = sym.assign(abs_signed=sym["signed_asymmetry_mean"].abs())
    lo, hi = _tfm_range(sym, "abs_signed")
    ref = float(sym[sym["method"].isin(TFMS)]["pure_limit_max_mean"].min())
    out[("component_order_symmetry", "D2")] = {
        "tfm_min": lo, "tfm_max": hi, "reference_method": "own pure_limit_max",
        "reference_value": ref, "ratio": hi / ref,
        "verdict": "passed" if hi < 1e-3 else "failed",
    }

    skill = accuracy_rollup()
    shrink = _dataset(_read("s24_shrinkage.csv"))
    cal = _dataset(_read("s24_calibration.csv"))
    bias = _read("s25_deviation_bias.csv")
    for dataset in ("D1", "D2", "D3"):
        sub = skill[(skill["dataset"] == dataset) & (skill["task"] == "xsys_pair_k0")]
        lo, hi = _tfm_range(sub, "skill_vs_constant")
        out[("accuracy", dataset)] = {
            "tfm_min": lo, "tfm_max": hi, "reference_method": CONSTANT,
            "reference_value": 0.0, "ratio": np.nan,
            # Not graded. There is no pre-registered accuracy threshold for a
            # frozen model on a dataset it never saw, and inventing one here
            # would be a story rather than a measurement. The skill numbers are
            # the result; `stage2_accuracy_by_method.csv` carries them in full.
            "verdict": "reported",
        }

        sub = shrink[(shrink["dataset"] == dataset) & (shrink["task"] == "xsys_pair_k0")]
        lo, hi = _tfm_range(sub, "slope")
        out[("shrinkage_fidelity", dataset)] = {
            "tfm_min": lo, "tfm_max": hi, "reference_method": "perfect fidelity",
            "reference_value": 1.0, "ratio": lo,
            "verdict": "failed" if lo < 0.75 else "passed",
        }

        sub = cal[(cal["dataset"] == dataset) & (cal["task"] == "xsys_pair_k0")]
        lo, hi = _tfm_range(sub, "coverage_90_mean")
        out[("calibration", dataset)] = {
            "tfm_min": lo, "tfm_max": hi, "reference_method": "G4 band",
            "reference_value": BAND_LOW, "ratio": np.nan,
            "verdict": "passed" if BAND_LOW <= lo and hi <= BAND_HIGH else "mixed",
        }

        sub = bias[
            (bias["dataset"] == dataset)
            & (bias["task"] == "xsys_pair_k0")
            & (bias["band"] == "negative")
        ]
        if len(sub):
            lo, hi = _tfm_range(sub, "bias_mean")
            ref_rows = sub.loc[sub["method"] == CONSTANT, "bias_mean"]
            ref = float(ref_rows.iloc[0]) if len(ref_rows) else np.nan
            out[("deviation_class_bias", dataset)] = {
                "tfm_min": lo, "tfm_max": hi, "reference_method": CONSTANT,
                "reference_value": ref, "ratio": lo / ref if ref else np.nan,
                "verdict": "failed" if ref and (lo / ref) >= 0.25 else "passed",
            }
    return out


# -- render ----------------------------------------------------------------- #


def _markdown(frames: dict[str, pd.DataFrame]) -> str:
    parts = [
        "# Stage 2 summary tables\n",
        "Rolled up from committed `reports/tables/s2*.csv` by "
        "`experiments/stage2_summary.py`. No new measurement.\n",
        "\n**Read coverage with width.** A method can post high coverage by "
        "predicting little with wide intervals; only `rankable` rows (intrinsic "
        "uncertainty) are comparable at all.\n",
        "\n**No consistency column reads on its own.** Three of the five are "
        "satisfied for free by a prediction that has collapsed toward the "
        "context mean -- `constant`'s row is the worked example.\n",
        "\n**Three seeds.** Where `separated` is false the ordering is not "
        "established, and this summary does not assert one.\n",
    ]
    titles = {
        "datasets": "What D1, D2 and D3 are",
        "rq1_verdict": "RQ1: where it can be asked, and what it answered",
        "accuracy_by_method": "Skill against the predict-the-mean floor",
        "holdout_severity": "Does error rise with hold-out severity?",
        "calibration_band": "Coverage, with width",
        "consistency_rollup": "Thermodynamic consistency on D2",
        "separation": "What three seeds separate",
        "shrinkage_rollup": "Signal fidelity, measured three ways",
    }
    for name, title in titles.items():
        frame = frames.get(name)
        if frame is None or frame.empty:
            continue
        parts.append(f"\n## {title}\n\n{frame.to_markdown(index=False, floatfmt='.4f')}\n")
    return "\n".join(parts)


def main() -> None:
    rollup = accuracy_rollup()
    frames = {
        "datasets": datasets(),
        "rq1_verdict": rq1_verdict(),
        "accuracy_rollup": rollup,
        "accuracy_by_method": accuracy_by_method(rollup),
        "holdout_severity": holdout_severity(),
        "calibration_band": calibration_band(),
        "consistency_rollup": consistency_rollup(),
        "separation": separation(),
        "shrinkage_rollup": shrinkage_rollup(),
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    md = TABLE_DIR / f"{PREFIX}_summary.md"
    md.write_text(_markdown(frames))
    print(f"wrote {md.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
