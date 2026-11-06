"""S3.2: does the Framing B prior teach what Stage 2 found missing?

    python experiments/s32_prior_report.py        # ~2 min, CPU only

S3.1 proved TabICLv2 can be continued-pretrained on a custom prior. This builds
the prior and checks the four things that decide whether pretraining on it is
worth GPU time at all:

1. **Do the generated curves satisfy Gibbs-Duhem?** Stage 2's headline defect is
   a ~10^4 GD violation. A prior that violates GD itself cannot teach the fix.
2. **Do the descriptors carry signal?** If a system's non-ideality is not
   predictable from its 40 descriptor columns, the prior trains a model to
   ignore them and Framing B pretraining is pointless.
3. **Does the prior cover the negative-deviation band** Stage 2 failed on?
4. **Can generation keep a GPU fed?** This sizes S3.4's `--cpus-per-task`.

**On the comparisons against D2 in `s32_descriptor_distributions.csv` and
`s32_deviation_coverage.csv`:** they are diagnostics and are never fed back.
Under the leakage rule recorded 2026-11-05 the generator uses physical ranges
only, so a mismatch is reported rather than tuned away -- the precedent is
S1.7a, which measured a prior-coverage gap and deliberately left it, because
tuning a prior against scores from our own simulator optimises for the
simulator.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import deviation
from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES
from thermotfm.eval import consistency
from thermotfm.generators import base, registry
from thermotfm.generators.framing_b import ComponentPool, FramingBMixture
from thermotfm.generators.synth_descriptors import INTEGER_DESCRIPTORS
from thermotfm.utils.seeding import rng_for

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s32"
D2_SPLIT = REPO_ROOT / "data" / "splits" / "d2_thermoml.parquet"

#: The configured prior, unchanged from configs/prior/thermo_acm.yaml.
WEIGHTS = {"nrtl": 0.5, "wilson": 0.5}

#: Calibration from the S1.1/S1.2 analytic sweep (~8,900 systems): an exact
#: thermodynamic curve scores below these. They are what "the prior is itself
#: consistent" means, and are thresholds, not targets to approach.
ANALYTIC_GD_NORM = 5e-3
ANALYTIC_PURE_LIMIT = 2e-3
OSCILLATION_CEILING = 2.66

DENSE_GRID = np.linspace(0.005, 0.995, 201)
schema_ln_gamma1 = "ln_gamma1"


def _pool_and_mixture(seed: int, n_components: int = 512):
    rng = rng_for(seed, "s32/pool")
    pool = ComponentPool(rng, n_components)
    return pool, FramingBMixture(pool, WEIGHTS)


# -- 1. are the generated curves thermodynamically consistent? ------------ #


def generated_consistency(n_systems: int = 300) -> pd.DataFrame:
    """Score the *analytic* curve of generated systems on a dense grid.

    The exact curve, not the noisy sampled rows: this asks whether the
    generator's physics is sound, which is a different question from whether a
    model can recover it from noisy points.
    """
    rng = rng_for(0, "s32/consistency")
    pool, mixture = _pool_and_mixture(0)
    rows = []
    for i in range(n_systems):
        c1, c2 = pool.sample_pair(rng)
        model_name = mixture.model_names[
            int(rng.choice(len(mixture.model_names), p=mixture.model_probs))
        ]
        module = registry.GENERATORS[model_name]
        pmap = base.sample_param_map(rng)
        params = module.sample_params(rng, c1.latent, c2.latent, pmap, mixture.config)
        T = float(rng.uniform(280.0, 420.0))
        try:
            g1, g2 = registry.analytic_ln_gammas(model_name, params.__dict__, DENSE_GRID, T)
        except Exception:  # noqa: BLE001
            continue
        if not (np.isfinite(g1).all() and np.isfinite(g2).all()):
            continue
        rows.append({"model_name": model_name, **consistency.consistency_metrics(DENSE_GRID, g1, g2)})
    df = pd.DataFrame(rows)
    out = []
    for name, g in [("all", df), *df.groupby("model_name")]:
        out.append(
            {
                "model_name": name,
                "n_systems": len(g),
                "gd_residual_norm_median": float(g["gd_residual_norm"].median()),
                "gd_residual_norm_p95": float(g["gd_residual_norm"].quantile(0.95)),
                "gd_passes_analytic_threshold": float((g["gd_residual_norm"] < ANALYTIC_GD_NORM).mean()),
                "pure_limit_max_median": float(g["pure_limit_max"].median()),
                "pure_limit_passes": float((g["pure_limit_max"] < ANALYTIC_PURE_LIMIT).mean()),
                "slope_oscillation_median": float(g["slope_oscillation"].median()),
                "slope_oscillation_max": float(g["slope_oscillation"].max()),
                "oscillation_within_ceiling": float((g["slope_oscillation"] <= OSCILLATION_CEILING).mean()),
            }
        )
    return pd.DataFrame(out)


# -- 2. do the descriptors carry signal? ---------------------------------- #


def descriptor_signal(n_tables: int = 12, n_rows: int = 2000, rows_per_system: int = 10) -> pd.DataFrame:
    """Do the 40 descriptor columns buy anything over the conditions alone?

    Posed as the task the model actually performs: predict ``ln gamma1`` at a
    given ``(T_K, x1)`` for a **held-out system** of the same table, with and
    without the descriptor block. The difference is the signal the prior
    offers; if it is near zero the prior trains a model to ignore 40 of its 42
    inputs, and Framing B pretraining would run and teach nothing.

    Grouped 5-fold over systems, so the split is cross-system exactly as
    `CrossSystemTask` is. Gradient boosting rather than a linear probe,
    because the latents-to-parameters map is deliberately non-linear
    (tanh saturation, ``|d_polarity|``, ``min()`` cross terms) and a linear
    probe would understate a signal a TFM can use.

    Entirely within the simulator; no real data, so no leakage question.
    """
    rng = rng_for(0, "s32/signal")
    _, mixture = _pool_and_mixture(0)
    cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES] + [f"c2_{n}" for n in DESCRIPTOR_NAMES]
    scores: dict[str, list[float]] = {"conditions_only": [], "conditions_plus_descriptors": []}
    for _ in range(n_tables):
        df = mixture.sample_table(rng, n_rows=n_rows, rows_per_system=rows_per_system)
        y = df[schema_ln_gamma1].to_numpy()
        groups = df["system_id"].to_numpy()
        cond = df[["T_K", "x1"]].to_numpy()
        full = np.concatenate([cond, df[cols].to_numpy()], axis=1)
        for label, X in (("conditions_only", cond), ("conditions_plus_descriptors", full)):
            scores[label].append(
                float(
                    cross_val_score(
                        HistGradientBoostingRegressor(max_iter=250),
                        X, y, groups=groups, cv=GroupKFold(n_splits=5), scoring="r2",
                    ).mean()
                )
            )
    rows = [
        {
            "features": label,
            "n_tables": len(v),
            "n_features": 2 if label == "conditions_only" else 42,
            "r2_mean": round(float(np.mean(v)), 4),
            "r2_std": round(float(np.std(v)), 4),
        }
        for label, v in scores.items()
    ]
    rows.append(
        {
            "features": "lift_from_descriptors",
            "n_tables": n_tables,
            "n_features": 40,
            "r2_mean": round(
                float(np.mean(scores["conditions_plus_descriptors"]) - np.mean(scores["conditions_only"])),
                4,
            ),
            "r2_std": np.nan,
        }
    )
    return pd.DataFrame(rows)


# -- 3. deviation coverage, reported not corrected ------------------------ #


def deviation_coverage(n_systems: int = 600) -> pd.DataFrame:
    """Prior vs D2 deviation mix. A diagnostic; the weights are not tuned to it."""
    rows = []
    for label, weights in (
        ("prior (nrtl 0.5 / wilson 0.5)", WEIGHTS),
        ("nrtl only", {"nrtl": 1.0}),
        ("wilson only", {"wilson": 1.0}),
    ):
        rng = rng_for(0, f"s32/cov/{label}")
        pool = ComponentPool(rng_for(0, "s32/pool"), 512)
        mixture = FramingBMixture(pool, weights)
        frames = []
        for i in range(n_systems):
            try:
                frames.append(mixture.sample_system(rng, f"c_{i:05d}", n_rows=12).table)
            except base.RejectedTable:
                continue
        counts = deviation.class_counts(pd.concat(frames, ignore_index=True))
        total = sum(counts.values()) or 1
        rows.append(
            {
                "source": label,
                "n_systems": total,
                **{f"frac_{k}": round(v / total, 4) for k, v in counts.items()},
                **{f"n_{k}": v for k, v in counts.items()},
            }
        )
    if D2_SPLIT.exists():
        counts = deviation.class_counts(pd.read_parquet(D2_SPLIT))
        total = sum(counts.values()) or 1
        rows.append(
            {
                "source": "D2 real (diagnostic reference, not a target)",
                "n_systems": total,
                **{f"frac_{k}": round(v / total, 4) for k, v in counts.items()},
                **{f"n_{k}": v for k, v in counts.items()},
            }
        )
    return pd.DataFrame(rows)


# -- 4. descriptor distributions vs D2 ------------------------------------ #


def descriptor_distributions(n_components: int = 2000) -> pd.DataFrame:
    """Per-descriptor synthetic vs D2 summary. **Diagnostic only.**"""
    rng = rng_for(0, "s32/desc")
    pool = ComponentPool(rng, n_components)
    syn = pd.DataFrame([c.descriptors for c in pool.components])
    rows = []
    real = None
    if D2_SPLIT.exists():
        d2 = pd.read_parquet(D2_SPLIT)
        cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES]
        real = d2.drop_duplicates("comp1")[cols].rename(columns=lambda c: c[3:])
    for name in DESCRIPTOR_NAMES:
        s = syn[name]
        row = {
            "descriptor": name,
            "is_integer_by_design": name in INTEGER_DESCRIPTORS,
            "synth_min": round(float(s.min()), 3),
            "synth_median": round(float(s.median()), 3),
            "synth_max": round(float(s.max()), 3),
            "synth_all_integral": bool(np.allclose(s, np.round(s))),
        }
        if real is not None:
            r = real[name]
            row.update(
                {
                    "d2_min": round(float(r.min()), 3),
                    "d2_median": round(float(r.median()), 3),
                    "d2_max": round(float(r.max()), 3),
                    "median_ratio_synth_over_d2": (
                        round(float(s.median() / r.median()), 3) if r.median() else np.nan
                    ),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def descriptor_correlations(n_components: int = 2000, top: int = 8) -> pd.DataFrame:
    """Top collinear pairs, synthetic vs D2. The structure a model must read."""
    rng = rng_for(0, "s32/corr")
    pool = ComponentPool(rng, n_components)
    syn = pd.DataFrame([c.descriptors for c in pool.components])

    def pairs(df):
        c = df.corr().abs().unstack()
        c = c[c < 0.9999].sort_values(ascending=False)
        seen, out = set(), []
        for (a, b), v in c.items():
            if (b, a) in seen:
                continue
            seen.add((a, b))
            out.append((a, b, float(v)))
            if len(out) >= top:
                break
        return out

    rows = [{"source": "synthetic", "rank": i + 1, "a": a, "b": b, "abs_corr": round(v, 3)}
            for i, (a, b, v) in enumerate(pairs(syn))]
    if D2_SPLIT.exists():
        d2 = pd.read_parquet(D2_SPLIT)
        cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES]
        real = d2.drop_duplicates("comp1")[cols].rename(columns=lambda c: c[3:])
        rows += [{"source": "D2 real", "rank": i + 1, "a": a, "b": b, "abs_corr": round(v, 3)}
                 for i, (a, b, v) in enumerate(pairs(real))]
    return pd.DataFrame(rows)


# -- 5. throughput --------------------------------------------------------- #


def throughput() -> pd.DataFrame:
    """Tables/s at Framing B shape, which sizes S3.4's producer."""
    rows = []
    for n_rows, rows_per_system in ((256, 10), (1000, 10), (1000, 20)):
        pool, mixture = _pool_and_mixture(0)
        rng = rng_for(0, "s32/throughput")
        mixture.sample_table(rng, n_rows=n_rows, rows_per_system=rows_per_system)  # warm-up
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            mixture.sample_table(rng, n_rows=n_rows, rows_per_system=rows_per_system)
        dt = (time.perf_counter() - t0) / reps
        rows.append(
            {
                "n_rows": n_rows,
                "rows_per_system": rows_per_system,
                "systems_per_table": n_rows // rows_per_system,
                "ms_per_table": round(dt * 1e3, 1),
                "tables_per_second": round(1.0 / dt, 1),
                "systems_per_second": round((n_rows / rows_per_system) / dt, 1),
            }
        )
    return pd.DataFrame(rows)


def pool_recurrence(n_tables: int = 20, n_rows: int = 1000, rows_per_system: int = 10) -> pd.DataFrame:
    """Molecules must recur **within a table**, or `holdout="component"` is vacuous.

    Measured per table, not over a run: the cast is redrawn per table, so a
    run-level count would mix worlds and report near-total distinctness even
    when every table recurs properly.
    """
    rng = rng_for(0, "s32/recur")
    _, mixture = _pool_and_mixture(0)
    rows = []
    for _ in range(n_tables):
        df = mixture.sample_table(rng, n_rows=n_rows, rows_per_system=rows_per_system)
        n_sys = df["system_id"].nunique()
        mols = set(df["comp1"]) | set(df["comp2"])
        rows.append(
            {
                "n_systems": n_sys,
                "n_distinct_molecules": len(mols),
                "component_slots": 2 * n_sys,
                "appearances_per_molecule": 2 * n_sys / len(mols),
                "n_families": df["c1_family"].nunique(),
            }
        )
    df = pd.DataFrame(rows)
    return pd.DataFrame(
        [
            {
                "n_tables": len(df),
                "mean_systems_per_table": round(df["n_systems"].mean(), 1),
                "mean_distinct_molecules": round(df["n_distinct_molecules"].mean(), 1),
                "mean_appearances_per_molecule": round(df["appearances_per_molecule"].mean(), 2),
                "min_appearances_per_molecule": round(df["appearances_per_molecule"].min(), 2),
                "mean_families_per_table": round(df["n_families"].mean(), 1),
            }
        ]
    )


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "generated_consistency": generated_consistency(),
        "descriptor_signal": descriptor_signal(),
        "deviation_coverage": deviation_coverage(),
        "descriptor_distributions": descriptor_distributions(),
        "descriptor_correlations": descriptor_correlations(),
        "pool_recurrence": pool_recurrence(),
        "throughput": throughput(),
    }
    for name, frame in artifacts.items():
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
