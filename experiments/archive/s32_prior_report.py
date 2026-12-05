"""S3.2: does the Framing B prior teach what Stage 2 found missing?

    python experiments/archive/s32_prior_report.py        # ~2 min, CPU only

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

**On the comparisons against D1 in `s32_descriptor_distributions.csv` and
`s32_deviation_coverage.csv`:** they are diagnostics and are never fed back.
Under the leakage rule recorded 2026-11-05 the generator uses physical ranges
only, so a mismatch is reported rather than tuned away -- the precedent is
S1.7a, which measured a prior-coverage gap and deliberately left it, because
tuning a prior against scores from our own simulator optimises for the
simulator.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score

from thermotfm.config import REPO_ROOT
from thermotfm.reports.figures import FIGURE_DIR
from thermotfm.datasets import deviation
from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES
from thermotfm.eval import consistency
from thermotfm.generators import base, registry
from thermotfm.generators.cross_system import ComponentPool, CrossSystemMixture
from thermotfm.generators.synth_descriptors import INTEGER_DESCRIPTORS
from thermotfm.utils.seeding import rng_for

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s32"
D1_SPLIT = REPO_ROOT / "data" / "splits" / "d1_thermoml.parquet"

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
    return pool, CrossSystemMixture(pool, WEIGHTS)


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


def design_diagnostics(n_tables: int = 10, n_systems: int = 200) -> pd.DataFrame:
    """The three per-system-vs-per-table choices, measured as an ablation.

    S3.2's main finding, and it needs a committed number rather than a
    sentence: each of these is a choice that is per-system in Framing A --
    where one table *is* one system -- and that silently becomes wrong when a
    table is a population. All three produced data that validated and ran.

    The oracle rows are the sharpest, because feeding a model the **true
    latent properties** removes descriptor noise from the question and leaves
    only "is the mapping well defined within a table at all".
    """
    rng = rng_for(0, "s32/design")
    pool_big = ComponentPool(rng_for(0, "s32/pool"), 512)
    cfg = base.GeneratorConfig()
    grid = np.linspace(0.05, 0.95, 19)
    rows = []

    def oracle(mix_models: bool, fix_params: bool) -> float:
        scores = []
        for _ in range(5):
            pmap = base.sample_param_map(rng)
            L, Y = [], []
            for _ in range(300):
                c1, c2 = pool_big.sample_pair(rng)
                name = "nrtl"
                if mix_models and rng.random() < 0.5:
                    name = "wilson"
                params = registry.GENERATORS[name].sample_params(
                    rng, c1.latent, c2.latent, pmap, cfg
                )
                if fix_params and name == "nrtl":
                    params = params.__class__(
                        **{**params.__dict__, "alpha": 0.3, "a12": 0.0, "a21": 0.0}
                    )
                try:
                    g1, g2 = registry.analytic_ln_gammas(name, params.__dict__, grid, 320.0)
                except Exception:  # noqa: BLE001
                    continue
                if not np.isfinite(g1).all():
                    continue
                L.append(
                    [
                        c.latent.molar_volume_cm3_mol for c in (c1, c2)
                    ] + [c.latent.polarity for c in (c1, c2)]
                    + [c.latent.hb_donor for c in (c1, c2)]
                    + [c.latent.hb_acceptor for c in (c1, c2)]
                )
                Y.append(float(np.mean(grid * g1 + (1 - grid) * g2)))
            scores.append(
                float(
                    cross_val_score(
                        HistGradientBoostingRegressor(max_iter=250),
                        np.asarray(L), np.asarray(Y), cv=5, scoring="r2",
                    ).mean()
                )
            )
        return float(np.mean(scores))

    for label, mix_models, fix_params in (
        ("models mixed within a table", True, False),
        ("one model per table", False, False),
        ("one model per table, alpha and a_ij fixed too", False, True),
    ):
        rows.append(
            {
                "diagnostic": "oracle_r2_from_true_latents",
                "setting": label,
                "value": round(oracle(mix_models, fix_params), 4),
                "unit": "r2",
                "is_the_shipped_design": label == "one model per table",
                "role": (
                    "shipped" if label == "one model per table"
                    else "replaced" if label == "models mixed within a table"
                    else "ablation"
                ),
            }
        )

    # Parameter law: per system vs per table, on the real prediction task.
    mixture = CrossSystemMixture(pool_big, WEIGHTS)
    cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES] + [f"c2_{n}" for n in DESCRIPTOR_NAMES]
    for label, shared in (("law redrawn per system", False), ("one law per table", True)):
        scores = []
        for _ in range(n_tables):
            pmap = base.sample_param_map(rng) if shared else None
            name = mixture.model_names[
                int(rng.choice(len(mixture.model_names), p=mixture.model_probs))
            ]
            pool = ComponentPool(rng, 40, prefix="d")
            frames = []
            for i in range(n_systems):
                try:
                    frames.append(
                        mixture.sample_system(
                            rng, f"d_{i:04d}", n_rows=10, pool=pool,
                            pmap=pmap, model_name=name if shared else None,
                        ).table
                    )
                except base.RejectedTable:
                    continue
            df = pd.concat(frames, ignore_index=True)
            y = df["ln_gamma1"].to_numpy()
            X = np.concatenate([df[["T_K", "x1"]].to_numpy(), df[cols].to_numpy()], axis=1)
            scores.append(
                float(
                    cross_val_score(
                        HistGradientBoostingRegressor(max_iter=250), X, y,
                        groups=df["system_id"].to_numpy(),
                        cv=GroupKFold(n_splits=5), scoring="r2",
                    ).mean()
                )
            )
        rows.append(
            {
                "diagnostic": "held_out_system_r2_with_descriptors",
                "setting": label,
                "value": round(float(np.mean(scores)), 4),
                "unit": "r2",
                "is_the_shipped_design": shared,
                "role": "shipped" if shared else "replaced",
            }
        )

    # Component pool: one cast for the whole run vs one sized cast per table.
    for label, per_table in (("one pool for the run (512)", False), ("a cast sized per table", True)):
        appearances = []
        for _ in range(10):
            if per_table:
                df = mixture.sample_table(rng, n_rows=1000, rows_per_system=10)
            else:
                frames = []
                for i in range(100):
                    try:
                        frames.append(
                            mixture.sample_system(
                                rng, f"p_{i:04d}", n_rows=10, pool=pool_big
                            ).table
                        )
                    except base.RejectedTable:
                        continue
                df = pd.concat(frames, ignore_index=True)
            n_sys = df["system_id"].nunique()
            mols = set(df["comp1"]) | set(df["comp2"])
            appearances.append(2 * n_sys / len(mols))
        rows.append(
            {
                "diagnostic": "appearances_per_molecule_per_table",
                "setting": label,
                "value": round(float(np.mean(appearances)), 3),
                "unit": "count",
                "is_the_shipped_design": per_table,
                "role": "shipped" if per_table else "replaced",
            }
        )
    return pd.DataFrame(rows)


# -- 3. deviation coverage, reported not corrected ------------------------ #


def deviation_coverage(n_systems: int = 600) -> pd.DataFrame:
    """Prior vs D1 deviation mix. A diagnostic; the weights are not tuned to it."""
    rows = []
    for label, weights in (
        ("prior (nrtl 0.5 / wilson 0.5)", WEIGHTS),
        ("nrtl only", {"nrtl": 1.0}),
        ("wilson only", {"wilson": 1.0}),
    ):
        rng = rng_for(0, f"s32/cov/{label}")
        pool = ComponentPool(rng_for(0, "s32/pool"), 512)
        mixture = CrossSystemMixture(pool, weights)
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
    if D1_SPLIT.exists():
        counts = deviation.class_counts(pd.read_parquet(D1_SPLIT))
        total = sum(counts.values()) or 1
        rows.append(
            {
                "source": "D1 real (diagnostic reference, not a target)",
                "n_systems": total,
                **{f"frac_{k}": round(v / total, 4) for k, v in counts.items()},
                **{f"n_{k}": v for k, v in counts.items()},
            }
        )
    return pd.DataFrame(rows)


# -- 4. descriptor distributions vs D1 ------------------------------------ #


def descriptor_distributions(n_components: int = 2000) -> pd.DataFrame:
    """Per-descriptor synthetic vs D1 summary. **Diagnostic only.**"""
    rng = rng_for(0, "s32/desc")
    pool = ComponentPool(rng, n_components)
    syn = pd.DataFrame([c.descriptors for c in pool.components])
    rows = []
    real = None
    if D1_SPLIT.exists():
        d1 = pd.read_parquet(D1_SPLIT)
        cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES]
        real = d1.drop_duplicates("comp1")[cols].rename(columns=lambda c: c[3:])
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
                    "d1_min": round(float(r.min()), 3),
                    "d1_median": round(float(r.median()), 3),
                    "d1_max": round(float(r.max()), 3),
                    "median_ratio_synth_over_d1": (
                        round(float(s.median() / r.median()), 3) if r.median() else np.nan
                    ),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def descriptor_correlations(n_components: int = 2000, top: int = 8) -> pd.DataFrame:
    """Top collinear pairs, synthetic vs D1. The structure a model must read."""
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
    if D1_SPLIT.exists():
        d1 = pd.read_parquet(D1_SPLIT)
        cols = [f"c1_{n}" for n in DESCRIPTOR_NAMES]
        real = d1.drop_duplicates("comp1")[cols].rename(columns=lambda c: c[3:])
        rows += [{"source": "D1 real", "rank": i + 1, "a": a, "b": b, "abs_corr": round(v, 3)}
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


# -- figures ---------------------------------------------------------------- #

#: Two poles plus a neutral midpoint. Deviation class is a *polarity* -- a
#: mixture is more or less ideal than Raoult in one direction or the other --
#: so it gets a diverging scale, not three categorical hues. Both poles pass
#: every check in the project's validator (CVD dE 24.7 protan, 33.6 normal);
#: the neutral midpoint is gray by design, and its sub-3:1 contrast is
#: relieved by direct labels on every segment.
BAND_COLOR = {"negative": "#2a78d6", "near_ideal": "#9a9892", "positive": "#eb6834"}

#: Shipped design against the one it replaced. Two hues, dE 25.4 deutan.
#: A third, neutral slot marks an ablation arm that was neither shipped nor
#: replaced -- colouring it "replaced" would assert something untrue about it.
ROLE_COLOR = {"shipped": "#2a78d6", "replaced": "#a0522d", "ablation": "#9a9892"}
INK = "#52514e"


def _bars(ax, labels, values, roles, *, ref=None, ref_label=None, fmt="{:+.2f}"):
    y = np.arange(len(labels))[::-1]
    colors = [ROLE_COLOR[r] for r in roles]
    ax.barh(y, values, height=0.52, color=colors, zorder=3)
    if ref is not None and ref != 0.0:
        ax.axvline(ref, color=INK, linestyle=":", linewidth=1.2, zorder=2)
        if ref_label:
            # Below the bars, not above: the panel titles are two lines and
            # an annotation over the top collides with them.
            ax.annotate(
                ref_label, (ref, y.min() - 0.55), fontsize=7, color=INK,
                ha="center", va="top", annotation_clip=False,
            )
    pad = 0.02 * (max(values + [0]) - min(values + [0]) or 1)
    for yi, v in zip(y, values):
        ax.annotate(
            fmt.format(v), (v + (pad if v >= 0 else -pad), yi),
            va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0.0, color=INK, linewidth=1.0, zorder=2)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.margins(x=0.22)


def design_corrections_figure(diag: pd.DataFrame) -> None:
    """The three per-system choices that had to become per-table.

    One panel per diagnostic because the units are incommensurable -- an R^2
    and a count do not share an axis. Blue is the shipped design, brown the
    one it replaced, and the ordering within each panel is the ablation, not
    a ranking.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.1))
    specs = [
        ("oracle_r2_from_true_latents", "A  one physics per table\noracle R² given the true latents", 0.0, "no skill"),
        ("held_out_system_r2_with_descriptors", "B  one parameter law per table\nheld-out-system R², with descriptors", 0.0, "no skill"),
        ("appearances_per_molecule_per_table", "C  a cast sized per table\nappearances per molecule, per table", 1.0, "1 = never recurs"),
    ]
    for ax, (key, title, ref, ref_label) in zip(axes, specs):
        g = diag[diag["diagnostic"] == key]
        fmt = "{:+.2f}" if g["unit"].iloc[0] == "r2" else "{:.2f}"
        _bars(ax, list(g["setting"]), [float(v) for v in g["value"]],
              list(g["role"]), ref=ref, ref_label=ref_label, fmt=fmt)
        ax.set_title(title, fontsize=9, loc="left")
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=ROLE_COLOR[r], label=lbl)
        for r, lbl in (("shipped", "shipped design"), ("replaced", "what it replaced"),
                       ("ablation", "further ablation"))
    ]
    fig.legend(handles=handles, fontsize=8, loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(
        "S3.2 — a Framing B table is one world: one physics, one law, one cast. "
        "Each was per-system first, and each made the prior unlearnable.",
        fontsize=10,
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{PREFIX}_design_corrections.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def prior_vs_d1_figure(cov: pd.DataFrame, dist: pd.DataFrame) -> None:
    """What the prior shares with D1 and where it departs.

    Both panels are diagnostics. Under the leakage rule the generator is not
    calibrated against D1, so a gap here is reported, not closed -- the D1 row
    is drawn as a reference, never as a target.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    ax = axes[0]
    order = list(cov["source"])[::-1]
    y = np.arange(len(order))
    for i, src in enumerate(order):
        row = cov[cov["source"] == src].iloc[0]
        left = 0.0
        for band in ("negative", "near_ideal", "positive"):
            w = float(row[f"frac_{band}"])
            # 2px surface gap between segments, per the mark spec.
            ax.barh(i, w, left=left, height=0.55, color=BAND_COLOR[band],
                    edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
            if w > 0.08:
                ax.annotate(f"{w:.2f}", (left + w / 2, i), ha="center", va="center",
                            fontsize=8, color="white" if band != "near_ideal" else INK)
            left += w
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace(" (diagnostic reference, not a target)", "\n(reference)") for s in order],
                       fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of systems", fontsize=9)
    ax.set_title("A  deviation mix — the prior carries 2.7× D1's negative band", fontsize=9, loc="left")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=7,
                          color=BAND_COLOR[b], label=b) for b in ("negative", "near_ideal", "positive")]
    ax.legend(handles=handles, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.46),
              ncol=3, frameon=False)

    ax = axes[1]
    # Paired medians, not their ratio. MolLogP's medians straddle zero
    # (synthetic -0.7 against D1 +1.5), so a ratio is negative there and a log
    # axis drops the point without saying so -- the first version of this
    # panel listed the descriptor with no marker beside it. Showing both
    # values on a symmetric-log axis states the gap without inventing a
    # quantity that is undefined for a sign change.
    d = dist.dropna(subset=["d1_median"]).copy()
    d = d.sort_values("d1_median")
    yy = np.arange(len(d))
    for i, row in enumerate(d.itertuples()):
        ax.plot([row.synth_median, row.d1_median], [i, i], color="#cfcdc8",
                linewidth=1.6, zorder=2, solid_capstyle="round")
    ax.scatter(d["d1_median"], yy, s=42, color=ROLE_COLOR["replaced"],
               edgecolor="white", linewidth=0.7, zorder=3, label="D1 (reference)")
    ax.scatter(d["synth_median"], yy, s=42, color=ROLE_COLOR["shipped"],
               edgecolor="white", linewidth=0.7, zorder=4, label="synthetic")
    ax.axvline(0.0, color=INK, linewidth=1.0, zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(
        [f"{n}*" if integer else n
         for n, integer in zip(d["descriptor"], d["is_integer_by_design"])],
        fontsize=7,
    )
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("median value   (symmetric log; * = integer count)", fontsize=9)
    ax.set_title("B  descriptor scale — the size block runs about half D1's", fontsize=9, loc="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)

    fig.suptitle(
        "S3.2 — prior against D1. Diagnostics only: under the leakage rule the generator "
        "is not calibrated to these, so gaps are recorded rather than closed.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{PREFIX}_prior_vs_d1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "design_diagnostics": design_diagnostics(),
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

    design_corrections_figure(artifacts["design_diagnostics"])
    print(f"wrote reports/figures/{PREFIX}_design_corrections.png")
    prior_vs_d1_figure(artifacts["deviation_coverage"], artifacts["descriptor_distributions"])
    print(f"wrote reports/figures/{PREFIX}_prior_vs_d1.png")


if __name__ == "__main__":
    main()
