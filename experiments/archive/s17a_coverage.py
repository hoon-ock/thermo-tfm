"""The two refuted explanations for the small-k weakness, made reproducible."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.generators.mixture_prior import mixture_from_config

TABLE_DIR = REPO_ROOT / "reports" / "tables"
SPLIT = REPO_ROOT / "data" / "splits" / "toy_real.parquet"
PRIOR_CONFIG = REPO_ROOT / "configs" / "prior" / "thermo_acm.yaml"
S16_PREDICTIONS = REPO_ROOT / "results" / "eval" / "s16_toy_real" / "predictions.parquet"
S14_PREDICTIONS = REPO_ROOT / "results" / "eval" / "s14_toy_synth" / "predictions.parquet"

#: Prior tables drawn to estimate the rarity percentiles.
N_PRIOR_TABLES = 3000

#: Must be disjoint from every other stream in the project, so this diagnostic
#: never shares tables with pretraining, a split, or another diagnostic.
SEED = 666000

#: The context size gate G3's third criterion is stated at.
K_TASK = "kshot_3_spread"

THERMO = "toy_tfm_thermo"
NRTL_FIT = "nrtl_fit"

#: Systems are stored in both component orderings; score each one once.
SWAPPED_SUFFIX = "_swapped"


def _span(values: pd.Series) -> float:
    """Non-ideality of one system or table: the range its ``ln gamma1`` covers."""
    return float(values.max() - values.min())


def prior_spans() -> pd.DataFrame:
    """Draw ``N_PRIOR_TABLES`` prior tables and record each one's span and model."""
    cfg = yaml.safe_load(PRIOR_CONFIG.read_text())
    mixture = mixture_from_config(cfg)
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(N_PRIOR_TABLES):
        table = mixture.sample_table(rng, system_id=f"prior_{i:05d}")
        rows.append(
            {
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "span": _span(table[schema.LN_GAMMA1]),
            }
        )
    return pd.DataFrame(rows)


def real_spans() -> pd.DataFrame:
    """Per real system: its span. Base orderings only, so 12 rows not 24."""
    real = pd.read_parquet(SPLIT)
    base = real[~real[schema.SYSTEM_ID].str.endswith(SWAPPED_SUFFIX)]
    spans = base.groupby(schema.SYSTEM_ID)[schema.LN_GAMMA1].agg(_span)
    return spans.rename("span").reset_index()


def k3_errors() -> pd.DataFrame:
    """Per-system k = 3 MAE for the thermo arm and the NRTL fit, from the within-system evaluation."""
    pred = pd.read_parquet(S16_PREDICTIONS)
    d = pred[(pred["task"] == K_TASK) & (~pred[schema.SYSTEM_ID].str.endswith(SWAPPED_SUFFIX))]
    d = d[d["method"].isin([THERMO, NRTL_FIT])].copy()
    d["abs_err"] = (d["y_true"] - d["pred_mean"]).abs()
    # Per seed within a system first, then across seeds: the project-wide
    # aggregation order, so a seed with more query rows cannot dominate.
    per_seed = d.groupby(["method", "seed", schema.SYSTEM_ID])["abs_err"].mean().reset_index()
    out = per_seed.groupby(["method", schema.SYSTEM_ID])["abs_err"].mean().unstack("method")
    return out.rename(columns={THERMO: "thermo_mae", NRTL_FIT: "nrtl_fit_mae"}).reset_index()


def rarity_table(prior: pd.DataFrame, real: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """Per real system: span, rarity in the prior, and error in both forms."""
    merged = real.merge(errors, on=schema.SYSTEM_ID, how="inner")
    if len(merged) != len(real):
        missing = sorted(set(real[schema.SYSTEM_ID]) - set(errors[schema.SYSTEM_ID]))
        raise ValueError(f"no saved k=3 predictions for {missing}")

    prior_sorted = np.sort(prior["span"].to_numpy())
    merged["rarity"] = np.searchsorted(prior_sorted, merged["span"].to_numpy(), side="left") / len(
        prior_sorted
    )
    # The scale-free form: what fraction of each system's own signal was missed.
    merged["thermo_mae_over_span"] = merged["thermo_mae"] / merged["span"]
    merged["nrtl_fit_mae_over_span"] = merged["nrtl_fit_mae"] / merged["span"]
    return merged.sort_values("span").reset_index(drop=True)


def correlations(rarity: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of rarity against error, absolute and normalised."""
    rows = []
    for metric, column in (
        ("absolute MAE", "thermo_mae"),
        ("span-normalised MAE", "thermo_mae_over_span"),
    ):
        r, p = spearmanr(rarity["rarity"], rarity[column])
        rows.append(
            {
                "metric": metric,
                "column": column,
                "spearman_r": float(r),
                "p_value": float(p),
                "n_systems": int(len(rarity)),
            }
        )
    return pd.DataFrame(rows)


def span_distributions(prior: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """p10/p50/p90 of span for the prior, each of its halves, and the real data."""
    groups = {
        "prior (NRTL + Wilson mixture)": prior["span"],
        "prior, NRTL half only": prior.loc[prior["model_name"] == "nrtl", "span"],
        "prior, Wilson half only": prior.loc[prior["model_name"] == "wilson", "span"],
        "real data (toy_real)": real["span"],
    }
    rows = []
    for name, values in groups.items():
        rows.append(
            {
                "population": name,
                "n": int(len(values)),
                "p10": float(np.percentile(values, 10)),
                "p50": float(np.percentile(values, 50)),
                "p90": float(np.percentile(values, 90)),
            }
        )
    return pd.DataFrame(rows)


def real_systems_in_prior_tail(prior: pd.DataFrame, rarity: pd.DataFrame) -> pd.DataFrame:
    """Where the most non-ideal real systems sit inside each prior half."""
    halves = {
        "mixture": prior["span"].to_numpy(),
        "nrtl": prior.loc[prior["model_name"] == "nrtl", "span"].to_numpy(),
        "wilson": prior.loc[prior["model_name"] == "wilson", "span"].to_numpy(),
    }
    tail = rarity[rarity["rarity"] >= 0.90].copy()
    for name, values in halves.items():
        srt = np.sort(values)
        tail[f"top_pct_of_{name}"] = 100.0 * (
            1.0 - np.searchsorted(srt, tail["span"].to_numpy(), side="left") / len(srt)
        )
    cols = [schema.SYSTEM_ID, "span", "rarity", *[f"top_pct_of_{n}" for n in halves]]
    return tail[cols].reset_index(drop=True)


def baseline_by_generating_model() -> pd.DataFrame:
    """Row 1's decisive test: is the baseline's edge an NRTL-generated artifact?"""
    pred = pd.read_parquet(S14_PREDICTIONS)
    d = pred[(pred["split"] == "synth_id") & (pred["task"] == K_TASK)]
    d = d[d["method"].isin([THERMO, NRTL_FIT])].copy()
    d["abs_err"] = (d["y_true"] - d["pred_mean"]).abs()

    per_seed = (
        d.groupby(["method", "seed", schema.MODEL_NAME, schema.SYSTEM_ID])["abs_err"]
        .mean()
        .reset_index()
    )
    per_system = (
        per_seed.groupby(["method", schema.MODEL_NAME, schema.SYSTEM_ID])["abs_err"]
        .mean()
        .unstack("method")
    )
    per_system["ratio"] = per_system[NRTL_FIT] / per_system[THERMO]

    out = (
        per_system.groupby(schema.MODEL_NAME)
        .agg(
            n_systems=("ratio", "size"),
            median_ratio=("ratio", "median"),
            median_thermo_mae=(THERMO, "median"),
            median_nrtl_fit_mae=(NRTL_FIT, "median"),
        )
        .reset_index()
    )
    out["nrtl_fit_wins"] = out["median_ratio"] < 1.0
    return out.sort_values("median_ratio").reset_index(drop=True)


def _markdown(
    rarity: pd.DataFrame,
    corr: pd.DataFrame,
    spans: pd.DataFrame,
    tail: pd.DataFrame,
    baseline: pd.DataFrame,
) -> str:
    lines = [
        "# The two refuted explanations, regenerated",
        "",
        "Regenerated by `experiments/archive/s17a_coverage.py`. The original run did",
        f"not record a seed, so figures here need not match that log exactly; this run",
        f"uses seed {SEED} and {N_PRIOR_TABLES} prior tables. What must survive is the",
        "verdict, not the digits.",
        "",
        "## The prior-coverage hypothesis",
        "",
        "`rarity` is the fraction of prior tables milder than this real system, so 0.98",
        "means the system sits in the prior's top 2%. `*_over_span` divides each error by",
        "the system's own signal range -- the scale-free question, *what fraction of the",
        "signal was missed?*",
        "",
        rarity.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Correlation of rarity with error",
        "",
        "The confound: `rarity` is computed **from** span, and absolute error grows with",
        "span for any model, so the first row would appear even if the prior covered",
        "everything. The refutation is the **sign flip and magnitude collapse** between",
        "the rows -- with 12 systems the p-values are weak either way.",
        "",
        corr.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Span distributions — the independent check",
        "",
        "If real systems sat outside the prior, these would not overlap.",
        "",
        spans.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### The real systems in the prior's top decile",
        "",
        "The hypothesis was about a *Wilson*-shaped gap specifically. These systems are",
        "compared against each half of the prior separately.",
        "",
        tail.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## The unfair-baseline hypothesis",
        "",
        "`median_ratio` is the per-system median of `nrtl_fit` MAE / `toy_tfm_thermo`",
        "MAE at k = 3 on `synth_id`; below 1 means the baseline wins. If the baseline's",
        "edge were an artifact of NRTL generating half the split, the ratio would be",
        "**lowest for `nrtl`**. It is highest.",
        "",
        baseline.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    print(f"drawing {N_PRIOR_TABLES} prior tables (seed {SEED}) ...", flush=True)
    prior = prior_spans()
    real = real_spans()
    errors = k3_errors()

    rarity = rarity_table(prior, real, errors)
    corr = correlations(rarity)
    spans = span_distributions(prior, real)
    tail = real_systems_in_prior_tail(prior, rarity)
    baseline = baseline_by_generating_model()

    written = []
    for frame, name in (
        (rarity, "s17a_rarity.csv"),
        (corr, "s17a_correlations.csv"),
        (spans, "s17a_span_distributions.csv"),
        (tail, "s17a_prior_tail_systems.csv"),
        (baseline, "s17a_baseline_by_generating_model.csv"),
    ):
        frame.to_csv(TABLE_DIR / name, index=False)
        written.append(TABLE_DIR / name)

    md = TABLE_DIR / "s17a_coverage.md"
    md.write_text(_markdown(rarity, corr, spans, tail, baseline))
    written.append(md)

    for path in written:
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
