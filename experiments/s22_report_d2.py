"""S2.2b report: characterise the frozen D2 split.

    python experiments/s22_report_d2.py

Reads ``data/splits/d2_thermoml.parquet`` and nothing else. Like the D1 report,
this is about **what can be asked of the data** rather than how big it is -- but
D2 carries composition curves, so it can answer one question D1 cannot: whether
the archive contains negative-deviation systems at all.

That question is not idle. The ``toy_real`` data card records a known bias:
across the 80 well-covered systems available in S1.5, the most negative mean
``GE/RT`` was only -0.022, so the negative-deviation family the research plan
wanted had no representative. With 956 systems instead of 80, it is worth
re-asking before S2.4 designs splits around chemistry.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.reports.figures import FIGURE_DIR

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s22_d2"

#: Finite differences need this many points before a Gibbs-Duhem residual means
#: anything -- the metric D2 exists to support.
MIN_POINTS_GIBBS_DUHEM = 8
MIN_POINTS_FOR_KSHOT = 20
MIN_TEMPERATURES = 3

#: Composition extrapolation splits at x1 = 0.5, so both halves need points.
EXTRAP_SPLIT = 0.5
MIN_POINTS_PER_HALF = 4

BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#008300", "#e34948"


def per_system(t: pd.DataFrame) -> pd.DataFrame:
    """One row per base system: size, span, deviation type, task support."""
    base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")].copy()
    # Excess Gibbs energy: the sign is what "positive/negative deviation" means.
    base["ge_over_rt"] = (
        base[schema.X1] * base[schema.LN_GAMMA1]
        + (1.0 - base[schema.X1]) * base[schema.LN_GAMMA2]
    )
    g = base.groupby(schema.SYSTEM_ID)
    out = pd.DataFrame(
        {
            "n_points": g.size(),
            "n_temperatures": g[schema.T_K].nunique(),
            "T_min_K": g[schema.T_K].min().round(2),
            "T_max_K": g[schema.T_K].max().round(2),
            "x1_min": g[schema.X1].min().round(4),
            "x1_max": g[schema.X1].max().round(4),
            "mean_GE_over_RT": g["ge_over_rt"].mean().round(4),
            "min_GE_over_RT": g["ge_over_rt"].min().round(4),
            "P_median_kPa": (g[schema.P_PA].median() / 1000.0).round(2),
            "comp1": g["comp1_name"].first(),
            "comp2": g["comp2_name"].first(),
            "family1": g["c1_family"].first(),
            "family2": g["c2_family"].first(),
        }
    )
    out["x1_span"] = (out.x1_max - out.x1_min).round(4)
    out["supports_gibbs_duhem"] = out.n_points >= MIN_POINTS_GIBBS_DUHEM
    out["supports_kshot"] = out.n_points >= MIN_POINTS_FOR_KSHOT
    out["supports_extrap_T"] = out.n_temperatures >= MIN_TEMPERATURES
    low = base[base[schema.X1] < EXTRAP_SPLIT].groupby(schema.SYSTEM_ID).size()
    high = base[base[schema.X1] >= EXTRAP_SPLIT].groupby(schema.SYSTEM_ID).size()
    out["supports_extrap_x"] = (
        low.reindex(out.index).fillna(0) >= MIN_POINTS_PER_HALF
    ) & (high.reindex(out.index).fillna(0) >= MIN_POINTS_PER_HALF)
    out["deviation"] = np.where(
        out.mean_GE_over_RT > 0.02, "positive",
        np.where(out.mean_GE_over_RT < -0.02, "negative", "near_ideal"),
    )
    return out.reset_index()


def summary(t: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")]
    return pd.DataFrame([{
        "n_rows_base": len(base),
        "n_rows_with_swapped": len(t),
        "n_systems": len(s),
        "n_molecules": len(set(base[schema.COMP1]) | set(base[schema.COMP2])),
        "T_min_K": round(float(base[schema.T_K].min()), 1),
        "T_max_K": round(float(base[schema.T_K].max()), 1),
        "points_per_system_median": int(s.n_points.median()),
        "points_per_system_max": int(s.n_points.max()),
        "n_supports_gibbs_duhem": int(s.supports_gibbs_duhem.sum()),
        "n_supports_kshot": int(s.supports_kshot.sum()),
        "n_supports_extrap_x": int(s.supports_extrap_x.sum()),
        "n_supports_extrap_T": int(s.supports_extrap_T.sum()),
        "n_positive_deviation": int((s.deviation == "positive").sum()),
        "n_near_ideal": int((s.deviation == "near_ideal").sum()),
        "n_negative_deviation": int((s.deviation == "negative").sum()),
        "most_negative_mean_GE_over_RT": round(float(s.mean_GE_over_RT.min()), 4),
        "n_families": len(set(s.family1) | set(s.family2)),
    }])


def figures(s: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    ax = axes[0]
    counts = s.n_points.value_counts().sort_index()
    ax.bar(counts.index, counts.to_numpy(), color=BLUE, width=0.9)
    ax.axvline(MIN_POINTS_FOR_KSHOT, color="k", ls="--", lw=1)
    ax.text(0.45, 0.85, f"20+ points\n({int(s.supports_kshot.sum())} systems)",
            transform=ax.transAxes, fontsize=7.5, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("points in a system")
    ax.set_ylabel("systems")
    ax.set_title("D2 systems are far richer than D1's", fontsize=10)

    ax = axes[1]
    ax.hist(s.mean_GE_over_RT, bins=60, color=GREEN)
    ax.axvline(0.0, color="k", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel(r"mean $G^E/RT$ per system")
    ax.set_title(f"Deviation type: {int((s.deviation=='negative').sum())} negative "
                 f"of {len(s)}", fontsize=10)

    ax = axes[2]
    ax.hist(s.x1_span, bins=40, color=ORANGE)
    ax.set_xlabel(r"composition span of a system")
    ax.set_title("Composition coverage", fontsize=10)

    fig.suptitle("S2.2b  D2 coverage: what the split can support", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_markdown(summ: pd.DataFrame, s: pd.DataFrame) -> str:
    r = summ.iloc[0]
    neg = s[s.deviation == "negative"].nsmallest(10, "mean_GE_over_RT")
    lines = [
        "# S2.2b — D2 split characterisation",
        "",
        "Regenerated from `data/splits/d2_thermoml.parquet` alone:",
        "`python experiments/s22_report_d2.py`.",
        "",
        "## Headline",
        "",
        "| systems | rows (base) | rows (+swapped) | molecules | T / K |",
        "|---|---|---|---|---|",
        f"| {int(r.n_systems):,} | {int(r.n_rows_base):,} | {int(r.n_rows_with_swapped):,} "
        f"| {r.n_molecules} | {r.T_min_K}–{r.T_max_K} |",
        "",
        "## What the split can support",
        "",
        "| task | systems |",
        "|---|---|",
        f"| Gibbs–Duhem (≥{MIN_POINTS_GIBBS_DUHEM} points) "
        f"| **{int(r.n_supports_gibbs_duhem):,}** |",
        f"| within-system k-shot (≥{MIN_POINTS_FOR_KSHOT} points) "
        f"| **{int(r.n_supports_kshot):,}** |",
        f"| composition extrapolation (≥{MIN_POINTS_PER_HALF} each side of x₁=0.5) "
        f"| **{int(r.n_supports_extrap_x):,}** |",
        f"| temperature extrapolation (≥{MIN_TEMPERATURES} temperatures) "
        f"| **{int(r.n_supports_extrap_T):,}** |",
        "",
        "This is the contrast with D1, where only 53 systems carried 20+ points and "
        "the consistency metrics were undefined entirely. **D2 is where RQ1 can "
        "actually be asked.**",
        "",
        "## Deviation type — re-testing a known bias",
        "",
        "`docs/data_cards/toy_real.md` records that across the 80 well-covered systems "
        "available in S1.5, the most negative mean `GE/RT` was **−0.022**, so the "
        "negative-deviation family the research plan asked for had no representative "
        "at any strength. With 956 systems instead of 80:",
        "",
        "| positive | near-ideal (\\|mean GE/RT\\| ≤ 0.02) | negative |",
        "|---|---|---|",
        f"| {int(r.n_positive_deviation):,} | {int(r.n_near_ideal):,} "
        f"| **{int(r.n_negative_deviation):,}** |",
        "",
        f"Most negative mean `GE/RT`: **{r.most_negative_mean_GE_over_RT}** "
        f"(was −0.022 in S1.5).",
        "",
    ]
    if len(neg):
        lines += ["Strongest negative-deviation systems:", "",
                  "| system | mean GE/RT | points |", "|---|---|---|"]
        for _, row in neg.iterrows():
            lines.append(f"| {row.comp1} – {row.comp2} | {row.mean_GE_over_RT} "
                         f"| {row.n_points} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    t = d2.load()
    s = per_system(t)
    summ = summary(t, s)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(TABLE_DIR / f"{PREFIX}_summary.csv", index=False)
    s.to_csv(TABLE_DIR / f"{PREFIX}_systems.csv", index=False)
    pd.crosstab(s.family1, s.family2).to_csv(TABLE_DIR / f"{PREFIX}_families.csv")
    (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(summ, s))
    figures(s)

    print(summ.T.to_string(header=False))
    print(f"\ntables -> reports/tables/{PREFIX}*.csv, {PREFIX}.md")


if __name__ == "__main__":
    main()
