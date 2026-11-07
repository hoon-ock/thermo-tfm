"""S2.2c report: characterise D3, and close S2.2 with a D1/D2/D3 comparison.

    python experiments/s22_report_d3.py

Reads the three frozen splits and nothing else.

The number this report exists to make unmissable is the **fraction of rows at
x1 = 0**. D3 looks like a composition dataset -- it has an `x1` column and
finite-composition rows in it -- but it is overwhelmingly infinite dilution, so
it does not broaden the RQ1 consistency diagnosis. Printing that fraction
beside D1's and D2's is the cheapest way to stop the dataset being read as
something it is not.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d1_brouwer as d1
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.datasets import d3_ilthermo as d3
from thermotfm.reports.figures import FIGURE_DIR

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s22_d3"

MIN_POINTS_GIBBS_DUHEM = 8
MIN_POINTS_FOR_KSHOT = 20
MIN_TEMPERATURES = 3

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008300"


def per_system(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby(schema.SYSTEM_ID)
    out = pd.DataFrame(
        {
            "n_points": g.size(),
            "n_temperatures": g[schema.T_K].nunique(),
            "T_min_K": g[schema.T_K].min().round(2),
            "T_max_K": g[schema.T_K].max().round(2),
            "x1_max": g[schema.X1].max().round(4),
            "ln_gamma_mean": g[schema.LN_GAMMA1].mean().round(4),
            "noise_sigma_median": g[schema.NOISE_SIGMA].median().round(4),
            "solute": g["comp1_name"].first(),
            "ionic_liquid": g["comp2_name"].first(),
            "solute_family": g["c1_family"].first(),
            "solvent_family": g["c2_family"].first(),
        }
    )
    out["all_infinite_dilution"] = out.x1_max == 0.0
    out["supports_kshot"] = out.n_points >= MIN_POINTS_FOR_KSHOT
    out["supports_extrap_T"] = out.n_temperatures >= MIN_TEMPERATURES
    return out.reset_index()


def comparison() -> pd.DataFrame:
    """One row per dataset: what S2.2 actually delivered."""
    rows = []
    for name, loader in (("D1", d1.load), ("D2", d2.load), ("D3", d3.load)):
        try:
            t = loader()
        except FileNotFoundError:
            continue
        base = t[~t[schema.SYSTEM_ID].str.endswith("_swapped")]
        g = base.groupby(schema.SYSTEM_ID)
        sizes = g.size()
        at_zero = (base[schema.X1] == 0.0).sum()
        # Union, not a sum of two nuniques. Adding them double-counts any salt
        # that appears in both component positions, which is exactly what
        # happened: the committed table read 243 where the split holds 242, and
        # the S2.2c/S2.4/S2.5 logs' "2 of 242" was right against a `reports/`
        # artifact that was wrong. Found while building the Stage 2 synthesis.
        ils = len(
            set(base.loc[base["c2_family"] == "ionic_liquid", schema.COMP2])
            | set(base.loc[base["c1_family"] == "ionic_liquid", schema.COMP1])
        )
        rows.append(
            {
                "dataset": name,
                "systems": int(base[schema.SYSTEM_ID].nunique()),
                "rows": int(len(base)),
                "molecules": int(len(set(base[schema.COMP1]) | set(base[schema.COMP2]))),
                "frac_infinite_dilution": round(float(at_zero / len(base)), 4),
                "has_both_ln_gamma": bool(base[schema.LN_GAMMA2].notna().any()),
                "systems_gibbs_duhem": (
                    int((sizes >= MIN_POINTS_GIBBS_DUHEM).sum())
                    if base[schema.LN_GAMMA2].notna().any() else 0
                ),
                "systems_kshot": int((sizes >= MIN_POINTS_FOR_KSHOT).sum()),
                "systems_extrap_T": int(
                    (g[schema.T_K].nunique() >= MIN_TEMPERATURES).sum()
                ),
                "distinct_ionic_liquids": int(ils),
                "noise_sigma_median": round(float(base[schema.NOISE_SIGMA].median()), 4),
            }
        )
    return pd.DataFrame(rows)


def figures(s: pd.DataFrame, t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    ax = axes[0]
    counts = s.n_points.value_counts().sort_index()
    ax.bar(counts.index, counts.to_numpy(), color=BLUE, width=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Explicit decade ticks: matplotlib's log minor labels overlap illegibly at
    # this width.
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("points in a system")
    ax.set_ylabel("systems")
    ax.set_title("System sizes", fontsize=10)

    ax = axes[1]
    frac = float((t[schema.X1] == 0.0).mean())
    ax.bar(["x₁ = 0", "x₁ > 0"], [frac, 1 - frac], color=[ORANGE, BLUE])
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of rows")
    ax.set_title(f"Mostly infinite dilution ({frac:.0%})\n— like D1, not D2", fontsize=10)

    ax = axes[2]
    ax.hist(t[schema.NOISE_SIGMA], bins=60, color=GREEN)
    ax.set_yscale("log")
    ax.set_xlabel(r"reported $\sigma(\ln\gamma)$")
    ax.set_title("D3 has a real per-point uncertainty", fontsize=10)

    fig.suptitle("S2.2c  D3 (ILThermo): ionic-liquid activity coefficients", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_markdown(s: pd.DataFrame, t: pd.DataFrame, comp: pd.DataFrame) -> str:
    frac = float((t[schema.X1] == 0.0).mean())
    ils = t.loc[t["c2_family"] == "ionic_liquid", schema.COMP2].nunique()
    lines = [
        "# S2.2c — D3 characterisation, and the S2.2 summary",
        "",
        "Regenerated from the frozen splits alone: "
        "`python experiments/s22_report_d3.py`.",
        "",
        "## D3",
        "",
        "| systems | rows | molecules | distinct ionic liquids | T / K |",
        "|---|---|---|---|---|",
        f"| {len(s):,} | {len(t):,} | "
        f"{len(set(t[schema.COMP1]) | set(t[schema.COMP2])):,} | **{ils:,}** "
        f"| {t[schema.T_K].min():.1f}–{t[schema.T_K].max():.1f} |",
        "",
        f"**{frac:.0%} of rows sit at x₁ = 0.** D3 has an `x1` column and some "
        "finite-composition rows, but it is overwhelmingly infinite dilution — "
        "**structurally D1, not D2**. It does not broaden the consistency "
        "diagnosis; its value is chemistry neither other dataset contains.",
        "",
        "## What S2.2 delivered",
        "",
        comp.to_markdown(index=False),
        "",
        "`systems_gibbs_duhem` is 0 wherever the second activity coefficient is "
        "missing: the metric is **undefined** there, not failed. Only D2 carries "
        "both components, which is why the RQ1 consistency diagnosis rides on it.",
        "",
        "## Solute chemistry",
        "",
        s.solute_family.value_counts().rename("systems").to_frame().to_markdown(),
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    t = d3.load()
    s = per_system(t)
    comp = comparison()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(TABLE_DIR / f"{PREFIX}_systems.csv", index=False)
    comp.to_csv(TABLE_DIR / "s22_datasets_comparison.csv", index=False)
    (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(s, t, comp))
    figures(s, t)

    print(comp.to_string(index=False))
    print(f"\ntables -> reports/tables/{PREFIX}*.csv, s22_datasets_comparison.csv")


if __name__ == "__main__":
    main()
