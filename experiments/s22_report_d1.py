"""S2.2a report: characterise the frozen D1 split.

    python experiments/s22_report_d1.py

Reads ``data/splits/d1_brouwer.parquet`` and nothing else, and writes every
number this step quotes to ``reports/tables/``. That is not bookkeeping: three
separate errors in this project came from computing an aggregate at the
terminal and typing it into a log (``pooled`` in S1.7c, the consistency table in
S2.1, and the figures in the first version of the S2.2a log). A number that
cannot be regenerated cannot be checked.

What a reader needs from a dataset report is not "how big is it" -- the manifest
says that -- but **what can be asked of it**. So the tables here are about
feasibility: how many systems carry enough points for a within-system task, how
many temperatures they span, and which leave-one-family-out splits have enough
data on both sides to mean anything.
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
from thermotfm.datasets import d1_brouwer as d1
from thermotfm.reports.figures import FIGURE_DIR

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s22_d1"

#: Points a system needs before a within-system k-shot task is even defined
#: (k up to 10, plus queries worth measuring on) -- the same threshold
#: ``toy_real`` used.
MIN_POINTS_FOR_KSHOT = 20

#: Temperatures a system needs before temperature extrapolation is meaningful.
MIN_TEMPERATURES = 3

#: A leave-one-family-out split needs enough rows on the held-out side.
MIN_ROWS_PER_FAMILY = 200

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008300"


def per_system(t: pd.DataFrame) -> pd.DataFrame:
    """One row per system: size, span, and what it can support."""
    g = t.groupby(schema.SYSTEM_ID)
    out = pd.DataFrame(
        {
            "n_points": g.size(),
            "n_temperatures": g[schema.T_K].nunique(),
            "T_min_K": g[schema.T_K].min().round(2),
            "T_max_K": g[schema.T_K].max().round(2),
            "ln_gamma_min": g[schema.LN_GAMMA1].min().round(4),
            "ln_gamma_max": g[schema.LN_GAMMA1].max().round(4),
            "noise_sigma": g[schema.NOISE_SIGMA].first().round(4),
            "solute_family": g["c1_family"].first(),
            "solvent_family": g["c2_family"].first(),
        }
    )
    out["T_span_K"] = (out.T_max_K - out.T_min_K).round(2)
    out["supports_kshot"] = out.n_points >= MIN_POINTS_FOR_KSHOT
    out["supports_extrap_T"] = out.n_temperatures >= MIN_TEMPERATURES
    return out.reset_index()


def summary(t: pd.DataFrame, systems: pd.DataFrame) -> pd.DataFrame:
    """The headline figures, as one row, so they are diffable across rebuilds."""
    return pd.DataFrame(
        [
            {
                "n_rows": len(t),
                "n_systems": len(systems),
                "n_solutes": t[schema.COMP1].nunique(),
                "n_solvents": t[schema.COMP2].nunique(),
                "n_molecules": len(set(t[schema.COMP1]) | set(t[schema.COMP2])),
                "T_min_K": round(float(t[schema.T_K].min()), 2),
                "T_max_K": round(float(t[schema.T_K].max()), 2),
                "ln_gamma_min": round(float(t[schema.LN_GAMMA1].min()), 3),
                "ln_gamma_max": round(float(t[schema.LN_GAMMA1].max()), 3),
                "ln_gamma_median": round(float(t[schema.LN_GAMMA1].median()), 3),
                "points_per_system_median": int(systems.n_points.median()),
                "points_per_system_max": int(systems.n_points.max()),
                "n_systems_single_point": int((systems.n_points == 1).sum()),
                "n_systems_supports_kshot": int(systems.supports_kshot.sum()),
                "n_systems_supports_extrap_T": int(systems.supports_extrap_T.sum()),
                "n_families": len(
                    set(systems.solute_family) | set(systems.solvent_family)
                ),
                "noise_sigma_median": round(float(t[schema.NOISE_SIGMA].median()), 4),
            }
        ]
    )


def family_matrix(systems: pd.DataFrame) -> pd.DataFrame:
    """Solute family x solvent family, counted in systems."""
    return (
        pd.crosstab(systems.solute_family, systems.solvent_family)
        .sort_index()
        .sort_index(axis=1)
    )


def family_rows(t: pd.DataFrame) -> pd.DataFrame:
    """Rows a leave-one-family-out split would hold out, per family.

    A family appearing as either component is held out together -- splitting on
    the solute side alone would leave the same chemistry in the context on the
    solvent side, which is not a held-out family in any useful sense.
    """
    rows = []
    families = sorted(set(t["c1_family"]) | set(t["c2_family"]))
    for family in families:
        mask = (t["c1_family"] == family) | (t["c2_family"] == family)
        rows.append(
            {
                "family": family,
                "n_rows_held_out": int(mask.sum()),
                "n_rows_remaining": int((~mask).sum()),
                "n_systems_held_out": int(t.loc[mask, schema.SYSTEM_ID].nunique()),
                "viable_split": bool(mask.sum() >= MIN_ROWS_PER_FAMILY),
            }
        )
    return pd.DataFrame(rows).sort_values("n_rows_held_out", ascending=False)


def figures(t: pd.DataFrame, systems: pd.DataFrame, fam: pd.DataFrame) -> None:
    # -- coverage: what tasks the split can support ------------------------ #
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    ax = axes[0]
    counts = systems.n_points.value_counts().sort_index()
    ax.bar(counts.index, counts.to_numpy(), color=BLUE, width=0.9)
    ax.axvline(MIN_POINTS_FOR_KSHOT, color="k", ls="--", lw=1)
    # Axes-relative: a data-coordinate anchor on a log axis lands in the title.
    ax.text(0.52, 0.62,
            f"{MIN_POINTS_FOR_KSHOT}+ points\n= within-system\nk-shot possible\n"
            f"({int(systems.supports_kshot.sum())} systems)",
            transform=ax.transAxes, fontsize=7.5, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("points in a system")
    ax.set_ylabel("systems")
    ax.set_title("Most systems are tiny", fontsize=10)

    ax = axes[1]
    tcounts = systems.n_temperatures.value_counts().sort_index()
    ax.bar(tcounts.index, tcounts.to_numpy(), color=ORANGE, width=0.9)
    ax.axvline(MIN_TEMPERATURES, color="k", ls="--", lw=1)
    ax.text(0.40, 0.62,
            f"{MIN_TEMPERATURES}+ temperatures\n= extrapolation possible\n"
            f"({int(systems.supports_extrap_T.sum())} systems)",
            transform=ax.transAxes, fontsize=7.5, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distinct temperatures in a system")
    ax.set_title("Temperature coverage", fontsize=10)

    ax = axes[2]
    ax.hist(t[schema.LN_GAMMA1], bins=80, color=GREEN)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\ln\gamma^\infty$")
    ax.set_title("Target is strongly right-skewed", fontsize=10)

    fig.suptitle("S2.2a  D1 coverage: what the split can support", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURE_DIR / f"{PREFIX}_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # -- family cross-tab --------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 7.5))
    data = fam.to_numpy(dtype=float)
    im = ax.imshow(np.log10(data + 1), cmap="viridis", aspect="auto")
    ax.set_xticks(range(fam.shape[1]))
    ax.set_xticklabels(fam.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(fam.shape[0]))
    ax.set_yticklabels(fam.index, fontsize=7)
    ax.set_xlabel("solvent family")
    ax.set_ylabel("solute family")
    for i in range(fam.shape[0]):
        for j in range(fam.shape[1]):
            n = int(data[i, j])
            if n:
                ax.text(j, i, n, ha="center", va="center", fontsize=5.5,
                        color="white" if np.log10(n + 1) < np.log10(data.max()) * 0.6 else "black")
    fig.colorbar(im, ax=ax, label=r"$\log_{10}$(systems + 1)")
    ax.set_title("S2.2a  D1 chemical-family coverage, in systems", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{PREFIX}_families.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_markdown(s: pd.DataFrame, systems: pd.DataFrame, holdout: pd.DataFrame) -> str:
    r = s.iloc[0]
    viable = holdout[holdout.viable_split]
    lines = [
        "# S2.2a — D1 split characterisation",
        "",
        "Regenerated from `data/splits/d1_brouwer.parquet` alone:",
        "`python experiments/s22_report_d1.py`.",
        "",
        "## Headline",
        "",
        "| rows | systems | solutes | solvents | molecules | T / K | median σ |",
        "|---|---|---|---|---|---|---|",
        f"| {r.n_rows:,} | {r.n_systems:,} | {r.n_solutes} | {r.n_solvents} "
        f"| {r.n_molecules} | {r.T_min_K}–{r.T_max_K} | {r.noise_sigma_median} |",
        "",
        "## What the split can support",
        "",
        f"- **{r.n_systems_single_point:,} of {r.n_systems:,} systems have a single point.** "
        f"Median {r.points_per_system_median}, max {r.points_per_system_max}.",
        f"- **{r.n_systems_supports_kshot} systems** carry the "
        f"{MIN_POINTS_FOR_KSHOT}+ points a *within-system* k-shot task needs.",
        f"- **{r.n_systems_supports_extrap_T:,} systems** span "
        f"{MIN_TEMPERATURES}+ temperatures, so temperature extrapolation is defined there.",
        "",
        "The first of those is the planning consequence: within-system tasks are "
        "largely **infeasible** on D1, so the k-shot question has to be posed with a "
        "*cross-system* context — which is what Framing B is for. The same question on "
        "D2 will look different, since VLE systems carry whole composition curves.",
        "",
        f"The target spans {r.ln_gamma_min} to {r.ln_gamma_max} with median "
        f"{r.ln_gamma_median} — strongly right-skewed, which is why the predictive "
        "distribution is kept as quantiles rather than collapsed to a Gaussian "
        "(`QuantileDist`, S2.1).",
        "",
        "## Leave-one-family-out feasibility",
        "",
        "A family is held out whenever it appears as **either** component: holding it "
        "out on the solute side alone would leave the same chemistry in the context on "
        "the solvent side.",
        "",
        f"{len(viable)} of {len(holdout)} families clear {MIN_ROWS_PER_FAMILY} held-out "
        "rows.",
        "",
        "| family | rows held out | rows remaining | systems | viable |",
        "|---|---|---|---|---|",
    ]
    for _, row in holdout.iterrows():
        mark = "yes" if row.viable_split else "**no**"
        lines.append(
            f"| `{row.family}` | {row.n_rows_held_out:,} | {row.n_rows_remaining:,} "
            f"| {row.n_systems_held_out:,} | {mark} |"
        )
    lines += [
        "",
        "Note `alkane` holds out more than half the dataset — a leave-alkane-out split "
        "is a different kind of experiment from the others and should be read as such.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    t = d1.load()
    systems = per_system(t)
    s = summary(t, systems)
    fam = family_matrix(systems)
    holdout = family_rows(t)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(TABLE_DIR / f"{PREFIX}_summary.csv", index=False)
    systems.to_csv(TABLE_DIR / f"{PREFIX}_systems.csv", index=False)
    fam.to_csv(TABLE_DIR / f"{PREFIX}_families.csv")
    holdout.to_csv(TABLE_DIR / f"{PREFIX}_family_holdout.csv", index=False)
    (TABLE_DIR / f"{PREFIX}.md").write_text(to_markdown(s, systems, holdout))
    figures(t, systems, fam)

    print(s.T.to_string(header=False))
    print(f"\ntables  -> reports/tables/{PREFIX}*.csv, {PREFIX}.md")
    print(f"figures -> reports/figures/{PREFIX}_{{coverage,families}}.png")


if __name__ == "__main__":
    main()
