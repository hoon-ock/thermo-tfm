"""The headline tables for the process-modelling comparison.

    python experiments/report_process_designs.py

Reads `reports/tables/process/s4_designs_<run>.csv` -- step 4b's per-design
scores --
and, if step 5 has run with ``--methods``, `mesh_methods.csv`. Calls no model
and solves no column: this is aggregation only, so the tables regenerate from
disk, which is what CLAUDE.md requires of every number in a log.

The question each table answers:

``s4_by_cell.csv``
    The design error per (method, path, k, placement), as the **median over
    systems within a seed, then mean +/- std over seeds**. That order matters:
    a flat mean over the raw rows is the statistic CLAUDE.md records as one of
    this project's three past errors.
``s4_headline.csv``
    Whether a method's design beats current practice, with the seed scatter as
    the honesty column. Practice is the **better** of UNIFAC-refit and the
    k-point NRTL fit at each rung, which is the strongest form of the baseline
    and the same definition S3.6 used.
``s4_feasibility.csv``
    How often each method produced a design at all, and why not. The memo asks
    for the infeasible rate as a reported metric: a method that misplaces an
    azeotrope fails here, and that is a process failure, not a missing value.
``s4_refit_vs_direct.csv``
    What thermodynamic inconsistency costs **at the design level**. NRTL is
    consistent at any parameters, so the refit projects out whatever
    Gibbs-Duhem violation the prediction carries; the direct path keeps it. No
    property-level metric in this project could price that.
``s4_azeotrope.csv``
    Matched, missed, invented, or both-zeotropic -- S3.6d's open item, as a
    verdict rather than a boolean.
``s4_crossover.csv``
    The smallest k from which a method beats practice and never loses again.

**Feasibility and accuracy interact, and the tables say so.** A method that
declines the hard systems would otherwise look accurate on the easy ones, so
every accuracy column is reported twice: over the method's own feasible
designs, and over the **common subset** where practice and the method are both
feasible. Where the two differ, the gap is selection, not skill.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"

#: The two halves of current practice. ``unifac``'s refit path is what a
#: practitioner would actually hand a simulator; ``practice``/``nrtl_k`` is
#: NRTL fitted to the k measurements.
PRACTICE = (("unifac", "tfm_refit"), ("practice", "nrtl_k"))

#: Not a proposal and not practice: the floor, carried so that a "win" means
#: something, and excluded from the practice comparison.
FLOOR = ("constant",)

#: The design error the comparison is built on. ``R_min`` because the stage
#: count is an integer and the feed stage agrees with BioSTEAM only to within
#: one stage (step 2 section 2).
PRIMARY = "rel_r_min"

CELL = ["k", "placement", "method", "path"]


def _abs(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].abs()


def _per_system(frame: pd.DataFrame, keys: list[str], columns: dict[str, str]):
    """One row per (cell, seed, **system**), reducing a system's draws first.

    This is the reduction that has to happen before any median over systems.
    A system contributes as many designs as it has draws, and that count varies
    -- a one-sided placement can collapse two shots onto one measurement, and
    an infeasible configuration contributes none -- so a median taken straight
    over rows is weighted by how often each system happened to succeed.

    The first version of this function was missing and the mistake was exactly
    that: nine draws of one system at 0.01 and one draw of another at 0.91 gave
    0.01, where the median over systems is 0.46. CLAUDE.md records three
    earlier errors of the same shape.
    """
    return (
        frame.groupby([*keys, "seed", "system_id"], dropna=False)
        .agg(**{out: (src, "median") for out, src in columns.items()})
        .reset_index()
    )


def by_cell(designs: pd.DataFrame) -> pd.DataFrame:
    """Median over systems within a seed, then mean and std over seeds."""
    feasible = designs[designs["feasible"].astype(bool)].copy()
    feasible["abs_rel_r_min"] = _abs(feasible, "rel_r_min")
    feasible["abs_d_n_stages"] = _abs(feasible, "d_n_stages")
    feasible["abs_in_boot_sd"] = _abs(feasible, "d_r_min_in_boot_sd")

    # Draws first, then systems, then seeds. See `_per_system`.
    per_system = _per_system(feasible, CELL, {
        "abs_rel_r_min": "abs_rel_r_min",
        "abs_d_n_stages": "abs_d_n_stages",
        "abs_in_boot_sd": "abs_in_boot_sd",
    })
    counts = (
        feasible.groupby([*CELL, "seed"], dropna=False)
        .agg(n_designs=("system_id", "size"))
        .reset_index()
    )
    per_seed = (
        per_system.groupby([*CELL, "seed"], dropna=False)
        .agg(
            median_abs_rel_r_min=("abs_rel_r_min", "median"),
            median_abs_d_n_stages=("abs_d_n_stages", "median"),
            median_abs_in_boot_sd=("abs_in_boot_sd", "median"),
            n_systems=("system_id", "nunique"),
        )
        .reset_index()
        .merge(counts, on=[*CELL, "seed"], how="left")
    )
    out = (
        per_seed.groupby(CELL, dropna=False)
        .agg(
            rel_r_min_mean=("median_abs_rel_r_min", "mean"),
            rel_r_min_std=("median_abs_rel_r_min", "std"),
            d_n_stages_mean=("median_abs_d_n_stages", "mean"),
            in_boot_sd_mean=("median_abs_in_boot_sd", "mean"),
            n_seeds=("seed", "nunique"),
            n_systems=("n_systems", "max"),
            n_designs=("n_designs", "sum"),
        )
        .reset_index()
    )
    out["rel_r_min_std"] = out["rel_r_min_std"].fillna(0.0)
    # Within the reference's own uncertainty is the honest reading of "as good
    # as the truth"; step 3 put that spread at a median 1.5% of R_min.
    out["indistinguishable_from_reference"] = out["in_boot_sd_mean"] <= 1.0
    return out


def feasibility(designs: pd.DataFrame) -> pd.DataFrame:
    """How often a design was produced, and the reasons when it was not."""
    grouped = designs.groupby(CELL, dropna=False)
    out = grouped.agg(
        n_attempted=("feasible", "size"),
        n_feasible=("feasible", lambda s: int(s.astype(bool).sum())),
    ).reset_index()
    out["infeasible_rate"] = 1.0 - out["n_feasible"] / out["n_attempted"]
    reasons = (
        designs[~designs["feasible"].astype(bool)]
        .groupby([*CELL, "reason"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values("n", ascending=False)
    )
    top = (
        reasons.groupby(CELL, dropna=False)
        .first()
        .reset_index()[[*CELL, "reason", "n"]]
        .rename(columns={"reason": "top_infeasible_reason", "n": "top_reason_n"})
    )
    return out.merge(top, on=CELL, how="left")


def _practice_column(designs: pd.DataFrame) -> pd.DataFrame:
    """Per (k, placement, seed, system): practice's error, the better of its two."""
    mask = pd.Series(False, index=designs.index)
    for method, path in PRACTICE:
        mask |= designs["method"].eq(method) & designs["path"].eq(path)
    prac = designs[mask & designs["feasible"].astype(bool)].copy()
    prac["abs_rel_r_min"] = _abs(prac, PRIMARY)
    return (
        prac.groupby(["k", "placement", "seed", "system_id"], dropna=False)
        .agg(practice_abs_rel_r_min=("abs_rel_r_min", "min"))
        .reset_index()
    )


def headline(designs: pd.DataFrame) -> pd.DataFrame:
    """Each proposal against practice, paired per system and seed.

    Paired rather than compared cell-to-cell: practice and the method are
    scored on the **same** systems at the same seed, so a method cannot win by
    being feasible on a different, easier subset. The unpaired column is kept
    beside it, and a gap between the two is selection rather than skill.
    """
    practice = _practice_column(designs)
    if practice.empty:
        return pd.DataFrame()

    feasible = designs[designs["feasible"].astype(bool)].copy()
    feasible["abs_rel_r_min"] = _abs(feasible, PRIMARY)
    is_practice = pd.Series(False, index=feasible.index)
    for method, path in PRACTICE:
        is_practice |= feasible["method"].eq(method) & feasible["path"].eq(path)
    proposals = feasible[~is_practice & ~feasible["method"].isin(FLOOR)]

    merged = proposals.merge(
        practice, on=["k", "placement", "seed", "system_id"], how="left"
    )
    paired = merged[merged["practice_abs_rel_r_min"].notna()]

    rows = []
    for key, group in paired.groupby(CELL, dropna=False):
        # A system's draws are reduced before any median over systems, for the
        # same reason as in `by_cell` -- and here it matters on both sides at
        # once, since practice is carried alongside.
        per_system = _per_system(group, CELL, {
            "abs_rel_r_min": "abs_rel_r_min",
            "practice_abs_rel_r_min": "practice_abs_rel_r_min",
        })
        per_seed = per_system.groupby("seed").agg(
            method_median=("abs_rel_r_min", "median"),
            practice_median=("practice_abs_rel_r_min", "median"),
            n_systems=("system_id", "nunique"),
        )
        method_mean = float(per_seed["method_median"].mean())
        practice_mean = float(per_seed["practice_median"].mean())
        scatter = max(
            float(per_seed["method_median"].std(ddof=1) or 0.0),
            float(per_seed["practice_median"].std(ddof=1) or 0.0),
        )
        delta = method_mean - practice_mean
        unpaired = merged[
            (merged["k"] == key[0]) & (merged["placement"] == key[1])
            & (merged["method"] == key[2]) & (merged["path"] == key[3])
        ]
        rows.append({
            "k": key[0], "placement": key[1], "method": key[2], "path": key[3],
            "method_rel_r_min": method_mean,
            "practice_rel_r_min": practice_mean,
            "delta": delta,
            "beats_practice": bool(delta < 0),
            "seed_scatter": scatter,
            "clears_seed_scatter": bool(abs(delta) > scatter) if scatter else False,
            "n_systems_paired": int(per_seed["n_systems"].max()),
            "n_designs_unpaired": int(len(unpaired)),
            "n_designs_paired": int(len(group)),
        })
    return pd.DataFrame(rows).sort_values(["placement", "k", "method", "path"])


def crossover(head: pd.DataFrame) -> pd.DataFrame:
    """The smallest k from which a method beats practice and never loses again.

    The same rule as the property-level ladder, kept so the two are comparable:
    a single win followed by a loss is noise, not a crossover.
    """
    rows = []
    for (placement, method, path), group in head.groupby(
        ["placement", "method", "path"], sort=True
    ):
        group = group.sort_values("k")
        ks = group["k"].tolist()
        wins = group["beats_practice"].tolist()
        clears = group["clears_seed_scatter"].tolist()
        rows.append({
            "placement": placement, "method": method, "path": path,
            "n_rungs": len(ks),
            "n_wins": int(sum(wins)),
            "n_wins_clearing_scatter": int(sum(w and c for w, c in zip(wins, clears, strict=True))),
            "crossover_k": next(
                (ks[i] for i in range(len(ks)) if all(wins[i:])), None
            ),
            "crossover_k_clearing_scatter": next(
                (ks[i] for i in range(len(ks))
                 if all(wins[i:]) and all(clears[i:])), None
            ),
        })
    return pd.DataFrame(rows)


def refit_vs_direct(designs: pd.DataFrame) -> pd.DataFrame:
    """What inconsistency costs at the design level, paired per design.

    Paired on (method, system, k, placement, seed, draw), so the two paths are
    compared on exactly the same prediction. A ratio over separate medians
    would mix in the systems where only one path was feasible.
    """
    feasible = designs[designs["feasible"].astype(bool)].copy()
    feasible["abs_rel_r_min"] = _abs(feasible, PRIMARY)
    keys = ["method", "system_id", "k", "placement", "seed", "draw"]
    wide = feasible.pivot_table(
        index=keys, columns="path", values="abs_rel_r_min", aggfunc="median"
    )
    if not {"tfm_refit", "tfm_direct"} <= set(wide.columns):
        return pd.DataFrame()
    both = wide.dropna(subset=["tfm_refit", "tfm_direct"]).reset_index()
    both["direct_minus_refit"] = both["tfm_direct"] - both["tfm_refit"]
    return (
        both.groupby(["method", "k", "placement"], dropna=False)
        .agg(
            n_paired=("direct_minus_refit", "size"),
            refit_median=("tfm_refit", "median"),
            direct_median=("tfm_direct", "median"),
            direct_minus_refit_median=("direct_minus_refit", "median"),
            n_direct_worse=("direct_minus_refit", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )


def azeotrope(designs: pd.DataFrame) -> pd.DataFrame:
    """Matched, missed, invented, or both zeotropic -- S3.6d's open item."""
    feasible = designs[designs["feasible"].astype(bool)]
    if "azeotrope_verdict" not in feasible:
        return pd.DataFrame()
    counts = (
        feasible.groupby([*CELL, "azeotrope_verdict"], dropna=False)
        .size().rename("n").reset_index()
    )
    # `d_x_azeotrope` exists only once some design has matched an azeotrope,
    # and a cell of purely zeotropic systems has no such row at all -- which is
    # the common case, since 122 of the 165 evaluable systems are zeotropic.
    matched = feasible[feasible["azeotrope_verdict"].eq("matched")]
    if "d_x_azeotrope" not in feasible or matched.empty:
        return counts
    shifts = (
        matched.groupby(CELL, dropna=False)["d_x_azeotrope"]
        .agg(matched_shift_median=lambda s: float(s.abs().median()))
        .reset_index()
    )
    return counts.merge(shifts, on=CELL, how="left")


def ladder_figure(cells: pd.DataFrame, name: str = "s4_design_ladder.png") -> None:
    """Design error against k, one panel per shot placement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from thermotfm.reports import figures

    placements = sorted(cells["placement"].dropna().unique())
    if not placements:
        return
    fig, axes = plt.subplots(
        1, len(placements), figsize=(4.2 * len(placements), 3.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, placement in zip(axes, placements, strict=True):
        here = cells[cells["placement"].eq(placement)]
        for (method, path), group in here.groupby(["method", "path"], sort=True):
            group = group.sort_values("k")
            style = "-" if path == "tfm_refit" else "--"
            ax.errorbar(
                group["k"], group["rel_r_min_mean"], yerr=group["rel_r_min_std"],
                marker="o", markersize=3, linestyle=style, linewidth=1.2,
                color=figures._color(method), capsize=2,
                label=f"{figures.method_label(method)} {path.replace('tfm_', '')}",
            )
        ax.set_title(placement)
        ax.set_xlabel("measurements on the target mixture, k")
        ax.set_yscale("log")
    axes[0].set_ylabel(r"$|\Delta R_{min}| / R_{min}$ (median over systems)")
    axes[-1].legend(fontsize=6, ncol=1, frameon=False, loc="best")
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / name, dpi=200)
    plt.close(fig)
    print(f"  figure -> {(FIGURE_DIR / name).relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4",
                        help="which step-4 run to report on")
    parser.add_argument("--designs", default=None,
                        help="read this file instead of the run's own table")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    path = (
        pathlib.Path(args.designs) if args.designs
        else TABLE_DIR / f"s4_designs_{args.run}.csv"
    )
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Score a run first:\n"
            f"  python experiments/score_process_designs.py --run {args.run}"
        )
    designs = pd.read_csv(path)
    if designs.empty:
        raise SystemExit(f"{path} is empty")

    cells = by_cell(designs)
    head = headline(designs)
    suffix = args.run
    tables = {
        f"s4_by_cell_{suffix}.csv": cells,
        f"s4_feasibility_{suffix}.csv": feasibility(designs),
        f"s4_refit_vs_direct_{suffix}.csv": refit_vs_direct(designs),
        f"s4_azeotrope_{suffix}.csv": azeotrope(designs),
    }
    if not head.empty:
        tables[f"s4_headline_{suffix}.csv"] = head
        tables[f"s4_crossover_{suffix}.csv"] = crossover(head)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if frame is None or frame.empty:
            print(f"  (skipped {name}: nothing to write)")
            continue
        frame.to_csv(TABLE_DIR / name, index=False)
        print(f"  {name:28s} {len(frame):6d} rows")

    if not args.no_figure:
        ladder_figure(cells, name=f"s4_design_ladder_{suffix}.png")

    if not head.empty:
        print("\nwins over practice, counting only those that clear the seed scatter:")
        won = head[head["beats_practice"] & head["clears_seed_scatter"]]
        total = len(head)
        print(f"  {len(won)} of {total} cells")
        for (method, pth), g in head.groupby(["method", "path"], sort=True):
            clean = int((g["beats_practice"] & g["clears_seed_scatter"]).sum())
            print(f"    {method:16s} {pth:11s} {clean:2d} of {len(g):2d}")


if __name__ == "__main__":
    main()
