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


def _scored(designs: pd.DataFrame) -> pd.DataFrame:
    """Rows with an ``R_min`` to compare, which is not the same as feasible.

    A curve whose vapour at the feed already meets the distillate spec has
    ``R_min = 0``: no column is stepped, so there is no stage count, but the
    reflux **is** a prediction and a badly wrong one where the reference needs
    some. Keying the accuracy tables on `feasible` dropped those rows and left
    them visible only as an infeasible rate -- a rate neither UNIFAC nor the
    constant predictor ever pays, because neither produces a curve steep
    enough to trigger it, while every learned method does. 571 of this run's
    2,713 infeasible rows were that case.

    `feasibility` still counts by `feasible`; it is the accuracy tables that
    move here.
    """
    return designs[designs["rel_r_min"].notna()].copy()


def _expand_draws(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per **requested** draw, from the deduplicated stored rows.

    `predict_process_curves` drops a draw that lands on the same measurements
    as an earlier one in the same seed, and `score_process_designs` records
    how many requested draws each stored row therefore stands for. Without
    this expansion every statistic below is taken over *distinct shot sets*
    rather than over the distribution a practitioner samples from, and the
    collapse is worst exactly where a system was measured sparsely near the
    target composition -- 38.5% of requested draws in this run.
    """
    if "draws_represented" not in frame:
        raise KeyError(
            "the designs table has no `draws_represented` column; rescore with "
            "`experiments/score_process_designs.py --overwrite` so the draw "
            "weights deduplication removed can be restored"
        )
    out = frame.copy()
    out["draw_requested"] = out["draws_represented"].astype(str).str.split(",")
    out = out.explode("draw_requested", ignore_index=True)
    out["draw_requested"] = out["draw_requested"].astype(int)
    return out


#: What the *spread* varies over: one seed and one **requested** draw. Both
#: are luck a practitioner is subject to -- which measurements were taken, and
#: which other mixtures were in the context -- and the draw is the larger of
#: the two at k of 1 or 2.
REPLICATE = ["seed", "draw_requested"]

#: Methods the common-subset column is intersected over: the ones the ladder
#: figure draws. Intersecting over *every* method would let whichever is least
#: often feasible (`fb_three`, down to 26 of 33 systems) set the comparison for
#: lines the figure does not show.
COMMON_OVER = (("tabpfn", "tfm_direct"), ("tabicl", "tfm_direct"),
               ("causilo", "tfm_direct"), ("tabdpt", "tfm_direct"),
               ("unifac", "tfm_direct"), ("practice", "nrtl_k"))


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

    It runs on draw-**expanded** rows since 2026-11-27, so the median inside a
    system is over the draws that were requested rather than over the distinct
    shot sets deduplication left behind.
    """
    return (
        frame.groupby([*keys, "seed", "system_id"], dropna=False)
        .agg(**{out: (src, "median") for out, src in columns.items()})
        .reset_index()
    )


def _balanced(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Rows restricted to systems scored in **every** replicate of their cell.

    The population a spread is taken over has to be the same in every
    replicate, or what moves between replicates is partly which systems were
    in them. Costs 2 to 8 of the 33 systems per cell here; `n_systems_spread`
    records it, and the central value above keeps all of them.
    """
    if frame.empty:
        return frame
    reps = (
        frame.groupby(keys, dropna=False)[REPLICATE]
        .apply(lambda f: f.drop_duplicates().shape[0])
        .rename("n_replicates")
    )
    seen = (
        frame.groupby([*keys, "system_id"], dropna=False)[REPLICATE]
        .apply(lambda f: f.drop_duplicates().shape[0])
        .rename("seen")
        .reset_index()
        .merge(reps.reset_index(), on=keys, how="left")
    )
    keep = seen[seen["seen"] >= seen["n_replicates"]][[*keys, "system_id"]]
    return frame.merge(keep, on=[*keys, "system_id"], how="inner")


def _replicate_spread(frame: pd.DataFrame, keys: list[str],
                      column: str) -> pd.DataFrame:
    """Median over a fixed system set per replicate, then std over replicates.

    **The honesty column of this step** (user, 2026-11-27). The spread used to
    be taken over seeds alone, after each system's draws had been reduced by a
    median -- so the shot luck the draws exist to measure was averaged away
    before it could reach the error bar, and on the k = 1 rung that left
    `nrtl_k` at a seed std of exactly 0.000000 while 13 of its 33 systems did
    move with the seed. A median over systems is a rank statistic and did not
    notice.
    """
    balanced = _balanced(frame, keys)
    if balanced.empty:
        return pd.DataFrame(columns=[*keys, "spread_std", "n_systems_spread"])
    per_replicate = (
        balanced.groupby([*keys, *REPLICATE], dropna=False)
        .agg(value=(column, "median"), n_systems=("system_id", "nunique"))
        .reset_index()
    )
    # **Why a spread can still be exactly zero**, and it is not always the
    # method being deterministic. A median over systems is a rank statistic:
    # it only takes values the systems attain, so it can sit still while most
    # of them move. `nrtl_k` at k = 1 on the spread placement is that case --
    # 13 of its 33 systems change between replicates and the median does not.
    # Counted rather than smoothed over, so a reader can tell that apart from
    # UNIFAC, which does not read the measurements and genuinely cannot move.
    moving = (
        balanced.groupby([*keys, "system_id"], dropna=False)[column]
        .agg(lambda v: float(v.max() - v.min()) > 1e-12)
        .rename("moves")
        .reset_index()
        .groupby(keys, dropna=False)
        .agg(n_systems_moving=("moves", "sum"))
        .reset_index()
    )
    return (
        per_replicate.groupby(keys, dropna=False)
        .agg(spread_std=("value", "std"),
             n_replicates=("value", "size"),
             n_systems_spread=("n_systems", "max"))
        .reset_index()
        .fillna({"spread_std": 0.0})
        .merge(moving, on=keys, how="left")
    )


def _common_systems(scored: pd.DataFrame) -> pd.DataFrame:
    """Systems every method in :data:`COMMON_OVER` scored, per rung and seed.

    Without this the ladder's points rest on different mixtures -- 26 to 33 of
    the 33, depending on method and cell -- and a method that declined the
    hard ones sat lower for declining them. The headline table is paired
    against practice and so was never exposed; the ladder was.
    """
    wanted = pd.MultiIndex.from_tuples(COMMON_OVER)
    present = scored[
        pd.MultiIndex.from_arrays([scored["method"], scored["path"]]).isin(wanted)
    ]
    if present.empty:
        return pd.DataFrame(columns=["k", "placement", "seed", "system_id"])
    rung = ["k", "placement", "seed"]
    counts = (
        present.groupby([*rung, "system_id"], dropna=False)
        .agg(n_methods=("method", "nunique"))
        .reset_index()
    )
    want = present.groupby(rung, dropna=False)["method"].nunique().rename("n_wanted")
    counts = counts.merge(want.reset_index(), on=rung, how="left")
    keep = counts[counts["n_methods"] >= counts["n_wanted"]]
    return keep[[*rung, "system_id"]]


def by_cell(designs: pd.DataFrame) -> pd.DataFrame:
    """Median over systems within a seed, then mean over seeds.

    The spread beside it is **not** taken the same way: see
    :func:`_replicate_spread`.
    """
    scored = _expand_draws(_scored(designs))
    scored["abs_rel_r_min"] = _abs(scored, "rel_r_min")
    scored["abs_d_n_stages"] = _abs(scored, "d_n_stages")
    scored["abs_in_boot_sd"] = _abs(scored, "d_r_min_in_boot_sd")

    # Draws first, then systems, then seeds. See `_per_system`.
    per_system = _per_system(scored, CELL, {
        "abs_rel_r_min": "abs_rel_r_min",
        "abs_d_n_stages": "abs_d_n_stages",
        "abs_in_boot_sd": "abs_in_boot_sd",
    })
    counts = (
        scored.groupby([*CELL, "seed"], dropna=False)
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
            rel_r_min_seed_std=("median_abs_rel_r_min", "std"),
            d_n_stages_mean=("median_abs_d_n_stages", "mean"),
            in_boot_sd_mean=("median_abs_in_boot_sd", "mean"),
            n_seeds=("seed", "nunique"),
            n_systems=("n_systems", "max"),
            n_designs=("n_designs", "sum"),
        )
        .reset_index()
    )
    out["rel_r_min_seed_std"] = out["rel_r_min_seed_std"].fillna(0.0)

    spread = _replicate_spread(scored, CELL, "abs_rel_r_min")
    out = out.merge(
        spread.rename(columns={"spread_std": "rel_r_min_std"})
        [[*CELL, "rel_r_min_std", "n_replicates", "n_systems_spread",
          "n_systems_moving"]],
        on=CELL, how="left",
    )
    out["rel_r_min_std"] = out["rel_r_min_std"].fillna(0.0)

    # The same two statistics on the subset every drawn method scored, which
    # is what the ladder figure plots. See `_common_systems`.
    common = scored.merge(
        _common_systems(scored), on=["k", "placement", "seed", "system_id"],
        how="inner",
    )
    if not common.empty:
        common_seed = (
            _per_system(common, CELL, {"abs_rel_r_min": "abs_rel_r_min"})
            .groupby([*CELL, "seed"], dropna=False)
            .agg(median=("abs_rel_r_min", "median"),
                 n_systems=("system_id", "nunique"))
            .reset_index()
            .groupby(CELL, dropna=False)
            .agg(rel_r_min_common_mean=("median", "mean"),
                 n_systems_common=("n_systems", "max"))
            .reset_index()
        )
        out = out.merge(common_seed, on=CELL, how="left").merge(
            _replicate_spread(common, CELL, "abs_rel_r_min")
            .rename(columns={"spread_std": "rel_r_min_common_std"})
            [[*CELL, "rel_r_min_common_std"]],
            on=CELL, how="left",
        )
        out["rel_r_min_common_std"] = out["rel_r_min_common_std"].fillna(0.0)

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
    # **Two different things were being counted as one** (user, 2026-11-27).
    # `feed_vapour_meets_distillate_spec` is not a method failing to produce
    # thermodynamics; it is a curve steep enough that the vapour at the feed
    # already clears the distillate spec, so `R_min = 0` and no column is
    # stepped. BioSTEAM designs those systems. It is scored as the error it is
    # -- see `_scored` -- and it is pulled out of the failure rate here,
    # because only the learned methods ever trigger it and leaving it in made
    # their rate look worse for predicting a steeper curve.
    degenerate = (
        designs[designs["reason"].eq(DEGENERATE_REASON)]
        .groupby(CELL, dropna=False)
        .size().rename("n_degenerate").reset_index()
    )
    out = out.merge(degenerate, on=CELL, how="left")
    out["n_degenerate"] = out["n_degenerate"].fillna(0).astype(int)
    out["n_failed"] = out["n_attempted"] - out["n_feasible"] - out["n_degenerate"]
    out["failure_rate"] = out["n_failed"] / out["n_attempted"]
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


def _practice_column(designs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Practice's per-system error, and which of its two halves was used.

    **The better of the two is chosen per rung, not per system.** Taking the
    per-system minimum of UNIFAC and the k-point NRTL fit would be an oracle:
    it picks, for each mixture separately, whichever happened to come out
    ahead -- a choice no practitioner can make in advance, and one that makes
    the baseline unbeatable by construction. On the spread placement at k = 2
    the oracle form put practice at 0.025 where its better actual half is
    0.071, nearly three times stronger than anything a person could deploy.

    So the rule here is the one the property-level ladder used: compare the two
    halves by their median over systems at that rung, take the better **method**
    whole, and pair against its per-system values. At k = 0 only UNIFAC is
    defined, which is the point of that rung.
    """
    mask = pd.Series(False, index=designs.index)
    for method, path in PRACTICE:
        mask |= designs["method"].eq(method) & designs["path"].eq(path)
    prac = _expand_draws(_scored(designs[mask])).copy()
    if prac.empty:
        return pd.DataFrame(), pd.DataFrame()
    prac["abs_rel_r_min"] = _abs(prac, PRIMARY)
    prac["half"] = prac["method"] + "/" + prac["path"]

    # Rank the halves at each rung by median over systems, averaged over seeds.
    per_seed = (
        _per_system(prac, ["k", "placement", "half"], {"abs_rel_r_min": "abs_rel_r_min"})
        .groupby(["k", "placement", "half", "seed"], dropna=False)
        .agg(median=("abs_rel_r_min", "median"))
        .reset_index()
    )
    ranked = (
        per_seed.groupby(["k", "placement", "half"], dropna=False)
        .agg(score=("median", "mean"), n_seeds=("seed", "nunique"))
        .reset_index()
        .sort_values(["k", "placement", "score"])
    )
    chosen = ranked.groupby(["k", "placement"], dropna=False).first().reset_index()
    chosen = chosen.rename(columns={"half": "practice_half",
                                    "score": "practice_score"})

    column = prac.merge(
        chosen[["k", "placement", "practice_half"]], on=["k", "placement"], how="inner"
    )
    column = column[column["half"].eq(column["practice_half"])]
    # **Median over draws, not minimum** (user, 2026-11-26). A draw is one way
    # of choosing which k points were measured, and a system contributes
    # several. Every method's draws are reduced by `_per_system`'s median, so
    # a minimum here handed practice the luckiest draw of five on each system
    # separately while the method it is paired against got its typical one --
    # the same oracle this function's docstring rejects for halves, surviving
    # one level down. Nobody measures five pairs of points and keeps the pair
    # that happened to design the best column; knowing which pair that was
    # requires the answer.
    #
    # It bit one cell. UNIFAC does not read the measurements, so its value is
    # identical across draws (range exactly 0) and the six cells where it is
    # practice do not move. At `spread, k = 2`, where practice is the k-point
    # NRTL fit, the fit varies by up to 5.37 between draws of one system and
    # practice goes 0.0322 -> 0.0711.
    return (
        column.groupby(["k", "placement", *REPLICATE, "system_id"], dropna=False)
        .agg(practice_abs_rel_r_min=("abs_rel_r_min", "median"))
        .reset_index(),
        chosen[["k", "placement", "practice_half", "practice_score"]],
    )


def headline(designs: pd.DataFrame) -> pd.DataFrame:
    """Each proposal against practice, paired per system and seed.

    Paired rather than compared cell-to-cell: practice and the method are
    scored on the **same** systems at the same seed, so a method cannot win by
    being feasible on a different, easier subset. The unpaired column is kept
    beside it, and a gap between the two is selection rather than skill.
    """
    practice, chosen = _practice_column(designs)
    if practice.empty:
        return pd.DataFrame()

    feasible = _expand_draws(_scored(designs))
    feasible["abs_rel_r_min"] = _abs(feasible, PRIMARY)
    is_practice = pd.Series(False, index=feasible.index)
    for method, path in PRACTICE:
        is_practice |= feasible["method"].eq(method) & feasible["path"].eq(path)
    proposals = feasible[~is_practice & ~feasible["method"].isin(FLOOR)]

    merged = proposals.merge(
        practice, on=["k", "placement", *REPLICATE, "system_id"], how="left"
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
        group = group.copy()
        per_seed = per_system.groupby("seed").agg(
            method_median=("abs_rel_r_min", "median"),
            practice_median=("practice_abs_rel_r_min", "median"),
            n_systems=("system_id", "nunique"),
        )
        method_mean = float(per_seed["method_median"].mean())
        practice_mean = float(per_seed["practice_median"].mean())
        # The spread is over replicates, not seeds, and on a system set that
        # does not move between them. See `_replicate_spread`.
        balanced = _balanced(group, CELL)
        per_replicate = balanced.groupby(REPLICATE).agg(
            method_median=("abs_rel_r_min", "median"),
            practice_median=("practice_abs_rel_r_min", "median"),
            n_systems=("system_id", "nunique"),
        )
        scatter = max(
            float(per_replicate["method_median"].std(ddof=1) or 0.0),
            float(per_replicate["practice_median"].std(ddof=1) or 0.0),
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
            # Named for what it varies over. The property-level steps call
            # their honesty column `seed_scatter` because a seed is all they
            # vary; here a replicate is (seed, draw), and calling draw luck a
            # seed would be the wrong word for the larger of the two.
            "replicate_scatter": scatter,
            "clears_replicate_scatter": bool(abs(delta) > scatter) if scatter else False,
            "n_systems_paired": int(per_seed["n_systems"].max()),
            "n_systems_spread": int(per_replicate["n_systems"].max())
            if len(per_replicate) else 0,
            "n_replicates": int(len(per_replicate)),
            "n_designs_unpaired": int(len(unpaired)),
            "n_designs_paired": int(len(group)),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Record which half of practice the cell was measured against, so a reader
    # can see whether UNIFAC or the k-point fit was the one to beat.
    out = out.merge(chosen, on=["k", "placement"], how="left")
    return out.sort_values(["placement", "k", "method", "path"])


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
        clears = group["clears_replicate_scatter"].tolist()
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
    # Scored rather than feasible, like the rest of the accuracy tables: a
    # path whose curve is steep enough to make `R_min = 0` has still priced
    # the interface, and dropping it would compare the two paths on the
    # subset where neither was degenerate. The pairing is on the **stored**
    # draw, which is where the two paths meet; no expansion is needed because
    # a ratio of two paths of the same draw does not weight anything.
    feasible = _scored(designs)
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


#: Drawn in every figure as the line to beat, not as a competitor.
PRACTICE_COLOUR = "#222222"

#: **The ladder draws the common-subset column** (user, 2026-11-27). Every
#: other column is each method's own feasible set, which ran 26 to 33 of the
#: 33 systems depending on method and cell -- so a method that declined the
#: hard mixtures sat lower for declining them. `by_cell` intersects over the
#: methods this figure draws (`COMMON_OVER`); the per-method column stays in
#: the table beside it.
LADDER_VALUE = "rel_r_min_common_mean"
LADDER_ERROR = "rel_r_min_common_std"

#: Measured and tabulated, but not drawn (user, 2026-11-26). Both stay in
#: every table here -- what is dropped is the line, not the row, as
#: `report_balance.py` puts it.
#:
#: `constant` predicts the dataset mean: it is the floor a "win" is read
#: against, and on an error axis it sits above everything else and sets the
#: scale the real methods are then squeezed into. `fb_three` is this
#: project's own toy TFM under the thermodynamic prior; it travels the wrong
#: way on these axes and stretches the range the released models are read in,
#: and it has its own figures in the prior ablations and the
#: continued-pretraining run.
FIGURE_SKIP = ("constant", "fb_three")

#: Not a failure: the curve is steep enough that the vapour leaving the feed
#: already meets the distillate spec, so ``R_min = 0``. Scored as the error it
#: is and excluded from the failure rate. See `_scored` and `feasibility`.
DEGENERATE_REASON = "feed_vapour_meets_distillate_spec"

#: Methods that read no measurement of the target mixture, so they are flat by
#: construction. Drawn dashed and listed last, as `report_balance.py` draws its
#: instruments: a line that cannot move is not a competitor on a k axis.
INSTRUMENTS = ("unifac",)


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from thermotfm.reports import figures

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    return plt, figures


def _save(fig, name: str) -> None:
    fig.savefig(FIGURE_DIR / name, dpi=200, bbox_inches="tight")
    print(f"  figure -> {(FIGURE_DIR / name).relative_to(REPO_ROOT)}")


def _methods_in(frame: pd.DataFrame) -> list[str]:
    """The drawable methods present, in the project's canonical order."""
    from thermotfm.reports import figures

    present = (m for m in frame["method"].unique()
               if m not in FIGURE_SKIP and m != "practice")
    return figures.order_methods(present)


def _method_handles(plt, figures, methods: list[str], *, lw: float = 1.8,
                    ms: float = 5.0) -> list:
    """Legend entries built by hand, in `methods` order.

    Harvested handles come out in drawing order, which a panel missing a
    method quietly reorders; built here, the legend is the same list in every
    panel of every figure in this family.
    """
    handles = []
    for method in methods:
        flat = method in INSTRUMENTS
        handles.append(plt.Line2D(
            [], [], color=figures._color(method), marker=figures._style(method)[1],
            ls=(0, (4, 2)) if flat else "-", lw=lw * (0.75 if flat else 1.0),
            ms=ms, label=figures.method_label(method),
        ))
    return handles


def _bottom_legend(fig, handles, *, y: float = 0.0) -> None:
    """One row under the panels, the form `report_balance.py` settled on.

    `ncol` follows the entry count rather than being typed, so adding or
    dropping a method cannot silently wrap the row.
    """
    fig.legend(handles=handles, frameon=False, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, y))


def _share_k0(frame: pd.DataFrame, placements: list[str]) -> pd.DataFrame:
    """Copy the `k = 0` rung into every placement panel.

    `k = 0` has no shots, so a placement does not apply to it, and
    `predict_process_curves._configurations` emits it **once** -- under
    `spread`, because a name was needed -- rather than once per placement:
    storing the same prediction three times would understate a rung's seed
    scatter. That is right for the tables and wrong for this figure, where it
    leaves the two one-sided panels with no starting point and makes `spread`
    look like it was measured on a ladder one rung longer.

    So the rung is shared at drawing time only, exactly as
    `report_balance.load` shares its rule-free rung. Nothing is recomputed and
    no row is added to a table.
    """
    if frame.empty or 0 not in set(frame["k"]):
        return frame
    at_zero = frame[frame["k"].eq(0)]
    copies = [frame] + [
        at_zero.assign(placement=placement) for placement in placements
        if placement not in set(at_zero["placement"])
    ]
    return pd.concat(copies, ignore_index=True)


def ladder_figure(cells: pd.DataFrame, head: pd.DataFrame, suffix: str) -> None:
    """Design error against k: rows are the two paths, columns the placements.

    The dashed line is **the k-point NRTL fit, not "current practice"** (user,
    2026-11-26). Practice is the better of that and UNIFAC chosen per rung, so
    a single dashed line labelled "practice" switched identity between rungs
    and could not be read against the UNIFAC line drawn in the same panel.
    Both halves are now drawn as themselves: NRTL dashed, UNIFAC as its own
    method line. `s4_vs_practice` is where practice-as-defined is the baseline.
    """
    plt, figures = _setup()

    placements = [p for p in ("spread", "onesided_low", "onesided_high")
                  if p in set(cells["placement"])]
    paths_here = [p for p in ("tfm_direct", "tfm_refit") if p in set(cells["path"])]
    if not placements or not paths_here:
        return

    # The k-point NRTL fit lives under its own method name and path, and is
    # dropped from `paths_here` above, so it is pulled out here rather than
    # drawn as one of the method lines.
    nrtl = cells[cells["method"].eq("practice") & cells["path"].eq("nrtl_k")]
    cells = _share_k0(cells, placements)

    fig, axes = plt.subplots(
        len(paths_here), len(placements),
        figsize=(3.6 * len(placements) + 1.6, 3.1 * len(paths_here)),
        sharey=True, sharex=True, squeeze=False,
    )
    methods = _methods_in(cells)
    drew_nrtl = False
    for row, path in enumerate(paths_here):
        for col, placement in enumerate(placements):
            ax = axes[row][col]
            here = cells[cells["placement"].eq(placement) & cells["path"].eq(path)]
            for method in methods:
                group = here[here["method"].eq(method)].sort_values("k")
                if group.empty:
                    continue
                flat = method in INSTRUMENTS
                ax.errorbar(
                    group["k"], group[LADDER_VALUE], yerr=group[LADDER_ERROR],
                    marker=figures._style(method)[1], markersize=4.5,
                    linewidth=1.3 if flat else 1.8, capsize=2,
                    ls=(0, (4, 2)) if flat else "-",
                    alpha=0.75 if flat else 1.0,
                    color=figures._color(method),
                )
            here_nrtl = nrtl[nrtl["placement"].eq(placement)].sort_values("k")
            if len(here_nrtl):
                ax.errorbar(
                    here_nrtl["k"], here_nrtl[LADDER_VALUE],
                    yerr=here_nrtl[LADDER_ERROR], ls="--", marker="X",
                    markersize=5, color=PRACTICE_COLOUR, lw=2, capsize=2,
                    zorder=4,
                )
                drew_nrtl = True
            ax.set_yscale("log")
            ax.set_xticks(sorted(cells["k"].unique()))
            ax.grid(axis="y", color="#e8e8e8", lw=0.6)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(placement.replace("_", " "), fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{path.replace('tfm_', '')}\n"
                              r"$|\Delta R_{min}|/R_{min}$", fontsize=10)


    handles = _method_handles(plt, figures, methods)
    if drew_nrtl:
        handles.append(plt.Line2D([], [], color=PRACTICE_COLOUR, ls="--", lw=2,
                                  marker="X", ms=5,
                                  label=figures.method_label("nrtl_fit_target")))
    fig.suptitle("Design error against the number of measurements\n"
                 "the two baselines are drawn as themselves: NRTL fitted to "
                 "the k points (dashed) and UNIFAC, which reads none",
                 fontsize=12)
    # The strip under the panels holds two things, so they are placed rather
    # than left to default: the shared x label first -- three per-panel copies
    # collided -- and the legend below it.
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.supxlabel("measurements on the target mixture, k", fontsize=10, y=0.085)
    notes = []
    if 0 in set(cells["k"]) and len(placements) > 1:
        # Said on the page rather than left to be inferred: three identical
        # points at k = 0 otherwise read as three measurements that agreed.
        notes.append("k = 0 has no measurements to place, so the three panels "
                     "share one rung there")
    if "n_systems_common" in cells:
        n = cells["n_systems_common"].dropna()
        if len(n):
            lo, hi = int(n.min()), int(n.max())
            span = f"{lo}" if lo == hi else f"{lo}-{hi}"
            notes.append(
                f"every point is the same {span} mixtures, scored by all of "
                "these methods at that rung"
            )
    if notes:
        fig.text(0.5, 0.125, ";  ".join(notes), ha="center", fontsize=8.5,
                 color="#555555")
    _bottom_legend(fig, handles, y=0.0)
    _save(fig, f"s4_ladder_{suffix}.png")


def versus_practice_figure(head: pd.DataFrame, suffix: str) -> None:
    """Every cell's margin over practice, with the replicate scatter it must clear."""
    plt, figures = _setup()
    if head.empty:
        return

    paths_here = [p for p in ("tfm_direct", "tfm_refit") if p in set(head["path"])]
    cells = (
        head[["placement", "k", "practice_half"]].drop_duplicates()
        .sort_values(["placement", "k"], ascending=[True, False])
    )
    # **Each row names the baseline it was measured against.** Practice is the
    # better of its two halves chosen per rung, so the zero of this axis is
    # UNIFAC on six rows and the k-point NRTL fit on one -- and without that
    # on the page, the one row where it switches reads as every method
    # behaving oddly at that rung. It is most visible in UNIFAC, which is
    # *inside* practice on the other six rows and so sits at +0.002 there and
    # at +0.026 here, with its own error identical (0.0916) at all seven.
    half_name = {"unifac/tfm_refit": "vs UNIFAC",
                 "practice/nrtl_k": "vs NRTL fit"}
    labels = [
        # `k = 0` is stored under `spread` because the generator needed a
        # name for it, not because it was placed there; see `_share_k0`.
        ("all placements  k=0" if int(r.k) == 0
         else f"{r.placement.replace('_', ' ')}  k={int(r.k)}")
        + "   " + half_name.get(r.practice_half, str(r.practice_half))
        for r in cells.itertuples()
    ]
    index = {(r.placement, r.k): i for i, r in enumerate(cells.itertuples())}
    switches = cells["practice_half"].nunique() > 1

    fig, axes = plt.subplots(1, len(paths_here),
                             figsize=(5.4 * len(paths_here) + 1.4, 4.4),
                             sharey=True, squeeze=False)
    methods = _methods_in(head)
    for col, path in enumerate(paths_here):
        ax = axes[0][col]
        here = head[head["path"].eq(path)]
        # The same offsets in both panels, so a method sits at one height
        # whichever panel a reader is in -- `refit` has one method fewer.
        offsets = dict(zip(methods, np.linspace(-0.3, 0.3, max(len(methods), 1)),
                           strict=True))
        for method in methods:
            rows = here[here["method"].eq(method)]
            if rows.empty:
                continue
            ys = [index[(r.placement, r.k)] + offsets[method]
                  for r in rows.itertuples()]
            ax.errorbar(
                rows["delta"], ys, xerr=rows["replicate_scatter"],
                fmt=figures._style(method)[1],
                markersize=5, capsize=2, lw=1.2,
                color=figures._color(method),
            )
        ax.axvline(0.0, color=PRACTICE_COLOUR, lw=1.8)
        ax.axvspan(ax.get_xlim()[0], 0.0, color="#1baf7a", alpha=0.07)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.5)
        # A blank row above the first cell, so the "better than practice" note
        # has somewhere to sit: at k = 0 UNIFAC's marker is on the zero line,
        # which is exactly where the note would otherwise be written.
        ax.set_ylim(len(labels) - 0.5, -1.1)
        # Both terms are errors against the measured reference, and the axis
        # says so (user, 2026-11-26). Practice sitting at this axis's zero
        # reads as practice being the right answer; it is not. The reference
        # is the model-free x-y curve fitted to the measurements
        # (`process.reference`), every method here is scored against it, and
        # UNIFAC's own error against it is 9.2% at the median -- 3.1x the
        # reference's own bootstrap spread, so `s4_by_cell` marks it
        # `indistinguishable_from_reference` False.
        ax.set_xlabel(
            r"$|\Delta R_{min}|/R_{min}$  minus practice's"
            "\nboth are errors against the measured reference, not against "
            "practice",
            fontsize=10,
        )
        ax.set_title(path.replace("tfm_", ""), fontsize=11)
        ax.grid(axis="x", color="#e8e8e8", lw=0.6)
        ax.set_axisbelow(True)
    # Top-left: the only corner with neither data nor tick labels in it.
    axes[0][0].text(0.02, 0.97, "← better than practice",
                    transform=axes[0][0].transAxes, fontsize=9,
                    color="#0d7a52", va="top")

    fig.suptitle("Margin over current practice, with the replicate scatter it must clear"
                 + ("\nthe baseline is the better half at each rung, and each "
                    "row says which half that was" if switches else ""),
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    _bottom_legend(fig, _method_handles(plt, figures, methods), y=0.0)
    _save(fig, f"s4_vs_practice_{suffix}.png")


def refit_figure(pairs: pd.DataFrame, suffix: str) -> None:
    """Refitting a prediction to NRTL, against using it directly."""
    plt, figures = _setup()
    if pairs.empty:
        return

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    methods = _methods_in(pairs)
    for method in methods:
        group = pairs[pairs["method"].eq(method)]
        if group.empty:
            continue
        ax.scatter(group["direct_median"], group["refit_median"],
                   s=38, marker=figures._style(method)[1],
                   color=figures._color(method), alpha=0.85,
                   edgecolor="white", linewidth=0.6,
                   label=figures.method_label(method))
    lo = float(min(pairs["direct_median"].min(), pairs["refit_median"].min())) * 0.8
    hi = float(max(pairs["direct_median"].max(), pairs["refit_median"].max())) * 1.2
    ax.plot([lo, hi], [lo, hi], "-", color=PRACTICE_COLOUR, lw=1.2)
    ax.fill_between([lo, hi], [lo, hi], hi, color="#e34948", alpha=0.06)
    ax.text(0.04, 0.95, "refitting to NRTL makes it worse",
            transform=ax.transAxes, fontsize=9, color="#a8322f", va="top")
    ax.text(0.45, 0.06, "refitting helps", transform=ax.transAxes,
            fontsize=9, color="#0d7a52")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"used directly:  $|\Delta R_{min}|/R_{min}$")
    ax.set_ylabel(r"refitted to NRTL:  $|\Delta R_{min}|/R_{min}$")
    ax.set_title("What the simulator interface costs\n"
                 "one point per method, rung and placement; paired on the same "
                 "prediction", fontsize=11)
    ax.grid(color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, f"s4_refit_vs_direct_{suffix}.png")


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
        ladder_figure(cells, head, suffix)
        versus_practice_figure(head, suffix)
        refit_figure(tables.get(f"s4_refit_vs_direct_{suffix}.csv", pd.DataFrame()),
                     suffix)

    if not head.empty:
        print("\nwins over practice, counting only those that clear the seed scatter:")
        won = head[head["beats_practice"] & head["clears_replicate_scatter"]]
        total = len(head)
        print(f"  {len(won)} of {total} cells")
        for (method, pth), g in head.groupby(["method", "path"], sort=True):
            clean = int((g["beats_practice"] & g["clears_replicate_scatter"]).sum())
            print(f"    {method:16s} {pth:11s} {clean:2d} of {len(g):2d}")


if __name__ == "__main__":
    main()
