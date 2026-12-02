"""Reducing many designs to one number, and to the uncertainty around it.

Step 4 produces a design for every (system, method, path, k, placement, seed,
draw). Step 5 simulates the ones that stepped a column. Turning that into a
statement about a *method* means two reductions, and the order of them is the
whole difficulty -- three of the errors CLAUDE.md records came from getting it
wrong, and all three were the same mistake: a flat mean over rows where the
rows are not exchangeable.

The order used everywhere here:

1. **Within a system**, over its replicates. A system contributes as many
   designs as it has draws, and that count varies -- a one-sided placement can
   collapse two shots onto the same measurement, an infeasible configuration
   contributes none. Reducing here first is what stops a system that happened
   to succeed often from outvoting one that did not.
2. **Across systems**, over the per-system values from (1).

A *replicate* is one (seed, requested draw). Both are luck a practitioner is
subject to: which other mixtures were in the context, and which measurements
were taken. At k of 1 or 2 the draw is much the larger of the two.

## The uncertainty this module reports, and the one it does not

:func:`shot_band` reports **shot luck**: the p10-p90 width of a metric over
one system's replicates, then the median of that width over systems (user,
2026-11-29). It answers *"I will measure k points; how much does my design
depend on which ones I happen to get?"* -- the risk the practitioner actually
carries.

:func:`system_band` reports the other source: how much the metric varies
**between mixtures**. It answers *"my mixture is not the median mixture; how
different could the answer be?"*

**Both are drawn, as two tiers of one bar** (user, 2026-11-30). The plotted
central value is a median over systems, so its uncertainty has both sources,
and reporting only the first produced a visible absurdity: UNIFAC reads no
measurement, so its shot band is exactly zero, and a zero-length bar read as
"no uncertainty" for a method whose error spans a factor of 30 across the
five quick-check mixtures (0.0063 to 0.1907).

**What makes pooling across mixtures legitimate** is that every metric is
already measured against its own mixture's reference -- the reflux and the
duty as fractions of the reference value, the purity as the gap to the
reference design's own simulated column. The numbers being pooled are on one
scale by construction.

Two caveats the figure cannot carry, and the per-mixture companion
(``report_process_viability.by_system``) exists for:

* the spread between mixtures is largely **common mode**, since every method
  faces the same ones -- pairing by mixture roughly halves it, 0.177 to
  0.105 for TabICL on one cell -- so two methods are not distinguishable
  merely because their thin bars overlap;
* a band cannot summarise a sign change, and there is one: on those five
  mixtures the ranking of TabICL against UNIFAC reverses, 0.252 against
  0.043 on methyl acetate + methanol and 0.106 against 0.191 on water +
  2-methoxyethanol.

The two tiers stay separate rather than being added, because they answer
different questions: one shrinks if you choose your measurements better, the
other does not shrink at all -- your mixture is the one you have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: One replicate: a seed and a **requested** draw. The draw must be the
#: requested one rather than the stored one -- see :func:`expand_draws`.
REPLICATE = ["seed", "draw_requested"]

#: The band's percentiles. 10-90 rather than min-max because the tail of a
#: shot distribution is one unlucky pair of measurements, and rather than a
#: standard deviation because these distributions are skewed: a reflux error
#: is bounded below by zero and not above.
LOW, HIGH = 0.10, 0.90


def expand_draws(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per **requested** draw, from the deduplicated stored rows.

    ``predict_process_curves`` drops a draw that lands on the same
    measurements as an earlier one in the same seed, and
    ``score_process_designs`` records in ``draws_represented`` how many
    requested draws each stored row therefore stands for. Without this
    expansion every statistic below is taken over *distinct shot sets* rather
    than over the distribution a practitioner samples from, and the collapse
    is worst exactly where a system was measured sparsely near the target
    composition -- 38.5% of requested draws in the ``process_s4`` run.

    It matters most for :func:`shot_band`, whose entire subject is that
    distribution.
    """
    if "draws_represented" not in frame:
        raise KeyError(
            "the designs table has no `draws_represented` column; rescore "
            "with `experiments/score_process_designs.py --overwrite` so the "
            "draw weights deduplication removed can be restored"
        )
    out = frame.copy()
    out["draw_requested"] = out["draws_represented"].astype(str).str.split(",")
    out = out.explode("draw_requested", ignore_index=True)
    out["draw_requested"] = out["draw_requested"].astype(int)
    return out


def balanced(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Rows restricted to systems scored in **every** replicate of their cell.

    A band over replicates is only a band if the replicates exist. A system
    present in 2 of 15 replicates has a p10-p90 that reports how few designs
    it produced, not how much they varied -- and it is the hard systems that
    go missing, so the bias runs toward reporting the difficult mixtures as
    stable.

    Costs 2 to 8 of the 33 systems per cell on the ``process_s4`` run. The
    central value keeps all of them; only the band is restricted, and
    ``n_systems_band`` records the difference.
    """
    if frame.empty:
        return frame
    replicates = (
        frame.groupby(keys, dropna=False)[REPLICATE]
        .apply(lambda f: f.drop_duplicates().shape[0])
        .rename("n_replicates")
    )
    seen = (
        frame.groupby([*keys, "system_id"], dropna=False)[REPLICATE]
        .apply(lambda f: f.drop_duplicates().shape[0])
        .rename("seen")
        .reset_index()
        .merge(replicates.reset_index(), on=keys, how="left")
    )
    keep = seen[seen["seen"] >= seen["n_replicates"]][[*keys, "system_id"]]
    return frame.merge(keep, on=[*keys, "system_id"], how="inner")


def per_system(frame: pd.DataFrame, keys: list[str],
               columns: dict[str, str]) -> pd.DataFrame:
    """Reduction (1): one row per (cell, system), median over its replicates.

    ``columns`` maps output name to source column. Runs on draw-expanded
    rows, so the median inside a system is over the draws that were requested
    rather than over the distinct shot sets deduplication left behind.
    """
    return (
        frame.groupby([*keys, "system_id"], dropna=False)
        .agg(**{out: (src, "median") for out, src in columns.items()})
        .reset_index()
    )


def central(frame: pd.DataFrame, keys: list[str], column: str) -> pd.DataFrame:
    """Reduction (2): the median over systems of each system's own median.

    Both levels are medians. A mean at either would be carried by one mixture
    whose reflux error is a factor of ten rather than a factor of two, and
    those exist in this set -- a misplaced azeotrope has no bounded error.
    """
    systems = per_system(frame, keys, {"value": column})
    return (
        systems.groupby(keys, dropna=False)
        .agg(**{column: ("value", "median"),
                "n_systems": ("system_id", "nunique")})
        .reset_index()
    )


def shot_band(frame: pd.DataFrame, keys: list[str], column: str,
              *, prefix: str | None = None) -> pd.DataFrame:
    """The shot-luck band: p10-p90 **within** a system, median over systems.

    Five columns come out:

    ``<col>_shot_low`` / ``<col>_shot_high``
        The median over systems of the within-system p10, and of the
        within-system p90. **These are what a figure should draw**, because
        each endpoint is itself a statistic: *"the 10th percentile a typical
        mixture reaches"*. They also bracket the central value by
        construction -- within a system p10 <= median <= p90, and a median
        over systems preserves that ordering -- so the bar can never fail to
        contain the point it is drawn on.
    ``<col>_shot_band``
        Their difference, the one number a table can carry. *"How much my
        answer moves depending on which k points I happen to measure."*
    ``<col>_shot_band_p90``
        The same width at the 90th percentile over systems, so that one
        mixture where shot luck dominates cannot hide behind the median.
    ``n_systems_band``
        How many systems the band rests on, which is at most
        ``n_systems`` and is smaller wherever :func:`balanced` dropped one.

    **Why the endpoints and not the width** (changed 2026-11-29). The first
    version returned only the width, and the figure drew the central value
    plus and minus half of it. That bar's endpoints were not quantiles of
    anything -- the centre is a median of medians and the half-width is half
    a median of ranges, two different reductions -- and on a skewed quantity
    like a reflux error, which is bounded below by zero and not above, it
    put the lower whisker in a place nothing had been measured.

    A method that reads no measurement -- UNIFAC -- has ``low == high`` here
    and a width of exactly zero, and that is the correct answer rather than
    a missing one.
    """
    name = prefix or column
    out_columns = [*keys, f"{name}_shot_low", f"{name}_shot_high",
                   f"{name}_shot_band", f"{name}_shot_band_p90",
                   "n_systems_band"]
    kept = balanced(frame, keys)
    if kept.empty:
        return pd.DataFrame(columns=out_columns)
    per_system_quantiles = (
        kept.groupby([*keys, "system_id"], dropna=False)
        .agg(low=(column, lambda v: v.quantile(LOW)),
             high=(column, lambda v: v.quantile(HIGH)))
        .reset_index()
    )
    per_system_quantiles["width"] = (
        per_system_quantiles["high"] - per_system_quantiles["low"])
    return (
        per_system_quantiles.groupby(keys, dropna=False)
        .agg(**{f"{name}_shot_low": ("low", "median"),
                f"{name}_shot_high": ("high", "median"),
                f"{name}_shot_band": ("width", "median"),
                f"{name}_shot_band_p90": ("width", lambda v: v.quantile(HIGH)),
                "n_systems_band": ("system_id", "nunique")})
        .reset_index()
    )


def system_band(frame: pd.DataFrame, keys: list[str], column: str,
                *, prefix: str | None = None) -> pd.DataFrame:
    """The between-mixture band: p10-p90 of the per-system values.

    Reduction (1) first, so each mixture contributes one number however many
    designs it produced; then the 10th and 90th percentiles **across**
    mixtures. The result brackets :func:`central`'s median by construction.

    This is the spread a practitioner faces for a reason they cannot control
    by measuring more carefully -- their mixture is the one they have. It is
    also the one that does not shrink as ``k`` grows, except where the extra
    measurements make the hard mixtures less hard.

    Unlike :func:`shot_band` it is **not** restricted to balanced systems: a
    system scored in only some replicates still has a per-system median, and
    dropping it here would narrow the across-mixture spread by removing
    exactly the mixtures that were hard enough to fail somewhere.
    """
    name = prefix or column
    out_columns = [*keys, f"{name}_system_low", f"{name}_system_high",
                   f"{name}_system_band"]
    if frame.empty:
        return pd.DataFrame(columns=out_columns)
    systems = per_system(frame, keys, {"value": column})
    out = (
        systems.groupby(keys, dropna=False)
        .agg(**{f"{name}_system_low": ("value", lambda v: v.quantile(LOW)),
                f"{name}_system_high": ("value", lambda v: v.quantile(HIGH))})
        .reset_index()
    )
    out[f"{name}_system_band"] = (
        out[f"{name}_system_high"] - out[f"{name}_system_low"])
    return out


def pass_rate(frame: pd.DataFrame, keys: list[str], column: str,
              tolerance: str | float, *, name: str) -> pd.DataFrame:
    """Fraction of designs whose metric sits inside the reference's own band.

    **The absolute standard**, and the reason this pipeline can answer "is it
    usable" rather than only "is it better". ``tolerance`` is either a number
    or the name of a per-system column -- the reference's bootstrap spread,
    say, which differs by a factor of a hundred across the set.

    Counted over designs rather than over systems, because the question is
    how often a design a practitioner builds would be indistinguishable from
    one built on the right answer, and each design is one such attempt.
    """
    if frame.empty:
        return pd.DataFrame(columns=[*keys, name, f"{name}_n"])
    limit = (frame[tolerance] if isinstance(tolerance, str)
             else pd.Series(tolerance, index=frame.index))
    inside = frame[column].abs() <= limit.abs()
    scored = frame.assign(_inside=inside.where(frame[column].notna()))
    return (
        scored.groupby(keys, dropna=False)
        .agg(**{name: ("_inside", "mean"), f"{name}_n": ("_inside", "count")})
        .reset_index()
    )


def duty_ratio_from_reflux(r_min: pd.Series, ref_r_min: pd.Series,
                           reflux_factor: float) -> pd.Series:
    """Reboiler duty relative to the reference design, without a simulator.

    The separation spec fixes the distillate flow, so the reboiler boils
    ``V' = (R + 1) D`` and duty is affine in the reflux ratio. Measured
    against ``MultiStageEquilibrium`` on the 735 designs of one mixture, this
    reproduces the simulated duty ratio to a median 3.8e-04 and a worst
    3.3e-02.

    It is kept as a **check on** the simulated duty rather than a replacement
    for it: the report computes both and refuses on a disagreement it cannot
    explain. Where step 5 has not run, it is also the only duty available.
    """
    return (reflux_factor * r_min + 1.0) / (reflux_factor * ref_r_min + 1.0)


def resolution(designs: pd.DataFrame, reflux_factor: float,
               purity_resolution: float) -> pd.DataFrame:
    """Per-system bands inside which a design is indistinguishable from the reference.

    Every metric needs one, or "the error is 4%" has no reading. All three
    come from something already measured rather than chosen here:

    ``rel_r_min_resolution``
        ``boot_r_min_sd / ref_r_min`` -- the reference design's own
        bootstrap spread over the measurements it was built from, as a
        fraction. Median 1.5% over the set, but it ranges over two orders of
        magnitude, which is why it is per system.
    ``duty_resolution``
        The same spread carried through the affine duty relation, so the two
        bands are the same statement in two units.
    ``purity_resolution``
        Constant: the median absolute shortfall of the reference designs
        themselves when simulated (``mesh_profile.csv``), which is the
        constant-molar-overflow artefact and not a method's error.
    """
    out = designs[["system_id"]].drop_duplicates().copy()
    per_system_reference = (
        designs.groupby("system_id")[["ref_r_min", "boot_r_min_sd"]]
        .first()
    )
    out = out.merge(per_system_reference, on="system_id", how="left")
    out["rel_r_min_resolution"] = out["boot_r_min_sd"] / out["ref_r_min"]
    # The duty band is the reflux band seen through `duty_ratio_from_reflux`:
    # a reference reflux of R_ref +/- sd gives a duty ratio of 1 +/- this.
    out["duty_resolution"] = (
        reflux_factor * out["boot_r_min_sd"]
        / (reflux_factor * out["ref_r_min"] + 1.0)
    )
    out["purity_resolution"] = float(purity_resolution)
    return out.replace({np.inf: np.nan, -np.inf: np.nan})
