"""McCabe-Thiele design on an x-y curve, with nothing else in it.

Memo section 6b hands the design to BioSTEAM's ``BinaryDistillation``, and
:mod:`thermotfm.process.column` does that. This module is the part BioSTEAM
cannot do: **design straight from a curve**.

That matters because the reference in step 3 is *model-free* -- a smoothed fit
to the measured ``(x1, y1)`` points. A simulator needs a thermodynamic package,
and an x-y curve does not determine one: the measured curve fixes the ratio
``gamma1/gamma2`` through the relative volatility and says nothing about either
coefficient alone. So the reference design cannot go through BioSTEAM, and
comparing a curve-designed reference against a BioSTEAM-designed method would
compare two algorithms rather than two thermodynamics.

The way out is to run **both** algorithms on the same NRTL parameters and check
they agree, which ``experiments/check_design_agreement.py`` does. Then the
reference may use this one and the methods may use BioSTEAM.

Assumptions, which are McCabe-Thiele's and are stated because they bound the
claim: constant molar overflow, a binary mixture, a saturated-liquid feed
(``q = 1``, so the feed line is vertical), and a total trays count that
includes the reboiler. BioSTEAM's shortcut column makes the same ones.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "BIOSTEAM_STAGE_SEED",
    "MAX_STAGES",
    "TANGENT_PINCH_TOL",
    "ColumnDesign",
    "azeotropes",
    "check_staircase",
    "design_column",
    "minimum_reflux",
    "operating_lines",
    "staircase",
]

#: Stage-stepping gives up here. A column needing more stages than this is not
#: a design, it is a pinch that the reflux ratio failed to clear, and reporting
#: "infeasible" is more honest than reporting 500 trays.
MAX_STAGES = 200

#: BioSTEAM seeds its staircase with the reboiler already on the diagonal at
#: ``x_bot`` and counts that seed in ``Theoretical stages``; this construction
#: steps from the top and counts equilibrium stages. The two therefore differ
#: by exactly one, verified as a **constant** offset on 157 of the 158 systems
#: where both designs succeed, the exception being one system clamped by
#: BioSTEAM's own reflux floor.
#:
#: The offset is added here rather than corrected downstream, because the
#: reference design in step 3 must use this construction (a model-free x-y
#: curve cannot be handed to a simulator) while the method designs go through
#: BioSTEAM. A one-stage convention difference between the two would otherwise
#: appear as a systematic stage error in every method, in the same direction,
#: for every system.
BIOSTEAM_STAGE_SEED = 1

#: How far the tangent-pinch minimum may exceed the q-line minimum before the
#: curve is flagged as S-shaped. Well below any reflux difference that would
#: change a stage count.
TANGENT_PINCH_TOL = 1.0e-3

#: Grid the curve is scanned on for pinches and azeotropes. Finer than the 201
#: points the dense-grid consistency metrics use, because a tangent pinch is a
#: maximum of a ratio and is easy to step over.
_SCAN = 2001


def azeotropes(y1_of: Callable[[np.ndarray], np.ndarray]) -> list[float]:
    """Interior compositions where ``y1 = x1``.

    An azeotrope is a wall: no distillation at this pressure can cross it, so
    this is what makes a design feasible or not, and its location is the
    ``delta x1`` the memo asks for in place of S3.6d's boolean.
    """
    x = np.linspace(0.0, 1.0, _SCAN)
    gap = np.asarray(y1_of(x), dtype=float) - x
    interior = (x > 0.0) & (x < 1.0)

    found: list[float] = []
    # A root sitting exactly on a grid point has ``gap == 0`` there, so the
    # product test below never sees a sign change across it. An earlier version
    # tested ``sign(gap[:-1]) * sign(gap[1:]) < 0`` and missed an azeotrope at
    # x = 0.7 for precisely that reason -- 0.7 is a grid point.
    found.extend(float(v) for v in x[interior & (gap == 0.0)])

    straddles = np.flatnonzero(gap[:-1] * gap[1:] < 0.0)
    for i in straddles:
        if x[i] <= 0.0 or x[i + 1] >= 1.0:
            continue
        try:
            found.append(
                float(brentq(lambda v: float(y1_of(np.array([v]))[0]) - v, x[i], x[i + 1]))
            )
        except ValueError:
            continue

    # Deduplicate: a root on a grid point can also be picked up by a
    # neighbouring bracket once the solver nudges it.
    unique: list[float] = []
    for root in sorted(found):
        if not unique or root - unique[-1] > 1e-6:
            unique.append(root)
    return unique


def minimum_reflux(
    y1_of: Callable[[np.ndarray], np.ndarray],
    *,
    z_feed: float,
    x_distillate: float,
) -> tuple[float, float, str | None]:
    """``(R_min, R_min_tangent, reason)`` for a saturated-liquid feed.

    **The first is the q-line construction** -- the rectifying line through
    ``(x_D, x_D)`` and the point where the feed line meets the equilibrium
    curve. With ``q = 1`` the feed line is vertical, so that point is
    ``(z_F, y(z_F))`` and

        R_min = (x_D - y*) / (y* - z_F).

    This is what BioSTEAM computes (``distillation.py``, ``Rmin_intersection``),
    and matching it on purpose is what makes a reference designed here
    comparable with a method designed there.

    **The second is the tangent pinch**, the steepest the rectifying line may
    be anywhere in ``[z_F, x_D]`` without crossing the curve. For an S-shaped
    curve this can exceed the q-line value, and where it does the q-line
    ``R_min`` is optimistic: the column pinches before reaching the spec. It is
    reported rather than substituted, because substituting it would silently
    stop reproducing BioSTEAM.

    An earlier version scanned from ``x_B`` instead of ``z_F`` and returned
    38.1 against BioSTEAM's 1.13 on benzene-toluene: below the feed the
    stripping line governs, and ``(y - x)`` there goes to zero at the bottoms
    spec, so the ratio diverges for reasons that have nothing to do with reflux.
    """
    y_star = float(np.asarray(y1_of(np.array([z_feed])), dtype=float)[0])
    # Three distinct conditions, kept apart because they mean different things
    # and an earlier version returned the same "no finite minimum reflux" for
    # all three. Only the first is a broken curve.
    if not np.isfinite(y_star):
        return float("inf"), float("inf"), "curve_undefined_at_feed"
    if y_star <= z_feed:
        # The light key does not enrich in the vapour at the feed: either an
        # azeotrope sits at or below the feed, or the light key is the wrong
        # component. No reflux can separate in this direction.
        return float("inf"), float("inf"), "no_enrichment_at_feed"
    if y_star >= x_distillate:
        # The vapour leaving the feed already meets the distillate spec, so the
        # rectifying pinch is not binding and R_min is zero. No stage count is
        # reported -- a zero-reflux column is a flash, and its stages would not
        # be comparable with the rest -- but **`R_min = 0` is a prediction, not
        # a missing value**, and `design_column` carries it out so the scorer
        # can charge it as the error it is. A method that says a separation
        # needs no reflux where the reference needs some is 100% under, and
        # dropping the row hid that in the feasibility column instead.
        return 0.0, 0.0, "feed_vapour_meets_distillate_spec"
    q_line = (x_distillate - y_star) / (y_star - z_feed)

    x = np.linspace(z_feed, x_distillate, _SCAN)
    y = np.asarray(y1_of(x), dtype=float)
    usable = (y > x + 1e-12) & (y < x_distillate - 1e-12) & np.isfinite(y)
    tangent = (
        float(np.max((x_distillate - y[usable]) / (y[usable] - x[usable])))
        if usable.any()
        else float("inf")
    )
    return float(q_line), tangent, None


@dataclass(frozen=True)
class ColumnDesign:
    """What a McCabe-Thiele construction reports.

    Attributes:
        n_stages: theoretical stages **in BioSTEAM's convention** -- the
            equilibrium stages plus its reboiler seed
            (:data:`BIOSTEAM_STAGE_SEED`), so this field is directly
            comparable with ``design_results["Theoretical stages"]``.
        n_equilibrium_steps: the raw count of equilibrium stages stepped off
            here, without that seed. Carried so the convention stays visible
            instead of being folded invisibly into ``n_stages``.
        n_stages_fractional: the same count with the last stage prorated, so
            stage error is a continuous metric rather than a step function.
            Ours, not BioSTEAM's, and labelled separately for that reason.
        feed_stage: stage, counted from the top, where the composition crosses
            the feed. BioSTEAM's "Theoretical feed stage".
        r_min: minimum reflux ratio, from the q-line construction. Present
            on an infeasible design only when the failure itself fixed it --
            see `feed_vapour_meets_distillate_spec` in :func:`minimum_reflux`.
        r_min_tangent: the tangent-pinch minimum over the rectifying section.
            Equal to ``r_min`` for a well-behaved curve and larger where the
            curve is S-shaped.
        tangent_pinched: whether ``r_min_tangent`` exceeds ``r_min`` by more
            than :data:`TANGENT_PINCH_TOL`. The design is still reported, with
            this flag, so the count of such systems is a result rather than a
            silent difference between the two algorithms.
        reflux: operating reflux, ``reflux_factor * r_min``.
        feasible: whether the construction reached the bottoms spec at all.
        reason: why not, when it did not.
        x_azeotrope: interior ``y1 = x1`` crossings of this curve. Empty for a
            zeotropic one.
    """

    n_stages: int | None
    n_equilibrium_steps: int | None
    n_stages_fractional: float | None
    feed_stage: int | None
    r_min: float | None
    r_min_tangent: float | None
    tangent_pinched: bool
    reflux: float | None
    feasible: bool
    reason: str | None
    x_azeotrope: tuple[float, ...]


def _equilibrium_x(y1_of: Callable[[np.ndarray], np.ndarray], y: float,
                   lo: float, hi: float) -> float | None:
    """Invert the curve: the liquid in equilibrium with vapour ``y``."""
    def residual(v: float) -> float:
        return float(y1_of(np.array([v]))[0]) - y

    f_lo, f_hi = residual(lo), residual(hi)
    if f_lo * f_hi > 0.0:
        return None
    return float(brentq(residual, lo, hi, xtol=1e-12))


def design_column(
    y1_of: Callable[[np.ndarray], np.ndarray],
    *,
    z_feed: float,
    x_distillate: float,
    x_bottoms: float,
    reflux_factor: float,
) -> ColumnDesign:
    """Step off stages between the two operating lines.

    Compositions are **light-key mole fractions**: the caller has already
    decided which component rises (:mod:`thermotfm.process.spec`), and ``y1_of``
    must be the curve for that component.
    """
    found = tuple(azeotropes(y1_of))

    def fail(reason: str, *, r_min: float | None = None,
             r_min_tangent: float | None = None) -> ColumnDesign:
        """No design. `r_min` is carried when the failure still determines it.

        `feasible` stays False either way -- nothing downstream may count
        stages for these -- but a reflux the construction *did* compute is a
        number the scorer can use, and withholding it would silently remove
        the row from the accuracy comparison.
        """
        return ColumnDesign(None, None, None, None, r_min, r_min_tangent,
                            False, None, False, reason, found)

    if not x_bottoms < z_feed < x_distillate:
        return fail("spec_not_ordered")
    # An azeotrope strictly inside the required span cannot be crossed at this
    # pressure, whatever the reflux. This is the failure the memo wants counted
    # rather than dropped: a method that misplaces the azeotrope fails here.
    if any(x_bottoms < a < x_distillate for a in found):
        return fail("azeotrope_inside_spec")

    r_min, r_min_tangent, reflux_reason = minimum_reflux(
        y1_of, z_feed=z_feed, x_distillate=x_distillate
    )
    if reflux_reason is not None:
        # `feed_vapour_meets_distillate_spec` is the one failure with a
        # determinate reflux: the construction found R_min = 0 rather than
        # failing to find it. The other two mean the curve gave no answer.
        determinate = reflux_reason == "feed_vapour_meets_distillate_spec"
        return fail(
            reflux_reason,
            r_min=r_min if determinate else None,
            r_min_tangent=r_min_tangent if determinate else None,
        )
    if not np.isfinite(r_min) or r_min <= 0.0:
        return fail("no_finite_minimum_reflux")
    reflux = float(reflux_factor) * r_min
    pinched = bool(np.isfinite(r_min_tangent) and r_min_tangent > r_min + TANGENT_PINCH_TOL)

    # Rectifying line through (x_D, x_D); stripping line through (x_B, x_B) and
    # the rectifying line at x = z_F, which is where a saturated-liquid feed
    # puts the intersection.
    slope_r = reflux / (reflux + 1.0)
    intercept_r = x_distillate / (reflux + 1.0)
    y_feed = slope_r * z_feed + intercept_r
    if y_feed <= z_feed:
        return fail("operating_line_below_diagonal")
    slope_s = (y_feed - x_bottoms) / (z_feed - x_bottoms)
    intercept_s = x_bottoms - slope_s * x_bottoms

    # Stepping tracks the **vapour** composition on the operating lines and
    # inverts the curve for the liquid in equilibrium with it. Starting at the
    # diagonal point (x_D, x_D) is the total-condenser convention: the first
    # equilibrium step is the top tray.
    y = float(x_distillate)
    x_previous = float(x_distillate)
    stages = 0
    feed_stage: int | None = None
    while stages < MAX_STAGES:
        x_stage = _equilibrium_x(y1_of, y, 0.0, y)
        if x_stage is None or x_stage >= x_previous - 1e-12:
            return fail("stepping_pinched")
        stages += 1

        if x_stage <= x_bottoms:
            # Prorate the final stage, so a stage error is continuous. The
            # interpolation is in log composition, where stages are evenly
            # spaced at a constant relative volatility.
            span = np.log(x_previous / x_bottoms)
            step = np.log(x_previous / x_stage)
            fraction = float(np.clip(span / step, 0.0, 1.0)) if step > 0.0 else 1.0
            return ColumnDesign(
                n_stages=stages + BIOSTEAM_STAGE_SEED,
                n_equilibrium_steps=stages,
                n_stages_fractional=float(stages - 1 + fraction + BIOSTEAM_STAGE_SEED),
                feed_stage=feed_stage if feed_stage is not None else stages,
                r_min=r_min,
                r_min_tangent=r_min_tangent,
                tangent_pinched=pinched,
                reflux=reflux,
                feasible=True,
                reason=None,
                x_azeotrope=found,
            )

        if feed_stage is None and x_stage <= z_feed:
            feed_stage = stages
        y = (
            slope_r * x_stage + intercept_r
            if x_stage >= z_feed
            else slope_s * x_stage + intercept_s
        )
        if y <= x_stage + 1e-12:
            return fail("operating_line_below_diagonal")
        x_previous = x_stage
    return fail("stage_limit_reached")


def operating_lines(
    design: ColumnDesign,
    *,
    z_feed: float,
    x_bottoms: float,
    x_distillate: float,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """``(rectifying, stripping)`` at the design's operating reflux.

    The same two lines :func:`design_column` stepped between, as callables, so
    a figure draws the lines the design was built on rather than its own.
    """
    reflux = float(design.reflux)
    slope_r = reflux / (reflux + 1.0)
    intercept_r = x_distillate / (reflux + 1.0)
    y_feed = slope_r * z_feed + intercept_r
    slope_s = (y_feed - x_bottoms) / (z_feed - x_bottoms)
    intercept_s = x_bottoms - slope_s * x_bottoms
    # Written exactly as :func:`design_column` writes them. The point-slope
    # form of the stripping line is the same line in algebra and not in
    # floating point, and a replayed staircase that differs in the last bit
    # from the one that was scored is a replay that can disagree with it.
    return (lambda x: slope_r * np.asarray(x) + intercept_r,
            lambda x: slope_s * np.asarray(x) + intercept_s)


def staircase(
    y1_of: Callable[[np.ndarray], np.ndarray],
    design: ColumnDesign,
    *,
    z_feed: float,
    x_bottoms: float,
    x_distillate: float,
) -> list[dict]:
    """Step the construction again, for the path :func:`design_column` drops.

    That function returns counts, so the polyline a figure draws has to be
    regenerated. It is regenerated by the same rules -- horizontal to the
    curve, vertical to whichever operating line applies -- and
    :func:`check_staircase` then requires it to land on the same stage count
    and feed stage, which is what makes the duplication safe.
    """
    rectifying, stripping = operating_lines(
        design, z_feed=z_feed, x_bottoms=x_bottoms, x_distillate=x_distillate)

    steps: list[dict] = []
    y = float(x_distillate)
    x_from = float(x_distillate)
    for stage in range(1, MAX_STAGES + 1):
        x_stage = _equilibrium_x(y1_of, y, 0.0, y)
        if x_stage is None or x_stage >= x_from - 1e-12:
            break
        in_rectifying = x_stage >= z_feed
        y_next = float((rectifying if in_rectifying else stripping)(x_stage))
        steps.append({
            "stage": stage,
            "x_from": x_from,
            "x_stage": float(x_stage),
            "y_in": float(y),
            "y_out": y_next,
            "section": "rectifying" if in_rectifying else "stripping",
            "reached_bottoms": bool(x_stage <= x_bottoms),
        })
        if x_stage <= x_bottoms:
            break
        x_from, y = float(x_stage), y_next
    return steps


def check_staircase(steps: list[dict], design: ColumnDesign) -> int:
    """The feed stage the replay found, after agreeing with the design.

    Raises :class:`ValueError` where it does not, so a figure cannot draw a
    construction that is not the one its numbers came from.
    """
    if not steps or not steps[-1]["reached_bottoms"]:
        raise ValueError("the replayed staircase never reached the bottoms "
                         "spec, while the design it is drawn under did")
    if len(steps) != design.n_equilibrium_steps:
        raise ValueError(
            f"the replayed staircase has {len(steps)} steps where the design "
            f"counted {design.n_equilibrium_steps}"
        )
    feed = next((s["stage"] for s in steps if s["section"] == "stripping"),
                len(steps))
    if feed != design.feed_stage:
        raise ValueError(
            f"the replayed staircase crosses the feed at stage {feed} where "
            f"the design records {design.feed_stage}"
        )
    return feed
