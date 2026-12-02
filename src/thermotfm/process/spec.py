"""The separation problem, fixed before any method runs.

Memo section 6b, "Separation spec". Every number here is a constant and every
rule applies to every system identically, which is the point: a spec chosen per
system, or chosen after looking at a result, would be a free parameter in the
comparison.

**The spec reads the reference data, and that is not leakage.** It defines what
separation is being asked for -- which component goes up the column, how pure
the product must be -- and it is the same question put to UNIFAC, to a k-point
NRTL fit and to a TFM. Leakage would be tuning a *method* on the reference;
this tunes the *problem*, once, for all methods.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from thermotfm.generators.nrtl import NRTLParams

__all__ = [
    "AZEOTROPE_APPROACH",
    "REFLUX_FACTOR",
    "X_BOTTOMS",
    "X_DISTILLATE_ZEOTROPIC",
    "Z_FEED",
    "SeparationSpec",
    "light_key_curve",
    "light_key_index",
    "orient_to_light_key",
    "separation_spec",
    "to_light_key",
]

#: Feed composition in light-key mole fraction, saturated liquid.
Z_FEED = 0.5

#: Bottoms light-key mole fraction.
X_BOTTOMS = 0.02

#: Distillate light-key mole fraction for a zeotropic mixture.
X_DISTILLATE_ZEOTROPIC = 0.95

#: For an azeotropic mixture the distillate target is this fraction of the
#: azeotrope composition: the azeotrope is the wall, and a spec on it would be
#: unreachable by construction for every method including the reference.
AZEOTROPE_APPROACH = 0.9

#: Operating reflux, as a multiple of the minimum. The stage count is an
#: integer and so a coarse metric; ``R_min`` is the continuous one, and fixing
#: ``R`` relative to it keeps the two comparable across systems.
REFLUX_FACTOR = 1.5


def light_key_index(psat1: float, psat2: float) -> int:
    """``1`` or ``2``: which component is the light key.

    The more volatile component at the reference bubble temperature of the
    equimolar mixture. Evaluated there rather than at each end because the
    light key must be one component for the whole column, and the equimolar
    point is the feed.
    """
    return 1 if float(psat1) > float(psat2) else 2


def to_light_key(x1: np.ndarray, light_key: int) -> np.ndarray:
    """Re-express a component-1 mole fraction as a light-key mole fraction."""
    x1 = np.asarray(x1, dtype=float)
    return x1 if int(light_key) == 1 else 1.0 - x1


def light_key_curve(
    y1_of: Callable[[np.ndarray], np.ndarray], light_key: int
) -> Callable[[np.ndarray], np.ndarray]:
    """Re-express a component-1 x-y curve in light-key mole fraction.

    When the light key is component 2 the diagram is reflected through both
    axes: ``y_lk(x_lk) = 1 - y1(1 - x_lk)``. Everything downstream of the spec
    works in light-key terms and the light key is component 2 in 96 of the 184
    selected systems, so this is the common case rather than the exception.

    Forgetting it is silent and total: the reflected curve has ``y < x``
    everywhere, so every design fails with "no enrichment at the feed" rather
    than producing a wrong number. That is how the omission was caught.
    """
    if int(light_key) == 1:
        return y1_of

    def flipped(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return 1.0 - np.asarray(y1_of(1.0 - x), dtype=float)

    return flipped


def orient_to_light_key(params: NRTLParams, light_key: int) -> NRTLParams:
    """Re-index binary NRTL parameters so component 1 is the light key.

    Everything downstream of the spec works in light-key mole fraction, and
    NRTL's parameters are indexed by component position: swapping the
    components means swapping ``(a12, a21)`` and ``(b12, b21)``. ``alpha`` is
    symmetric and does not move.

    Getting this wrong is silent -- the design still runs, on the mirror image
    of the mixture -- which is why it is one function with one test rather than
    an inline conditional at each call site. The light key is component 2 in
    96 of the 184 selected systems, so the branch is not an edge case.
    """
    if int(light_key) == 1:
        return params
    return NRTLParams(
        a12=params.a21,
        a21=params.a12,
        b12_K=params.b21_K,
        b21_K=params.b12_K,
        alpha=params.alpha,
    )


@dataclass(frozen=True)
class SeparationSpec:
    """The design problem for one system, in light-key mole fraction.

    Attributes:
        light_key: ``1`` or ``2``, which component rises.
        z_feed: feed composition.
        x_bottoms: bottoms target.
        x_distillate: distillate target.
        reflux_factor: ``R / R_min``.
        azeotropic: whether the reference curve has an interior ``alpha = 1``
            crossing.
        x_azeotrope: that crossing in light-key mole fraction, or ``None``.
        feasible: whether the distillate target clears the feed. An azeotrope
            that sits too close to the feed leaves nothing to separate, and
            such a system is excluded by the memo's rule rather than scored.
        reason: why ``feasible`` is ``False``, else ``None``.
    """

    light_key: int
    z_feed: float
    x_bottoms: float
    x_distillate: float
    reflux_factor: float
    azeotropic: bool
    x_azeotrope: float | None
    feasible: bool
    reason: str | None


def separation_spec(
    *,
    light_key: int,
    x_azeotrope_comp1: float | None,
) -> SeparationSpec:
    """Build the spec for one system from the reference curve's azeotrope.

    Args:
        light_key: from :func:`light_key_index`.
        x_azeotrope_comp1: the reference azeotrope in **component-1** mole
            fraction, or ``None`` for a zeotropic mixture.
    """
    azeotropic = x_azeotrope_comp1 is not None
    x_az = (
        float(to_light_key(np.asarray(x_azeotrope_comp1), light_key))
        if azeotropic
        else None
    )

    if not azeotropic:
        x_distillate = X_DISTILLATE_ZEOTROPIC
    else:
        assert x_az is not None
        x_distillate = AZEOTROPE_APPROACH * x_az

    feasible, reason = True, None
    if x_distillate <= Z_FEED:
        feasible, reason = False, "distillate_spec_below_feed"
    elif x_distillate <= X_BOTTOMS:
        feasible, reason = False, "distillate_spec_below_bottoms"

    return SeparationSpec(
        light_key=int(light_key),
        z_feed=Z_FEED,
        x_bottoms=X_BOTTOMS,
        x_distillate=float(x_distillate),
        reflux_factor=REFLUX_FACTOR,
        azeotropic=azeotropic,
        x_azeotrope=x_az,
        feasible=feasible,
        reason=reason,
    )
