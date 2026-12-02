"""Which measurements of the target mixture a method is given.

Memo section 6b step 4: ``k`` in {0, 1, 2}, placement in {spread, one-sided
low, one-sided high}, three seeds, five draws. The placement is the part that
carries information, so it is defined here once and used by every method path
-- UNIFAC ignores it, a k-point NRTL fit and the TFM do not, and they must be
handed the **same** points or the comparison is between different experiments.

**At fixed pressure a composition window is also a temperature window.** The
isobar's temperature falls monotonically with the light key, so confining the
shots to low ``x1`` also confines them to the hot end. A one-sided placement is
therefore a composition *and* a temperature extrapolation at once, which is
what makes it the harder test and what closes S3.6d's open "one-sided ladder"
item.

The draws exist because at ``k`` of 1 or 2 *which* points you happen to have
matters more than anything else in the comparison, and a single draw would
report that luck as a result.
"""

from __future__ import annotations

import numpy as np

from thermotfm.process.reference import stable_seed

__all__ = ["PLACEMENTS", "shot_positions"]

#: The three placements. ``spread`` puts the shots across the whole measured
#: range; the one-sided forms confine them to one end and leave the rest
#: extrapolation.
PLACEMENTS = ("spread", "onesided_low", "onesided_high")

#: Fraction of the composition-ordered isobar a one-sided placement draws from.
#: A third leaves two thirds as extrapolation, which is the same split S3.5's
#: condition-extrapolation arms used.
ONESIDED_FRACTION = 1.0 / 3.0

#: How far from its target composition a shot may be drawn, which is the memo's
#: "randomised among nearby measured points".
#:
#: Stated as a composition window rather than as a number of rows. An earlier
#: version jittered the row index by one, and that produced a **median of 3
#: distinct shot sets across 15 runs** (3 seeds x 5 draws) -- so the draws,
#: which exist to stop a single lucky choice of measurements being reported as
#: a result, were mostly repeats. A window in composition adapts to how densely
#: the system was measured, which is the thing that actually determines how much
#: choice a practitioner has.
NEARBY_X1 = 0.05


def shot_positions(
    x1: np.ndarray,
    k: int,
    placement: str,
    *,
    system_id: str,
    seed: int,
    draw: int,
) -> np.ndarray:
    """Positional indices into the isobar of the ``k`` points handed to a method.

    Args:
        x1: the isobar's compositions. Need not be sorted; the ordering used
            is composition, not row order, so the result does not depend on
            how the table happened to be stored.
        k: how many measurements. ``0`` returns an empty array.
        placement: one of :data:`PLACEMENTS`.
        system_id: part of the seed, so a system's draws do not depend on how
            many systems were scored before it.
        seed: the run's seed.
        draw: which of the draws this is.

    Returns:
        Sorted positional indices, at most ``k`` of them. Fewer when two picks
        land on the same row -- the realised count is what a report must quote,
        the same caveat ``CrossSystemTask`` records as ``n_target_shots``.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
    k = int(k)
    if k <= 0:
        return np.empty(0, dtype=int)

    x1 = np.asarray(x1, dtype=float)
    order = np.argsort(x1, kind="stable")
    n = order.size
    if n == 0:
        return np.empty(0, dtype=int)

    if placement == "spread":
        candidates = order
    else:
        take = max(k, int(round(ONESIDED_FRACTION * n)))
        candidates = order[:take] if placement == "onesided_low" else order[-take:]

    if candidates.size <= k:
        return np.sort(candidates)

    # Target compositions: evenly spaced inside the placement's window, so
    # k = 1 sits near its middle and k = 2 near its thirds.
    window = x1[candidates]
    targets = np.linspace(window.min(), window.max(), k + 2)[1:-1]

    rng = np.random.default_rng(
        stable_seed(f"{system_id}|{placement}|k{k}|d{draw}", base=seed)
    )
    picked: list[int] = []
    for target in targets:
        near = candidates[np.abs(window - target) <= NEARBY_X1]
        if near.size == 0:
            near = candidates[[int(np.argmin(np.abs(window - target)))]]
        free = np.setdiff1d(near, np.asarray(picked, dtype=int))
        pool = free if free.size else near
        picked.append(int(rng.choice(pool)))
    return np.sort(np.unique(picked))
