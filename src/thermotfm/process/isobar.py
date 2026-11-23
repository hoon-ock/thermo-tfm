"""Pulling one isobaric series out of a mixture's rows.

A column operates at fixed pressure, so the design curve is isobaric: ``T``
moves with composition. D2 does not store series boundaries -- a ``system_id``
is every measurement on a component pair, which for the median mixture is one
series but reaches 74 distinct pressure levels. Filtering whole systems for a
constant pressure therefore throws away mixtures that hold a perfectly good
isobar next to an isotherm, so the series is selected rather than the system.

This is the pressure-axis counterpart of
:meth:`thermotfm.tasks.dense_grid.DenseGridTask.pick_temperature`, and it is
deliberately a separate function: the dense-grid task holds temperature and
sweeps composition, which is what the consistency metrics need, while a design
curve holds pressure and lets temperature follow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm import schema

__all__ = ["DEFAULT_P_RTOL", "IsobarSeries", "cluster_pressures", "select_isobar"]

#: How far apart two pressures may be and still count as the same isobar,
#: relative to the lower of the two. 0.5% is below the scatter of a reported
#: "101.3 kPa" series -- the archive carries 100.7, 101.0 and 101.325 kPa for
#: nominally atmospheric work -- and well under the 2% that would start to
#: merge genuinely different levels.
DEFAULT_P_RTOL = 0.005


@dataclass(frozen=True)
class IsobarSeries:
    """One isobaric series, as positional indices into the mixture's table.

    Attributes:
        rows: positional indices of the series' rows, ordered by ``x1``.
        P_Pa: median pressure of the series.
        P_rel_width: ``(max - min) / min`` over the series, bounded by the
            tolerance it was clustered at. Reported so a reader can see the
            series is flat rather than take it on trust.
        n_levels: how many distinct pressure levels the mixture holds in total.
            1 means the mixture is a single isobar and nothing was discarded.
    """

    rows: np.ndarray
    P_Pa: float
    P_rel_width: float
    n_levels: int


def cluster_pressures(P: np.ndarray, rtol: float = DEFAULT_P_RTOL) -> np.ndarray:
    """Group pressures into levels, each of bounded relative width.

    Bounded-width rather than single-linkage clustering: a chain of points each
    within ``rtol`` of its neighbour can span any range at all, which would let
    a slow pressure ramp pass as one isobar. Anchoring the comparison to the
    cluster's own first member caps every cluster at ``rtol`` wide.
    """
    P = np.asarray(P, dtype=float)
    labels = np.empty(P.size, dtype=int)
    order = np.argsort(P, kind="stable")
    anchor = P[order[0]]
    label = 0
    for position in order:
        if P[position] - anchor > rtol * anchor:
            label += 1
            anchor = P[position]
        labels[position] = label
    return labels


def select_isobar(
    table: pd.DataFrame, *, rtol: float = DEFAULT_P_RTOL
) -> IsobarSeries | None:
    """The largest isobaric series in one mixture's rows.

    Ties are broken by composition span and then by pressure, so the choice is
    a function of the data alone and does not depend on row order.

    Returns:
        The series, or ``None`` if no pressure is finite and positive.
    """
    P = table[schema.P_PA].to_numpy(dtype=float)
    usable = np.flatnonzero(np.isfinite(P) & (P > 0.0))
    if usable.size == 0:
        return None

    labels = cluster_pressures(P[usable], rtol)
    x1 = table[schema.X1].to_numpy(dtype=float)[usable]

    best: tuple[int, float, float] | None = None
    best_label = -1
    for label in np.unique(labels):
        member = labels == label
        span = float(np.ptp(x1[member])) if member.sum() > 1 else 0.0
        # Negated pressure: ties after count and span go to the lower level.
        key = (int(member.sum()), span, -float(np.median(P[usable][member])))
        if best is None or key > best:
            best, best_label = key, int(label)

    member = usable[labels == best_label]
    rows = member[np.argsort(x1[labels == best_label], kind="stable")]
    series = P[rows]
    return IsobarSeries(
        rows=rows,
        P_Pa=float(np.median(series)),
        P_rel_width=float((series.max() - series.min()) / series.min()),
        n_levels=int(np.unique(labels).size),
    )
