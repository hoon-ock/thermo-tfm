"""What the design half of the paper compares, in one place.

Saved runs and per-system checkpoints can hold more than this -- other shot
placements, a refit path, methods that are no longer part of the comparison --
because they were written before the scope was fixed. Every script that reads
a design, a simulated column or a predicted grid passes the frame through
:func:`in_scope` first, so what is tabulated does not depend on what a results
directory happens to contain.
"""

from __future__ import annotations

import pandas as pd

from thermotfm.process.paths import PATHS
from thermotfm.process.shots import PLACEMENTS

__all__ = ["METHODS", "in_scope"]

#: The released models, UNIFAC, and ``practice`` -- the k-point NRTL fit,
#: which reaches a design through the ``nrtl_k`` path.
METHODS = ("tabpfn", "tabicl", "causilo", "tabdpt", "unifac", "practice")


def in_scope(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows on the paper's methods, paths and shot placement.

    Each filter applies only where its column exists, so the same call serves
    a design table, a grid file and a shot log. A missing value is kept: the
    reference rows of some tables carry no method or path.
    """
    keep = pd.Series(True, index=frame.index)
    for column, allowed in (
        ("method", METHODS), ("path", PATHS), ("placement", PLACEMENTS)
    ):
        if column in frame.columns:
            keep &= frame[column].isin(allowed) | frame[column].isna()
    return frame[keep].copy()
