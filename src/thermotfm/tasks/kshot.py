"""k-shot task: k measurements on the target system, predict the rest.

This is the practical-value question of RQ5 in miniature, and the regime gate
G3 singles out (``k <= 3``): with only a handful of measurements, does placing
them in a TFM's context beat fitting NRTL to them?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.tasks.base import InsufficientRows, Task, sample_without_replacement
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class KShotTask(Task):
    """Exactly ``k`` randomly chosen context rows; all remaining rows queried.

    Args:
        k: number of context measurements.
        spread: if True, stratify the k context points across the composition
            range instead of drawing them uniformly at random. A real
            experimenter choosing k measurements would spread them out, and at
            k = 1 or 2 a clustered draw makes the task needlessly hopeless for
            every method. Both variants are reported.
        featurizer: Framing A by default.
    """

    def __init__(
        self, k: int, *, spread: bool = False, featurizer: Featurizer = DEFAULT_FEATURIZER
    ) -> None:
        super().__init__(featurizer)
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.spread = bool(spread)
        self.name = f"kshot_{k}" + ("_spread" if spread else "")

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        from thermotfm import schema

        n = len(table)
        if n <= self.k:
            raise InsufficientRows(f"{self.name} needs more than {self.k} rows, got {n}")
        all_idx = np.arange(n)

        if not self.spread:
            ctx = sample_without_replacement(rng, all_idx, self.k)
        else:
            # One point per composition quantile bin, chosen at random inside it.
            x1 = table[schema.X1].to_numpy()
            order = np.argsort(x1, kind="stable")
            bins = np.array_split(order, self.k)
            ctx = np.sort(np.array([int(rng.choice(b)) for b in bins if b.size]))

        qry = np.setdiff1d(all_idx, ctx, assume_unique=False)
        return ctx, qry

    def describe(self) -> dict:
        return {"task": self.name, "k": self.k, "spread": self.spread}
