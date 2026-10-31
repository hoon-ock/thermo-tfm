"""Random context/query split within one system (the warm-up task)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.tasks.base import InsufficientRows, Task
from thermotfm.tasks.featurize import DEFAULT_FEATURIZER, Featurizer


class InterpolationTask(Task):
    """A uniformly random subset becomes the context; the rest is the query.

    Everything the model is asked about lies inside the context's range, so
    this is the easiest task and acts as the pipeline's sanity floor: every
    method must beat the constant baseline here.
    """

    def __init__(
        self, context_frac: float = 0.5, featurizer: Featurizer = DEFAULT_FEATURIZER
    ) -> None:
        super().__init__(featurizer)
        if not 0.0 < context_frac < 1.0:
            raise ValueError("context_frac must lie strictly inside (0, 1)")
        self.context_frac = float(context_frac)
        self.name = f"interpolation_{int(round(context_frac * 100))}"

    def split_indices(
        self, table: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(table)
        if n < 4:
            raise InsufficientRows(f"interpolation needs >= 4 rows, got {n}")
        n_ctx = max(1, min(n - 1, int(round(self.context_frac * n))))
        perm = rng.permutation(n)
        return np.sort(perm[:n_ctx]), np.sort(perm[n_ctx:])

    def describe(self) -> dict:
        return {"task": self.name, "context_frac": self.context_frac}
