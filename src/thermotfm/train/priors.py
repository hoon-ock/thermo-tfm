"""Prior data loaders.

A prior yields batches in exactly the dict contract the vendored nanoTabPFN
training loop expects::

    {"x": (B, R, C) float tensor,
     "y": (B, R)    float tensor,   # z-scored with CONTEXT statistics
     "train_test_split_index": int} # one value shared by the whole batch

Two constraints come from the vendored architecture and are enforced here:
feature and row counts must be uniform inside a batch, and the split index is a
single integer per batch.

The controlled comparison
-------------------------
The thermodynamic prior and the general prior are the only difference between
the two Stage 1 pretraining runs. For that to mean anything they must agree on
everything else: number of features, row-count distribution, context-size
distribution, target noise, and even structural quirks such as a feature taking
only a handful of distinct values (temperature levels in the thermodynamic
tables). :class:`TableSpec` is the single object both sides are built from, so
a change to the table shape cannot be applied to one arm only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from thermotfm.utils.seeding import rng_for

MIN_SIGMA = 1e-6

#: Target scale assumed when a context carries no scale information -- a single
#: row, or several rows with identical targets. Training and inference MUST use
#: the same value: the model learns what a "1 sigma" target looks like under
#: this convention, and a different convention at inference rescales every
#: prediction by a constant factor. It is referenced by
#: :class:`~thermotfm.models.toy_tfm.NanoTabPFNRegressor` for exactly that
#: reason.
#:
#: 1.0 means a degenerate context leaves the targets in raw ``ln gamma`` units,
#: offset by the context value. There is no better choice: with one
#: measurement there is genuinely nothing to estimate a scale from.
DEGENERATE_CONTEXT_SIGMA = 1.0


@dataclass(frozen=True)
class TableSpec:
    """Shape of the tables a prior produces. Shared by every prior.

    Attributes:
        n_features: columns of ``x``. Framing A uses 2: ``(T_K, x1)``.
        n_rows: inclusive range for rows per table; one value is drawn per batch
            because the architecture needs a uniform row count inside a batch.
        context_frac: inclusive range for the fraction of rows used as context.
        min_context: hard floor on context rows.
        min_query: floor on query rows, so every batch contributes to the loss.
        small_context_prob: probability that a batch uses a *small absolute*
            context drawn from ``small_context_range`` instead of a fraction of
            the rows. This is not a nicety -- without it the k-shot regime is
            simply absent from pretraining. With ``n_rows`` of at least 40, a
            fraction of 0.1 already means 4 context rows, so ``min_context``
            alone never binds and the model would never once see a context of
            1, 2 or 3 points. Those are precisely the cases gate G3 asks
            about ("beats k-point NRTL fitting at small k, k <= 3"), so they
            have to be sampled deliberately.
        small_context_range: inclusive range for those small contexts, covering
            the evaluated k values (1, 2, 3, 5, 10) with a little headroom.
        max_abs_standardized_target: tables with any target beyond this many
            context standard deviations are resampled. Applied in the shared
            base loader so BOTH arms of the comparison get exactly the same
            rule. Measured over 960 tables per prior, the thermodynamic tables
            reach 34 context-sigma at worst while random-MLP tables reach 676,
            because an MLP can be flat across the context rows and jump far
            outside them. Those tables are not hard, they are unlearnable: the
            Riemann head's grid spans 4 sigma, so they contribute a constant
            loss and would handicap the control arm for a reason that has
            nothing to do with physics. 20 sigma sits far outside the useful
            range of both priors.
        max_resample_attempts: retries before giving up on a table.
    """

    n_features: int = 2
    n_rows: tuple[int, int] = (40, 200)
    context_frac: tuple[float, float] = (0.1, 0.8)
    min_context: int = 1
    min_query: int = 1
    small_context_prob: float = 0.3
    small_context_range: tuple[int, int] = (1, 12)
    max_abs_standardized_target: float = 20.0
    max_resample_attempts: int = 20

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> TableSpec:
        if data is None:
            return cls()
        fields = set(cls.__dataclass_fields__)
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in fields:
                continue
            if key in {"n_rows", "context_frac", "small_context_range"}:
                value = tuple(value)
            kwargs[key] = value
        return cls(**kwargs)

    def sample_shape(self, rng: np.random.Generator) -> tuple[int, int]:
        """Draw ``(n_rows, context_size)`` for one batch.

        Two regimes, mixed by ``small_context_prob``: a small absolute context
        (the k-shot regime) or a fraction of the table's rows (the ordinary
        interpolation regime). See the class docstring for why the small
        regime has to be sampled explicitly.
        """
        n_rows = int(rng.integers(self.n_rows[0], self.n_rows[1] + 1))
        if rng.random() < self.small_context_prob:
            lo, hi = self.small_context_range
            context = int(rng.integers(lo, hi + 1))
        else:
            context = int(round(float(rng.uniform(*self.context_frac)) * n_rows))
        return n_rows, max(self.min_context, min(context, n_rows - self.min_query))


def standardize_with_context(y: np.ndarray, context_size: int) -> np.ndarray:
    """Z-score each row-block of ``y`` using its first ``context_size`` entries.

    The vendored ``TargetEncoder`` embeds raw ``y`` through a ``Linear(1, E)``
    and pads query positions with ``mean(y_context)``, so an unscaled target
    would make the embedding magnitude depend on how non-ideal the system is.
    Standardising with *context* statistics (never query statistics) keeps the
    transform invertible at inference without leaking the answer.

    Args:
        y: ``(B, R)`` raw targets.
        context_size: number of leading rows that form the context.

    Returns:
        ``(B, R)`` z-scored targets.
    """
    ctx = y[:, :context_size]
    mu = ctx.mean(axis=1, keepdims=True)
    sigma = ctx.std(axis=1, keepdims=True)
    sigma = np.where(sigma < MIN_SIGMA, DEGENERATE_CONTEXT_SIGMA, sigma)
    return (y - mu) / sigma


class PriorLoader(ABC):
    """Base class: draws tables, assembles batches, yields the nanoTabPFN dict.

    Subclasses implement :meth:`sample_table` only.
    """

    #: Name recorded in run configs and result tables.
    name: str = "prior"

    def __init__(
        self,
        table_spec: TableSpec,
        *,
        batch_size: int,
        num_steps: int,
        seed: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.table_spec = table_spec
        self.batch_size = int(batch_size)
        self.num_steps = int(num_steps)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.n_tables_accepted = 0
        self.n_tables_resampled = 0
        self.n_tables_clipped = 0

    @abstractmethod
    def sample_table(
        self, rng: np.random.Generator, n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw one table.

        Args:
            rng: per-table random generator.
            n_rows: exact number of rows required.

        Returns:
            ``(X, y)`` of shapes ``(n_rows, n_features)`` and ``(n_rows,)``, in
            raw units. Standardisation is applied by :meth:`__iter__`.
        """

    def __len__(self) -> int:
        return self.num_steps

    def _draw_standardized_table(
        self, step: int, b: int, n_rows: int, context_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw one table, shuffle its rows, z-score it, and apply the shared filter.

        Row shuffling matters: generators emit rows in a structured order (the
        thermodynamic ones sort by temperature), so taking the first
        ``context_size`` rows as context would silently make every pretraining
        batch a temperature-extrapolation task. Shuffling makes the split a
        random subset, which is the regime the context/query attention is
        supposed to learn; the extrapolation splits are constructed
        deliberately at evaluation time instead.
        """
        spec = self.table_spec
        for attempt in range(spec.max_resample_attempts):
            rng = rng_for(self.seed, f"prior/{self.name}/table/{step}/{b}/{attempt}")
            X, y = self.sample_table(rng, n_rows)
            if X.shape != (n_rows, spec.n_features):
                raise ValueError(
                    f"{self.name}: expected X of shape "
                    f"{(n_rows, spec.n_features)}, got {X.shape}"
                )
            order = rng.permutation(n_rows)
            X, y = X[order], y[order]

            y_std = standardize_with_context(y[None, :], context_size)[0]
            in_range = np.max(np.abs(y_std)) <= spec.max_abs_standardized_target
            if np.all(np.isfinite(y_std)) and in_range:
                self.n_tables_accepted += 1
                return X, y_std
            self.n_tables_resampled += 1
        # Fall back to the last draw, clipped, rather than stalling a run.
        self.n_tables_clipped += 1
        limit = spec.max_abs_standardized_target
        return X, np.clip(np.nan_to_num(y_std), -limit, limit)

    #: Stream name for batch *shapes*. Deliberately independent of ``self.name``
    #: so that two priors run at the same seed see exactly the same sequence of
    #: row counts and context sizes, and differ only in table content. Keying
    #: this on the prior name would leave the arms' table shapes uncorrelated --
    #: unbiased over many steps, but a needless loosening of the control.
    SHAPE_STREAM = "prior/batch_shapes"

    def __iter__(self) -> Iterator[dict[str, Any]]:
        batch_rng = rng_for(self.seed, self.SHAPE_STREAM)
        for step in range(self.num_steps):
            n_rows, context_size = self.table_spec.sample_shape(batch_rng)
            xs = np.empty((self.batch_size, n_rows, self.table_spec.n_features), dtype=np.float32)
            ys = np.empty((self.batch_size, n_rows), dtype=np.float32)
            for b in range(self.batch_size):
                xs[b], ys[b] = self._draw_standardized_table(step, b, n_rows, context_size)
            yield {
                "x": torch.from_numpy(xs).to(self.device),
                "y": torch.from_numpy(ys).to(self.device),
                "train_test_split_index": context_size,
            }

    @property
    def resample_rate(self) -> float:
        """Fraction of draws rejected by the shared sanity filter. Reported per run."""
        total = self.n_tables_accepted + self.n_tables_resampled
        return self.n_tables_resampled / total if total else 0.0

    def describe(self) -> dict[str, Any]:
        """Serialisable description, written into the run config."""
        return {
            "name": self.name,
            "batch_size": self.batch_size,
            "num_steps": self.num_steps,
            "seed": self.seed,
            "table_spec": {
                "n_features": self.table_spec.n_features,
                "n_rows": list(self.table_spec.n_rows),
                "context_frac": list(self.table_spec.context_frac),
                "min_context": self.table_spec.min_context,
                "min_query": self.table_spec.min_query,
                "small_context_prob": self.table_spec.small_context_prob,
                "small_context_range": list(self.table_spec.small_context_range),
                "max_abs_standardized_target": self.table_spec.max_abs_standardized_target,
            },
            "filter_stats": {
                "accepted": self.n_tables_accepted,
                "resampled": self.n_tables_resampled,
                "clipped": self.n_tables_clipped,
                "resample_rate": self.resample_rate,
            },
        }
