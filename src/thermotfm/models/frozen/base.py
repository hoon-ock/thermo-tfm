"""Shared machinery for the frozen Tier 1 TFMs."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist, QuantileDist
from thermotfm.train.priors import DEGENERATE_CONTEXT_SIGMA

#: Quantile levels every frozen wrapper queries with.
QUANTILE_GRID: np.ndarray = np.concatenate(
    [[0.01, 0.025], np.arange(0.05, 0.96, 0.05), [0.975, 0.99]]
)

#: Context rows below which no in-context model can say anything useful, so the
#: wrapper answers from the context mean instead of asking the model.
MIN_CONTEXT_ROWS = 2

MIN_SIGMA = 1e-6


class FrozenTFMRegressor(TFMRegressor):
    """A released TFM, used as-is, behind the project's one model interface.

    Args:
        device: ``"cpu"`` by default, matching every the within-system study config. MPS is
            roughly twice as fast but silently falls back to CPU for
            unsupported ops, so published numbers should come from CPU.
        name: label used in result tables.
        default_sigma: predictive std when the context is too small to say
            anything. Shared with the toy TFM via
            :data:`~thermotfm.train.priors.DEGENERATE_CONTEXT_SIGMA` so the
            k = 1 column compares like with like across every method.
        **estimator_kwargs: passed through to the package's estimator.
    """

    #: Import name of the package this wrapper needs, for the error message.
    package: str = ""

    def __init__(
        self,
        *,
        device: str = "cpu",
        name: str | None = None,
        default_sigma: float = DEGENERATE_CONTEXT_SIGMA,
        **estimator_kwargs: Any,
    ) -> None:
        self.device = str(device)
        self.name = name or self.package
        self.default_sigma = float(default_sigma)
        self.estimator_kwargs = estimator_kwargs
        self._X_ctx: np.ndarray | None = None
        self._y_ctx: np.ndarray | None = None
        self._degenerate = False

    # -- what a subclass supplies ------------------------------------------ #

    @abstractmethod
    def _build_estimator(self) -> Any:
        """Construct the package's regressor, already pointed at ``self.device``."""

    @abstractmethod
    def _predict_quantiles(
        self, estimator: Any, X_qry: np.ndarray, levels: np.ndarray
    ) -> np.ndarray:
        """Return ``(n_query, len(levels))`` quantiles from a fitted estimator."""

    # -- the interface ------------------------------------------------------ #

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> FrozenTFMRegressor:
        X_ctx, y_ctx = check_context(X_ctx, y_ctx)
        self._X_ctx, self._y_ctx = X_ctx, y_ctx
        # One row, or every target identical: there is no scale to infer and
        # several of these packages divide by the target std internally.
        self._degenerate = (
            X_ctx.shape[0] < MIN_CONTEXT_ROWS or float(np.std(y_ctx)) < MIN_SIGMA
        )
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        if self._X_ctx is None or self._y_ctx is None:
            raise RuntimeError("fit must be called before predict_dist")

        if self._degenerate:
            n = X_qry.shape[0]
            return GaussianDist(
                np.full(n, float(np.mean(self._y_ctx))), np.full(n, self.default_sigma)
            )

        X_ctx, y_ctx, X_q = self._cast(self._X_ctx, self._y_ctx, X_qry)
        estimator = self._build_estimator()
        estimator.fit(X_ctx, y_ctx)
        q = np.asarray(
            self._predict_quantiles(estimator, X_q, QUANTILE_GRID), dtype=float
        )
        q = as_rows_by_levels(q, X_qry.shape[0], QUANTILE_GRID.size)

        dist = QuantileDist(QUANTILE_GRID, q)
        # No method may claim to be more certain than the measurement precision;
        # applied identically to every method (see MEASUREMENT_SIGMA_FLOOR).
        if np.any(dist.std < MEASUREMENT_SIGMA_FLOOR):
            return widened_to_floor(dist, MEASUREMENT_SIGMA_FLOOR)
        return dist

    def _cast(self, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        """Metal has no float64 at all, so MPS inputs must be narrowed."""
        if self.device == "mps":
            return tuple(a.astype(np.float32) for a in arrays)
        return arrays


def as_rows_by_levels(q: np.ndarray, n_rows: int, n_levels: int) -> np.ndarray:
    """Normalise the packages' disagreeing quantile shapes to ``(rows, levels)``."""
    q = np.atleast_2d(q)
    if q.shape == (n_rows, n_levels):
        return q
    if q.shape == (n_levels, n_rows):
        return q.T
    raise ValueError(
        f"expected quantiles shaped ({n_rows}, {n_levels}) or its transpose, got {q.shape}"
    )


def widened_to_floor(dist: QuantileDist, floor: float) -> QuantileDist:
    """Re-centre and stretch a distribution whose std sits below the floor."""
    mean = dist.mean[:, None]
    scale = np.maximum(floor / np.maximum(dist.std, 1e-12), 1.0)[:, None]
    return QuantileDist(dist.levels, mean + (dist.values - mean) * scale)
