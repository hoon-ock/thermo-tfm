"""Shared machinery for the frozen Tier 1 TFMs.

The S2.0 smoke test found that TabPFN, TabICL, Causilo and TabDPT all answer
``predict(X, output_type=...)`` with a predictive distribution, and differ only
in the companion argument and the returned shape
(``docs/log/2026-11-01-s20-env-smoke.md``). Everything that is the same across
the four lives here; a subclass supplies two short methods.

That split is the point. If per-model handling leaked into the evaluation
runner, every later comparison would be conditional on which model it was about
-- which is exactly the design rule in plan Section 9 that this package exists
to honour.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor, check_context
from thermotfm.models.distributions import GaussianDist, PredictiveDist, QuantileDist
from thermotfm.train.priors import DEGENERATE_CONTEXT_SIGMA

#: Quantile levels every frozen wrapper queries with.
#:
#: Dense enough that the piecewise-constant density of :class:`QuantileDist`
#: resolves NLL rather than smearing it across a third of the distribution, and
#: reaching 0.01/0.99 so the exponential tails carry only 2% of the mass between
#: them. Three levels -- enough for a 90% interval -- would have been enough for
#: coverage but not for NLL, and both are reported.
QUANTILE_GRID: np.ndarray = np.concatenate(
    [[0.01, 0.025], np.arange(0.05, 0.96, 0.05), [0.975, 0.99]]
)

#: Context rows below which no in-context model can say anything useful, so the
#: wrapper answers from the context mean instead of asking the model.
MIN_CONTEXT_ROWS = 2

MIN_SIGMA = 1e-6


class FrozenTFMRegressor(TFMRegressor):
    """A released TFM, used as-is, behind the project's one model interface.

    ``fit`` stores the context; no weights move. ``predict_dist`` runs the
    package's own fit/predict pair -- for a PFN-style model that *is* the
    forward pass over context plus queries.

    Args:
        device: ``"cpu"`` by default, matching every Stage 1 config. MPS is
            roughly twice as fast (S2.0) but silently falls back to CPU for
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
        """Metal has no float64 at all, so MPS inputs must be narrowed.

        TabDPT raises without this while the others cast internally, so it is a
        property of the device rather than of one package (S2.0).
        """
        if self.device == "mps":
            return tuple(a.astype(np.float32) for a in arrays)
        return arrays


def as_rows_by_levels(q: np.ndarray, n_rows: int, n_levels: int) -> np.ndarray:
    """Normalise the packages' disagreeing quantile shapes to ``(rows, levels)``.

    They return a list of per-level arrays, an ``(n, levels)`` matrix, or a dict.
    Written once here rather than four times, which was the finding that made
    the common wrapper worth building.
    """
    q = np.atleast_2d(q)
    if q.shape == (n_rows, n_levels):
        return q
    if q.shape == (n_levels, n_rows):
        return q.T
    raise ValueError(
        f"expected quantiles shaped ({n_rows}, {n_levels}) or its transpose, got {q.shape}"
    )


def widened_to_floor(dist: QuantileDist, floor: float) -> QuantileDist:
    """Re-centre and stretch a distribution whose std sits below the floor.

    Scaling about the mean preserves the shape -- the skew the quantile
    representation exists to keep -- while lifting the width to the floor.
    """
    mean = dist.mean[:, None]
    scale = np.maximum(floor / np.maximum(dist.std, 1e-12), 1.0)[:, None]
    return QuantileDist(dist.levels, mean + (dist.values - mean) * scale)
