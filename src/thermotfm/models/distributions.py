"""Predictive distributions returned by :meth:`TFMRegressor.predict_dist`.

Both live in *physical* ``ln gamma`` units: the standardisation a model applies
internally is undone before a distribution is constructed, so every metric in
:mod:`thermotfm.eval` compares like with like across methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import log_ndtr, ndtri

EPS = 1e-12


class PredictiveDist(ABC):
    """A per-query-point predictive distribution over ``ln gamma``."""

    @property
    @abstractmethod
    def mean(self) -> np.ndarray:
        """Predictive mean, shape ``(n_query,)``."""

    @property
    @abstractmethod
    def std(self) -> np.ndarray:
        """Predictive standard deviation, shape ``(n_query,)``."""

    @abstractmethod
    def quantile(self, q: float) -> np.ndarray:
        """Predictive quantile at level ``q`` in (0, 1), shape ``(n_query,)``."""

    @abstractmethod
    def log_prob(self, y: np.ndarray) -> np.ndarray:
        """Log density at ``y``, shape ``(n_query,)``."""

    def interval(self, level: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        """Central interval containing ``level`` probability mass."""
        tail = (1.0 - level) / 2.0
        return self.quantile(tail), self.quantile(1.0 - tail)

    def __len__(self) -> int:
        return int(self.mean.shape[0])


class GaussianDist(PredictiveDist):
    """Gaussian predictive distribution."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self._mean = np.asarray(mean, dtype=float).reshape(-1)
        self._std = np.maximum(np.asarray(std, dtype=float).reshape(-1), EPS)
        if self._mean.shape != self._std.shape:
            raise ValueError("mean and std must have the same shape")

    @property
    def mean(self) -> np.ndarray:
        return self._mean

    @property
    def std(self) -> np.ndarray:
        return self._std

    def quantile(self, q: float) -> np.ndarray:
        return self._mean + self._std * float(ndtri(q))

    def log_prob(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1)
        z = (y - self._mean) / self._std
        return -0.5 * np.log(2.0 * np.pi) - np.log(self._std) - 0.5 * z**2

    def log_cdf(self, y: np.ndarray) -> np.ndarray:
        return log_ndtr((np.asarray(y, dtype=float).reshape(-1) - self._mean) / self._std)


class RiemannDist(PredictiveDist):
    """Piecewise-constant ("bar") distribution over bins, with exponential tails.

    This is TabPFN's regression output: the model emits a probability over ``K``
    bins instead of a mean and a variance, so the predictive distribution can be
    skewed, heavy-tailed or multi-modal. That flexibility is what the G4
    calibration gate asks for.

    The two outer bins are replaced by exponential tails so the support is the
    whole real line and a query far outside the context range is not assigned
    zero density. Each tail's scale is half its bin width, which reproduces the
    uniform bin's mean while giving slightly heavier tails.

    Args:
        probs: ``(n_query, K)`` bin probabilities; rows are renormalised.
        edges: ``(K + 1,)`` bin edges in physical ``ln gamma`` units, ascending.
    """

    def __init__(self, probs: np.ndarray, edges: np.ndarray) -> None:
        probs = np.asarray(probs, dtype=float)
        if probs.ndim != 2:
            raise ValueError("probs must be 2-D (n_query, K)")
        edges = np.asarray(edges, dtype=float).reshape(-1)
        if edges.size != probs.shape[1] + 1:
            raise ValueError("edges must have one more element than probs has columns")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("edges must be strictly ascending")

        self.probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), EPS)
        self.edges = edges
        self.widths = np.diff(edges)
        # Tail scales: half the outer bin widths (see class docstring).
        self.tail_scale_left = float(self.widths[0] / 2.0)
        self.tail_scale_right = float(self.widths[-1] / 2.0)
        self._cdf_at_edges = np.concatenate(
            [np.zeros((probs.shape[0], 1)), np.cumsum(self.probs, axis=1)], axis=1
        )

    # -- bin moments ------------------------------------------------------- #

    @property
    def _bin_means(self) -> np.ndarray:
        m = 0.5 * (self.edges[:-1] + self.edges[1:])
        # Exponential tails are centred on the same midpoints by construction.
        return m

    @property
    def _bin_second_moments(self) -> np.ndarray:
        m = self._bin_means
        var = self.widths**2 / 12.0  # uniform interior bins
        var = var.copy()
        var[0] = self.tail_scale_left**2  # exponential tail variance = scale^2
        var[-1] = self.tail_scale_right**2
        return var + m**2

    @property
    def mean(self) -> np.ndarray:
        return self.probs @ self._bin_means

    @property
    def std(self) -> np.ndarray:
        second = self.probs @ self._bin_second_moments
        return np.sqrt(np.maximum(second - self.mean**2, EPS))

    # -- density and quantiles --------------------------------------------- #

    def log_prob(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1)
        n, k = self.probs.shape
        if y.shape[0] != n:
            raise ValueError(f"expected {n} targets, got {y.shape[0]}")
        rows = np.arange(n)

        idx = np.clip(np.searchsorted(self.edges, y, side="right") - 1, 0, k - 1)
        p = self.probs[rows, idx]
        log_density = np.log(np.maximum(p, EPS)) - np.log(self.widths[idx])

        # Left tail: density (p0 / s) * exp((y - e1) / s) for y <= e1.
        left = y <= self.edges[1]
        if left.any():
            p0 = self.probs[rows[left], 0]
            log_density[left] = (
                np.log(np.maximum(p0, EPS))
                - np.log(self.tail_scale_left)
                + (y[left] - self.edges[1]) / self.tail_scale_left
            )
        # Right tail: density (pK / s) * exp(-(y - e_{K-1}) / s) for y >= e_{K-1}.
        right = y >= self.edges[-2]
        if right.any():
            pk = self.probs[rows[right], -1]
            log_density[right] = (
                np.log(np.maximum(pk, EPS))
                - np.log(self.tail_scale_right)
                - (y[right] - self.edges[-2]) / self.tail_scale_right
            )
        return log_density

    def quantile(self, q: float) -> np.ndarray:
        if not 0.0 < q < 1.0:
            raise ValueError("q must lie strictly inside (0, 1)")
        n, k = self.probs.shape
        rows = np.arange(n)
        p0 = self.probs[:, 0]
        pk = self.probs[:, -1]
        out = np.empty(n, dtype=float)

        in_left = q <= p0
        in_right = q >= 1.0 - pk
        interior = ~(in_left | in_right)

        # Left exponential tail: F(y) = p0 * exp((y - e1) / s).
        if in_left.any():
            out[in_left] = self.edges[1] + self.tail_scale_left * np.log(
                np.maximum(q / np.maximum(p0[in_left], EPS), EPS)
            )
        # Right exponential tail: 1 - F(y) = pK * exp(-(y - e_{K-1}) / s).
        if in_right.any():
            out[in_right] = self.edges[-2] - self.tail_scale_right * np.log(
                np.maximum((1.0 - q) / np.maximum(pk[in_right], EPS), EPS)
            )
        # Interior bins: linear interpolation inside the bin holding q.
        if interior.any():
            sub = rows[interior]
            cdf = self._cdf_at_edges[sub]
            bin_idx = np.clip(np.sum(cdf[:, 1:] < q, axis=1), 0, k - 1)
            lower_cdf = cdf[np.arange(sub.size), bin_idx]
            p = self.probs[sub, bin_idx]
            frac = (q - lower_cdf) / np.maximum(p, EPS)
            out[interior] = self.edges[bin_idx] + frac * self.widths[bin_idx]
        return out
