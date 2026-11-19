"""Predictive distributions returned by :meth:`TFMRegressor.predict_dist`."""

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
        var = self.widths**2 / 12.0 # uniform interior bins
        var = var.copy()
        var[0] = self.tail_scale_left**2 # exponential tail variance = scale^2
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


class QuantileDist(PredictiveDist):
    """Distribution defined by its own quantiles, with per-row knots.

    Args:
        levels: ``(K,)`` quantile levels, strictly ascending inside ``(0, 1)``.
            The same levels apply to every row.
        values: ``(n_query, K)`` quantile values in physical ``ln gamma`` units.
            Non-monotonic rows are sorted: quantile *crossing* is a known
            artefact of models that estimate each level separately, and a
            crossed row would otherwise produce a negative density.
    """

    def __init__(self, levels: np.ndarray, values: np.ndarray) -> None:
        levels = np.asarray(levels, dtype=float).reshape(-1)
        values = np.atleast_2d(np.asarray(values, dtype=float))
        if levels.size < 2:
            raise ValueError("need at least two quantile levels")
        if np.any(np.diff(levels) <= 0):
            raise ValueError("levels must be strictly ascending")
        if not (levels[0] > 0.0 and levels[-1] < 1.0):
            raise ValueError("levels must lie strictly inside (0, 1)")
        if values.shape[1] != levels.size:
            raise ValueError(
                f"values has {values.shape[1]} columns but there are {levels.size} levels"
            )

        self.levels = levels
        # Enforce monotonicity rather than trusting it (see Args).
        self.values = np.sort(values, axis=1)

        # Segment geometry. Widths are floored so a model that returns identical
        # values for adjacent levels gives a finite density instead of inf.
        self._dp = np.diff(levels) # (K-1,)
        self._dy = np.maximum(np.diff(self.values, axis=1), EPS) # (n, K-1)

        # Exponential tail scales, fitted to the **outer two knots** rather than
        # to the adjacent segment's average density.
        self._tail_scale_left = np.maximum(
            self._dy[:, 0] / np.log(levels[1] / levels[0]), EPS
        )
        self._tail_scale_right = np.maximum(
            self._dy[:, -1] / np.log((1.0 - levels[-2]) / (1.0 - levels[-1])), EPS
        )

    # -- moments ------------------------------------------------------------ #

    @property
    def mean(self) -> np.ndarray:
        """Mean by integrating the piecewise-constant density, tails included."""
        midpoints = 0.5 * (self.values[:, :-1] + self.values[:, 1:])
        interior = midpoints @ self._dp
        left = self.levels[0] * (self.values[:, 0] - self._tail_scale_left)
        right = (1.0 - self.levels[-1]) * (self.values[:, -1] + self._tail_scale_right)
        return interior + left + right

    @property
    def std(self) -> np.ndarray:
        a, b = self.values[:, :-1], self.values[:, 1:]
        # Second moment of a uniform segment: (a^2 + ab + b^2) / 3.
        interior = ((a**2 + a * b + b**2) / 3.0) @ self._dp
        # Exponential tail at knot y0 with scale s, pointing outward:
        # E[Y^2] = y0^2 -/+ 2*y0*s + 2*s^2.
        y0, s0 = self.values[:, 0], self._tail_scale_left
        y1, s1 = self.values[:, -1], self._tail_scale_right
        left = self.levels[0] * (y0**2 - 2.0 * y0 * s0 + 2.0 * s0**2)
        right = (1.0 - self.levels[-1]) * (y1**2 + 2.0 * y1 * s1 + 2.0 * s1**2)
        second = interior + left + right
        return np.sqrt(np.maximum(second - self.mean**2, EPS))

    # -- density and quantiles ---------------------------------------------- #

    def quantile(self, q: float) -> np.ndarray:
        if not 0.0 < q < 1.0:
            raise ValueError("q must lie strictly inside (0, 1)")
        n = self.values.shape[0]
        if q <= self.levels[0]:
            # F(y) = p0 * exp((y - y0) / s) -> invert.
            return self.values[:, 0] + self._tail_scale_left * np.log(
                max(q / self.levels[0], EPS)
            )
        if q >= self.levels[-1]:
            return self.values[:, -1] - self._tail_scale_right * np.log(
                max((1.0 - q) / (1.0 - self.levels[-1]), EPS)
            )
        j = int(np.searchsorted(self.levels, q, side="right") - 1)
        frac = (q - self.levels[j]) / self._dp[j]
        rows = np.arange(n)
        return self.values[rows, j] + frac * self._dy[rows, j]

    def log_prob(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1)
        n, k = self.values.shape
        if y.shape[0] != n:
            raise ValueError(f"expected {n} targets, got {y.shape[0]}")
        rows = np.arange(n)

        # Which segment holds each y? One searchsorted per row, since the knots
        # differ by row.
        idx = np.array(
            [np.searchsorted(self.values[i], y[i], side="right") - 1 for i in rows]
        )
        inner = np.clip(idx, 0, k - 2)
        out = np.log(self._dp[inner]) - np.log(self._dy[rows, inner])

        below = idx < 0
        if below.any():
            r = rows[below]
            out[below] = (
                np.log(self.levels[0])
                - np.log(self._tail_scale_left[r])
                + (y[below] - self.values[r, 0]) / self._tail_scale_left[r]
            )
        above = idx >= k - 1
        if above.any():
            r = rows[above]
            out[above] = (
                np.log(1.0 - self.levels[-1])
                - np.log(self._tail_scale_right[r])
                - (y[above] - self.values[r, -1]) / self._tail_scale_right[r]
            )
        return out
