"""Regression output heads for the toy TFM.

The vendored ``NanoTabPFNModel`` decodes to ``num_outputs`` numbers per query
row and says nothing about what they mean. A head supplies that meaning: the
loss during pretraining, and the predictive distribution at inference.

Both heads operate on **z-scored targets**. ``TargetEncoder`` in the vendored
model embeds raw ``y`` with a ``Linear(1, E)``, so an unscaled ``ln gamma``
would make the embedding scale depend on the system's non-ideality. The
wrapper standardises with context statistics and passes ``(mu, sigma)`` back
here to invert the transform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from thermotfm.models.distributions import GaussianDist, PredictiveDist, RiemannDist

MIN_SIGMA = 1e-3


class RegressionHead(ABC):
    """Interprets the decoder's ``num_outputs`` logits for one query row."""

    name: str

    @property
    @abstractmethod
    def num_outputs(self) -> int:
        """Width the ``NanoTabPFNModel`` decoder must be built with."""

    @abstractmethod
    def loss(self, logits: Tensor, y_std: Tensor) -> Tensor:
        """Mean loss over query rows.

        Args:
            logits: ``(..., num_outputs)`` decoder output.
            y_std: ``(...,)`` z-scored targets.
        """

    @abstractmethod
    def to_dist(self, logits: Tensor, mu: float, sigma: float) -> PredictiveDist:
        """Build a physical-unit predictive distribution from ``(n_query, num_outputs)``.

        Args:
            logits: decoder output for one table.
            mu: context mean used to standardise that table's targets.
            sigma: context std used to standardise that table's targets.
        """

    def config(self) -> dict[str, Any]:
        """Constructor kwargs plus ``name``, so ``build_head(h.config())`` rebuilds ``h``."""
        return {"name": self.name}


class GaussianHead(RegressionHead):
    """Two outputs: mean and (softplus) standard deviation of a Gaussian.

    The simplest thing that produces a calibrated-ish interval. Its weakness is
    that intervals are forced symmetric, which is why :class:`RiemannHead` is
    the default.
    """

    name = "gaussian"

    def __init__(self, min_sigma: float = MIN_SIGMA) -> None:
        self.min_sigma = float(min_sigma)

    @property
    def num_outputs(self) -> int:
        return 2

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "min_sigma": self.min_sigma}

    def _unpack(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        mean = logits[..., 0]
        sigma = F.softplus(logits[..., 1]) + self.min_sigma
        return mean, sigma

    def loss(self, logits: Tensor, y_std: Tensor) -> Tensor:
        mean, sigma = self._unpack(logits)
        nll = 0.5 * torch.log(2 * torch.pi * sigma**2) + 0.5 * ((y_std - mean) / sigma) ** 2
        return nll.mean()

    def to_dist(self, logits: Tensor, mu: float, sigma_ctx: float) -> PredictiveDist:
        mean, sigma = self._unpack(logits.detach())
        return GaussianDist(
            mean=mu + sigma_ctx * mean.cpu().numpy(),
            std=sigma_ctx * sigma.cpu().numpy(),
        )


class RiemannHead(RegressionHead):
    """TabPFN's binned ("bar") distribution over z-scored targets.

    ``n_bins`` logits define a piecewise-constant density on a fixed grid
    spanning ``[-half_width, half_width]`` in z-score units; the outer bins
    become exponential tails in :class:`~thermotfm.models.distributions.RiemannDist`
    so the support stays unbounded. The loss is plain cross-entropy on the bin
    containing the target, which is why this head can represent skewed and
    multi-modal predictive distributions that a Gaussian cannot.

    ``half_width`` of 4 z-scores keeps essentially all in-distribution targets
    inside the grid while leaving the tails to absorb the rest.
    """

    name = "riemann"

    def __init__(self, n_bins: int = 64, half_width: float = 4.0) -> None:
        if n_bins < 4:
            raise ValueError("n_bins must be at least 4")
        self.n_bins = int(n_bins)
        self.half_width = float(half_width)
        self.edges_std = np.linspace(-self.half_width, self.half_width, self.n_bins + 1)
        self._edges_torch: Tensor | None = None

    @property
    def num_outputs(self) -> int:
        return self.n_bins

    def bin_index(self, y_std: Tensor) -> Tensor:
        """Index of the bin containing each z-scored target, clamped to the tails."""
        if self._edges_torch is None or self._edges_torch.device != y_std.device:
            self._edges_torch = torch.as_tensor(
                self.edges_std[1:-1], dtype=y_std.dtype, device=y_std.device
            )
        return torch.bucketize(y_std.contiguous(), self._edges_torch)

    def loss(self, logits: Tensor, y_std: Tensor) -> Tensor:
        target = self.bin_index(y_std).reshape(-1)
        return F.cross_entropy(logits.reshape(-1, self.n_bins), target)

    def to_dist(self, logits: Tensor, mu: float, sigma_ctx: float) -> PredictiveDist:
        probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()
        edges = mu + sigma_ctx * self.edges_std
        return RiemannDist(probs=probs, edges=edges)

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "n_bins": self.n_bins, "half_width": self.half_width}


HEADS: dict[str, type[RegressionHead]] = {"gaussian": GaussianHead, "riemann": RiemannHead}


def build_head(cfg: Mapping[str, Any] | str | None) -> RegressionHead:
    """Build a head from a config block such as ``{"name": "riemann", "n_bins": 64}``."""
    if cfg is None:
        return RiemannHead()
    if isinstance(cfg, str):
        return HEADS[cfg]()
    kwargs = {k: v for k, v in cfg.items() if k != "name"}
    name = str(cfg.get("name", "riemann"))
    try:
        cls = HEADS[name]
    except KeyError:
        raise KeyError(f"unknown head {name!r}; available: {sorted(HEADS)}") from None
    return cls(**kwargs)
