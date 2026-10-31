"""The general-purpose prior: the control arm.

Random-MLP tables, the family nanoTabPFN's own prior is drawn from: sample
inputs, push them through a randomly initialised multi-layer perceptron with a
random depth, width and activation, and read one output as the target.

Matching the thermodynamic prior
--------------------------------
A control is only a control if it differs in the intended way. Beyond the
shared :class:`TableSpec` (feature count, row count, context size, noise), two
*structural* quirks of the thermodynamic tables are reproduced here on purpose:

* **Quantized features.** A Framing A table holds 1-5 discrete temperature
  levels, so one of its two features takes very few distinct values. Without
  this, a model pretrained on the thermodynamic prior would gain an advantage
  simply from having seen near-degenerate columns before -- an advantage about
  table *shape*, not about physics.
* **Clustered inputs.** Composition grids are often dense near one end, so the
  input distribution choices include a skewed Beta alongside uniform and
  normal.

What is deliberately *not* matched is the function class: smoothness,
monotonicity, the pure-component limits and Gibbs-Duhem consistency are exactly
the structure the thermodynamic prior is supposed to supply.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from thermotfm.train.priors import MIN_SIGMA, PriorLoader, TableSpec

ACTIVATIONS: dict[str, Any] = {
    "tanh": np.tanh,
    "relu": lambda z: np.maximum(z, 0.0),
    "gelu": lambda z: 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3))),
    "sin": np.sin,
    "identity": lambda z: z,
}


@dataclass(frozen=True)
class GeneralPriorConfig:
    """Settings of the random-MLP prior.

    Attributes:
        n_hidden_layers: inclusive range of hidden layers.
        hidden_width: inclusive range of units per hidden layer.
        activations: names drawn from per table.
        input_distributions: ``uniform``, ``normal`` or ``clustered`` (Beta).
        noise_sigma_range: log-uniform noise std, in units of the z-scored
            target. Matched to the thermodynamic prior's band.
        dropout_prob: fraction of hidden units zeroed per table, as in TabPFN's
            prior; creates tables where some structure is unreachable.
        quantize_prob: probability that a feature column is quantized.
        quantize_levels: inclusive range of distinct values when quantizing,
            matching the thermodynamic prior's temperature-level count.
        weight_gain: multiplier on the He-style weight scale.
    """

    n_hidden_layers: tuple[int, int] = (1, 3)
    hidden_width: tuple[int, int] = (4, 32)
    activations: Sequence[str] = field(default_factory=lambda: ["tanh", "relu", "gelu", "sin"])
    input_distributions: Sequence[str] = field(
        default_factory=lambda: ["uniform", "normal", "clustered"]
    )
    noise_sigma_range: tuple[float, float] = (0.005, 0.05)
    dropout_prob: float = 0.15
    quantize_prob: float = 0.5
    quantize_levels: tuple[int, int] = (1, 5)
    weight_gain: float = 1.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> GeneralPriorConfig:
        if data is None:
            return cls()
        fields = set(cls.__dataclass_fields__)
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in fields:
                continue
            if key in {"n_hidden_layers", "hidden_width", "noise_sigma_range", "quantize_levels"}:
                value = tuple(value)
            kwargs[key] = value
        return cls(**kwargs)


def _sample_inputs(
    rng: np.random.Generator, n_rows: int, n_features: int, cfg: GeneralPriorConfig
) -> np.ndarray:
    """Draw the feature matrix, including the quantization quirk."""
    X = np.empty((n_rows, n_features), dtype=float)
    for j in range(n_features):
        kind = str(rng.choice(cfg.input_distributions))
        if kind == "uniform":
            col = rng.uniform(-1.0, 1.0, size=n_rows)
        elif kind == "normal":
            col = rng.normal(0.0, 1.0, size=n_rows)
        elif kind == "clustered":
            a, b = (0.6, 2.5) if rng.random() < 0.5 else (2.5, 0.6)
            col = 2.0 * rng.beta(a, b, size=n_rows) - 1.0
        else:
            raise ValueError(f"unknown input distribution {kind!r}")

        if rng.random() < cfg.quantize_prob:
            lo, hi = cfg.quantize_levels
            n_levels = int(rng.integers(lo, hi + 1))
            levels = np.sort(rng.uniform(col.min(), col.max(), size=n_levels))
            col = levels[np.repeat(np.arange(n_levels), int(np.ceil(n_rows / n_levels)))[:n_rows]]
        X[:, j] = col
    return X


def sample_random_mlp_table(
    rng: np.random.Generator, n_rows: int, n_features: int, cfg: GeneralPriorConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one random-MLP table.

    Returns:
        ``(X, y)``. ``y`` is z-scored before noise is added, so the noise band
        means the same thing here as in the thermodynamic prior.
    """
    X = _sample_inputs(rng, n_rows, n_features, cfg)

    n_layers = int(rng.integers(cfg.n_hidden_layers[0], cfg.n_hidden_layers[1] + 1))
    activation = ACTIVATIONS[str(rng.choice(cfg.activations))]

    h = (X - X.mean(axis=0)) / np.where(X.std(axis=0) < MIN_SIGMA, 1.0, X.std(axis=0))
    for _ in range(n_layers):
        width = int(rng.integers(cfg.hidden_width[0], cfg.hidden_width[1] + 1))
        W = rng.normal(0.0, cfg.weight_gain / np.sqrt(h.shape[1]), size=(h.shape[1], width))
        b = rng.normal(0.0, 0.3, size=width)
        h = activation(h @ W + b)
        if cfg.dropout_prob > 0:
            keep = rng.random(width) >= cfg.dropout_prob
            if keep.any():
                h = h * keep
    w_out = rng.normal(0.0, 1.0 / np.sqrt(h.shape[1]), size=h.shape[1])
    y = h @ w_out

    sigma = y.std()
    y = (y - y.mean()) / (sigma if sigma > MIN_SIGMA else 1.0)
    lo, hi = cfg.noise_sigma_range
    y = y + rng.normal(0.0, float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), size=n_rows)
    return X, y


class GeneralPrior(PriorLoader):
    """Random-MLP prior, the control arm of the Stage 1 comparison."""

    name = "general"

    def __init__(
        self,
        config: GeneralPriorConfig,
        table_spec: TableSpec,
        *,
        batch_size: int,
        num_steps: int,
        seed: int,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(
            table_spec, batch_size=batch_size, num_steps=num_steps, seed=seed, device=device
        )
        self.config = config

    def sample_table(
        self, rng: np.random.Generator, n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        return sample_random_mlp_table(rng, n_rows, self.table_spec.n_features, self.config)

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["kind"] = "general"
        out["generator"] = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in self.config.__dict__.items()
        }
        return out


def build_general_prior(
    cfg: Mapping[str, Any],
    table_spec: TableSpec,
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> GeneralPrior:
    """Build a :class:`GeneralPrior` from a ``configs/prior/*.yaml`` block."""
    return GeneralPrior(
        GeneralPriorConfig.from_mapping(cfg),
        table_spec,
        batch_size=batch_size,
        num_steps=num_steps,
        seed=seed,
        device=device,
    )
