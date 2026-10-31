"""The Stage 1 toy TFM: a nanoTabPFN regressor.

The architecture is the vendored ``NanoTabPFNModel``, unmodified. This module
supplies the three things that turn it into a regressor:

1. a :class:`~thermotfm.models.heads.RegressionHead` interpreting the decoder's
   ``num_outputs`` logits;
2. target standardisation with *context* statistics, inverted at prediction
   time (the vendored ``TargetEncoder`` embeds raw ``y``);
3. the :class:`~thermotfm.models.base.TFMRegressor` interface, so the toy model
   is called exactly like every baseline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thermotfm.models.base import TFMRegressor, check_context
from thermotfm.models.distributions import PredictiveDist
from thermotfm.models.heads import RegressionHead, build_head
from thermotfm.models.nanotabpfn import NanoTabPFNModel
from thermotfm.models.safe_encoder import install_safe_feature_encoder
from thermotfm.train.priors import DEGENERATE_CONTEXT_SIGMA
from thermotfm.utils.device import resolve_device

MIN_SIGMA = 1e-6


@dataclass(frozen=True)
class ToyTFMArch:
    """Architecture of the toy model. Identical across both pretraining arms."""

    embedding_size: int = 96
    num_attention_heads: int = 4
    mlp_hidden_size: int = 192
    num_layers: int = 3

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> ToyTFMArch:
        if data is None:
            return cls()
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in fields})


class NanoTabPFNRegressor(TFMRegressor):
    """In-context regressor wrapping the vendored nanoTabPFN architecture.

    Args:
        model: the ``NanoTabPFNModel``. Its ``num_outputs`` must equal
            ``head.num_outputs``.
        head: output head defining the loss and the predictive distribution.
        device: where to run. ``"auto"`` picks cuda > mps > cpu.
        name: label used in result tables, e.g. ``"toy_tfm_thermo"``.
        default_sigma: fallback context std when the context has one row, or
            all its targets are equal, so the z-scoring would divide by zero.
            Defaults to
            :data:`~thermotfm.train.priors.DEGENERATE_CONTEXT_SIGMA`, which is
            what the prior loader uses during pretraining. These two must
            agree: the model learns what a "1 sigma" target looks like under
            the training convention, and using a different one at inference
            rescales every prediction by a constant factor.
    """

    def __init__(
        self,
        model: NanoTabPFNModel,
        head: RegressionHead,
        *,
        device: str | torch.device = "auto",
        name: str = "toy_tfm",
        default_sigma: float = DEGENERATE_CONTEXT_SIGMA,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.head = head
        self.name = name
        self.default_sigma = float(default_sigma)
        self._X_ctx: np.ndarray | None = None
        self._y_ctx_std: np.ndarray | None = None
        self._mu = 0.0
        self._sigma = 1.0

    # -- construction ------------------------------------------------------ #

    @classmethod
    def build(
        cls,
        arch: ToyTFMArch | Mapping[str, Any] | None = None,
        head: RegressionHead | Mapping[str, Any] | str | None = None,
        **kwargs: Any,
    ) -> NanoTabPFNRegressor:
        """Create a fresh (untrained) regressor from config blocks."""
        arch = arch if isinstance(arch, ToyTFMArch) else ToyTFMArch.from_mapping(arch)
        head = head if isinstance(head, RegressionHead) else build_head(head)
        model = NanoTabPFNModel(
            embedding_size=arch.embedding_size,
            num_attention_heads=arch.num_attention_heads,
            mlp_hidden_size=arch.mlp_hidden_size,
            num_layers=arch.num_layers,
            num_outputs=head.num_outputs,
        )
        # Single construction point, so training and inference share the fix.
        install_safe_feature_encoder(model)
        obj = cls(model, head, **kwargs)
        obj.arch = arch
        return obj

    # -- TFMRegressor interface -------------------------------------------- #

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> NanoTabPFNRegressor:
        """Store the context and the standardisation it implies.

        No gradient step is taken: conditioning on the context happens inside
        the forward pass of :meth:`predict_dist`.
        """
        X_ctx, y_ctx = check_context(X_ctx, y_ctx)
        self._mu = float(np.mean(y_ctx))
        sigma = float(np.std(y_ctx))
        self._sigma = sigma if sigma > MIN_SIGMA else self.default_sigma
        self._X_ctx = X_ctx
        self._y_ctx_std = (y_ctx - self._mu) / self._sigma
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        if self._X_ctx is None or self._y_ctx_std is None:
            raise RuntimeError("call fit() before predict_dist()")
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        if X_qry.shape[1] != self._X_ctx.shape[1]:
            raise ValueError(
                f"query has {X_qry.shape[1]} features, context has {self._X_ctx.shape[1]}"
            )

        split = self._X_ctx.shape[0]
        x = torch.from_numpy(np.concatenate([self._X_ctx, X_qry], axis=0)).to(
            torch.float32
        ).unsqueeze(0).to(self.device)
        y = torch.from_numpy(self._y_ctx_std).to(torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model((x, y), train_test_split_index=split).squeeze(0)
        return self.head.to_dist(logits, mu=self._mu, sigma_ctx=self._sigma)

    # -- persistence ------------------------------------------------------- #

    def save(self, path: str | Path) -> Path:
        """Write weights plus everything needed to rebuild the model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "arch": asdict(getattr(self, "arch", ToyTFMArch())),
                "head": self.head.config(),
                "name": self.name,
                "default_sigma": self.default_sigma,
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls, path: str | Path, *, device: str | torch.device = "auto", name: str | None = None
    ) -> NanoTabPFNRegressor:
        """Rebuild a regressor saved by :meth:`save`."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        head = build_head(dict(ckpt["head"]))
        obj = cls.build(
            ToyTFMArch(**ckpt["arch"]),
            head,
            device=device,
            name=name or ckpt.get("name", "toy_tfm"),
            default_sigma=ckpt.get("default_sigma", DEGENERATE_CONTEXT_SIGMA),
        )
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.to(obj.device).eval()
        return obj
