"""A drop-in ``FeatureEncoder`` that survives a single-row context."""

from __future__ import annotations

import torch

from thermotfm.models.nanotabpfn.model import FeatureEncoder, NanoTabPFNModel


class SafeFeatureEncoder(FeatureEncoder):
    """``FeatureEncoder`` with a unit-scale fallback for degenerate contexts."""

    def forward(self, x: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        x = x.unsqueeze(-1)
        context = x[:, :train_test_split_index]
        mean = torch.mean(context, dim=1, keepdims=True)
        if train_test_split_index < 2:
            # torch.std would have zero degrees of freedom here: it returns NaN
            # and warns. A unit scale is the only sensible fallback when the
            # context carries no scale information.
            std = torch.ones_like(mean)
        else:
            std = torch.std(context, dim=1, keepdims=True)
        std = std + 1e-20
        x = (x - mean) / std
        x = torch.clip(x, min=-100, max=100)
        return self.linear_layer(x)


def install_safe_feature_encoder(model: NanoTabPFNModel) -> NanoTabPFNModel:
    """Replace ``model.feature_encoder`` in place, preserving its weights."""
    original = model.feature_encoder
    safe = SafeFeatureEncoder(original.linear_layer.out_features)
    safe.linear_layer = original.linear_layer
    model.feature_encoder = safe
    return model
