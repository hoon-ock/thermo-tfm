"""A drop-in ``FeatureEncoder`` that survives a single-row context.

The vendored ``FeatureEncoder`` normalises features with context statistics::

    std = torch.std(x[:, :train_test_split_index], dim=1, keepdims=True) + 1e-20

With one context row ``torch.std`` has zero degrees of freedom and returns
NaN, so every prediction becomes NaN. The S1.4 k-shot task evaluates k = 1
explicitly, and the prior's ``min_context`` is 1, so this case has to work in
both training and inference.

Rather than edit the vendored file -- which the NOTICE and
``tests/test_vendored_nanotabpfn.py`` promise is byte-identical to upstream --
the encoder is subclassed and swapped in at the single point where the model is
constructed.

Behaviour is **identical to upstream whenever the standard deviation is
finite**, which includes the constant-feature case: upstream's ``0 / 1e-20``
already evaluates to exactly 0, and that is left alone. Only non-finite
entries, i.e. a context of fewer than two rows, fall back to a unit scale --
the only sensible choice when the context carries no scale information at all.
"""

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
