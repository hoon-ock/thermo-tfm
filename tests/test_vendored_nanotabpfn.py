"""Guard the vendored nanoTabPFN copy.

The NOTICE file claims ``model.py`` is byte-identical to upstream commit
6071eec. If someone edits it, the regression head's "no architecture change"
story quietly stops being true, so the checksum is asserted here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from thermotfm.models.nanotabpfn import NanoTabPFNModel

VENDOR_DIR = Path(__file__).resolve().parents[1] / "src" / "thermotfm" / "models" / "nanotabpfn"
UPSTREAM_SHA256 = "a295d6779c5ecbd84534c0ae670fa69e3e9b22d095505cedcbe47d6e5dba33cb"


def test_vendored_model_is_unmodified() -> None:
    digest = hashlib.sha256((VENDOR_DIR / "model.py").read_bytes()).hexdigest()
    assert digest == UPSTREAM_SHA256, (
        "src/thermotfm/models/nanotabpfn/model.py differs from the vendored upstream "
        "commit. Keep it unmodified and put changes in heads.py / toy_tfm.py, or "
        "update NOTICE and this checksum deliberately."
    )


def test_license_and_notice_present() -> None:
    assert "Apache License" in (VENDOR_DIR / "LICENSE").read_text()[:200]
    assert "Commit:" in (VENDOR_DIR / "NOTICE").read_text()


def test_output_head_is_arbitrary_width() -> None:
    """The architecture claim the regression head rests on: num_outputs is free."""
    for num_outputs in (2, 64):
        model = NanoTabPFNModel(
            embedding_size=16,
            num_attention_heads=2,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=num_outputs,
        )
        x = torch.randn(3, 20, 2)
        y = torch.randn(3, 12)
        out = model((x, y), train_test_split_index=12)
        assert out.shape == (3, 8, num_outputs)


def test_prediction_is_invariant_to_context_row_order() -> None:
    """No positional encoding over rows, so context order must not matter.

    This is the architectural invariance underlying in-context learning; it is
    asserted here rather than reported as a research metric.
    """
    torch.manual_seed(0)
    model = NanoTabPFNModel(
        embedding_size=32, num_attention_heads=4, mlp_hidden_size=64, num_layers=2, num_outputs=8
    ).eval()
    x_ctx, x_qry = torch.randn(1, 30, 3), torch.randn(1, 7, 3)
    y_ctx = torch.randn(1, 30)

    perm = torch.randperm(30)
    with torch.no_grad():
        a = model((torch.cat([x_ctx, x_qry], 1), y_ctx), train_test_split_index=30)
        b = model(
            (torch.cat([x_ctx[:, perm], x_qry], 1), y_ctx[:, perm]), train_test_split_index=30
        )
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
