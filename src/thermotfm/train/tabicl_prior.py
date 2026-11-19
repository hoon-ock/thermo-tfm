"""Write our prior tables in the on-disk format TabICL's trainer reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tabicl.prior._genload import dense2sparse

__all__ = ["write_prior_batch", "write_prior_batches"]


def _as_tensor(a, dtype=torch.float32) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a.to(dtype)
    return torch.as_tensor(np.asarray(a), dtype=dtype)


def write_prior_batch(
    path: Path,
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    *,
    train_size: int,
    n_features: int | None = None,
) -> Path:
    """Write one ``batch_*.pt`` file holding ``B`` tables of shape ``(T, H)``."""
    X = _as_tensor(X)
    y = _as_tensor(y)
    if X.dim() != 3:
        raise ValueError(f"X must be (B, T, H), got {tuple(X.shape)}")
    if y.shape != X.shape[:2]:
        raise ValueError(f"y must be (B, T)={tuple(X.shape[:2])}, got {tuple(y.shape)}")
    batch_size, seq_len, width = X.shape
    d_value = width if n_features is None else int(n_features)
    if not 0 < d_value <= width:
        raise ValueError(f"n_features must be in (0, {width}], got {d_value}")
    if not 0 < train_size < seq_len:
        raise ValueError(f"train_size must be in (0, {seq_len}), got {train_size}")

    d = torch.full((batch_size,), d_value, dtype=torch.long)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
    train_sizes = torch.full((batch_size,), int(train_size), dtype=torch.long)

    # Exactly the encoding the reader inverts; see the module docstring.
    flat = X.reshape(-1, width)
    sparse = dense2sparse(flat, d.repeat_interleave(seq_len))

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "X": sparse,
            "y": y,
            "d": d,
            "seq_lens": seq_lens,
            "train_sizes": train_sizes,
            "batch_size": batch_size,
        },
        path,
    )
    return path


def write_prior_batches(
    tables,
    out_dir: str | Path,
    *,
    train_size: int,
    n_features: int | None = None,
) -> list[Path]:
    """Write a sequence of ``(X, y)`` batches as ``batch_000000.pt`` onwards."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (X, y) in enumerate(tables):
        written.append(
            write_prior_batch(
                out_dir / f"batch_{i:06d}.pt", X, y,
                train_size=train_size, n_features=n_features,
            )
        )
    if written:
        first = torch.load(written[0], map_location="cpu", weights_only=True)
        (out_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "n_batches": len(written),
                    "batch_size": int(first["batch_size"]),
                    "seq_len": int(first["seq_lens"][0]),
                    "n_features": int(first["d"][0]),
                    "train_size": int(first["train_sizes"][0]),
                    "written_by": "thermotfm.train.tabicl_prior",
                },
                indent=2,
            )
        )
    return written
