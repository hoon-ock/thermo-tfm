"""Write our prior tables in the on-disk format TabICL's trainer reads.

TabICL 2.2.0 ships its own pretraining loop (``python -m tabicl.train``), and
its built-in prior generators are a closed enum -- ``mlp_scm``, ``tree_scm``,
``mix_scm``, ``graph_scm``, ``dummy`` -- with **no hook for a custom generator
object**. The supported route for a custom prior is ``--prior_dir``: the
trainer reads pre-generated batches off disk through
``tabicl.prior._genload.LoadPriorDataset``.

So this module is the pipe between the project's own prior and TabICL's loop.
It writes the batch files; it does not decide what is in them. S3.1 proves the
pipe holds using random tables of the right shape; filling it with
thermodynamics is S3.2.

**Why the encoder is imported rather than reimplemented.** ``dense2sparse`` is
the part of the format most likely to drift, and CLAUDE.md's rule is not to
guess an external API. Note that ``tabicl.train.*`` is documented upstream as
non-public ("may change without notice"), and ``tabicl.prior._genload`` is
private by name, which is exactly why
``tests/test_tabicl_prior.py`` round-trips what we write back through
TabICL's own reader rather than through our own assumptions about it.

Format, from ``LoadPriorDataset._load_batch_file``: ``batch_%06d.pt`` holding
``{"X", "y", "d", "seq_lens", "train_sizes", "batch_size"}``, where ``X`` is
the flattened ``(B*T, H)`` matrix passed through ``dense2sparse`` with row
lengths ``d.repeat_interleave(T)``. The reader rebuilds it as
``sparse2dense(...).view(batch_size, seq_lens[0], -1)``, so **every table in a
file shares one sequence length** while the active feature count ``d`` may
vary per table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tabicl.prior._genload import dense2sparse

__all__ = ["write_prior_batch", "write_prior_batches"]


def _as_tensor(a, dtype=torch.float32) -> torch.Tensor:
    return a.to(dtype) if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a), dtype=dtype)


def write_prior_batch(
    path: Path,
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    *,
    train_size: int,
    n_features: int | None = None,
) -> Path:
    """Write one ``batch_*.pt`` file holding ``B`` tables of shape ``(T, H)``.

    Parameters
    ----------
    X : array of shape (B, T, H)
        One table per batch element. All tables share ``T``, which is what the
        reader assumes when it calls ``.view(batch_size, seq_lens[0], -1)``.
    y : array of shape (B, T)
        Continuous targets. Kept float32: the trainer casts to ``long`` only on
        the classification branch, so a float dtype is what selects regression.
    train_size : int
        Context/query split index, shared by every table in the batch -- the
        same convention the project's own pretraining loop uses.
    n_features : int, optional
        Active feature count per table. Defaults to ``H``; pass a smaller value
        only if the tables are zero-padded on the right.
    """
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
    """Write a sequence of ``(X, y)`` batches as ``batch_000000.pt`` onwards.

    ``LoadPriorDataset`` indexes files by position and raises on a gap, so the
    numbering is dense and starts at zero.
    """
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
