"""Seeding helpers."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the global ``random``, ``numpy`` and ``torch`` generators."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stream_id(name: str) -> int:
    """Map a stream name to a stable 64-bit integer (stable across processes)."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def rng_for(seed: int, stream: str) -> np.random.Generator:
    """Return an independent ``Generator`` for ``(seed, stream)``.

    Args:
        seed: the experiment seed.
        stream: a name such as ``"prior/thermo"``, ``"split/synth_id"``,
            ``"task/kshot"``. Distinct names give statistically independent
            streams, which is how we keep evaluation data out of pretraining.
    """
    return np.random.default_rng(np.random.SeedSequence([seed, stream_id(stream)]))
