"""Device selection, matching nanoTabPFN's precedence (cuda > mps > cpu)."""

from __future__ import annotations

import torch


def get_default_device() -> torch.device:
    """Return the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(spec: str | torch.device | None) -> torch.device:
    """Resolve a config string (``"auto"``, ``"cpu"``, ``"mps"``, ``"cuda"``)."""
    if spec is None or spec == "auto":
        return get_default_device()
    return torch.device(spec)
