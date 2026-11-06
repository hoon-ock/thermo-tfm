"""One entry point that turns a prior config into a loader."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from thermotfm.train.general_prior import build_general_prior
from thermotfm.train.priors import PriorLoader, TableSpec

BUILDERS = {"thermo": None, "thermo_b": None, "mixed": None, "general": build_general_prior}


def build_prior(
    cfg: Mapping[str, Any],
    table_spec: TableSpec,
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> PriorLoader:
    """Build the prior named by ``cfg["kind"]``.

    ``thermo`` is Framing A (2 columns, one system per table), ``thermo_b`` is
    Framing B (42 columns, many systems per table), ``general`` is the matched
    random-MLP control and is width-agnostic, so it serves both.
    """
    kind = str(cfg.get("kind", "")).lower()
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_steps": num_steps,
        "seed": seed,
        "device": device,
    }
    if kind == "thermo":
        from thermotfm.train.thermo_prior import build_thermo_prior

        return build_thermo_prior(cfg, table_spec, **kwargs)
    if kind == "thermo_b":
        from thermotfm.train.thermo_prior import build_framing_b_prior

        return build_framing_b_prior(cfg, table_spec, **kwargs)
    if kind == "mixed":
        from thermotfm.train.thermo_prior import build_mixed_prior

        return build_mixed_prior(cfg, table_spec, **kwargs)
    if kind == "general":
        return build_general_prior(cfg, table_spec, **kwargs)
    raise KeyError(
        f"unknown prior kind {kind!r}; expected one of {sorted(BUILDERS)}"
    )
