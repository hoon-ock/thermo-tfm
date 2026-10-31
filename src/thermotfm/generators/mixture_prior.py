"""Mixing several thermodynamic models inside one prior.

Plan Section 7.4: the thermodynamic model is chosen **per table**, so the prior
carries model-form uncertainty instead of overfitting to a single functional
form. The same class builds the frozen evaluation sets, with different weights
(e.g. UNIQUAC-only for the model-form OOD split).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.generators import base, registry


class MixtureGenerator:
    """Samples tables from a weighted mixture of thermodynamic models.

    Args:
        weights: model name -> unnormalised weight, e.g. ``{"nrtl": 0.5,
            "wilson": 0.5}``. Names must be registered in
            :mod:`thermotfm.generators.registry`.
        config: generator settings shared by every model.
        swap_prob: probability of applying the component-order swap to a drawn
            table. 0.5 makes the prior symmetric in component ordering, which is
            the augmentation of plan Section 4.
    """

    def __init__(
        self,
        weights: Mapping[str, float],
        config: base.GeneratorConfig | None = None,
        swap_prob: float = 0.5,
    ) -> None:
        if not weights:
            raise ValueError("weights must be non-empty")
        total = float(sum(weights.values()))
        if total <= 0:
            raise ValueError("weights must sum to a positive number")
        self.names: list[str] = list(weights)
        self.probs = np.array([weights[n] / total for n in self.names], dtype=float)
        self.modules = [registry.get_generator(n) for n in self.names]
        self.config = config or base.GeneratorConfig()
        self.swap_prob = float(swap_prob)
        self.stats = base.GenerationStats()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        mix = ", ".join(f"{n}={p:.2f}" for n, p in zip(self.names, self.probs, strict=True))
        return f"MixtureGenerator({mix}, swap_prob={self.swap_prob})"

    def sample_system(self, rng: np.random.Generator, system_id: str) -> base.SystemDraw:
        """Draw one valid system, retrying rejected draws and counting them.

        Returns the full :class:`~thermotfm.generators.base.SystemDraw`, so the
        caller can record the exact parameters alongside the measurements.
        """
        index = int(rng.choice(len(self.names), p=self.probs))
        module = self.modules[index]
        draw_box: list[base.SystemDraw] = []

        def generate(r, cfg, sid):
            draw = module.sample_system(r, cfg, sid)
            draw_box.clear()
            draw_box.append(draw)
            return draw.table

        df = base.sample_valid_table(rng, self.config, generate, system_id, self.stats)
        draw = draw_box[-1]
        if rng.random() < self.swap_prob:
            df = base.swap_components(df)
            df[schema.SYSTEM_ID] = system_id  # keep the caller's id after the swap
            # The stored parameters describe the ORIGINAL ordering, so mark the
            # draw as swapped rather than silently mismatching them.
            return base.SystemDraw(
                table=df, model_name=draw.model_name + "_swapped", params=draw.params,
                components=draw.components,
            )
        return base.SystemDraw(
            table=df, model_name=draw.model_name, params=draw.params, components=draw.components
        )

    def sample_table(self, rng: np.random.Generator, system_id: str) -> pd.DataFrame:
        """Draw one valid table, retrying rejected draws and counting them."""
        return self.sample_system(rng, system_id).table

    def sample_dataset(
        self, rng: np.random.Generator, n_systems: int, *, prefix: str = "sys"
    ) -> pd.DataFrame:
        """Draw ``n_systems`` tables and concatenate them into one dataset.

        System ids are ``f"{prefix}_{i:05d}"``, so a dataset can be sliced back
        into tables by ``groupby(schema.SYSTEM_ID)``.
        """
        frames = [
            self.sample_table(rng, f"{prefix}_{i:05d}") for i in range(n_systems)
        ]
        out = pd.concat(frames, ignore_index=True)
        return schema.validate_table(out)


def mixture_from_config(cfg: Mapping[str, object]) -> MixtureGenerator:
    """Build a :class:`MixtureGenerator` from a ``prior``/``generator`` config block.

    Expected keys: ``weights`` (mapping), ``swap_prob`` (float, optional) and any
    :class:`~thermotfm.generators.base.GeneratorConfig` field at the same level
    or nested under ``generator``.
    """
    weights = cfg.get("weights")
    if not isinstance(weights, Mapping):
        raise ValueError("prior config needs a 'weights' mapping of model name -> weight")
    gen_block = cfg.get("generator", cfg)
    assert isinstance(gen_block, Mapping)
    return MixtureGenerator(
        weights={str(k): float(v) for k, v in weights.items()},
        config=base.GeneratorConfig.from_mapping(gen_block),
        swap_prob=float(cfg.get("swap_prob", 0.5)),  # type: ignore[arg-type]
    )
