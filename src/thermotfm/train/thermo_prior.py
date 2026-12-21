"""The thermodynamic simulator prior used for the further-pretraining comparison."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from thermotfm.generators import base
from thermotfm.generators.cross_system import ComponentPool, CrossSystemMixture
from thermotfm.tasks.featurize import CrossSystemFeaturizer, Featurizer
from thermotfm.train.priors import PriorLoader, TableSpec
from thermotfm.utils.seeding import rng_for


#: Molecules in the prior's cast. Large enough that a model cannot memorise the
#: pool, small enough that each one recurs in many mixtures -- which is the
#: whole point of cross-system. D1 has 302 molecules across 956 systems, so this
DEFAULT_POOL_SIZE = 512

#: Conditions per system inside a cross-system table. D1's median system has 21
#: points; this is deliberately smaller so that one table holds many systems.
DEFAULT_ROWS_PER_SYSTEM = 10


class CrossSystemThermoPrior(PriorLoader):
    """Cross-system: many systems per table, descriptors as features."""

    name = "thermo_b"

    def __init__(
        self,
        mixture: CrossSystemMixture,
        table_spec: TableSpec,
        *,
        batch_size: int,
        num_steps: int,
        seed: int,
        device: torch.device | str = "cpu",
        rows_per_system: int = DEFAULT_ROWS_PER_SYSTEM,
        featurizer: Featurizer | None = None,
    ) -> None:
        featurizer = featurizer or CrossSystemFeaturizer()
        if table_spec.n_features != featurizer.n_features:
            raise ValueError(
                f"table_spec.n_features={table_spec.n_features} but "
                f"{featurizer.name} produces {featurizer.n_features} features"
            )
        super().__init__(
            table_spec, batch_size=batch_size, num_steps=num_steps, seed=seed, device=device
        )
        self.mixture = mixture
        self.featurizer = featurizer
        self.rows_per_system = int(rows_per_system)

    def sample_table(
        self, rng: np.random.Generator, n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        df = self.mixture.sample_table(
            rng, n_rows=n_rows, rows_per_system=self.rows_per_system
        )
        return self.featurizer.transform(df)

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out.update(
            {
                "kind": "thermo_b",
                "weights": dict(
                    zip(self.mixture.model_names, self.mixture.model_probs.tolist(), strict=True)
                ),
                "swap_prob": self.mixture.swap_prob,
                "featurizer": self.featurizer.name,
                "pool_size": len(self.mixture.pool),
                "pool_families": self.mixture.pool.families(),
                "rows_per_system": self.rows_per_system,
                "generation_stats": self.mixture.stats.as_dict(),
            }
        )
        return out


def build_cross_system_prior(
    cfg: Mapping[str, Any],
    table_spec: TableSpec,
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> CrossSystemThermoPrior:
    """Build a :class:`CrossSystemThermoPrior` from a ``configs/prior/*.yaml`` block."""
    weights = {str(k): float(v) for k, v in dict(cfg.get("weights", {})).items()}
    if not weights:
        raise KeyError("framing_b prior config needs a non-empty 'weights' block")
    generator_cfg = base.GeneratorConfig.from_mapping(
        {**dict(cfg.get("generator", {})), "n_rows": table_spec.n_rows[0]}
    )
    pool_rng = rng_for(seed, "prior/thermo_b/pool")
    pool = ComponentPool(pool_rng, int(cfg.get("pool_size", DEFAULT_POOL_SIZE)))
    mixture = CrossSystemMixture(
        pool,
        weights,
        config=generator_cfg,
        swap_prob=float(cfg.get("swap_prob", 0.5)),
    )
    return CrossSystemThermoPrior(
        mixture,
        table_spec,
        batch_size=batch_size,
        num_steps=num_steps,
        seed=seed,
        device=device,
        rows_per_system=int(cfg.get("rows_per_system", DEFAULT_ROWS_PER_SYSTEM)),
    )


class MixedPrior(PriorLoader):
    """A per-table blend of the thermodynamic prior and the general control."""

    name = "mixed"

    def __init__(
        self,
        thermo: PriorLoader,
        general: PriorLoader,
        table_spec: TableSpec,
        *,
        thermo_frac: float,
        batch_size: int,
        num_steps: int,
        seed: int,
        device: torch.device | str = "cpu",
    ) -> None:
        if not 0.0 <= thermo_frac <= 1.0:
            raise ValueError(f"thermo_frac must be in [0, 1], got {thermo_frac}")
        super().__init__(
            table_spec, batch_size=batch_size, num_steps=num_steps, seed=seed, device=device
        )
        self.thermo = thermo
        self.general = general
        self.thermo_frac = float(thermo_frac)
        self.n_thermo_tables = 0
        self.n_general_tables = 0

    def sample_table(
        self, rng: np.random.Generator, n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if rng.random() < self.thermo_frac:
            self.n_thermo_tables += 1
            return self.thermo.sample_table(rng, n_rows)
        self.n_general_tables += 1
        return self.general.sample_table(rng, n_rows)

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        drawn = self.n_thermo_tables + self.n_general_tables
        out.update(
            {
                "kind": "mixed",
                "thermo_frac_requested": self.thermo_frac,
                # What the coin actually delivered, so a short run cannot be
                # reported as if it hit its nominal ratio.
                "thermo_frac_realised": (self.n_thermo_tables / drawn) if drawn else None,
                "n_thermo_tables": self.n_thermo_tables,
                "n_general_tables": self.n_general_tables,
                "thermo": self.thermo.describe(),
                "general": self.general.describe(),
            }
        )
        return out


def build_mixed_prior(
    cfg: Mapping[str, Any],
    table_spec: TableSpec,
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> MixedPrior:
    """Build a :class:`MixedPrior` from a ``configs/prior/*.yaml`` block."""
    from thermotfm.train.general_prior import build_general_prior

    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_steps": num_steps,
        "seed": seed,
        "device": device,
    }
    thermo_cfg = {"kind": "thermo_b", **dict(cfg.get("thermo", {}))}
    return MixedPrior(
        build_cross_system_prior(thermo_cfg, table_spec, **kwargs),
        build_general_prior(dict(cfg.get("general", {})), table_spec, **kwargs),
        table_spec,
        thermo_frac=float(cfg.get("thermo_frac", 1.0)),
        **kwargs,
    )
