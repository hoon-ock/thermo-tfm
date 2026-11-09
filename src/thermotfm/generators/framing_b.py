"""Framing B tables: many systems per table, molecules that recur.

Framing A asks "interpolate a curve you have partly seen". Framing B asks the
question the project is about -- "predict a mixture you have never seen, from
measurements on *other* mixtures" -- and that needs two things the Stage 1
generators do not provide.

**A pool of molecules.** `base.sample_pair` invents two brand-new components per
system and names them after it (``f"{system_id}_c1"``), so no molecule ever
appears in two mixtures. Under that scheme a model cannot learn anything
transferable about a component, and `CrossSystemTask(holdout="component")` and
``holdout="family"`` are vacuous -- every held-out molecule is unseen by
construction. :class:`ComponentPool` samples a fixed cast once and draws pairs
from it, so the same molecule carries the same descriptor block everywhere.

**Many systems per table.** One prior table has to contain a population of
mixtures for a context/query split across systems to mean anything.

Everything thermodynamic is reused unchanged: each module's ``sample_params``
and ``ln_gammas``, the rejection accounting, and
``registry.analytic_ln_gammas`` for the exact curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets.descriptors import DESCRIPTOR_NAMES
from thermotfm.generators import base, registry
from thermotfm.generators.synth_descriptors import descriptor_values, family_of_latents

__all__ = ["PooledComponent", "ComponentPool", "FramingBMixture"]


@dataclass(frozen=True)
class PooledComponent:
    """One fictitious molecule: its latents, its descriptors, its family.

    The descriptor block is drawn **once**, when the pool is built, and reused
    in every mixture this molecule appears in. Redrawing per system would mean
    the same name described a different molecule each time, which is the
    Framing B equivalent of a leak.
    """

    latent: base.LatentComponent
    descriptors: dict[str, float]
    family: str

    @property
    def name(self) -> str:
        return self.latent.name


class ComponentPool:
    """A fixed cast of fictitious molecules to draw mixtures from."""

    def __init__(self, rng: np.random.Generator, n_components: int, *, prefix: str = "mol") -> None:
        if n_components < 2:
            raise ValueError(f"need at least 2 components, got {n_components}")
        self.components: list[PooledComponent] = []
        for i in range(n_components):
            latent = base.sample_component(rng, f"{prefix}_{i:05d}")
            self.components.append(
                PooledComponent(
                    latent=latent,
                    descriptors=descriptor_values(rng, latent),
                    family=family_of_latents(latent),
                )
            )

        # Precomputed once: attaching descriptors row by row cost 62% of
        # generation time (42 pandas __setitem__ calls per system). With a
        # matrix the whole table is two array lookups.
        self._index = {c.name: i for i, c in enumerate(self.components)}
        self._matrix = np.array(
            [[c.descriptors[name] for name in DESCRIPTOR_NAMES] for c in self.components],
            dtype=float,
        )
        self._families = np.array([c.family for c in self.components], dtype=object)

    def __len__(self) -> int:
        return len(self.components)

    def blocks_for(self, names) -> tuple[np.ndarray, np.ndarray]:
        """``(descriptors, families)`` for a sequence of molecule names."""
        idx = np.fromiter((self._index[n] for n in names), dtype=int, count=len(names))
        return self._matrix[idx], self._families[idx]

    def sample_pair(self, rng: np.random.Generator) -> tuple[PooledComponent, PooledComponent]:
        """Two distinct molecules from the pool."""
        i, j = rng.choice(len(self.components), size=2, replace=False)
        return self.components[int(i)], self.components[int(j)]

    def families(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.components:
            out[c.family] = out.get(c.family, 0) + 1
        return out


def attach_descriptors(df: pd.DataFrame, pool: ComponentPool) -> pd.DataFrame:
    """Add the ``c1_*``/``c2_*`` blocks for a whole table, by molecule name.

    Attached **after** any component swap and for the whole table at once, not
    per system. Both matter:

    * doing it by name means a swapped row automatically gets the right
      molecule's descriptors, so the Framing B half of the swap trap cannot
      recur in this path at all;
    * doing it once per table replaces ~42 pandas column assignments per
      system with two array lookups, which was 62% of generation time.

    Column names match `descriptors.descriptor_columns`, which is what
    `FramingBFeaturizer` selects by.
    """
    pieces = [df.reset_index(drop=True)]
    for prefix, col in (("c1", schema.COMP1), ("c2", schema.COMP2)):
        block, families = pool.blocks_for(df[col].to_numpy())
        pieces.append(
            pd.DataFrame(
                block, columns=[f"{prefix}_{name}" for name in DESCRIPTOR_NAMES]
            )
        )
        pieces.append(pd.DataFrame({f"{prefix}_family": families}))
    return pd.concat(pieces, axis=1)


class FramingBMixture:
    """Draw multi-system Framing B tables from a component pool.

    ``weights`` selects the thermodynamic model per system, exactly as
    `MixtureGenerator` does, so the model-form mixture of the prior is
    unchanged from `configs/prior/thermo_acm.yaml`.
    """

    def __init__(
        self,
        pool: ComponentPool,
        weights: dict[str, float],
        *,
        config: base.GeneratorConfig | None = None,
        swap_prob: float = 0.5,
    ) -> None:
        self.pool = pool
        names = sorted(weights)
        total = float(sum(weights[n] for n in names))
        if total <= 0:
            raise ValueError("weights must sum to a positive number")
        self.model_names = names
        self.model_probs = np.array([weights[n] / total for n in names], dtype=float)
        self.config = config or base.GeneratorConfig()
        self.swap_prob = float(swap_prob)
        self.stats = base.GenerationStats()

    # -- one system -------------------------------------------------------- #

    def sample_system(
        self,
        rng: np.random.Generator,
        system_id: str,
        *,
        n_rows: int,
        pool: "ComponentPool | None" = None,
        pmap: base.ParamMap | None = None,
        model_name: str | None = None,
    ) -> base.SystemDraw:
        """One binary system on ``n_rows`` conditions, with descriptors attached.

        ``pmap`` is the table's shared latents-to-parameters law. Passing it in
        is what makes a table learnable in context; see
        :meth:`sample_table`. Left unset it is drawn here, which is only
        correct for a one-system table.
        """
        cfg = self.config.with_overrides(n_rows=n_rows)
        if model_name is None:
            model_name = self.model_names[
                int(rng.choice(len(self.model_names), p=self.model_probs))
            ]
        module = registry.GENERATORS[model_name]

        c1, c2 = (pool or self.pool).sample_pair(rng)
        if pmap is None:
            pmap = base.sample_param_map(rng)
        params = module.sample_params(rng, c1.latent, c2.latent, pmap, cfg)
        T, x1 = base.sample_grid(rng, cfg)

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                ln_g1, ln_g2 = registry.analytic_ln_gammas(
                    model_name, params.__dict__, x1, T
                )
            except FloatingPointError as exc:
                raise base.RejectedTable("numerical_failure") from exc

        df = base.assemble_table(
            system_id=system_id,
            c1=c1.latent,
            c2=c2.latent,
            T=T,
            x1=x1,
            ln_gamma1=ln_g1,
            ln_gamma2=ln_g2,
            model_name=model_name,
            source=cfg.source,
        )
        df = base.finalize(base.add_noise(rng, df, cfg), cfg)
        if rng.random() < self.swap_prob:
            # Schema-only here on purpose: descriptors are attached by name
            # once the whole table is assembled, so they follow the swap for
            # free. `base.swap_components` is still descriptor-aware for every
            # other caller.
            df = base.swap_components(df)
        return base.SystemDraw(
            table=df, model_name=model_name, params=params, components=(c1.latent, c2.latent)
        )

    #: Component slots per molecule inside one table. A molecule that appears
    #: once tells the model nothing transferable about it, so the cast is sized
    #: from the number of systems rather than fixed. This is a property of what
    #: Framing B asks, not a match to any dataset.
    APPEARANCES_PER_MOLECULE = 6.0

    @staticmethod
    def pool_size_for(n_systems: int) -> int:
        """How many molecules a table of ``n_systems`` mixtures should draw from."""
        return max(4, int(round(2 * n_systems / FramingBMixture.APPEARANCES_PER_MOLECULE)))

    # -- a table of many systems ------------------------------------------- #

    def sample_table(
        self,
        rng: np.random.Generator,
        *,
        n_rows: int,
        rows_per_system: int,
        prefix: str = "sys",
    ) -> pd.DataFrame:
        """A table of exactly ``n_rows`` rows, spread over whole systems.

        ``PriorLoader._draw_standardized_table`` asserts the exact row count, so
        the last system is trimmed rather than the table padded -- padding would
        duplicate conditions and hand the model a free repeated row.
        """
        if rows_per_system < 2:
            raise ValueError(f"rows_per_system must be >= 2, got {rows_per_system}")

        # One table is one self-contained world, and both halves of that matter.
        #
        # *One parameter law.* Plan Section 7 says to randomise the functional
        # form per *table*. In Framing A a table is a single system so the
        # distinction was invisible, and drawing a fresh ParamMap per system
        # carried over silently. Here it breaks the premise of in-context
        # learning: if every system follows its own random law, the context
        # says nothing about the query. Measured before the fix, descriptors
        # predicted a system's mean GE/RT with R^2 = 0.011.
        #
        # *Its own cast.* The pool is redrawn per table and is small relative
        # to the number of component slots, so molecules recur *within* the
        # table -- which is what `holdout="component"` asks about. A single
        # pool fixed across the whole run gave 1.99 appearances per molecule
        # and would also let a long pretraining run memorise the cast.
        # *One physics.* Plan Section 7 asks for a mixture of thermodynamic
        # models so the prior carries model-form uncertainty -- but that
        # mixture belongs *across* tables. Drawing NRTL or Wilson per system
        # inside one table means the same pair of molecules maps to a
        # different curve depending on a coin flip the model cannot see, which
        # is unlearnable noise rather than diversity. Measured: an oracle given
        # the true latents scores R^2 = -0.08 on a mixed table and +0.59 on a
        # single-model one. Framing A never hit this because one table was one
        # system.
        n_systems = max(1, -(-n_rows // rows_per_system))
        pool = ComponentPool(
            rng, max(4, min(len(self.pool), self.pool_size_for(n_systems))), prefix="tmol"
        )
        pmap = base.sample_param_map(rng)
        model_name = self.model_names[
            int(rng.choice(len(self.model_names), p=self.model_probs))
        ]

        frames: list[pd.DataFrame] = []
        collected = 0
        index = 0
        attempts = 0
        max_attempts = max(32, 8 * (n_rows // rows_per_system + 1))
        while collected < n_rows:
            attempts += 1
            if attempts > max_attempts:
                raise base.RejectedTable("framing_b_table_attempts_exhausted")
            want = min(rows_per_system, n_rows - collected)
            try:
                draw = self.sample_system(
                    rng, f"{prefix}_{index:05d}", n_rows=max(want, 2),
                    pool=pool, pmap=pmap, model_name=model_name,
                )
            except base.RejectedTable as exc:
                self.stats.record_rejection(str(exc))
                continue
            # Counted in *systems*, the same unit `record_rejection` counts, so
            # `rejection_rate` has a denominator. This increment was missing
            # until 2026-11-06: `sample_system` here inlines what Framing A
            # gets from `base.sample_valid_table`, which does both halves of
            # the accounting, and only the reject half was carried over. The
            # rate was therefore structurally 1.0 whenever anything was
            # rejected -- see the correction in the S3.2 log.
            self.stats.accepted += 1
            table = draw.table.iloc[:want]
            frames.append(table)
            collected += len(table)
            index += 1
        out = pd.concat(frames, ignore_index=True)
        if len(out) != n_rows:
            raise AssertionError(f"built {len(out)} rows, wanted {n_rows}")
        return attach_descriptors(out, pool)
