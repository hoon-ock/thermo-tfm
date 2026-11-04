"""Framing B: context from other systems, query from a held-out one.

The Stage 1 tasks put context and query inside one binary system, which asks
"can a model interpolate a curve it has partly seen". Stage 2 asks the question
the project is actually about: **can a model predict a mixture it has never
seen, from measurements on other mixtures**. That needs the context drawn from
*different* systems, which is why these override
:meth:`~thermotfm.tasks.base.Task.instances` rather than ``split_indices``.

Three hold-out axes, increasingly hard, matching plan Section 8:

``pair``       whole systems are held out. Both components may still appear in
               the context, in other mixtures. The easiest: the model has seen
               this chemistry, just not this combination.
``component``  a set of molecules is withheld; query systems are those where
               **both** components are withheld, and the context keeps only
               systems where **neither** is. Systems with one of each are
               dropped -- in the context they would leak a query component, and
               in the query set they would not be the case the name describes.
``family``     a whole chemical family is held out, on either side. The hardest,
               and the one D3 exists for.

``k`` adds that many measurements **on the target system itself** to the
context, which is the RQ5 question posed cross-system: ``k = 0`` is pure
zero-shot prediction for an unseen mixture, and larger ``k`` buys information
that no amount of other-system data can supply.

Two design points worth stating, because both would be easy to get silently
wrong:

* **The held-out partition is drawn per seed, not per system.** Every query
  system in one seed shares one training pool, so a model is never evaluated
  against a context that happens to contain the answer for one system and not
  another. It also means the seed spread measures *which systems were held
  out*, which is the variability that matters here.
* **The ``k`` target points are removed from the query set.** Scoring a model
  on rows it was just given would inflate every method that memorises its
  context, which is all of them.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.tasks.base import InsufficientRows, Task, TaskInstance
from thermotfm.tasks.featurize import FramingBFeaturizer

#: Hold-out axes, in increasing difficulty.
HOLDOUTS = ("pair", "component", "family")

#: Default cap on context rows drawn from the training systems.
#:
#: TabPFN warns above 1,000 samples on CPU (S2.2a), and the Stage 2 sweep has
#: to run on this hardware. It is a knob, not a claim about what is optimal --
#: S2.4 sweeps it.
DEFAULT_N_CONTEXT = 1000

#: Default cap on how many held-out systems are scored per seed.
DEFAULT_N_QUERY_SYSTEMS = 50

#: Default fraction withheld, **per axis**, because the axes do not scale alike.
#:
#: ``component`` withholds molecules but keeps only systems where *both* are
#: withheld, which is quadratic: 10% of molecules yields about 1% of systems --
#: 13 of 956 on D2, too few to measure anything. 30% brings it to ~100. ``pair``
#: withholds systems directly and needs no such correction. ``family`` ignores
#: the fraction entirely: it holds out one whole family.
DEFAULT_HOLDOUT_FRAC = {"pair": 0.1, "component": 0.3, "family": 0.0}


class CrossSystemTask(Task):
    """Predict a held-out system from measurements on other systems.

    Args:
        holdout: which axis defines "unseen" -- one of :data:`HOLDOUTS`.
        k: measurements on the target system added to the context. ``0`` is
            zero-shot.
        n_context: cap on context rows drawn from the training systems.
        n_query_systems: cap on held-out systems scored per seed.
        holdout_frac: fraction of the axis's units to withhold. Defaults
            per axis -- see :data:`DEFAULT_HOLDOUT_FRAC`. Ignored for
            ``holdout="family"``, which withholds one whole family.
        family: for ``holdout="family"``, hold out this named family instead of
            drawing one at random. Lets a config target the ionic liquids.
        featurizer: defaults to Framing B, which is the point of this task.
    """

    def __init__(
        self,
        holdout: str = "pair",
        *,
        k: int = 0,
        n_context: int = DEFAULT_N_CONTEXT,
        n_query_systems: int = DEFAULT_N_QUERY_SYSTEMS,
        holdout_frac: float | None = None,
        family: str | None = None,
        featurizer: Any = None,
    ) -> None:
        if holdout not in HOLDOUTS:
            raise ValueError(f"holdout must be one of {HOLDOUTS}, got {holdout!r}")
        if holdout != "family" and family is not None:
            raise ValueError("`family` only applies to holdout='family'")
        super().__init__(featurizer or FramingBFeaturizer())
        self.holdout = holdout
        self.k = int(k)
        self.n_context = int(n_context)
        self.n_query_systems = int(n_query_systems)
        self.holdout_frac = (
            DEFAULT_HOLDOUT_FRAC[holdout] if holdout_frac is None else float(holdout_frac)
        )
        self.family = family
        suffix = f"_{family}" if family else ""
        self.name = f"xsys_{holdout}{suffix}_k{self.k}"

    @property
    def stream_key(self) -> str:
        """Shared across k, so the k effect is a **paired** comparison.

        The runner seeds one stream per task. Keying it on the task name would
        put k in it, and the partition is drawn before anything k-dependent --
        so k = 0 and k = 5 would hold out entirely different systems. Measured
        on the S2.4 run, which did exactly that, they shared **1 of 50** query
        systems, and the `constant` baseline moved by 37% on D1 from the sample
        change alone.

        Dropping k from the key makes k = 0 and k = 5 share the held-out set
        *and* the context pool; only which rows become the shots differs.
        """
        suffix = f"_{self.family}" if self.family else ""
        return f"xsys_{self.holdout}{suffix}"

    # -- partitioning ------------------------------------------------------ #

    def _partition(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[set[str], set[str]]:
        """``(train ids, test ids)`` for this hold-out axis.

        Returns a partition rather than just the held-out set, because
        ``component`` has to **discard** a middle group: a system with one
        withheld component and one kept component belongs in neither side. Put
        in training it leaks a query system's component into the context; put in
        test it is not a both-components-unseen case. Dropping it is what makes
        the axis mean what its name says.
        """
        systems = np.sort(df[schema.SYSTEM_ID].unique())

        if self.holdout == "pair":
            n = max(1, int(round(self.holdout_frac * systems.size)))
            test = set(rng.choice(systems, size=min(n, systems.size), replace=False))
            return set(systems) - test, test

        pairs = df.groupby(schema.SYSTEM_ID)[[schema.COMP1, schema.COMP2]].first()

        if self.holdout == "component":
            molecules = np.sort(pd.unique(pd.concat([df[schema.COMP1], df[schema.COMP2]])))
            n = max(1, int(round(self.holdout_frac * molecules.size)))
            withheld = set(rng.choice(molecules, size=min(n, molecules.size), replace=False))
            in1 = pairs[schema.COMP1].isin(withheld)
            in2 = pairs[schema.COMP2].isin(withheld)
            test = set(pairs.index[in1 & in2])      # both components unseen
            train = set(pairs.index[~in1 & ~in2])   # neither component withheld
            return train, test                       # the one-sided middle is dropped

        families = df.groupby(schema.SYSTEM_ID)[["c1_family", "c2_family"]].first()
        available = np.sort(pd.unique(pd.concat([df["c1_family"], df["c2_family"]])))
        if self.family is not None:
            if self.family not in set(available):
                raise InsufficientRows(f"family {self.family!r} absent from this split")
            chosen = self.family
        else:
            chosen = str(rng.choice(available))
        touches = (families["c1_family"] == chosen) | (families["c2_family"] == chosen)
        # The family is held out wholesale: every system touching it is a query
        # system, and none of them is in the context.
        return set(families.index[~touches]), set(families.index[touches])

    @staticmethod
    def _spread_positions(table: pd.DataFrame, k: int) -> np.ndarray:
        """``k`` positions spread across the system's own condition range.

        Sorted by ``(x1, T_K)`` and sampled evenly rather than at random: a
        practitioner choosing k measurements would spread them, and a clumped
        draw would understate what k points are worth. On D1 and D3, where
        ``x1`` is constant, this reduces to spreading over temperature.
        """
        order = np.lexsort((table[schema.T_K].to_numpy(), table[schema.X1].to_numpy()))
        if k >= order.size:
            return order
        picks = np.linspace(0, order.size - 1, num=k).round().astype(int)
        return np.unique(order[picks])

    # -- the contract the runner uses -------------------------------------- #

    def instances(
        self, df: pd.DataFrame, rng: np.random.Generator, *, skip_unusable: bool = True
    ) -> Iterator[TaskInstance]:
        """One instance per held-out system, all sharing one training context."""
        # Both orderings of a VLE system describe the same mixture, so a
        # swapped twin in the context would leak the answer for its base.
        base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
        if base.empty:
            base = df

        train_ids, held_out = self._partition(base, rng)
        train = base[base[schema.SYSTEM_ID].isin(train_ids)]
        if train.empty or not held_out:
            if skip_unusable:
                return
            raise InsufficientRows(f"{self.name}: nothing left to train on")

        # One shared context pool per seed; see the module docstring.
        take = min(self.n_context, len(train))
        pool = train.iloc[np.sort(rng.choice(len(train), size=take, replace=False))]
        X_pool, y_pool = self.featurizer.transform(pool)

        # Eligibility before the cap, not after. A system with k or fewer rows
        # cannot support this task, and D1's median system has 3 points -- so
        # sampling first and skipping later spent 50 slots to yield 2 usable
        # systems. Filtering first makes the cap mean what it says.
        sizes = base[base[schema.SYSTEM_ID].isin(held_out)].groupby(schema.SYSTEM_ID).size()
        eligible = sorted(sizes.index[sizes > self.k])
        n_eligible = len(eligible)
        if not eligible:
            if skip_unusable:
                return
            raise InsufficientRows(
                f"{self.name}: no held-out system has more than k={self.k} rows"
            )
        targets = eligible
        if len(targets) > self.n_query_systems:
            targets = sorted(
                rng.choice(targets, size=self.n_query_systems, replace=False)
            )

        for system_id in targets:
            table = base[base[schema.SYSTEM_ID] == system_id].reset_index(drop=True)
            try:
                yield self._build_one(
                    system_id, table, X_pool, y_pool, len(train),
                    n_held_out=len(held_out), n_eligible=n_eligible,
                )
            except InsufficientRows:
                if not skip_unusable:
                    raise

    def _build_one(
        self,
        system_id: str,
        table: pd.DataFrame,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        n_train_rows: int,
        *,
        n_held_out: int,
        n_eligible: int,
    ) -> TaskInstance:
        X, y = self.featurizer.transform(table)
        if y.size <= self.k:
            raise InsufficientRows(
                f"{self.name}: {system_id} has {y.size} rows, needs more than k={self.k}"
            )

        shot = self._spread_positions(table, self.k) if self.k else np.array([], dtype=int)
        query = np.setdiff1d(np.arange(y.size), shot)
        if query.size == 0:
            raise InsufficientRows(f"{self.name}: no query rows left for {system_id}")

        X_ctx = np.vstack([X_pool, X[shot]]) if shot.size else X_pool
        y_ctx = np.concatenate([y_pool, y[shot]]) if shot.size else y_pool

        return TaskInstance(
            system_id=system_id,
            task=self.name,
            X_ctx=X_ctx,
            y_ctx=y_ctx,
            X_qry=X[query],
            y_qry=y[query],
            meta={
                "model_name": str(table[schema.MODEL_NAME].iloc[0]),
                "comp1": str(table[schema.COMP1].iloc[0]),
                "comp2": str(table[schema.COMP2].iloc[0]),
                "n_context": int(X_ctx.shape[0]),
                "n_query": int(query.size),
                "holdout": self.holdout,
                "k": self.k,
                "n_context_from_other_systems": int(X_pool.shape[0]),
                "n_train_rows_available": int(n_train_rows),
                # How much of the held-out set this k could actually be asked
                # of -- the report must not read 50 systems as 50 of 50.
                "n_systems_held_out": int(n_held_out),
                "n_systems_eligible_for_k": int(n_eligible),
                **self.featurizer.condition_indices(),
                "c1_family": str(table["c1_family"].iloc[0]),
                "c2_family": str(table["c2_family"].iloc[0]),
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "holdout": self.holdout,
            "k": self.k,
            "n_context": self.n_context,
            "n_query_systems": self.n_query_systems,
            "holdout_frac": self.holdout_frac,
            "family": self.family,
            "featurizer": self.featurizer.name,
        }
