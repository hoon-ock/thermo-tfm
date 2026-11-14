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

A **ladder over several ``k`` needs one more thing**, and it is not optional.
``stream_key`` already shares the partition across ``k``, but eligibility
defaults to "more rows than ``k``", so a larger ``k`` admits fewer systems and
``rng.choice`` then draws a different sample from a shorter list. Measured on
these splits at ``holdout="pair"``, ``k = 0`` and ``k = 10`` share **1 of 50**
query systems on D1, **0 of 50** under ``component``, and 27 of 50 on D2 -- and
S2.6 measured the MAE movement from a partition change alone at **0.045**,
against a ``k`` effect of 0.021-0.146 (`s35_rq3_kshot_delta.csv`). An unpaired
ladder therefore measures its own sampling noise.

:paramref:`CrossSystemTask.min_rows` is the fix: set it to ``k_max`` plus the
query rows every rung must keep, and every rung of the ladder scores the *same*
systems. It is the same device as
:class:`~thermotfm.tasks.condition_extrapolate.ConditionExtrapolationTask`'s
fixed floors, for the same reason.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets import deviation
from thermotfm.tasks.base import InsufficientRows, Task, TaskInstance
from thermotfm.tasks.featurize import FramingBFeaturizer

#: Hold-out axes, in increasing difficulty.
HOLDOUTS = ("pair", "component", "family")

#: How the k target measurements are chosen. "spread" is even over the
#: system's condition range -- the best case, and the default every result
#: before 2026-11-13 used. "random" is a uniform draw, which is what someone
#: holding k measurements they did not choose actually has.
SHOT_RULES = ("spread", "random")

#: Default cap on context rows drawn from the training systems.
#:
#: TabPFN warns above 1,000 samples on CPU (S2.2a), and the Stage 2 sweep has
#: to run on this hardware. **That is the whole provenance of this number: a
#: hardware limit, not a measured optimum.**
#:
#: This comment used to end "S2.4 sweeps it". S2.4 does not, and nothing else
#: did either -- every eval config in the repository set 1,000 and every
#: saved prediction carried it. The sweep that settles it is
#: `configs/eval/s36n_d2.yaml` with `--n-context`; until its result is
#: written up, read 1,000 as an untested default.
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
        min_rows: eligibility floor on rows per system, **independent of k**.
            Required for a ``k`` ladder -- see the module docstring. Defaults to
            ``None``, which falls back to "more rows than ``k``" and is correct
            for a single ``k``.
        shot_rule: how the ``k`` shots are chosen from the target system.
            ``"spread"`` samples evenly over its condition range -- the
            best case, and what :meth:`_spread_positions` documents. 
            ``"random"`` draws them uniformly, which is what a practitioner
            has when the measurements they happen to own were not chosen for
            this purpose. The difference matters: with spread shots a query
            between them is interpolation, so the headline "two measurements
            close 64-74% of the parity gap" is conditioned on the two points
            being well placed.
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
        min_rows: int | None = None,
        shot_rule: str = "spread",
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
        if min_rows is not None and int(min_rows) <= self.k:
            raise ValueError(
                f"min_rows={min_rows} must exceed k={self.k}: a system cannot "
                "supply k shots and still have a query row left"
            )
        self.min_rows = None if min_rows is None else int(min_rows)
        if shot_rule not in SHOT_RULES:
            raise ValueError(f"shot_rule must be one of {SHOT_RULES}, got {shot_rule!r}")
        self.shot_rule = shot_rule
        suffix = f"_{family}" if family else ""
        # The rule is in the name so two rules can be scored side by side, and
        # **not** in `stream_key`, so they are scored on the same systems.
        rule = "" if shot_rule == "spread" else f"_{shot_rule}"
        self.name = f"xsys_{holdout}{suffix}_k{self.k}{rule}"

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
        #
        # Drawn from a *spawned* sub-stream, not from `rng` directly, so that
        # how the pool is sampled cannot move which systems get queried.
        # `rng` is consumed `_partition` -> pool -> targets, so a sampler that
        # draws a different number of values would shift the target draw and
        # two context variants would score different systems -- which is
        # exactly the confound `stream_key` exists to avoid for k. `spawn`
        # does not advance `rng`, so the target draw below is independent of
        # everything the pool does. This is what makes S2.5a's arms paired.
        rng_pool = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
        pool = self._context_pool(train, rng_pool)
        X_pool, y_pool = self.featurizer.transform(pool)
        self._last_pool = pool
        self._last_train = train

        # Eligibility before the cap, not after. A system with k or fewer rows
        # cannot support this task, and D1's median system has 3 points -- so
        # sampling first and skipping later spent 50 slots to yield 2 usable
        # systems. Filtering first makes the cap mean what it says.
        eligible = self._eligible_systems(base, held_out)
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

        # A *spawned* stream again, for the same reason the pool uses one: the
        # partition and the target draw are already fixed above, and a shot
        # draw that consumed `rng` would make "which systems are scored"
        # depend on the shot rule. Spawned per system from a sorted list, so
        # it is reproducible and independent of iteration order.
        shot_seqs = (
            rng.bit_generator.seed_seq.spawn(1)[0].spawn(len(targets))
            if self.shot_rule != "spread" and self.k else None
        )
        for i, system_id in enumerate(targets):
            table = base[base[schema.SYSTEM_ID] == system_id].reset_index(drop=True)
            shot_rng = (
                np.random.default_rng(shot_seqs[i])
                if shot_seqs is not None else None
            )
            try:
                yield self._build_one(
                    system_id, table, X_pool, y_pool, len(train),
                    n_held_out=len(held_out), n_eligible=n_eligible,
                    shot_rng=shot_rng,
                )
            except InsufficientRows:
                if not skip_unusable:
                    raise

    def _eligible_systems(self, base: pd.DataFrame, held_out: set[str]) -> list[str]:
        """Held-out systems this task can actually be asked of.

        The extension point for a task with a stricter requirement than "more
        rows than k" -- a condition-extrapolating subclass also needs rows on
        both sides of its cutoff. Filtering here rather than letting
        `_build_one` raise is what keeps `n_systems_eligible_for_k` honest: the
        field exists so a report cannot read "50 systems" as "50 of 50".

        The floor is `min_rows` when set and `k` otherwise. Only the first is
        safe for a ladder: a k-dependent floor changes which systems are
        eligible, and `instances` then samples the cap from a shorter list.
        """
        sizes = base[base[schema.SYSTEM_ID].isin(held_out)].groupby(schema.SYSTEM_ID).size()
        floor = self.k if self.min_rows is None else self.min_rows
        return sorted(sizes.index[sizes > floor])

    def _shot_and_query(
        self, table: pd.DataFrame, n_rows: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(shot positions, query positions)`` within one system's table.

        The extension point for a task that restricts *which* rows may be
        queried. A condition-extrapolating subclass queries only beyond its
        cutoff and must draw its k shots from inside it -- otherwise k > 0
        quietly turns extrapolation back into interpolation.
        """
        if not self.k:
            return np.array([], dtype=int), np.arange(n_rows)
        shot = self._pick_shots(table, self.k, rng)
        return shot, np.setdiff1d(np.arange(n_rows), shot)

    def _pick_shots(
        self, table: pd.DataFrame, k: int, rng: np.random.Generator | None
    ) -> np.ndarray:
        """``k`` positions under this task's :paramref:`shot_rule`."""
        if self.shot_rule == "spread" or rng is None:
            return self._spread_positions(table, k)
        if k >= len(table):
            return np.arange(len(table))
        return np.sort(rng.choice(len(table), size=k, replace=False))

    def _context_pool(
        self, train: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        """``n_context`` rows drawn uniformly at row level, in original order.

        The extension point for a stratified context: a subclass overriding
        this changes *what is in* the context without touching the partition
        or the query set. See :class:`StratifiedCrossSystemTask`.
        """
        take = min(self.n_context, len(train))
        return train.iloc[np.sort(rng.choice(len(train), size=take, replace=False))]

    def pool_composition(self) -> dict[str, Any]:
        """Realised class mix of the pool the last ``instances()`` call built.

        Reported for the uniform sampler too, not just the stratified one: the
        unstratified arm is S2.5a's control, and a dose-response needs its
        realised negative fraction on the same footing as the others. It is a
        measurement of what the context turned out to contain, never a
        restatement of what was requested -- a short class is topped up from
        elsewhere, so those two differ.

        Bands are taken from the **training frame**, not from the pool: a
        system's deviation class is the mean over all its measurements, and
        recomputing it from whichever rows were sampled would give a different
        label for the same system in different arms.
        """
        pool = getattr(self, "_last_pool", None)
        train = getattr(self, "_last_train", None)
        if pool is None or train is None:
            return {}
        out: dict[str, Any] = {"context_rows": int(len(pool))}
        bands = deviation.label_rows(train).loc[pool.index]
        if bands.isna().all():
            # No composition axis (D1, almost all of D3): report the size and
            # say nothing about classes that do not exist here.
            return out
        out["context_mean_y"] = float(
            pd.to_numeric(pool[schema.LN_GAMMA1], errors="coerce").mean()
        )
        ids = pool[schema.SYSTEM_ID].to_numpy()
        values = bands.to_numpy()
        for band in deviation.BANDS:
            mask = values == band
            out[f"context_rows_{band}"] = int(mask.sum())
            out[f"context_systems_{band}"] = int(pd.unique(ids[mask]).size)
        return out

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
        shot_rng: np.random.Generator | None = None,
    ) -> TaskInstance:
        X, y = self.featurizer.transform(table)
        if y.size <= self.k:
            raise InsufficientRows(
                f"{self.name}: {system_id} has {y.size} rows, needs more than k={self.k}"
            )

        shot, query = self._shot_and_query(table, y.size, shot_rng)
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
                # The *realised* shot count, which is not always `k`: shots are
                # `k` rounded positions on a sorted index passed through
                # `np.unique`, so two picks can collapse onto one row. A method
                # that reads only the target points (RQ5's "NRTL fitted to k
                # points") must slice by what it got, never by what was asked.
                # They are the trailing rows of `X_ctx` by construction below.
                "n_target_shots": int(shot.size),
                "shot_rule": self.shot_rule,
                "n_context_from_other_systems": int(X_pool.shape[0]),
                **self.pool_composition(),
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
            "min_rows": self.min_rows,
            "featurizer": self.featurizer.name,
        }


class StratifiedCrossSystemTask(CrossSystemTask):
    """Framing B with the context balanced by deviation class.

    S2.5 measured that every frozen TFM is biased by about +0.20 on D2's
    negative-deviation systems, tracks none of the within-band variation, and
    gets the sign wrong on 39-58% of rows. S2.4b proposed that they shrink
    toward the positive-deviation behaviour that dominates the data; S2.5
    refuted that as *sufficient*, because D1 and D3 are equally
    positive-dominated and do not fail. This task tests whether it is
    **necessary**, by changing the one thing the hypothesis names: the class
    mix of the context.

    **Row-level, not system-level.** The hypothesis is about what the model
    sees, and the model sees rows. The price is chemical diversity -- on D2 a
    third of the context drawn from ~108 negative systems is less diverse than
    a third drawn from ~616 positive ones -- so :meth:`pool_composition`
    reports realised rows *and* distinct systems per class. That cost is a
    candidate explanation if balancing makes things worse, which is one of the
    three outcomes S2.5a is prepared to record.

    **The partition is deliberately shared with the plain task.**
    ``stream_key`` is inherited unchanged, so at a given seed this holds out
    the same systems and -- because the base class draws its pool from a
    spawned sub-stream -- queries the same ones. Only ``name`` differs, so the
    arms can coexist in one predictions file while remaining paired per
    system. Getting this wrong is the confound recorded in
    :attr:`CrossSystemTask.stream_key`.

    Systems with no usable ``GE/RT`` -- every D1 row, 96.8% of D3 -- have no
    deviation class, so this task refuses those splits rather than quietly
    falling back to uniform sampling.
    """

    def __init__(
        self,
        holdout: str = "pair",
        *,
        quotas: dict[str, float] | None = None,
        label: str = "bal",
        **kwargs: Any,
    ) -> None:
        super().__init__(holdout, **kwargs)
        self.quotas = dict(quotas) if quotas else {b: 1.0 for b in deviation.BANDS}
        # Validate early: a typo in a config should fail at build time, not
        # three hours into a sweep.
        deviation.quota_counts(self.quotas, self.n_context)
        self.label = str(label)
        suffix = f"_{self.family}" if self.family else ""
        self.name = f"xsys_{holdout}{suffix}_{self.label}_k{self.k}"

    def _context_pool(
        self, train: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        bands = deviation.label_rows(train)
        if bands.isna().all():
            raise InsufficientRows(
                f"{self.name}: no row has a deviation class -- this split has no "
                "composition axis, so a deviation-stratified context is undefined"
            )
        take = min(self.n_context, len(train))
        wanted = deviation.quota_counts(self.quotas, take)

        picked: list[np.ndarray] = []
        shortfall = 0
        available = {}
        for band in deviation.BANDS:
            idx = np.flatnonzero((bands == band).to_numpy())
            available[band] = idx
            want = wanted.get(band, 0)
            if idx.size <= want:
                # Short class: take all of it and record the gap rather than
                # silently returning a pool smaller than n_context.
                picked.append(idx)
                shortfall += want - idx.size
            else:
                picked.append(rng.choice(idx, size=want, replace=False))

        if shortfall:
            chosen = np.concatenate(picked) if picked else np.array([], dtype=int)
            rest = np.setdiff1d(np.arange(len(train)), chosen)
            rest = rest[~pd.isna(bands.to_numpy()[rest])]
            top_up = rng.choice(rest, size=min(shortfall, rest.size), replace=False)
            picked.append(top_up)

        rows = np.sort(np.concatenate([p for p in picked if p.size]))
        pool = train.iloc[rows]
        self._last_shortfall = int(shortfall)
        return pool

    def pool_composition(self) -> dict[str, Any]:
        out = super().pool_composition()
        if out:
            out["context_quota_shortfall"] = int(getattr(self, "_last_shortfall", 0))
        return out

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["task"] = self.name
        out["quotas"] = dict(self.quotas)
        out["label"] = self.label
        return out
