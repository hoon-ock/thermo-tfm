"""Schema DataFrame -> (X, y) matrices.

Framing A (Stage 1) uses one table per binary system with features
``(T_K, x1)`` and target ``ln gamma1``. Framing B (Stage 2) is the second
:class:`Featurizer` implementation, adding component descriptors so a model can
generalise *across* systems. Nothing downstream changed to accommodate it --
every task, model and metric takes arrays.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from thermotfm import schema


class Featurizer(ABC):
    """Turns a shared-schema table into model inputs."""

    name: str

    @property
    @abstractmethod
    def feature_names(self) -> tuple[str, ...]:
        """Schema columns used as features, in order."""

    @property
    @abstractmethod
    def target_name(self) -> str:
        """Schema column used as the target."""

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X, y)`` as float arrays of shape ``(n, n_features)`` and ``(n,)``."""
        missing = [c for c in (*self.feature_names, self.target_name) if c not in df.columns]
        if missing:
            raise KeyError(f"{self.name}: table is missing columns {missing}")
        X = df.loc[:, list(self.feature_names)].to_numpy(dtype=float)
        y = df.loc[:, self.target_name].to_numpy(dtype=float)
        return X, y

    def condition_indices(self) -> dict[str, int]:
        """Positions of ``T_K`` and ``x1`` in the feature matrix.

        The runner records temperature and composition alongside every
        prediction, and their position is **not** fixed across framings:
        Framing A puts them first, Framing B puts them last after 40 descriptor
        columns. Reading position 0 and 1 regardless would silently log
        descriptor values as temperatures.
        """
        names = self.feature_names
        out = {}
        for key, column in (("t_index", schema.T_K), ("x_index", schema.X1)):
            if column in names:
                out[key] = names.index(column)
        return out

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Features only -- for dense query grids that carry no target."""
        return df.loc[:, list(self.feature_names)].to_numpy(dtype=float)


class FramingAFeaturizer(Featurizer):
    """``(T_K, x1) -> ln gamma1`` within a single binary system.

    Args:
        target: which activity coefficient to predict. ``ln gamma2`` is
            obtained by featurizing the component-swapped table instead, which
            keeps the model single-target (see
            :func:`thermotfm.generators.base.swap_components`).
    """

    name = "framing_a"

    def __init__(self, target: str = schema.LN_GAMMA1) -> None:
        if target not in (schema.LN_GAMMA1, schema.LN_GAMMA2):
            raise ValueError(f"target must be one of the ln_gamma columns, got {target!r}")
        self._target = target

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (schema.T_K, schema.X1)

    @property
    def target_name(self) -> str:
        return self._target


class FramingBFeaturizer(Featurizer):
    """``(component descriptors, T_K, x1) -> ln gamma1`` across many systems.

    The Stage 2 framing. A table here holds rows from *many* binary systems, so
    the model has to learn from the components' properties rather than from one
    system's curve shape -- which is the only way a prediction for an unseen
    pair is possible at all.

    Feature order is ``c1`` descriptors, then ``c2``, then the conditions, and
    it is fixed by :data:`~thermotfm.datasets.descriptors.DESCRIPTOR_NAMES`
    being sorted. That matters more than it looks: a TFM attends over columns,
    so a feature order that drifted between fitting and querying would silently
    scramble the context.

    ``x1`` is kept even for D1, where it is identically 0. Dropping a constant
    column per dataset would make the feature matrices differ in width between
    datasets and break the "same descriptor set everywhere" rule in CLAUDE.md;
    a constant column costs a TFM nothing.

    Args:
        target: which activity coefficient to predict.
        include_conditions: keep ``T_K`` and ``x1``. Off only for ablations
            asking what the descriptors alone can do.
    """

    name = "framing_b"

    def __init__(
        self,
        target: str = schema.LN_GAMMA1,
        *,
        include_conditions: bool = True,
    ) -> None:
        if target not in (schema.LN_GAMMA1, schema.LN_GAMMA2):
            raise ValueError(f"target must be one of the ln_gamma columns, got {target!r}")
        self._target = target
        self.include_conditions = bool(include_conditions)

    @property
    def feature_names(self) -> tuple[str, ...]:
        from thermotfm.datasets.descriptors import descriptor_columns

        names = [*descriptor_columns("c1"), *descriptor_columns("c2")]
        if self.include_conditions:
            names += [schema.T_K, schema.X1]
        return tuple(names)

    @property
    def target_name(self) -> str:
        return self._target


DEFAULT_FEATURIZER = FramingAFeaturizer()
