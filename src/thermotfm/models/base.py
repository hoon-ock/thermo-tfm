"""The one model interface the whole project runs on.

Every method compared in the result tables -- the toy TFM under either prior,
the NRTL fit, the GP, the constant baseline, and in Stage 2 the frozen TFMs and
UNIFAC -- implements :class:`TFMRegressor`. Experiment scripts therefore
contain no per-model branches, which is the design rule of plan Section 9.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np

from thermotfm.models.distributions import GaussianDist, PredictiveDist

__all__ = ["TFMRegressor", "PredictiveDist", "GaussianDist", "MEASUREMENT_SIGMA_FLOOR"]

#: Smallest predictive standard deviation any method may claim, in ``ln gamma``
#: units. The generators add measurement noise with sigma in 0.005-0.05
#: (``GeneratorConfig.noise_sigma_range``, chosen to bracket real low-pressure
#: VLE precision), so no method can legitimately be more certain than 0.005
#: about a measured value. Without a floor, a saturated least-squares fit
#: reports residuals of ~0, claims near-perfect certainty, and produces NLL
#: values of 1e5 that say nothing except "this number underflowed".
#:
#: This is a statement about measurement precision, not a tuning knob, and it
#: is applied identically to every method.
MEASUREMENT_SIGMA_FLOOR = 5e-3


class TFMRegressor(ABC):
    """In-context regressor: ``fit`` stores a context, ``predict_dist`` queries it.

    "Fitting" here does not mean gradient descent. For a TFM it stores the
    context rows that the forward pass will attend to; for the NRTL baseline it
    runs a least-squares fit. Either way ``fit`` is cheap and is called once per
    (system, task) pair.
    """

    #: Short name used as the method column in result tables.
    name: str = "unnamed"

    @abstractmethod
    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> TFMRegressor:
        """Condition on the context rows.

        Args:
            X_ctx: ``(n_context, n_features)`` context features.
            y_ctx: ``(n_context,)`` context targets, in physical ``ln gamma`` units.

        Returns:
            ``self``, so calls can be chained.
        """

    @abstractmethod
    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        """Predictive distribution at the query rows.

        Args:
            X_qry: ``(n_query, n_features)`` query features.

        Returns:
            A :class:`PredictiveDist` in physical ``ln gamma`` units.
        """

    def predict(self, X_qry: np.ndarray) -> np.ndarray:
        """Point prediction: the predictive mean."""
        return self.predict_dist(X_qry).mean

    def set_system(self, comp1: str, comp2: str) -> TFMRegressor:
        """Tell the model which two components the next ``fit`` concerns.

        A no-op for every data-driven method: they see only the numbers in the
        table and have no use for the component names. UNIFAC overrides it,
        because it predicts from molecular structure and nothing else -- it is
        the one method that must know *which molecules* these are.

        Called once per system by the evaluation runner, before ``fit``.
        """
        return self

    def set_feature_layout(self, t_index: int, x_index: int) -> TFMRegressor:
        """Tell the model where ``T_K`` and ``x1`` sit in the feature matrix.

        A no-op for every data-driven method: they treat the columns as opaque
        and never need to know which is which. The physics baselines do --
        UNIFAC evaluates an activity-coefficient model at a temperature and a
        composition, so it has to read them out by position.

        That position is **not fixed across framings**. Framing A puts the
        conditions first; Framing B puts them last, after 40 descriptor
        columns. A model holding the Framing A default while being fed Framing B
        reads two descriptors as a temperature and a mole fraction, and returns
        numbers that look like predictions. Called by the evaluation runner
        before ``set_system``.
        """
        return self

    def set_target_shots(self, n_shots: int) -> TFMRegressor:
        """Tell the model how many trailing context rows are target-system shots.

        A no-op for every method that uses its whole context, which is all of
        them but one. It exists for the baseline RQ5 names -- "NRTL fitted to k
        points" -- which in Framing B is *not* `nrtl_fit` on the context: that
        context holds a thousand rows of other binaries, and fitting one
        parameter set to them is the category error S2.4 recorded. The k points
        are the trailing rows, and :class:`TargetOnlyRegressor` reads this to
        find them.

        The count is the **realised** one, which can be below the task's `k`
        when two spread positions collapse onto one row. Called by the
        evaluation runner before `set_feature_layout`.
        """
        return self

    def pretrain(self, prior: Iterable[dict[str, Any]], **kwargs: Any) -> TFMRegressor:
        """Optional: pretrain on a prior. Models that cannot are left untouched."""
        raise NotImplementedError(f"{type(self).__name__} does not support pretraining")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(name={self.name!r})"


def check_context(X_ctx: np.ndarray, y_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalise the shapes a wrapper receives in ``fit``."""
    X_ctx = np.atleast_2d(np.asarray(X_ctx, dtype=float))
    y_ctx = np.asarray(y_ctx, dtype=float).reshape(-1)
    if X_ctx.shape[0] != y_ctx.shape[0]:
        raise ValueError(f"X_ctx has {X_ctx.shape[0]} rows but y_ctx has {y_ctx.shape[0]}")
    if X_ctx.shape[0] == 0:
        raise ValueError("context must contain at least one row")
    return X_ctx, y_ctx
