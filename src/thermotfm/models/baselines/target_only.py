"""Restrict any method to the k measurements on the target system.

This exists for the baseline RQ5 names: *"does the TFM beat current practice
(UNIFAC -> NRTL fitted to k points)?"*. In Framing A that baseline is just
``nrtl_fit``, because the context **is** the k points. In Framing B it is not.
There the context is a thousand rows drawn from *other* binaries plus the k
target rows, and fitting one NRTL parameter set to all of it is the category
error S2.4 recorded when it dropped ``nrtl_fit`` from the benchmark:

    "fitting one NRTL parameter set to a context drawn from a thousand rows of
    *different* binaries is a category error, not a baseline"

That reasoning is correct and is not reversed here. What it leaves behind is a
hole: with ``nrtl_fit`` absent, Framing B has **no** representative of the
practice RQ5 is posed against, and the question cannot be asked. This wrapper
fills it the way a practitioner would -- fit the parametric model to the
measurements you have on *this* mixture, and ignore the rest.

Why a wrapper and not a second NRTL class
-----------------------------------------
The restriction is orthogonal to the model. ``unifac`` already ignores its
context; a GP or an XGBoost fitted to k target points is a meaningful baseline
too, and the k-point learning curve of *any* method is a legitimate question.
Keeping the slice separate from the fit means none of that needs new code.

What it refuses, and why that is the result
-------------------------------------------
At ``k = 0`` there are no target measurements, so there is nothing to fit, and
this raises. That is not a gap in the comparison -- it is the comparison. The
practice RQ5 names is *"UNIFAC -> NRTL fitted to k points"*: UNIFAC is what a
practitioner uses when k = 0 and the parametric fit is what takes over once
measurements exist. The refusal is recorded in the run's ``unavailable`` table
with its reason, so the k = 0 column reads as "undefined by construction"
rather than silently missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.base import TFMRegressor
from thermotfm.models.distributions import PredictiveDist


class TargetOnlyRegressor(TFMRegressor):
    """Fit ``inner`` to the trailing target-system rows of the context only.

    The shots are the last ``n_target_shots`` rows of ``X_ctx``, which is how
    :meth:`~thermotfm.tasks.cross_system.CrossSystemTask._build_one` stacks
    them. The count arrives through
    :meth:`~thermotfm.models.base.TFMRegressor.set_target_shots` and is the
    **realised** one, not the task's ``k``: two spread positions can collapse
    onto one row, and slicing by ``k`` would then silently take a row belonging
    to another mixture -- the exact leak this class exists to prevent.

    Args:
        inner: the wrapped regressor. Receives only the target rows.
    """

    name = "target_only"

    def __init__(self, inner: TFMRegressor) -> None:
        self.inner = inner
        self._n_shots = 0

    # -- hooks: the slice is ours, everything else is the inner model's ---- #

    def set_target_shots(self, n_shots: int) -> TargetOnlyRegressor:
        self._n_shots = int(n_shots)
        self.inner.set_target_shots(n_shots)
        return self

    def set_feature_layout(self, t_index: int, x_index: int) -> TargetOnlyRegressor:
        self.inner.set_feature_layout(t_index, x_index)
        return self

    def set_system(self, comp1: str, comp2: str) -> TargetOnlyRegressor:
        self.inner.set_system(comp1, comp2)
        return self

    # -- TFMRegressor interface -------------------------------------------- #

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> TargetOnlyRegressor:
        X_ctx = np.atleast_2d(np.asarray(X_ctx, dtype=float))
        y_ctx = np.asarray(y_ctx, dtype=float).reshape(-1)
        if self._n_shots <= 0:
            raise ValueError(
                f"{self.name}: no measurements on the target system (k = 0), so "
                "there is nothing to fit. This method is undefined at k = 0 by "
                "construction; UNIFAC is the k = 0 half of current practice."
            )
        if self._n_shots > X_ctx.shape[0]:
            raise ValueError(
                f"{self.name}: asked for {self._n_shots} target rows but the "
                f"context has {X_ctx.shape[0]}"
            )
        self.inner.fit(X_ctx[-self._n_shots :], y_ctx[-self._n_shots :])
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        return self.inner.predict_dist(X_qry)

    def describe(self) -> dict[str, Any]:
        inner = self.inner.describe() if hasattr(self.inner, "describe") else {}
        return {
            "model": self.name,
            "n_target_shots": self._n_shots,
            "inner": inner or {"model": getattr(self.inner, "name", "?")},
        }
