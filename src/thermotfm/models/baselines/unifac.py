"""UNIFAC (Dortmund) baseline -- Stage 1 placeholder.

UNIFAC predicts activity coefficients from a molecule's functional groups with
no fitting at all, which makes it the natural zero-measurement baseline. It
cannot be applied in S1.4: those systems are *fictitious* components with
latent properties and no molecular structure, so they have no UNIFAC groups.

It becomes available at S1.6 on the toy-real ThermoML systems, where group
assignments can be written out by hand for the ~12 molecules involved. The
verified API is recorded here so that step does not have to re-derive it::

    from thermo.unifac import UNIFAC
    model = UNIFAC.from_subgroups(
        T=T_K, xs=[x1, x2], chemgroups=[groups1, groups2], version=1
    )
    gammas = model.gammas()   # version=1 selects modified UNIFAC (Dortmund)

``chemgroups`` is a list of ``{subgroup_id: count}`` dicts, one per component.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from thermotfm.models.base import TFMRegressor
from thermotfm.models.distributions import PredictiveDist

#: ``version`` argument selecting modified UNIFAC (Dortmund) in ``thermo``.
UNIFAC_DORTMUND_VERSION = 1


class UNIFACRegressor(TFMRegressor):
    """Not usable on synthetic systems; implemented at S1.6 for real components."""

    name = "unifac"

    def __init__(self, chemgroups: list[dict[int, int]] | None = None, **_: Any) -> None:
        self.chemgroups = chemgroups

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> UNIFACRegressor:
        raise NotImplementedError(
            "UNIFAC needs functional-group assignments, which the S1.4 synthetic "
            "systems do not have (they are fictitious components). This baseline "
            "enters at S1.6 on the toy-real ThermoML systems."
        )

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        raise NotImplementedError(self.fit.__doc__)
