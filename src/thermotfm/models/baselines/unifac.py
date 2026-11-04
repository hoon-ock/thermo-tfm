"""UNIFAC (Dortmund) -- the zero-measurement baseline.

UNIFAC predicts activity coefficients from a molecule's functional groups with
**no fitting and no context at all**. That makes it the sharpest comparison in
the study: everything else in the table is allowed to look at k measurements of
the target system, and UNIFAC is not. If a TFM given three measurements cannot
beat a method given none, the premise of the work is in trouble.

It is unavailable on the S1.4 synthetic systems -- those are fictitious
components with latent properties and no molecular structure, hence no groups.
It becomes available at S1.6, where the components are real molecules.

Group assignments come from DDBST via
:func:`thermo.unifac.UNIFAC_group_assignment_DDBST`, which covers all 18
components in the toy-real split. ``version=1`` selects modified UNIFAC
(Dortmund).

Predictive distribution
-----------------------
UNIFAC returns a point estimate with no uncertainty of its own, so the wrapper
attaches a fixed standard deviation. :data:`DEFAULT_SIGMA` of 0.2 in ``ln gamma``
reflects modified UNIFAC's documented typical accuracy on binary VLE; it is a
stated assumption, not a fitted quantity, and it is recorded in the run config.
Reading UNIFAC's calibration columns as a property of UNIFAC would therefore be
a mistake -- they are a property of this constant.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from thermotfm.models.base import MEASUREMENT_SIGMA_FLOOR, TFMRegressor
from thermotfm.models.distributions import GaussianDist, PredictiveDist

#: ``version`` argument selecting modified UNIFAC (Dortmund) in ``thermo``.
UNIFAC_DORTMUND_VERSION = 1

#: Assumed predictive std, in ``ln gamma``. See the module docstring.
DEFAULT_SIGMA = 0.2


class UNIFACUnavailable(RuntimeError):
    """Raised when a component has no UNIFAC group assignment."""


@lru_cache(maxsize=256)
def group_assignment(cas: str, version: int = UNIFAC_DORTMUND_VERSION) -> dict[int, int]:
    """DDBST functional-group counts for one component.

    Raises:
        UNIFACUnavailable: if DDBST has no assignment for this CAS.
    """
    from thermo.unifac import UNIFAC_group_assignment_DDBST

    model = "MODIFIED_UNIFAC" if version == UNIFAC_DORTMUND_VERSION else "UNIFAC"
    groups = UNIFAC_group_assignment_DDBST(cas, model)
    if not groups:
        raise UNIFACUnavailable(f"no {model} group assignment for CAS {cas}")
    return groups


def _to_cas(identifier: str) -> str:
    """Resolve a component identifier to a CAS number, trying several forms.

    Framing B identifies components by SMILES and Framing A by name, so one
    wrapper has to serve both. The forms are tried in order because
    ``chemicals`` does not accept them interchangeably:

    ``SMILES=<s>``   the direct form, which **fails for aromatic SMILES** --
                     ``SMILES=c1ccccc1`` does not resolve, and benzene is not an
                     exotic molecule.
    Kekulé           the same structure written with explicit alternating bonds,
                     which does resolve. This one line is what the S2.4 run was
                     missing.
    InChI            catches the remainder.
    bare string      a plain common name, for Framing A.

    The gap this closes was not small. On D1 the first form alone resolved 50%
    of molecules, and the S2.4 log reported the shortfall as *UNIFAC lacking
    group assignments* -- a claim about UNIFAC's coverage. With the Kekulé and
    InChI forms, 95% resolve and 84% have DDBST groups. The physics baseline was
    being under-served by a lookup, in the direction that flatters the models it
    is there to check.
    """
    import chemicals
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    candidates = [f"SMILES={identifier}"]
    mol = Chem.MolFromSmiles(identifier)
    if mol is not None:
        try:
            candidates.append("SMILES=" + Chem.MolToSmiles(mol, kekuleSmiles=True))
        except Exception:  # noqa: BLE001 - the next form may still work
            pass
        try:
            inchi = Chem.MolToInchi(mol)
            if inchi:
                candidates.append(inchi)
        except Exception:  # noqa: BLE001
            pass
    candidates.append(identifier)

    for query in candidates:
        try:
            return chemicals.search_chemical(query).CASs
        except Exception:  # noqa: BLE001 - try the next form
            continue
    raise UNIFACUnavailable(f"cannot resolve {identifier!r} to a CAS number")


class UNIFACRegressor(TFMRegressor):
    """Predicts ``ln gamma1`` from functional groups, ignoring the context.

    Args:
        cas1, cas2: CAS numbers of components 1 and 2.
        t_index, x_index: columns of ``X`` holding ``T_K`` and ``x1``.
        sigma: assumed predictive std; see the module docstring.
        version: ``thermo`` UNIFAC variant. 1 is modified UNIFAC (Dortmund).
    """

    name = "unifac"

    def __init__(
        self,
        cas1: str | None = None,
        cas2: str | None = None,
        *,
        t_index: int = 0,
        x_index: int = 1,
        sigma: float = DEFAULT_SIGMA,
        version: int = UNIFAC_DORTMUND_VERSION,
    ) -> None:
        self.cas1 = cas1
        self.cas2 = cas2
        self.t_index = int(t_index)
        self.x_index = int(x_index)
        self.sigma = max(float(sigma), MEASUREMENT_SIGMA_FLOOR)
        self.version = int(version)

    def set_components(self, cas1: str, cas2: str) -> UNIFACRegressor:
        """Point the model at a system. Required before ``fit``.

        The evaluation runner calls this per system, which is why UNIFAC needs
        a hook the other baselines do not: it is the only method whose
        prediction depends on *which molecules* these are rather than only on
        the numbers in the table.
        """
        self.cas1, self.cas2 = cas1, cas2
        return self

    def set_feature_layout(self, t_index: int, x_index: int) -> UNIFACRegressor:
        """Honour the task's layout: this model reads T and x1 by position."""
        self.t_index = int(t_index)
        self.x_index = int(x_index)
        return self

    def set_system(self, comp1: str, comp2: str) -> UNIFACRegressor:
        """Resolve component names to CAS and point the model at them.

        Raises:
            UNIFACUnavailable: if a name cannot be resolved, so a mis-named
                component fails loudly instead of silently predicting the
                wrong molecule.
        """
        return self.set_components(_to_cas(comp1), _to_cas(comp2))

    def fit(self, X_ctx: np.ndarray, y_ctx: np.ndarray) -> UNIFACRegressor:
        """Ignores the context entirely -- that is the point of this baseline."""
        if self.cas1 is None or self.cas2 is None:
            raise UNIFACUnavailable("call set_components(cas1, cas2) before fit()")
        group_assignment(self.cas1, self.version)
        group_assignment(self.cas2, self.version)
        return self

    def predict_dist(self, X_qry: np.ndarray) -> PredictiveDist:
        from thermo.unifac import UNIFAC

        if self.cas1 is None or self.cas2 is None:
            raise UNIFACUnavailable("call set_components(cas1, cas2) before predict_dist()")
        X_qry = np.atleast_2d(np.asarray(X_qry, dtype=float))
        chemgroups = [
            group_assignment(self.cas1, self.version),
            group_assignment(self.cas2, self.version),
        ]

        out = np.empty(X_qry.shape[0], dtype=float)
        for i, row in enumerate(X_qry):
            T = float(row[self.t_index])
            x1 = float(np.clip(row[self.x_index], 1e-9, 1 - 1e-9))
            try:
                model = UNIFAC.from_subgroups(
                    T=T, xs=[x1, 1.0 - x1], chemgroups=chemgroups, version=self.version
                )
                out[i] = float(np.log(model.gammas()[0]))
            except Exception:
                # A failed point is NaN, not a silent zero: zero would read as
                # "ideal solution", which is a confident wrong answer.
                out[i] = np.nan
        return GaussianDist(out, np.full(out.shape[0], self.sigma))

    def describe(self) -> dict:
        return {
            "model": self.name,
            "cas": [self.cas1, self.cas2],
            "version": self.version,
            "sigma_assumed": self.sigma,
        }
