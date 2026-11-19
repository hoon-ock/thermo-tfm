"""Turning predicted activity coefficients into what an engineer reads.

Modified Raoult at low pressure, forward -- one evaluation, not an equilibrium
solve::

    P  = x1 gamma1 Psat1(T) + x2 gamma2 Psat2(T)              bubble pressure
    y1 = x1 gamma1 Psat1(T) / P                               vapour composition
    ln alpha_12 = ln gamma1 - ln gamma2 + ln(Psat1/Psat2)     relative volatility

The targets were derived by inverting this relation, so feeding them back must
return the measured pressure. :func:`round_trip` is that identity;
:func:`thermotfm.eval.guards.require_round_trip` refuses on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

__all__ = [
    "CAS_OVERRIDES",
    "VLEPoint",
    "canonical_smiles",
    "cas_lookup",
    "psat_pa",
    "vle_from_gamma",
    "ln_alpha_from_gamma",
    "has_azeotrope",
    "round_trip",
]

#: Single- and two-atom SMILES that ``chemicals.CAS_from_any`` reads as the
#: **element** rather than the molecule. All four are ordinary VLE components,
#: and 81 of the 956 finite-composition mixtures contain one.
CAS_OVERRIDES = {
    "O": "7732-18-5",    # water, not atomic oxygen (17778-80-2)
    "N": "7664-41-7",    # ammonia, not atomic nitrogen (17778-88-0)
    "C": "74-82-8",      # methane, not carbon (7440-44-0)
    "CO": "67-56-1",     # methanol, not carbon monoxide (630-08-0)
}


def canonical_smiles(smiles: str) -> str | None:
    """RDKit-canonical form, or ``None`` if the string does not parse."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def cas_lookup(smiles: str, cache: dict[str, str | None]) -> str | None:
    """SMILES -> CAS, memoised and **validated**. ``None`` if it cannot be trusted."""
    if smiles in cache:
        return cache[smiles]
    cas: str | None = None
    if smiles in CAS_OVERRIDES:
        cas = CAS_OVERRIDES[smiles]
    else:
        try:
            from chemicals import CAS_from_any, search_chemical

            candidate = str(CAS_from_any(smiles))
            back = getattr(search_chemical(candidate), "smiles", None)
            if back is not None and canonical_smiles(back) == canonical_smiles(smiles):
                cas = candidate
        except Exception:
            cas = None
    cache[smiles] = cas
    return cas


@dataclass(frozen=True)
class VLEPoint:
    """The three quantities a VLE table reports, elementwise over an array."""

    P_Pa: np.ndarray
    y1: np.ndarray
    ln_alpha: np.ndarray


def vle_from_gamma(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    psat1: np.ndarray,
    psat2: np.ndarray,
) -> VLEPoint:
    """Modified Raoult, forward. One evaluation -- not an equilibrium solve."""
    x1 = np.asarray(x1, float)
    g1 = np.exp(np.asarray(ln_gamma1, float))
    g2 = np.exp(np.asarray(ln_gamma2, float))
    partial1 = x1 * g1 * np.asarray(psat1, float)
    partial2 = (1.0 - x1) * g2 * np.asarray(psat2, float)
    P = partial1 + partial2
    return VLEPoint(
        P_Pa=P,
        y1=partial1 / P,
        ln_alpha=ln_alpha_from_gamma(ln_gamma1, ln_gamma2, psat1, psat2),
    )


def ln_alpha_from_gamma(
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    psat1: np.ndarray,
    psat2: np.ndarray,
) -> np.ndarray:
    """``ln alpha_12``, computed from gamma rather than from ``(y/x)``."""
    return (
        np.asarray(ln_gamma1, float)
        - np.asarray(ln_gamma2, float)
        + np.log(np.asarray(psat1, float))
        - np.log(np.asarray(psat2, float))
    )


def has_azeotrope(
    x1_grid: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    psat1: np.ndarray,
    psat2: np.ndarray,
) -> bool:
    """Does the curve imply an azeotrope -- a sign change of ``y1 - x1``?"""
    x1_grid = np.asarray(x1_grid, float)
    y1 = vle_from_gamma(x1_grid, ln_gamma1, ln_gamma2, psat1, psat2).y1
    return bool(np.any(np.diff(np.sign(y1 - x1_grid)) != 0))


def round_trip(
    measured: pd.DataFrame, cas_cache: dict[str, str | None]
) -> pd.DataFrame:
    """Feed the dataset's own gamma back through the relation it came from."""
    rows: list[dict] = []
    for sid, s in measured.groupby(schema.SYSTEM_ID):
        cas1 = cas_lookup(str(s["comp1"].iloc[0]), cas_cache)
        cas2 = cas_lookup(str(s["comp2"].iloc[0]), cas_cache)
        if cas1 is None or cas2 is None:
            continue
        x1 = s[schema.X1].to_numpy()
        T = s[schema.T_K].to_numpy()
        P_meas = s[schema.P_PA].to_numpy()
        point = vle_from_gamma(
            x1,
            s[schema.LN_GAMMA1].to_numpy(),
            s[schema.LN_GAMMA2].to_numpy(),
            psat_pa(cas1, T),
            psat_pa(cas2, T),
        )
        y1_err = float("nan")
        if schema.Y1 in s:
            y_meas = s[schema.Y1].to_numpy()
            ok = np.isfinite(y_meas) & (y_meas > 0.0) & (y_meas < 1.0)
            if ok.any():
                y1_err = float(np.max(np.abs(point.y1[ok] - y_meas[ok])))
        rows.append(
            {
                "system_id": sid,
                "n_rows": int(len(x1)),
                "P_mape_pct": float(
                    np.mean(np.abs(100.0 * (point.P_Pa - P_meas) / P_meas))
                ),
                "y1_max_abs_err": y1_err,
            }
        )
    return pd.DataFrame(rows)
