"""What the data itself permits: the best a thermodynamically consistent fit can do."""

from __future__ import annotations

import numpy as np

__all__ = ["FLOOR_ORDERS", "rk_coupled_design", "rk_uncoupled_design", "fit_floor"]

#: Polynomial orders the floor is fitted at. The point is not to pick one: the
#: quantity the argument rests on is the **gap** between the coupled and
#: uncoupled fits, which is flat across the whole range, so a table should carry
FLOOR_ORDERS = tuple(range(0, 9))


def rk_coupled_design(x: np.ndarray, order: int) -> np.ndarray:
    """Design matrix for a Redlich-Kister ``G^E``, stacked ``[ln g1; ln g2]``."""
    x = np.asarray(x, float)
    u = 2.0 * x - 1.0
    basis, deriv = [], []
    for i in range(order + 1):
        basis.append(x * (1.0 - x) * u**i)
        deriv.append(
            -(u ** (i + 1)) + (2 * i * x * (1 - x) * u ** (i - 1) if i else 0.0)
        )
    b = np.asarray(basis).T
    db = np.asarray(deriv).T
    return np.vstack([b + (1.0 - x)[:, None] * db, b - x[:, None] * db])


def rk_uncoupled_design(x: np.ndarray, order: int) -> np.ndarray:
    """The same function space per curve, with the coupling removed."""
    x = np.asarray(x, float)
    u = 2.0 * x - 1.0
    n, p = x.size, order + 2
    poly = np.asarray([u**i for i in range(p)]).T
    m = np.zeros((2 * n, 2 * p))
    m[:n, :p] = (1.0 - x)[:, None] * poly
    m[n:, p:] = x[:, None] * poly
    return m


def fit_floor(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    order: int,
    *,
    row_mask: np.ndarray | None = None,
) -> dict[str, float] | None:
    """Both fits on one system. ``None`` if the system cannot carry the order."""
    x = np.asarray(x1, float)
    y = np.concatenate([np.asarray(ln_gamma1, float), np.asarray(ln_gamma2, float)])
    out: dict[str, float] = {
        "order": int(order),
        "n_params_coupled": order + 1,
        "n_params_uncoupled": 2 * (order + 2),
        "n_rows": int(x.size),
    }
    for name, design in (("coupled", rk_coupled_design),
                         ("uncoupled", rk_uncoupled_design)):
        m = design(x, order)
        if m.shape[1] > y.size - 2:
            return None
        coef, *_ = np.linalg.lstsq(m, y, rcond=None)
        resid = np.abs(m @ coef - y)
        out[f"{name}_mae"] = float(resid.mean())
        if row_mask is not None:
            mask = np.asarray(row_mask, bool)
            mask = np.concatenate([mask, mask]) if mask.size == x.size else mask
            if mask.any():
                out[f"{name}_mae_masked"] = float(resid[mask].mean())
    out["gibbs_duhem_cost"] = out["coupled_mae"] - out["uncoupled_mae"]
    return out
