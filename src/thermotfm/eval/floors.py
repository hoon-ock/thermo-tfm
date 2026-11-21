"""What the data itself permits: the best a thermodynamically consistent fit can do."""

from __future__ import annotations

import numpy as np

__all__ = ["FLOOR_ORDERS", "rk_coupled_design", "rk_uncoupled_design",
           "fit_floor", "fit_floor_curves"]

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


def fit_floor_curves(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    order: int,
    *,
    n_grid: int = 201,
    x_lo: float = 0.0,
    x_hi: float = 1.0,
    fit_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float] | None:
    """Both fits as drawable curves, plus their residual at each measurement.

    :func:`fit_floor` returns the two residuals as numbers; this returns the
    two fits themselves so they can be drawn. Same design matrices, same
    least squares, so a picture made from this cannot disagree with a number
    made from that -- which is the only reason it lives here rather than in
    the report script.

    `x_lo`/`x_hi` bound the drawing grid, not the fit. A caller that draws
    only over the measured span is saying that a curve where there is no
    measurement is not evidence -- which matters here, because the coupled
    form can leave the panel entirely just past the last point.

    `fit_mask` restricts which rows the fit *sees*, while the residuals come
    back for every row. That is what makes a one-sided floor possible: fit
    on the half the shots came from, and read the error on the half nobody
    was shown. `<name>_mae` then covers every row, `<name>_mae_fit` the rows
    fitted and `<name>_mae_held` the rest.
    """
    x = np.asarray(x1, float)
    y = np.concatenate([np.asarray(ln_gamma1, float), np.asarray(ln_gamma2, float)])
    grid = np.linspace(float(x_lo), float(x_hi), n_grid)
    out: dict[str, np.ndarray | float] = {"x_grid": grid, "order": int(order)}
    for name, design in (("coupled", rk_coupled_design),
                         ("uncoupled", rk_uncoupled_design)):
        m = design(x, order)
        rows = (np.concatenate([np.asarray(fit_mask, bool)] * 2)
                if fit_mask is not None else np.ones(y.size, bool))
        if m.shape[1] > int(rows.sum()) - 2:
            return None
        coef, *_ = np.linalg.lstsq(m[rows], y[rows], rcond=None)
        at_data = m @ coef
        on_grid = design(grid, order) @ coef
        resid = np.abs(at_data - y)
        out[f"{name}_fit1"] = on_grid[:n_grid]
        out[f"{name}_fit2"] = on_grid[n_grid:]
        out[f"{name}_at1"] = at_data[: x.size]
        out[f"{name}_at2"] = at_data[x.size:]
        out[f"{name}_mae"] = float(resid.mean())
        if fit_mask is not None:
            out[f"{name}_mae_fit"] = float(resid[rows].mean())
            out[f"{name}_mae_held"] = (float(resid[~rows].mean())
                                       if (~rows).any() else float("nan"))
    return out
