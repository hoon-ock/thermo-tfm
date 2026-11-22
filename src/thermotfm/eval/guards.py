"""The checks that refuse, rather than warn."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from thermotfm import schema

__all__ = [
    "GuardFailure",
    "require_pairing",
    "require_spread",
    "require_round_trip",
    "require_match",
    "pairing_table",
    "shot_row_indices",
]


class GuardFailure(RuntimeError):
    """A pipeline guard refused. The run is wrong, not merely suspicious."""


def pairing_table(
    rows: pd.DataFrame,
    *,
    instrument: str = "constant",
    group: Sequence[str] = ("dataset", "seed"),
    ladder: str = "k",
    cell: str = "run",
) -> pd.DataFrame:
    """Do all rungs, and all passes at one rung, score the same systems?"""
    base = rows[rows["method"] == instrument]
    out: list[dict] = []
    for keys, g in base.groupby(list(group), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        by_cell = {
            (int(k), c): set(h[schema.SYSTEM_ID])
            for (k, c), h in g.groupby([ladder, cell], sort=True)
        }
        rungs = sorted({k for k, _ in by_cell})
        cells = sorted({c for _, c in by_cell})
        here: list[dict] = []
        for k in rungs:
            at_k = [by_cell[(k, c)] for c in cells if (k, c) in by_cell]
            here.append(
                dict(
                    zip(group, keys, strict=True),
                    **{
                        ladder: k,
                        "n_cells": len(at_k),
                        "n_systems": len(at_k[0]) if at_k else 0,
                        "passes_identical": bool(at_k)
                        and all(s == at_k[0] for s in at_k),
                    },
                )
            )
        sets = [by_cell[(k, cells[0])] for k in rungs if (k, cells[0]) in by_cell]
        identical = bool(sets) and all(s == sets[0] for s in sets)
        shared = len(set.intersection(*sets)) if sets else 0
        for r in here:
            r["ladder_identical"] = identical
            r["ladder_n_shared"] = shared
        out.extend(here)
    return pd.DataFrame(out)


def require_pairing(table: pd.DataFrame) -> pd.DataFrame:
    """Raise unless every row of a :func:`pairing_table` is paired."""
    bad = table[~(table["passes_identical"] & table["ladder_identical"])]
    if len(bad):
        raise GuardFailure(
            "cells of the same ladder scored different systems, so movement "
            f"along it is the sample and not the axis:\n{bad.to_string(index=False)}"
        )
    return table


def require_spread(
    predictions: pd.DataFrame,
    *,
    target: str = "y_pred",
    reference_sd: float,
    min_fraction: float = 0.1,
    group: Sequence[str] = ("method",),
) -> pd.DataFrame:
    """Raise if a method's predictions are flat enough to fake consistency."""
    rows = []
    for keys, g in predictions.groupby(list(group), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        sd = float(np.nanstd(g[target].to_numpy(float)))
        rows.append(
            dict(
                zip(group, keys, strict=True),
                prediction_sd=sd,
                reference_sd=float(reference_sd),
                ratio=sd / reference_sd if reference_sd else np.nan,
                collapsed=bool(sd < min_fraction * reference_sd),
            )
        )
    table = pd.DataFrame(rows)
    bad = table[table["collapsed"]]
    if len(bad):
        raise GuardFailure(
            "these predictions are flat against the data's own spread, so their "
            "consistency metrics are satisfied by collapse rather than by "
            f"physics:\n{bad.to_string(index=False)}"
        )
    return table


def require_round_trip(
    table: pd.DataFrame, *, tolerances: dict[str, float]
) -> pd.DataFrame:
    """Raise unless the identity that produced the targets closes on them."""
    rows = []
    for col, tol in tolerances.items():
        if col not in table:
            continue
        v = table[col].to_numpy(float)
        finite = np.isfinite(v)
        worst = float(np.max(np.abs(v[finite]))) if finite.any() else np.nan
        rows.append(
            {
                "column": col,
                "tolerance": tol,
                "n_checked": int(v.size),
                "n_nan": int((~finite).sum()),
                "worst": worst,
                "ok": bool(v.size and finite.all() and worst <= tol),
            }
        )
    check = pd.DataFrame(rows)
    bad = check[~check["ok"]]
    if len(bad):
        raise GuardFailure(
            "the round trip does not close, so an error reported under a "
            f"method's name would not be that method's:\n{bad.to_string(index=False)}"
        )
    return check


def require_match(
    new: pd.DataFrame,
    stored: pd.DataFrame,
    *,
    keys: Sequence[str],
    columns: Sequence[str],
    atol: float = 1e-9,
    rtol: float = 1e-6,
    what: str = "the published columns",
) -> pd.DataFrame:
    """Raise unless recomputed values reproduce the ones already published."""
    if stored.empty:
        return pd.DataFrame()
    keys = list(keys)
    columns = [c for c in columns if c in stored.columns and c in new.columns]
    if new.duplicated(keys).any() or stored.duplicated(keys).any():
        raise GuardFailure(
            f"the merge key {keys} is not unique, so this comparison would match "
            "a cell against a different cell"
        )
    merged = new[keys + columns].merge(
        stored[keys + columns], on=keys, suffixes=("_new", "_stored"), how="inner"
    )
    rows = []
    for c in columns:
        a = merged[f"{c}_new"].to_numpy(float)
        b = merged[f"{c}_stored"].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a[ok] - b[ok])
        rel = diff / np.maximum(np.abs(b[ok]), 1e-300)
        tol = atol + rtol * np.abs(b[ok])
        rows.append(
            {
                "metric": c,
                "n_compared": int(ok.sum()),
                "n_over_tolerance": int((diff > tol).sum()),
                "max_abs_diff": float(diff.max()) if diff.size else np.nan,
                # Reported beside the absolute difference because the two
                # disagree exactly where the absolute tolerance earns its place:
                # two different roundings of zero differ by 100% of nothing.
                "max_abs_rel_diff": float(rel.max()) if rel.size else np.nan,
                "max_rel_diff_over_tolerance": (
                    float(rel[diff > tol].max()) if (diff > tol).any() else 0.0
                ),
                "atol": atol,
                "rtol": rtol,
            }
        )
    check = pd.DataFrame(rows)
    bad = check[check["n_over_tolerance"] > 0]
    if len(bad):
        raise GuardFailure(
            f"the recomputation disagrees with {what}, so a number computed here "
            f"would not be on the same footing:\n{bad.to_string(index=False)}"
        )
    return check


def shot_row_indices(
    table: pd.DataFrame,
    T_grid: float,
    k: int,
    *,
    window_K: float,
    n_grid: int | None = None,
    x_range: tuple[float, float] | None = None,
    x_fraction: float | None = None,
) -> np.ndarray:
    """Positional indices of the rows handed to the model as its ``k`` shots.

    ``x_range`` is an absolute composition band; ``x_fraction`` is the lower
    fraction of each system's *own* range on the isotherm, which is what the
    one-sided shot rule applies. They are different restrictions and a run
    uses one of them, so reconstructing with the wrong one excludes the wrong
    rows from the score -- the same shape of failure the exclusion exists to
    correct.
    """
    if x_range is not None and x_fraction is not None:
        raise ValueError("x_range and x_fraction are two answers to one question")
    from thermotfm.tasks.cross_system import CrossSystemTask
    from thermotfm.tasks.dense_grid import DEFAULT_N_GRID, DenseGridTask

    if int(k) <= 0:
        return np.array([], dtype=int)
    task = DenseGridTask(
        n_grid=DEFAULT_N_GRID if n_grid is None else n_grid, max_window_K=window_K
    )
    try:
        at_T, _ = task.select_rows(table, T_grid)
    except Exception:
        return np.array([], dtype=int)
    at_T = np.asarray(at_T)
    if at_T.size == 0:
        return np.array([], dtype=int)
    if x_range is not None or x_fraction is not None:
        x1 = table.iloc[at_T][schema.X1].to_numpy(dtype=float)
        if x_range is not None:
            lo, hi = x_range
        else:
            lo = x1.min()
            hi = lo + float(x_fraction) * (x1.max() - lo)
        at_T = at_T[(x1 >= lo) & (x1 <= hi)]
        if at_T.size == 0:
            return np.array([], dtype=int)
    picks = CrossSystemTask._spread_positions(table.iloc[at_T], int(k))
    return at_T[picks]
