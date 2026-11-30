"""Re-solving one system's curves from saved grids, for the worked examples.

The aggregate tables reduce every curve to one number before they are
written, so they cannot say *what* a method got wrong about a mixture. The
demonstration figures need the curve itself, and they have to get it by the
**scorer's own route** -- the same pivot, the same orderings, the same design
call as ``score_process_designs`` -- or the picture and the table would be
describing different objects.

These four helpers lived inside `report_process_demo.py` and were loaded from
it by file path by a second script, which is how two experiment scripts come
to disagree. They are here so that every figure that draws a predicted curve
draws the same one.

Nothing here calls a model: the grids are read from `results/process/`, which
step 4a wrote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.process import bubble, isobar, mccabe, paths, spec


def series_of(table: pd.DataFrame, system_id: str) -> dict:
    """The chosen isobar, as the scorer and the reference builder both read it."""
    rows = table[table["system_id"] == system_id]
    found = isobar.select_isobar(rows)
    if found is None:
        raise ValueError(f"no isobar selected for {system_id}")
    idx = found.rows
    return {
        "x1": rows["x1"].to_numpy()[idx],
        "y1": rows["y1"].to_numpy()[idx],
        "T_K": rows["T_K"].to_numpy()[idx],
        "ln_gamma1": rows["ln_gamma1"].to_numpy()[idx],
        "ln_gamma2": rows["ln_gamma2"].to_numpy()[idx],
    }


def shot_compositions(shot_log: pd.DataFrame, *, k: int, placement: str,
                      seed: int, draw: int) -> list[float]:
    """The compositions the model was shown, from step 4a's own log."""
    match = shot_log[
        (shot_log["k"] == k) & (shot_log["placement"] == placement)
        & (shot_log["seed"] == seed) & (shot_log["draw"] == draw)
    ]
    if not len(match) or not isinstance(match["shot_x1"].iloc[0], str):
        return []
    return [float(v) for v in str(match["shot_x1"].iloc[0]).split(",") if v]


def shot_rows_for(obs: dict, shots: list[float]) -> np.ndarray:
    """Which measured rows the k shots are, by the scorer's own rule.

    ``score_process_designs`` resolves a shot composition to a measured row
    with ``argmin|x1 - v|``; the same rule here is what makes the marked
    points the ones the model was actually given rather than the ones nearest
    on the page.
    """
    if not shots:
        return np.empty(0, dtype=int)
    return np.array([int(np.argmin(np.abs(obs["x1"] - v))) for v in shots],
                    dtype=int)


def predicted_curve(grids: pd.DataFrame, record: dict,
                    problem: spec.SeparationSpec, *, method: str, k: int,
                    seed: int, draw: int):
    """One method's solved isobaric curve, by the scorer's own route.

    Returns ``(curve, design, gamma)`` or ``None`` when the method has no grid
    for this configuration. The pivot, the orderings and the design call are
    the ones in ``score_process_designs._score_system``; keeping them
    identical is what makes a panel checkable against the table, and the
    demonstration scripts do check it.
    """
    here = grids[
        (grids["method"] == method) & (grids["k"] == k)
        & (grids["seed"] == seed) & (grids["draw"] == draw)
    ]
    if here.empty:
        return None
    wide = here.pivot_table(index=["x1", "T_K"], columns="ordering",
                            values="ln_gamma")
    if "base" not in wide or "swapped" not in wide:
        return None
    x1 = wide.index.get_level_values("x1").to_numpy()
    T_K = wide.index.get_level_values("T_K").to_numpy()
    gamma = paths.gamma_from_grid(x1, T_K, wide["base"].to_numpy(),
                                  wide["swapped"].to_numpy())
    curve = bubble.isobaric_curve(
        gamma, record["cas1"], record["cas2"], record["P_Pa"],
        x1=np.linspace(0.0, 1.0, 201),
    )
    design = mccabe.design_column(
        spec.light_key_curve(curve.y1_of, problem.light_key),
        z_feed=problem.z_feed, x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms, reflux_factor=problem.reflux_factor,
    )
    return curve, design, gamma


def nrtl_k_curve(series: dict, shot_rows: np.ndarray, record: dict):
    """Practice's curve: NRTL fitted to the k measurements and solved.

    The same call ``score_process_designs._nrtl_k_path`` makes, so the
    ``R_min`` this produces is the one in the scored table.
    """
    from thermotfm.process import nrtl_refit

    fit = nrtl_refit.fit_nrtl(
        series["x1"][shot_rows], series["T_K"][shot_rows],
        series["ln_gamma1"][shot_rows], series["ln_gamma2"][shot_rows],
    )
    gamma = bubble.nrtl_gamma_model(fit.params)
    return bubble.isobaric_curve(
        gamma, record["cas1"], record["cas2"], record["P_Pa"],
        x1=np.linspace(0.0, 1.0, 201),
    )
