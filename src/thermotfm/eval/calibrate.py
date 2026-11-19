"""What a metric reads when the answer is already right."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from thermotfm.utils.seeding import rng_for

__all__ = [
    "ANALYTIC_MODELS",
    "CurveDraw",
    "analytic_curves",
    "metric_floor",
    "degenerate_probe",
    "resolution_probe",
]

#: The activity-coefficient models with an exact, noise-free analytic curve.
ANALYTIC_MODELS = ("nrtl", "wilson", "uniquac")


class CurveDraw(tuple):
    """``(model, seed, x1, ln_gamma1, ln_gamma2)`` -- one exact curve."""

    __slots__ = ()

    @property
    def model(self) -> str:
        return self[0]

    @property
    def seed(self) -> int:
        return self[1]

    @property
    def x1(self) -> np.ndarray:
        return self[2]

    @property
    def ln_gamma1(self) -> np.ndarray:
        return self[3]

    @property
    def ln_gamma2(self) -> np.ndarray:
        return self[4]


def analytic_curves(
    n_draws: int,
    *,
    grid: np.ndarray | None = None,
    T_K: float = 330.0,
    models: Sequence[str] = ANALYTIC_MODELS,
    namespace: str = "calibrate",
) -> list[CurveDraw]:
    """Noise-free curves from the generators, on the grid the models are scored on."""
    from thermotfm.generators import base, nrtl, uniquac, wilson

    grid = np.linspace(0.005, 0.995, 201) if grid is None else np.asarray(grid, float)
    T = np.full_like(grid, float(T_K))
    out: list[CurveDraw] = []
    for model in models:
        for seed in range(n_draws):
            rng = rng_for(seed, f"{namespace}/{model}")
            cfg = base.GeneratorConfig()
            c1, c2 = base.sample_pair(rng, "floor")
            pmap = base.sample_param_map(rng)
            if model == "nrtl":
                p = nrtl.sample_params(rng, c1, c2, pmap, cfg)
                g1, g2 = nrtl.ln_gammas(grid, *p.taus(T), p.alpha)
            elif model == "wilson":
                p = wilson.sample_params(rng, c1, c2, pmap, cfg)
                g1, g2 = wilson.ln_gammas(grid, *p.lambdas(T))
            elif model == "uniquac":
                p = uniquac.sample_params(rng, c1, c2, pmap, cfg)
                g1, g2 = uniquac.ln_gammas(grid, p.r1, p.r2, p.q1, p.q2, *p.taus(T))
            else:
                raise ValueError(f"no analytic curve for {model!r}")
            out.append(CurveDraw((model, seed, grid, g1, g2)))
    return out


def metric_floor(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, float]],
    draws: Sequence[CurveDraw],
) -> pd.DataFrame:
    """Run ``metric(x1, ln_g1, ln_g2)`` on exact curves. One row per draw."""
    return pd.DataFrame(
        [
            {"model": d.model, "seed": d.seed,
             **metric(d.x1, d.ln_gamma1, d.ln_gamma2)}
            for d in draws
        ]
    )


def degenerate_probe(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, float]],
    *,
    grid: np.ndarray | None = None,
    noise_sd: float = 0.1,
    seed: int = 0,
) -> pd.DataFrame:
    """Is the metric *fooled*?"""
    grid = np.linspace(0.005, 0.995, 201) if grid is None else np.asarray(grid, float)
    rng = rng_for(seed, "calibrate/degenerate")
    zero = np.zeros_like(grid)
    cases = {
        "constant_equal": (zero, zero),
        "constant_split": (np.full_like(grid, 0.5), np.full_like(grid, 0.2)),
        "noise": (rng.normal(0.0, noise_sd, grid.size),
                  rng.normal(0.0, noise_sd, grid.size)),
    }
    return pd.DataFrame(
        [{"case": name, **metric(grid, g1, g2)} for name, (g1, g2) in cases.items()]
    )


def resolution_probe(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, float]],
    draws: Sequence[CurveDraw],
    positions: Sequence[np.ndarray],
) -> pd.DataFrame:
    """The same exact curves read at the real data's compositions."""
    rows = []
    for d in draws:
        for i, pos in enumerate(positions):
            pos = np.asarray(pos, float)
            g1 = np.interp(pos, d.x1, d.ln_gamma1)
            g2 = np.interp(pos, d.x1, d.ln_gamma2)
            rows.append(
                {"model": d.model, "seed": d.seed, "position_set": i,
                 "n_points": int(pos.size), **metric(pos, g1, g2)}
            )
    return pd.DataFrame(rows)
