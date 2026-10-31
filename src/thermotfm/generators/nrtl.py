"""NRTL generator for Framing A tables.

Each module in this package exposes

* a pure ``ln_gammas`` function, cross-checked against ``thermo`` in the tests;
* ``sample_params``, which turns the (magnitude, asymmetry) pair from a
  :class:`~thermotfm.generators.base.ParamMap` into model parameters;
* ``generate_table(rng, config, system_id)`` returning a shared-schema table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm.generators import base

MODEL_NAME = "nrtl"

# Per unit of ParamMap magnitude, the two tau_b coefficients sum to this many K.
# tau ~ b / T with T ~ 350 K, so this keeps tau in the physically usual -1..3 band.
TAU_B_SCALE_K = 900.0


@dataclass(frozen=True)
class NRTLParams:
    """Binary NRTL parameters with ``tau_ij = a_ij + b_ij / T``."""

    a12: float
    a21: float
    b12_K: float
    b21_K: float
    alpha: float

    def taus(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = np.asarray(T, dtype=float)
        return self.a12 + self.b12_K / T, self.a21 + self.b21_K / T


def ln_gammas(
    x1: np.ndarray, tau12: np.ndarray, tau21: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Binary NRTL activity coefficients.

    Args:
        x1: liquid mole fraction of component 1.
        tau12: dimensionless NRTL parameter tau_12 (same shape as ``x1``, or scalar).
        tau21: dimensionless NRTL parameter tau_21.
        alpha: non-randomness parameter alpha_12 = alpha_21.

    Returns:
        ``(ln gamma1, ln gamma2)``.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = 1.0 - x1
    tau12 = np.asarray(tau12, dtype=float)
    tau21 = np.asarray(tau21, dtype=float)
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)

    d1 = x1 + x2 * G21
    d2 = x2 + x1 * G12
    ln_g1 = x2**2 * (tau21 * (G21 / d1) ** 2 + tau12 * G12 / d2**2)
    ln_g2 = x1**2 * (tau12 * (G12 / d2) ** 2 + tau21 * G21 / d1**2)
    return ln_g1, ln_g2


def sample_params(
    rng: np.random.Generator,
    c1: base.LatentComponent,
    c2: base.LatentComponent,
    pmap: base.ParamMap,
    cfg: base.GeneratorConfig,
) -> NRTLParams:
    """Draw NRTL parameters for one system from its latent properties."""
    magnitude, asym = pmap(c1, c2)
    b_total = 0.5 * TAU_B_SCALE_K * magnitude * cfg.interaction_scale
    return NRTLParams(
        a12=float(rng.normal(0.0, 0.2)),
        a21=float(rng.normal(0.0, 0.2)),
        b12_K=float(b_total * (1.0 + asym)),
        b21_K=float(b_total * (1.0 - asym)),
        alpha=float(rng.uniform(0.2, 0.47)),
    )


def sample_system(
    rng: np.random.Generator,
    config: base.GeneratorConfig,
    system_id: str = "nrtl_0",
) -> base.SystemDraw:
    """Generate one binary NRTL system as a shared-schema table."""
    c1, c2 = base.sample_pair(rng, system_id)
    pmap = base.sample_param_map(rng)
    params = sample_params(rng, c1, c2, pmap, config)
    T, x1 = base.sample_grid(rng, config)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            tau12, tau21 = params.taus(T)
            ln_g1, ln_g2 = ln_gammas(x1, tau12, tau21, params.alpha)
        except FloatingPointError as exc:
            raise base.RejectedTable("numerical_failure") from exc

    df = base.assemble_table(
        system_id=system_id,
        c1=c1,
        c2=c2,
        T=T,
        x1=x1,
        ln_gamma1=ln_g1,
        ln_gamma2=ln_g2,
        model_name=MODEL_NAME,
        source=config.source,
    )
    return base.SystemDraw(
        table=base.finalize(base.add_noise(rng, df, config), config),
        model_name=MODEL_NAME,
        params=params,
        components=(c1, c2),
    )


def generate_table(
    rng: np.random.Generator,
    config: base.GeneratorConfig,
    system_id: str = "nrtl_0",
) -> pd.DataFrame:
    """Generate one binary NRTL system as a shared-schema table."""
    return sample_system(rng, config, system_id).table
