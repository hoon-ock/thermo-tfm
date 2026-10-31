"""Wilson generator for Framing A tables.

The Wilson model cannot represent liquid-liquid phase splitting, which makes it
a useful contrast to NRTL inside the same prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm.generators import base

MODEL_NAME = "wilson"

# Per unit of ParamMap magnitude, the two lambda parameters sum to this many
# J/mol. R*T is ~2900 J/mol at 350 K, so lambda/(R T) lands in the usual range.
LAMBDA_SCALE_J_MOL = 3000.0


@dataclass(frozen=True)
class WilsonParams:
    """Binary Wilson parameters.

    ``Lambda_12 = (V2 / V1) * exp(-lambda12 / (R T))``, so the molar-volume
    ratio comes straight from the latent component sizes.
    """

    lambda12_J_mol: float
    lambda21_J_mol: float
    v1_cm3_mol: float
    v2_cm3_mol: float

    def lambdas(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = np.asarray(T, dtype=float)
        rt = base.R_GAS * T
        big12 = (self.v2_cm3_mol / self.v1_cm3_mol) * np.exp(-self.lambda12_J_mol / rt)
        big21 = (self.v1_cm3_mol / self.v2_cm3_mol) * np.exp(-self.lambda21_J_mol / rt)
        return big12, big21


def ln_gammas(
    x1: np.ndarray, Lambda12: np.ndarray, Lambda21: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Binary Wilson activity coefficients.

    Args:
        x1: liquid mole fraction of component 1.
        Lambda12: dimensionless Wilson parameter Lambda_12.
        Lambda21: dimensionless Wilson parameter Lambda_21.

    Returns:
        ``(ln gamma1, ln gamma2)``.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = 1.0 - x1
    Lambda12 = np.asarray(Lambda12, dtype=float)
    Lambda21 = np.asarray(Lambda21, dtype=float)

    d1 = x1 + Lambda12 * x2
    d2 = x2 + Lambda21 * x1
    bracket = Lambda12 / d1 - Lambda21 / d2
    ln_g1 = -np.log(d1) + x2 * bracket
    ln_g2 = -np.log(d2) - x1 * bracket
    return ln_g1, ln_g2


def sample_params(
    rng: np.random.Generator,
    c1: base.LatentComponent,
    c2: base.LatentComponent,
    pmap: base.ParamMap,
    cfg: base.GeneratorConfig,
) -> WilsonParams:
    """Draw Wilson parameters for one system from its latent properties."""
    magnitude, asym = pmap(c1, c2)
    lam_total = 0.5 * LAMBDA_SCALE_J_MOL * magnitude * cfg.interaction_scale
    return WilsonParams(
        lambda12_J_mol=float(lam_total * (1.0 + asym)),
        lambda21_J_mol=float(lam_total * (1.0 - asym)),
        v1_cm3_mol=c1.molar_volume_cm3_mol,
        v2_cm3_mol=c2.molar_volume_cm3_mol,
    )


def sample_system(
    rng: np.random.Generator,
    config: base.GeneratorConfig,
    system_id: str = "wilson_0",
) -> base.SystemDraw:
    """Generate one binary Wilson system as a shared-schema table."""
    c1, c2 = base.sample_pair(rng, system_id)
    pmap = base.sample_param_map(rng)
    params = sample_params(rng, c1, c2, pmap, config)
    T, x1 = base.sample_grid(rng, config)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            big12, big21 = params.lambdas(T)
            ln_g1, ln_g2 = ln_gammas(x1, big12, big21)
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
    system_id: str = "wilson_0",
) -> pd.DataFrame:
    """Generate one binary WILSON system as a shared-schema table."""
    return sample_system(rng, config, system_id).table
