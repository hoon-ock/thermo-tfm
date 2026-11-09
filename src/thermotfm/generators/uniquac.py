"""UNIQUAC generator for Framing A tables.

UNIQUAC is deliberately **excluded from the pretraining prior** (see
``configs/prior/thermo_acm.yaml``). Its combinatorial term makes ``ln gamma``
non-zero even with ideal residual interactions whenever the two components
differ in size, so UNIQUAC tables are structurally unlike NRTL/Wilson tables.
That makes it the model-form out-of-distribution test set for S1.4 (plan
Section 9, "Toy data").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thermotfm.generators import base

MODEL_NAME = "uniquac"

Z_COORDINATION = 10.0

# Per unit of ParamMap magnitude, the two interaction energies sum to this many
# J/mol; tau_ij = exp(-du_ij / (R T)).
DU_SCALE_J_MOL = 2400.0

# r_i = V_molar / R_VOLUME_DIVISOR_CM3_MOL. Calibrated so that water (18),
# ethanol (59) and n-hexane (131) cm3/mol reproduce published r of ~0.92,
# ~2.11 and ~4.50: the van der Waals volume is roughly 0.55 of the molar
# volume, and UNIQUAC divides that by 15.17.
R_VOLUME_DIVISOR_CM3_MOL = 27.6


@dataclass(frozen=True)
class UNIQUACParams:
    """Binary UNIQUAC parameters with ``tau_ij = exp(-du_ij / (R T))``."""

    r1: float
    r2: float
    q1: float
    q2: float
    du12_J_mol: float
    du21_J_mol: float

    def taus(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = np.asarray(T, dtype=float)
        rt = base.R_GAS * T
        return np.exp(-self.du12_J_mol / rt), np.exp(-self.du21_J_mol / rt)


def ln_gammas(
    x1: np.ndarray,
    r1: float,
    r2: float,
    q1: float,
    q2: float,
    tau12: np.ndarray,
    tau21: np.ndarray,
    z: float = Z_COORDINATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Binary UNIQUAC activity coefficients (combinatorial + residual).

    Args:
        x1: liquid mole fraction of component 1.
        r1, r2: volume parameters.
        q1, q2: surface-area parameters.
        tau12, tau21: dimensionless residual interaction parameters.
        z: lattice coordination number.

    Returns:
        ``(ln gamma1, ln gamma2)``.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = 1.0 - x1
    tau12 = np.asarray(tau12, dtype=float)
    tau21 = np.asarray(tau21, dtype=float)

    r_sum = r1 * x1 + r2 * x2
    q_sum = q1 * x1 + q2 * x2
    phi1 = r1 * x1 / r_sum
    phi2 = r2 * x2 / r_sum
    th1 = q1 * x1 / q_sum
    th2 = q2 * x2 / q_sum

    l1 = (z / 2.0) * (r1 - q1) - (r1 - 1.0)
    l2 = (z / 2.0) * (r2 - q2) - (r2 - 1.0)
    l_mix = x1 * l1 + x2 * l2

    # Combinatorial part. phi1/x1 = r1 / r_sum, which stays finite at x1 -> 0.
    ln_c1 = np.log(r1 / r_sum) + (z / 2.0) * q1 * np.log(th1 / phi1) + l1 - (r1 / r_sum) * l_mix
    ln_c2 = np.log(r2 / r_sum) + (z / 2.0) * q2 * np.log(th2 / phi2) + l2 - (r2 / r_sum) * l_mix

    # Residual part: ln gamma_i^R = q_i [1 - ln(sum_j th_j tau_ji)
    #                                     - sum_j th_j tau_ij / sum_k th_k tau_kj]
    s1 = th1 + th2 * tau21
    s2 = th2 + th1 * tau12
    ln_r1 = q1 * (1.0 - np.log(s1) - (th1 / s1 + th2 * tau12 / s2))
    ln_r2 = q2 * (1.0 - np.log(s2) - (th2 / s2 + th1 * tau21 / s1))

    return ln_c1 + ln_r1, ln_c2 + ln_r2


def sample_params(
    rng: np.random.Generator,
    c1: base.LatentComponent,
    c2: base.LatentComponent,
    pmap: base.ParamMap,
    cfg: base.GeneratorConfig,
) -> UNIQUACParams:
    """Draw UNIQUAC parameters for one system from its latent properties."""
    magnitude, asym = pmap(c1, c2)
    du_total = 0.5 * DU_SCALE_J_MOL * magnitude * cfg.interaction_scale
    r1 = c1.molar_volume_cm3_mol / R_VOLUME_DIVISOR_CM3_MOL
    r2 = c2.molar_volume_cm3_mol / R_VOLUME_DIVISOR_CM3_MOL
    # q / r^(2/3) is ~1.1-1.5 for common organics; larger for small polar ones.
    q1 = r1 ** (2.0 / 3.0) * float(rng.uniform(1.1, 1.5))
    q2 = r2 ** (2.0 / 3.0) * float(rng.uniform(1.1, 1.5))
    # `size_shrink` pulls the size parameters toward unity. Applied *after* both
    # uniforms are drawn, so the random stream is identical at every shrink
    # value and the ladder's rungs differ only in the curve they produce. At
    # s = 1 this is the identity and every existing table stays bit-identical.
    s = float(cfg.size_shrink)
    if s != 1.0:
        r1, r2 = 1.0 + s * (r1 - 1.0), 1.0 + s * (r2 - 1.0)
        q1, q2 = 1.0 + s * (q1 - 1.0), 1.0 + s * (q2 - 1.0)
    return UNIQUACParams(
        r1=float(r1),
        r2=float(r2),
        q1=float(q1),
        q2=float(q2),
        du12_J_mol=float(du_total * (1.0 + asym)),
        du21_J_mol=float(du_total * (1.0 - asym)),
    )


def sample_system(
    rng: np.random.Generator,
    config: base.GeneratorConfig,
    system_id: str = "uniquac_0",
) -> base.SystemDraw:
    """Generate one binary UNIQUAC system as a shared-schema table."""
    c1, c2 = base.sample_pair(rng, system_id)
    pmap = base.sample_param_map(rng)
    params = sample_params(rng, c1, c2, pmap, config)
    T, x1 = base.sample_grid(rng, config)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            tau12, tau21 = params.taus(T)
            ln_g1, ln_g2 = ln_gammas(
                x1, params.r1, params.r2, params.q1, params.q2, tau12, tau21
            )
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
    system_id: str = "uniquac_0",
) -> pd.DataFrame:
    """Generate one binary UNIQUAC system as a shared-schema table."""
    return sample_system(rng, config, system_id).table
