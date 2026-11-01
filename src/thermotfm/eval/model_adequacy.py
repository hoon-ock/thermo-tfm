"""Is a parametric excess-Gibbs-energy model the *correct* model for a system?

This answers a question the accuracy tables cannot. On real data the thermo arm
loses to a 3-point NRTL fit at small k, and two explanations for that have
already been refuted. The remaining possibility is that nothing is wrong at all:
if NRTL is the true model class for real low-pressure VLE, then three
well-spread points nearly determine it, and **no prior can beat a correctly
specified parametric model in that regime**. Gate G3's small-k criterion would
then be asking for something unachievable rather than detecting something
missing.

The test: fit a GE model to a system's **entire** dataset and compare what is
left over against the measurement scatter.

``rmse_full / sigma_noise ~ 1``  the model is correct; the residual *is* the
                                measurement noise, and nothing can do better
``rmse_full >> sigma_noise``     the model is mis-specified; the TFM's loss at
                                small k is a real deficiency to be explained

Three choices keep this honest rather than flattering:

* **Both activity coefficients are fitted jointly.** A real NRTL model produces
  ``ln gamma1`` and ``ln gamma2`` from one parameter set, so fitting only
  ``ln gamma1`` -- which is what
  :class:`~thermotfm.models.baselines.nrtl_fit.NRTLFitRegressor` does, correctly,
  for its own purpose -- would flatter the model by giving it twice the freedom
  per observation.
* **The two-parameter form is the headline**, because that is what three points
  can determine. The four-parameter temperature-dependent form is reported
  beside it as the ceiling on what NRTL could manage with unlimited data.
* **Wilson and UNIQUAC are fitted too.** If all three agree, the conclusion is
  about parametric GE models in general rather than about NRTL in particular.

One identity to know before reading the output: **with ``r = q = 1`` UNIQUAC's
residual term is exactly Wilson with the two parameters swapped** (verified to
machine precision). UNIQUAC is only a distinct model when its size parameters
are real, which they are for actual molecules and are not for the fictitious
components of the synthetic splits. ``sizes_resolved`` records which case
applies, so a degenerate UNIQUAC cannot be mistaken for independent agreement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from thermotfm import schema
from thermotfm.generators import nrtl, uniquac, wilson
from thermotfm.generators.base import R_GAS

#: Fixed non-randomness parameter. With a handful of points alpha is never
#: identifiable, so practice fixes it; see ``models/baselines/nrtl_fit.py``.
DEFAULT_ALPHA = 0.3

#: Bounds keep the optimiser inside the physically plausible region instead of
#: wandering into a numerically better but meaningless fit.
TAU_BOUND = 25.0
TAU_B_BOUND = 1.0e4
LAMBDA_BOUND = 2.5e4
DU_BOUND = 2.5e4

#: UNIQUAC size parameters come from real molar volumes rather than being
#: fitted, matching how the generator builds them. See
#: ``generators/uniquac.py::R_VOLUME_DIVISOR_CM3_MOL`` for the calibration.
R_VOLUME_DIVISOR_CM3_MOL = uniquac.R_VOLUME_DIVISOR_CM3_MOL


@dataclass
class AdequacyResult:
    """How well one GE model describes one system's full dataset."""

    system_id: str
    model: str
    n_params: int
    n_points: int
    #: Joint RMSE over both activity coefficients -- the headline number.
    rmse: float
    rmse_ln_gamma1: float
    rmse_ln_gamma2: float
    params: dict[str, float] = field(default_factory=dict)
    converged: bool = True
    #: UNIQUAC only: were real molar volumes found? If not, its size parameters
    #: fall back to 1 and the model degenerates to Wilson (see module docstring).
    sizes_resolved: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "system_id": self.system_id,
            "model": self.model,
            "n_params": self.n_params,
            "n_points": self.n_points,
            "rmse": self.rmse,
            "rmse_ln_gamma1": self.rmse_ln_gamma1,
            "rmse_ln_gamma2": self.rmse_ln_gamma2,
            "converged": self.converged,
            "sizes_resolved": self.sizes_resolved,
            **{f"param_{k}": v for k, v in self.params.items()},
        }


# --------------------------------------------------------------------------- #
# Model definitions: parameters -> (ln gamma1, ln gamma2)
# --------------------------------------------------------------------------- #


def _nrtl_2param(p, T, x1):
    tau12, tau21 = p
    return nrtl.ln_gammas(x1, np.full_like(T, tau12), np.full_like(T, tau21), DEFAULT_ALPHA)


def _nrtl_4param(p, T, x1):
    a12, a21, b12, b21 = p
    return nrtl.ln_gammas(x1, a12 + b12 / T, a21 + b21 / T, DEFAULT_ALPHA)


def _wilson_2param(p, T, x1):
    # The molar-volume ratio is absorbed into the fitted parameters: only the
    # product (V_j/V_i) * exp(-lambda/RT) is identifiable from gamma data.
    lam12, lam21 = p
    return wilson.ln_gammas(x1, np.exp(-lam12 / (R_GAS * T)), np.exp(-lam21 / (R_GAS * T)))


def _uniquac_2param_factory(r1: float, r2: float, q1: float, q2: float):
    def model(p, T, x1):
        du12, du21 = p
        return uniquac.ln_gammas(
            x1, r1, r2, q1, q2,
            np.exp(-du12 / (R_GAS * T)), np.exp(-du21 / (R_GAS * T)),
        )
    return model


#: name -> (builder, initial guess, bounds, parameter names)
MODELS: dict[str, tuple] = {
    "nrtl_2param": (
        lambda table: _nrtl_2param,
        np.array([0.5, 0.5]),
        (np.full(2, -TAU_BOUND), np.full(2, TAU_BOUND)),
        ("tau12", "tau21"),
    ),
    "nrtl_4param": (
        lambda table: _nrtl_4param,
        np.array([0.0, 0.0, 150.0, 150.0]),
        (
            np.array([-TAU_BOUND, -TAU_BOUND, -TAU_B_BOUND, -TAU_B_BOUND]),
            np.array([TAU_BOUND, TAU_BOUND, TAU_B_BOUND, TAU_B_BOUND]),
        ),
        ("a12", "a21", "b12_K", "b21_K"),
    ),
    "wilson_2param": (
        lambda table: _wilson_2param,
        np.array([500.0, 500.0]),
        (np.full(2, -LAMBDA_BOUND), np.full(2, LAMBDA_BOUND)),
        ("lambda12_J_mol", "lambda21_J_mol"),
    ),
    "uniquac_2param": (
        None,  # needs the components' sizes; built per system
        np.array([500.0, 500.0]),
        (np.full(2, -DU_BOUND), np.full(2, DU_BOUND)),
        ("du12_J_mol", "du21_J_mol"),
    ),
}


def uniquac_size_parameters(comp1: str, comp2: str) -> tuple[float, float, float, float]:
    """``(r1, r2, q1, q2)`` from the components' real liquid molar volumes.

    UNIQUAC's combinatorial term depends on molecular size, and size is a known
    property of a real molecule rather than something to fit -- fitting it would
    hand UNIQUAC two extra parameters and make the comparison against the
    two-parameter NRTL unfair.

    Volumes come from :class:`thermo.VolumeLiquid` at 298.15 K, which reproduces
    literature values for these components to within 0.4%. The ``r`` divisor is
    the same one the generator uses (see
    ``generators/uniquac.py::R_VOLUME_DIVISOR_CM3_MOL``).

    Falls back to equal sizes if a volume is unavailable, which makes the
    combinatorial term vanish; :func:`fit_all` records when that happened rather
    than letting it pass as a successful fit.
    """
    import chemicals
    from thermo import VolumeLiquid

    volumes = []
    for name in (comp1, comp2):
        try:
            cas = chemicals.search_chemical(name).CASs
            v = VolumeLiquid(CASRN=cas).T_dependent_property(298.15)
            volumes.append(v * 1e6 if v and np.isfinite(v) and v > 0 else None)
        except Exception:
            volumes.append(None)

    if any(v is None for v in volumes):
        return 1.0, 1.0, 1.0, 1.0
    r1, r2 = (v / R_VOLUME_DIVISOR_CM3_MOL for v in volumes)
    # q / r^(2/3) is ~1.1-1.5 for common organics; 1.3 is the midpoint the
    # generator samples around.
    return r1, r2, r1 ** (2 / 3) * 1.3, r2 ** (2 / 3) * 1.3


def fit_ge_model(table: pd.DataFrame, model_name: str) -> AdequacyResult:
    """Fit one GE model to a system's full dataset, jointly on both components.

    Args:
        table: one system's rows in the shared schema.
        model_name: a key of :data:`MODELS`.

    Returns:
        An :class:`AdequacyResult`. ``rmse`` is over both activity coefficients
        together, which is the number to compare against measurement scatter.
    """
    if model_name not in MODELS:
        raise KeyError(f"unknown model {model_name!r}; available: {sorted(MODELS)}")
    _, p0, bounds, names = MODELS[model_name]

    T = table[schema.T_K].to_numpy(dtype=float)
    x1 = table[schema.X1].to_numpy(dtype=float)
    y1 = table[schema.LN_GAMMA1].to_numpy(dtype=float)
    y2 = table[schema.LN_GAMMA2].to_numpy(dtype=float)

    sizes_resolved = None
    if model_name == "uniquac_2param":
        r1, r2, q1, q2 = uniquac_size_parameters(
            str(table[schema.COMP1].iloc[0]), str(table[schema.COMP2].iloc[0])
        )
        sizes_resolved = not (r1 == r2 == q1 == q2 == 1.0)
        model = _uniquac_2param_factory(r1, r2, q1, q2)
    else:
        model = MODELS[model_name][0](table)

    def residuals(p):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g1, g2 = model(p, T, x1)
        # Stack both components: one parameter set must explain both, which is
        # the whole point of asking whether the model class is correct.
        out = np.concatenate([g1 - y1, g2 - y2])
        return np.nan_to_num(out, nan=1e3, posinf=1e3, neginf=-1e3)

    result = least_squares(residuals, p0, bounds=bounds, method="trf", max_nfev=5000)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        g1, g2 = model(result.x, T, x1)
    g1 = np.nan_to_num(g1, nan=np.inf)
    g2 = np.nan_to_num(g2, nan=np.inf)

    return AdequacyResult(
        system_id=str(table[schema.SYSTEM_ID].iloc[0]),
        model=model_name,
        n_params=len(p0),
        n_points=len(table),
        rmse=float(np.sqrt(np.mean(np.concatenate([(g1 - y1) ** 2, (g2 - y2) ** 2])))),
        rmse_ln_gamma1=float(np.sqrt(np.mean((g1 - y1) ** 2))),
        rmse_ln_gamma2=float(np.sqrt(np.mean((g2 - y2) ** 2))),
        params=dict(zip(names, (float(v) for v in result.x), strict=True)),
        converged=bool(result.success),
        sizes_resolved=sizes_resolved,
    )


def fit_all(
    df: pd.DataFrame, models: tuple[str, ...] = tuple(MODELS)
) -> pd.DataFrame:
    """Fit every model to every base system in a split."""
    rows = []
    base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
    for _, table in base.groupby(schema.SYSTEM_ID, sort=True):
        table = table.reset_index(drop=True)
        for model_name in models:
            rows.append(fit_ge_model(table, model_name).as_dict())
    return pd.DataFrame(rows)
