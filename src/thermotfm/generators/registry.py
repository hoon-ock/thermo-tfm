"""Name -> generator lookup, so configs select generators by string."""

from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType

import numpy as np

from thermotfm.generators import nrtl, uniquac, wilson

GENERATORS: dict[str, ModuleType] = {
    nrtl.MODEL_NAME: nrtl,
    wilson.MODEL_NAME: wilson,
    uniquac.MODEL_NAME: uniquac,
}


def get_generator(name: str) -> ModuleType:
    """Return the generator module registered under ``name``."""
    try:
        return GENERATORS[name]
    except KeyError:
        raise KeyError(f"unknown generator {name!r}; available: {sorted(GENERATORS)}") from None


def available() -> list[str]:
    return sorted(GENERATORS)


def analytic_ln_gammas(
    model_name: str,
    params: Mapping[str, float],
    x1: np.ndarray,
    T_K: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact, noise-free ``ln gamma`` curves from stored generator parameters.

    Lets a frozen split's systems be evaluated on any composition grid after
    the fact -- for figures, and for the thermodynamically exact reference row
    in the consistency tables.

    Args:
        model_name: ``"nrtl"``, ``"wilson"`` or ``"uniquac"``.
        params: the dict produced by
            :meth:`thermotfm.generators.base.SystemDraw.params_dict`.
        x1: composition grid.
        T_K: temperature, scalar or same shape as ``x1``.

    Returns:
        ``(ln gamma1, ln gamma2)``.
    """
    x1 = np.asarray(x1, dtype=float)
    T = np.broadcast_to(np.asarray(T_K, dtype=float), x1.shape)
    module = get_generator(model_name)

    if model_name == nrtl.MODEL_NAME:
        p = nrtl.NRTLParams(**params)
        return module.ln_gammas(x1, *p.taus(T), p.alpha)
    if model_name == wilson.MODEL_NAME:
        p = wilson.WilsonParams(**params)
        return module.ln_gammas(x1, *p.lambdas(T))
    if model_name == uniquac.MODEL_NAME:
        p = uniquac.UNIQUACParams(**params)
        return module.ln_gammas(x1, p.r1, p.r2, p.q1, p.q2, *p.taus(T))
    raise KeyError(f"no analytic curve for model {model_name!r}")
