"""How far apart are two thermodynamic model forms?

Plan Section 8 asks S3.5 to *"define a numerical distance between models (the
difference between the curves they produce) and analyze distance vs.
performance degradation"*. Nothing in the project measured that before: the
consistency module holds single-curve functionals and compares a curve to the
laws it must obey, never one curve to another.

**What the distance is between.** Model forms as *functions*, evaluated under a
matched system: the same latent components, the same parameter law, the same
conditions. That comparison is well posed only because every generator shares
``sample_params(rng, c1, c2, pmap, cfg)`` -- the latents-to-parameters law is
one object for all of them and only the law-to-curve map differs. Two model
forms are therefore two readings of the same physical situation, which is the
sense in which their curves can be subtracted.

**Why a matched draw rather than two independent samples.** Independent draws
would mix the gap between model *forms* with the spread between parameter
*draws*, and the second is much the larger. Sharing ``(c1, c2, pmap)`` removes
it. Each model still gets its own fresh generator from the same key, so models
that consume different numbers of uniforms -- UNIQUAC draws two that Wilson
does not -- cannot desynchronise one another.

**What the lambda ladder varies, precisely.** Shrinking UNIQUAC's ``r, q``
toward 1 removes its *combinatorial* term and leaves a residual term that is
exactly Wilson's functional form (machine-precision identity, pinned in
``tests/test_generators.py``). It does **not** drive the distance to Wilson to
zero, and it is not supposed to: at shrink 0 the two generators still map
latents to parameters differently -- ``tau = exp(-du/RT)`` with a 2400 J/mol
scale against ``Lambda = (V2/V1) exp(-lambda/RT)`` with a 3000 J/mol scale. So
the ladder sweeps the combinatorial contribution and bottoms out on a
**parameter-mapping floor**, which :func:`ladder_floor` measures and the S3.5
report carries beside the ladder rather than hiding inside it. Reading the
whole ladder as "distance to Wilson" would attribute that floor to model form.

**Four columns, one of them primary.** ``d_abs`` is in ``ln gamma`` units, the
same units as the MAE it will be plotted against, so a reader can say "a
model-form gap of 0.3 costs 0.2 of MAE". The others exist so the robustness of
any conclusion to that choice is visible rather than assumed. ``d_abs`` is
declared primary here, in code, before any number is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from thermotfm.generators import base, registry
from thermotfm.utils.seeding import rng_for

#: Composition grid. Away from the pure limits, where every model form agrees
#: trivially (ln gamma -> 0) and a distance would be diluted by its own anchor.
GRID_X1 = np.linspace(0.02, 0.98, 49)

#: Temperatures bracketing the generators' own ``T_range_K`` of (280, 420).
GRID_T_K = (290.0, 320.0, 350.0, 380.0, 410.0)

#: Stream for the shared part of a system draw. Shared across model forms by
#: construction -- that is the whole point.
SYSTEM_STREAM = "s35/distance/system"

#: Primary column, fixed before the numbers are read (CLAUDE.md).
PRIMARY = "d_abs"


@dataclass(frozen=True)
class ModelSpec:
    """A model form plus the generator settings that define it.

    ``label`` is what appears in tables, and it is not the model name: the
    S3.5 ladder contains several UNIQUAC variants that differ only in
    ``config.size_shrink``, and they are different model forms for the purpose
    of this distance even though they share a generator.
    """

    label: str
    model_name: str
    config: base.GeneratorConfig = field(default_factory=base.GeneratorConfig)


def curves(spec: ModelSpec, n_systems: int, *, seed: int = 0) -> np.ndarray:
    """``(n_systems, n_points)`` of exact ln gamma curves on the shared grid.

    Row ``s`` of the output for two different specs describes the *same*
    system under two model forms, which is what makes a row-wise difference a
    model-form distance.
    """
    module = registry.get_generator(spec.model_name)
    out = np.empty((n_systems, GRID_X1.size * len(GRID_T_K) * 2), dtype=float)
    for s in range(n_systems):
        # Shared across specs: the system is the same physical situation.
        c1, c2 = base.sample_pair(rng_for(seed, f"{SYSTEM_STREAM}/{s}/pair"), f"sys_{s}")
        pmap = base.sample_param_map(rng_for(seed, f"{SYSTEM_STREAM}/{s}/pmap"))
        # Per-spec, but from the same key, so differing RNG appetite is harmless.
        params = module.sample_params(
            rng_for(seed, f"{SYSTEM_STREAM}/{s}/params"), c1, c2, pmap, spec.config
        )
        pieces = []
        for T in GRID_T_K:
            g1, g2 = registry.analytic_ln_gammas(
                spec.model_name, params.__dict__, GRID_X1, T
            )
            pieces.append(np.concatenate([g1, g2]))
        out[s] = np.concatenate(pieces)
    return out


def _ge_over_rt(flat: np.ndarray) -> np.ndarray:
    """``GE/RT = x1 ln g1 + x2 ln g2`` from the flattened curve vector.

    The thermodynamically primitive scalar curve, and the quantity
    `datasets/deviation.py` already bands systems by -- so this column ties the
    distance to the deviation classes S2.5 is written around.
    """
    n_x = GRID_X1.size
    blocks = flat.reshape(flat.shape[0], len(GRID_T_K), 2, n_x)
    g1, g2 = blocks[:, :, 0, :], blocks[:, :, 1, :]
    x1 = GRID_X1[None, None, :]
    return (x1 * g1 + (1.0 - x1) * g2).reshape(flat.shape[0], -1)


def distance(a: ModelSpec, b: ModelSpec, *, n_systems: int = 400,
             seed: int = 0) -> dict[str, Any]:
    """Distance between two model forms, four ways.

    Medians over systems, not means: ``tau = exp(-du / RT)`` gives heavy right
    tails and a mean would be set by a handful of extreme draws.
    """
    ga, gb = curves(a, n_systems, seed=seed), curves(b, n_systems, seed=seed)

    per_system = np.sqrt(np.mean((ga - gb) ** 2, axis=1))
    scale = np.sqrt(np.mean(0.5 * (ga**2 + gb**2), axis=1))
    dots = np.sum(ga * gb, axis=1)
    norms = np.linalg.norm(ga, axis=1) * np.linalg.norm(gb, axis=1)
    # Uncentred cosine: ln gamma -> 0 at the pure limits is a physical anchor,
    # not an arbitrary offset, so subtracting a mean would discard information.
    with np.errstate(invalid="ignore", divide="ignore"):
        shape = np.where(norms > 0, 1.0 - dots / norms, np.nan)

    ea, eb = _ge_over_rt(ga), _ge_over_rt(gb)
    per_system_ge = np.sqrt(np.mean((ea - eb) ** 2, axis=1))

    return {
        "model_a": a.label,
        "model_b": b.label,
        "n_systems": int(n_systems),
        "d_abs": float(np.median(per_system)),
        "d_abs_iqr": float(np.subtract(*np.percentile(per_system, [75, 25]))),
        "d_rel": float(np.median(per_system) / np.median(scale)),
        "d_shape": float(np.nanmedian(shape)),
        "d_ge": float(np.median(per_system_ge)),
        "curve_scale": float(np.median(scale)),
    }


def distance_table(specs: list[ModelSpec], *, n_systems: int = 400,
                   seed: int = 0) -> pd.DataFrame:
    """Every ordered pair, including the diagonal.

    The diagonal is kept deliberately: a self-distance that is not exactly zero
    means the matched draw is not matched, which is the one way this whole
    construction can be silently wrong.
    """
    rows = [
        distance(a, b, n_systems=n_systems, seed=seed)
        for a in specs
        for b in specs
    ]
    out = pd.DataFrame(rows)
    out["is_diagonal"] = out["model_a"] == out["model_b"]
    return out.sort_values(["model_a", PRIMARY]).reset_index(drop=True)


def ladder_floor(ladder_end: ModelSpec, target: ModelSpec, *,
                 n_systems: int = 400, seed: int = 0) -> dict[str, Any]:
    """The part of a ladder's residual gap that is not model form.

    At the ladder's endpoint the functional forms coincide, so whatever
    distance remains is the two generators' differing parameter maps. Reported
    as its own row so the ladder's dynamic range can be read honestly: the
    usable span is ``d(end, target) .. d(start, target)``, and the floor is
    where it stops, not an error.
    """
    out = distance(ladder_end, target, n_systems=n_systems, seed=seed)
    out["role"] = "parameter_mapping_floor"
    return out


def nearest_in_prior(table: pd.DataFrame, prior_models: list[str],
                     split_model: str, *, column: str = PRIMARY) -> float:
    """Distance from a *prior* (a set of model forms) to one evaluation split.

    ``min`` over the prior's models, because a prior containing NRTL is not
    made further from UNIQUAC by also containing Wilson. The alternative
    (``mean``) is reported alongside in the S3.5 report so the conclusion can
    be checked against it.
    """
    sub = table[(table["model_a"].isin(prior_models)) & (table["model_b"] == split_model)]
    if sub.empty:
        raise KeyError(f"no distance rows for {prior_models} -> {split_model}")
    return float(sub[column].min())
