"""The four method paths, from measurements to a column design.

Memo section 6b step 4. Each path ends in an isobaric x-y curve in light-key
mole fraction, and from there every path is scored by the *same* construction
(:mod:`thermotfm.process.mccabe`) against the *same* model-free reference
(:mod:`thermotfm.process.reference_design`), so what is being compared is the
thermodynamics and nothing else.

``unifac``
    Current practice with no measurements. It predicts on the same grid as any
    other method, so the interpolation step is identical and cannot favour one.
``nrtl_k``
    Current practice *with* measurements: NRTL fitted to the k points.
``tfm_refit``
    The proposal: the model's grid, refitted to NRTL -- which is the form a
    process simulator accepts.
``tfm_direct``
    The ablation: the model's grid used as the activity-coefficient model
    itself, with no NRTL in between.

**The refit is the point of the first proposal and the ablation prices it.**
NRTL is thermodynamically consistent at any parameters, so refitting projects
out whatever Gibbs-Duhem violation the prediction carries -- S3.6b and S3.6d
measured that violation and found it large. The gap between ``tfm_refit`` and
``tfm_direct`` is therefore what inconsistency costs at the design level, which
no property-level metric in this project could answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import bubble, mccabe, nrtl_refit, spec

__all__ = [
    "PATHS",
    "REFIT_T_SLACK_K",
    "PathResult",
    "design_path",
    "nrtl_params_in_light_key",
    "reference_curve_design",
    "gamma_from_grid",
    "refit_grid_to_nrtl",
    "score_against_reference",
]

#: The paths a design can take, in the order a table should list them.
#:
#: **`unifac` is a method, not a path** (corrected 2026-12-02). It reaches a
#: design through `tfm_direct` and `tfm_refit` like any other predictor --
#: that is the fairness property the module docstring claims, and listing it
#: here as a fourth path contradicted it. The scorer has only ever emitted
#: these three.
PATHS = ("nrtl_k", "tfm_refit", "tfm_direct")


def gamma_from_grid(
    x1: np.ndarray,
    T_K: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
) -> bubble.GammaModel:
    """A :data:`thermotfm.process.bubble.GammaModel` interpolated on a 2-D grid.

    Bilinear, and **extrapolating** at the edges rather than clamping: the
    bubble-point solver's bracket deliberately reaches beyond the pure boiling
    points, and a clamped model would make the residual flat out there and the
    root scan find a spurious crossing. Linear extrapolation keeps it monotone.

    The grid is the one :func:`thermotfm.process.task.condition_grid` built, so
    ``x1`` varies fastest; the shape is recovered from the unique values rather
    than passed in, so a mis-ordered table raises instead of silently
    transposing the surface.
    """
    x_levels = np.unique(np.asarray(x1, dtype=float))
    t_levels = np.unique(np.asarray(T_K, dtype=float))
    expected = x_levels.size * t_levels.size
    if np.asarray(x1).size != expected:
        raise ValueError(
            f"grid has {np.asarray(x1).size} points but {x_levels.size} x "
            f"{t_levels.size} = {expected} levels; it is not a full rectangle"
        )

    order = np.lexsort((np.asarray(x1, float), np.asarray(T_K, float)))
    shape = (t_levels.size, x_levels.size)
    surfaces = []
    for values in (ln_gamma1, ln_gamma2):
        grid = np.asarray(values, dtype=float)[order].reshape(shape)
        surfaces.append(
            RegularGridInterpolator(
                (t_levels, x_levels), grid, bounds_error=False, fill_value=None
            )
        )

    def model(x: float, T: float) -> tuple[float, float]:
        point = np.array([[float(T), float(x)]])
        return float(surfaces[0](point)[0]), float(surfaces[1](point)[0])

    return model


#: How far outside the operating curve's own temperature range the refit still
#: takes grid points. A few kelvin of slack so the fit is not pinned exactly to
#: the curve it is about to reproduce.
REFIT_T_SLACK_K = 5.0


def refit_grid_to_nrtl(
    x1: np.ndarray,
    T_K: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    T_window: tuple[float, float] | None = None,
) -> nrtl_refit.NRTLFit:
    """Fit NRTL to a predicted grid -- the interface a simulator accepts.

    Two restrictions, both of which change the answer.

    **The pure limits are dropped.** ``ln gamma`` at ``x1 = 0`` and ``1`` is the
    infinite-dilution value, where a prediction is least constrained by anything
    in the context and where NRTL's own form is stiffest, so including them lets
    two points at the edges set parameters the whole curve then wears.

    **Only the temperatures the column actually operates at are fitted**, when
    ``T_window`` is given. The query rectangle deliberately reaches tens of
    kelvin beyond the pure boiling points, because a minimum-boiling azeotrope
    boils below both; but no bubble point visits those corners, and with a
    ``tau = a + b / T`` form they are where the extrapolation is wildest.
    Fitting the whole rectangle on one glycol pair returned a curve 23.6% off
    in ``R_min`` while the same grid used directly was 0.08% off -- the refit,
    not the prediction, was wrong. Restricted to the operating band the same
    fit reproduces the curve to 1e-14.

    Args:
        T_window: ``(low, high)`` of the operating curve, widened by
            :data:`REFIT_T_SLACK_K`. ``None`` fits every temperature on the
            grid, which is only right when the grid is already the operating
            range.
    """
    x = np.asarray(x1, dtype=float)
    T = np.asarray(T_K, dtype=float)
    keep = (x > 1e-9) & (x < 1.0 - 1e-9)
    if T_window is not None:
        low, high = sorted(float(v) for v in T_window)
        band = (T >= low - REFIT_T_SLACK_K) & (T <= high + REFIT_T_SLACK_K)
        # Fall back rather than refuse: a curve that failed everywhere would
        # otherwise take the refit down with it, and the caller already
        # reports that failure.
        if band.sum() >= 4:
            keep &= band
    return nrtl_refit.fit_nrtl(
        x[keep], T[keep],
        np.asarray(ln_gamma1, dtype=float)[keep],
        np.asarray(ln_gamma2, dtype=float)[keep],
    )


@dataclass(frozen=True)
class PathResult:
    """One method's curve and design for one mixture under one configuration."""

    path: str
    design: mccabe.ColumnDesign | None
    n_curve_failed: int
    #: Fit residual, set by `_nrtl_k_path` and left ``nan`` elsewhere.
    #: **Carried but not scored**: `score_against_reference` does not emit
    #: it, so the k-point fit's quality is computed and dropped while the
    #: refit's is saved as `refit_rmse`. Emitting it would change the
    #: `s4_designs` schema and so need a re-score of step 4b, which is not
    #: worth one diagnostic column; recorded here rather than left looking
    #: like a bug.
    nrtl_rmse: float
    reason: str | None
    #: Temperature range the solved curve spans, for the refit's window.
    T_window: tuple[float, float] | None = None


def design_path(
    path: str,
    *,
    gamma: bubble.GammaModel | None,
    cas1: str,
    cas2: str,
    P_Pa: float,
    problem: spec.SeparationSpec,
    light_key: int,
    n_grid: int = 201,
) -> PathResult:
    """Solve the isobaric curve for one path and design a column on it.

    ``gamma`` is in **component-1** terms, the curve is solved in those terms,
    and the flip to light-key terms happens here -- once, for every path, so no
    caller can forget it.

    Failures are returned, not raised. A predicted activity-coefficient surface
    can have no bubble point over part of the range, and the memo counts that
    as a process failure alongside the design error.
    """
    if gamma is None:
        return PathResult(path, None, 0, float("nan"), "no_gamma_model")
    try:
        curve = bubble.isobaric_curve(
            gamma, cas1, cas2, P_Pa, x1=np.linspace(0.0, 1.0, int(n_grid))
        )
    except Exception as error:
        return PathResult(path, None, 0, float("nan"),
                          f"curve: {type(error).__name__}"[:60])
    if not np.isfinite(curve.y1).any():
        return PathResult(path, None, curve.n_failed, float("nan"), "curve_all_nan")

    design = mccabe.design_column(
        spec.light_key_curve(curve.y1_of, light_key),
        z_feed=problem.z_feed,
        x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms,
        reflux_factor=problem.reflux_factor,
    )
    finite_T = curve.T_K[np.isfinite(curve.T_K)]
    window = (
        (float(finite_T.min()), float(finite_T.max())) if finite_T.size else None
    )
    return PathResult(path, design, curve.n_failed, float("nan"), design.reason,
                      T_window=window)


def nrtl_params_in_light_key(params: NRTLParams, light_key: int) -> NRTLParams:
    """Shorthand for the orientation step, so callers cannot forget it."""
    return spec.orient_to_light_key(params, light_key)


def score_against_reference(
    result: PathResult, reference_row: dict
) -> dict:
    """What a design costs, in the quantities the memo asks for.

    ``R_min`` is the continuous metric -- the stage count is an integer and so
    a coarse one, and the feed stage agrees with BioSTEAM only to within one
    stage. The relative error is reported **and** the error in units of the
    reference's own bootstrap spread, because memo section 2 asks for a
    difference smaller than the reference's uncertainty to be called
    indistinguishable, and that needs the ratio rather than the difference.
    """
    out: dict = {
        "path": result.path,
        "feasible": bool(result.design is not None and result.design.feasible),
        "reason": result.reason,
        "n_curve_failed": result.n_curve_failed,
        "ref_r_min": reference_row.get("ref_r_min"),
        "ref_n_stages": reference_row.get("ref_n_stages"),
        "boot_r_min_sd": reference_row.get("boot_r_min_sd"),
    }
    design = result.design
    if design is None:
        return out
    # **An infeasible design can still have scored its reflux.** A curve whose
    # vapour at the feed already meets the distillate spec has `R_min = 0`,
    # which is a prediction and a wrong one; gating the whole block on
    # `feasible` dropped those configurations out of the accuracy comparison
    # and left them visible only as an infeasible rate. `n_stages` and the
    # rest stay out, because no column was stepped.
    if not design.feasible:
        if design.r_min is None:
            return out
        out.update(r_min=design.r_min, r_min_tangent=design.r_min_tangent)
        out.update(_r_min_errors(design.r_min, reference_row))
        return out

    out.update(
        r_min=design.r_min,
        n_stages=design.n_stages,
        n_stages_fractional=design.n_stages_fractional,
        feed_stage=design.feed_stage,
        tangent_pinched=design.tangent_pinched,
        n_azeotrope=len(design.x_azeotrope),
        x_azeotrope=design.x_azeotrope[0] if len(design.x_azeotrope) == 1 else np.nan,
    )
    out.update(_r_min_errors(design.r_min, reference_row))
    ref_n = reference_row.get("ref_n_stages")
    if ref_n:
        out["d_n_stages"] = design.n_stages - ref_n
        out["d_n_stages_fractional"] = (
            design.n_stages_fractional - reference_row.get("ref_n_stages_fractional", ref_n)
        )
    # The azeotrope as a displacement rather than a boolean, which is S3.6d's
    # open item: a method that invents or misses one has no finite shift, and
    # the string says which happened.
    ref_az = reference_row.get("ref_x_azeotrope")
    ref_has = bool(reference_row.get("ref_n_azeotrope", 0))
    mine_has = len(design.x_azeotrope) == 1
    if ref_has and mine_has:
        out["d_x_azeotrope"] = design.x_azeotrope[0] - float(ref_az)
        out["azeotrope_verdict"] = "matched"
    elif ref_has and not mine_has:
        out["azeotrope_verdict"] = "missed"
    elif mine_has and not ref_has:
        out["azeotrope_verdict"] = "invented"
    else:
        out["azeotrope_verdict"] = "both_zeotropic"
    return out


def _r_min_errors(r_min: float, reference_row: dict) -> dict:
    """The three ``R_min`` error columns, for a design that has a reflux."""
    ref_r = reference_row.get("ref_r_min")
    if not ref_r or not np.isfinite(ref_r):
        return {}
    sd = reference_row.get("boot_r_min_sd")
    return {
        "d_r_min": r_min - ref_r,
        "rel_r_min": (r_min - ref_r) / ref_r,
        "d_r_min_in_boot_sd": (
            (r_min - ref_r) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
        ),
    }


def reference_curve_design(
    reference_row: dict,
) -> dict:
    """The reference's own numbers, as a row the scorer can diff against."""
    return {
        "ref_r_min": reference_row.get("ref_r_min"),
        "ref_n_stages": reference_row.get("ref_n_stages"),
        "ref_n_stages_fractional": reference_row.get("ref_n_stages_fractional"),
        "ref_n_azeotrope": reference_row.get("ref_n_azeotrope"),
        "ref_x_azeotrope": reference_row.get("ref_x_azeotrope"),
        "boot_r_min_sd": reference_row.get("boot_r_min_sd"),
    }
