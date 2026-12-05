"""Step 1: which D1 mixtures the process comparison runs on.

Memo section 6b, step 1. The criteria are fixed constants, they are applied in
one order, and **none of them reads a method's score** -- they ask only whether
the measured data defines a design problem sharply enough to be a reference.
That is the whole reason this is its own step: a selection made after seeing a
result is not a selection, it is a choice of result.

Every candidate gets a row whether it is kept or not, with each criterion's
value in its own column, so a reader can move a threshold and see what it costs
instead of taking the count on trust. :func:`funnel` reports where the
candidates went.

**Both orderings are withheld together.** A D1 ``system_id`` exists twice, once
per component ordering, and the two carry identical physics. Withholding only
the ordering the design runs on would leave its mirror image in the TFM's
cross-system context, which is the answer. ``system_id_swapped`` is recorded
for that reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa, psat_spread
from thermotfm.eval import vle
from thermotfm.process import isobar, nrtl_refit, reference, spec

__all__ = [
    "DUPLICATE_X1_TOL",
    "EXCLUSION_ORDER",
    "MAX_AZEOTROPE_SD",
    "MAX_NRTL_RMSE",
    "MAX_Y1_BOOTSTRAP_SD",
    "MIN_AZEOTROPE_AGREEMENT",
    "MIN_POINTS",
    "MIN_T_SPREAD_K",
    "MIN_X1_SPAN",
    "evaluate_system",
    "funnel",
    "source_conflict",
    "screen",
    "selected_ids",
    "thresholds",
]

#: Points on the chosen isobar. The reference is built from the series minus
#: the k shots handed to a method, so at the memo's k <= 2 this floor keeps the
#: shots under a tenth of what defines the reference. It is also the threshold
#: where the candidate count stops being dominated by 8-point series.
MIN_POINTS = 20

#: Composition span of the isobar. A design needs both ends: the bottoms spec
#: sits at 0.02 and the distillate at 0.95, and a curve measured over half the
#: range would have the reference extrapolating to both.
MIN_X1_SPAN = 0.80

#: An isobar must have a temperature that moves. A series at one temperature
#: and one pressure is a single state, not a boiling curve, and nothing
#: downstream could solve a bubble temperature on it.
MIN_T_SPREAD_K = 1.0

#: Largest bootstrap std of the reference ``y1`` allowed, over the composition
#: grid. The median candidate sits at 0.0023, so this admits the bulk and cuts
#: the tail where the measurement scatter, not the mixture, sets the curve.
MAX_Y1_BOOTSTRAP_SD = 0.01

#: For an azeotropic mixture, the bootstrap std of the azeotrope location, and
#: the fraction of resamples that agree there is one at all. A mixture near the
#: zeotropic boundary fails the second and is excluded rather than labelled,
#: because the distillate spec is built on that location.
MAX_AZEOTROPE_SD = 0.02
MIN_AZEOTROPE_AGREEMENT = 0.95

#: Pooled ``ln gamma`` residual of a full-data NRTL fit. S3.6d measured the
#: floor for a structurally consistent fit on this data at 0.013-0.016, so this
#: is roughly three times the floor: loose enough not to select for mixtures
#: NRTL happens to suit, tight enough that the reference thermodynamics step 5
#: simulates under actually describes the mixture.
MAX_NRTL_RMSE = 0.05

#: How close two compositions must be to count as a repeat measurement of the
#: same state. 1e-3 in mole fraction is finer than any reported precision in
#: the archive, so a pair this close is two measurements of one point.
DUPLICATE_X1_TOL = 1.0e-3

#: Checked in this order, first failure wins. Cheap data checks come before the
#: fits so that a malformed series never reaches an optimiser.
EXCLUSION_ORDER = (
    "no_pressure",
    "too_few_points",
    "span_too_narrow",
    "isothermal",
    "y1_unusable",
    "no_psat",
    "curve_malformed",
    "reference_unstable",
    "azeotrope_unstable",
    "nrtl_misfit",
    # The two ways the separation spec itself can be impossible, kept apart
    # because they mean different things: an azeotrope too close to the feed,
    # versus one so close to pure component 1 that there is nothing to purify.
    "distillate_spec_below_feed",
    "distillate_spec_below_bottoms",
)


def thresholds() -> dict[str, float | int | str]:
    """Every threshold, for the manifest. Frozen with the selection it made."""
    return {
        "min_points": MIN_POINTS,
        "min_x1_span": MIN_X1_SPAN,
        "min_T_spread_K": MIN_T_SPREAD_K,
        "max_y1_bootstrap_sd": MAX_Y1_BOOTSTRAP_SD,
        "max_azeotrope_sd": MAX_AZEOTROPE_SD,
        "min_azeotrope_agreement": MIN_AZEOTROPE_AGREEMENT,
        "max_nrtl_rmse": MAX_NRTL_RMSE,
        "pressure_rtol": isobar.DEFAULT_P_RTOL,
        "reference_max_order": reference.DEFAULT_MAX_ORDER,
        "n_bootstrap": reference.DEFAULT_N_BOOTSTRAP,
        "nrtl_alpha": nrtl_refit.ALPHA,
        "z_feed": spec.Z_FEED,
        "x_bottoms": spec.X_BOTTOMS,
        "x_distillate_zeotropic": spec.X_DISTILLATE_ZEOTROPIC,
        "azeotrope_approach": spec.AZEOTROPE_APPROACH,
        "reflux_factor": spec.REFLUX_FACTOR,
    }


def source_conflict(
    x1: np.ndarray,
    ln_gamma1: np.ndarray,
    ln_gamma2: np.ndarray,
    *,
    tol: float = DUPLICATE_X1_TOL,
) -> tuple[int, float]:
    """How badly the series contradicts itself at repeated compositions.

    A D1 ``system_id`` pools every source dataset for a component pair -- the
    ``source`` column is a semicolon-joined list of DOIs, identical on every
    row -- so one isobar can hold the same composition measured by several
    laboratories. Where they disagree, no functional form can fit both, and the
    NRTL criterion will read that as a misfit. This measures it directly so the
    cause is in the table rather than inferred from the exclusion.

    Returns:
        ``(number of near-duplicate adjacent pairs, worst |delta ln gamma|)``.
        ``(0, nan)`` when no composition repeats.
    """
    order = np.argsort(np.asarray(x1, dtype=float), kind="stable")
    gaps = np.diff(np.asarray(x1, dtype=float)[order])
    repeated = gaps < float(tol)
    if not repeated.any():
        return 0, float("nan")
    worst = 0.0
    for values in (ln_gamma1, ln_gamma2):
        deltas = np.abs(np.diff(np.asarray(values, dtype=float)[order])[repeated])
        if deltas.size and np.isfinite(deltas).any():
            worst = max(worst, float(np.nanmax(deltas)))
    return int(repeated.sum()), worst


def _blank(system_id: str, table: pd.DataFrame) -> dict:
    """The row every candidate gets, with the identity that is always known."""
    return {
        "system_id": system_id,
        "system_id_swapped": f"{system_id}_swapped",
        "comp1": str(table[schema.COMP1].iloc[0]),
        "comp2": str(table[schema.COMP2].iloc[0]),
        "comp1_name": str(table.get("comp1_name", pd.Series([""])).iloc[0]),
        "comp2_name": str(table.get("comp2_name", pd.Series([""])).iloc[0]),
        "n_rows_total": int(len(table)),
        "selected": False,
        "exclusion_reason": None,
    }


def evaluate_system(
    system_id: str,
    table: pd.DataFrame,
    *,
    cas_cache: dict[str, str | None],
    seed: int = 0,
) -> dict:
    """Run every criterion on one mixture and return its row.

    The row carries each criterion's measured value even when an earlier
    criterion already excluded the mixture, as far as that value can be
    computed -- so the table reports the data, and ``exclusion_reason`` reports
    the decision.
    """
    row = _blank(system_id, table)

    series = isobar.select_isobar(table)
    if series is None:
        row["exclusion_reason"] = "no_pressure"
        return row

    rows = series.rows
    x1 = table[schema.X1].to_numpy(dtype=float)[rows]
    T_K = table[schema.T_K].to_numpy(dtype=float)[rows]
    row.update(
        n_points=int(rows.size),
        n_pressure_levels=series.n_levels,
        P_Pa=series.P_Pa,
        P_rel_width=series.P_rel_width,
        x1_span=float(np.ptp(x1)),
        T_spread_K=float(np.ptp(T_K)),
        T_min_K=float(T_K.min()),
        T_max_K=float(T_K.max()),
    )

    if rows.size < MIN_POINTS:
        row["exclusion_reason"] = "too_few_points"
        return row
    if row["x1_span"] < MIN_X1_SPAN:
        row["exclusion_reason"] = "span_too_narrow"
        return row
    if row["T_spread_K"] <= MIN_T_SPREAD_K:
        row["exclusion_reason"] = "isothermal"
        return row

    if schema.Y1 not in table.columns:
        row["exclusion_reason"] = "y1_unusable"
        return row
    y1 = table[schema.Y1].to_numpy(dtype=float)[rows]
    if not np.all(np.isfinite(y1) & (y1 > 0.0) & (y1 < 1.0)):
        row["exclusion_reason"] = "y1_unusable"
        return row

    cas1 = vle.cas_lookup(row["comp1"], cas_cache)
    cas2 = vle.cas_lookup(row["comp2"], cas_cache)
    row.update(cas1=cas1, cas2=cas2)
    if cas1 is None or cas2 is None:
        row["exclusion_reason"] = "no_psat"
        return row
    try:
        psat1 = psat_pa(cas1, T_K)
        psat2 = psat_pa(cas2, T_K)
    except Exception:
        row["exclusion_reason"] = "no_psat"
        return row
    if not (np.all(np.isfinite(psat1) & (psat1 > 0)) and np.all(np.isfinite(psat2) & (psat2 > 0))):
        row["exclusion_reason"] = "no_psat"
        return row
    # Reported, not gated. Water disagrees between correlations by 18% and
    # carries the mixtures this comparison most wants (ethanol-water,
    # methanol-water), so a threshold here would select against the chemistry
    # rather than against the data quality.
    row.update(
        psat_spread1=psat_spread(cas1, T_K),
        psat_spread2=psat_spread(cas2, T_K),
    )

    n_repeat, worst_conflict = source_conflict(
        x1,
        table[schema.LN_GAMMA1].to_numpy(dtype=float)[rows],
        table[schema.LN_GAMMA2].to_numpy(dtype=float)[rows],
    )
    row.update(n_repeated_x1=n_repeat, max_ln_gamma_conflict=worst_conflict)

    ref = reference.fit_reference(x1, y1, T_K)
    row.update(
        reference_order=ref.order,
        reference_resid_sd=ref.resid_sd,
        # The same residual in the units a design consumes. ``resid_sd`` is in
        # ``ln alpha``, which is the right space to fit in and the wrong one to
        # read a fidelity off.
        reference_y1_max_err=float(np.max(np.abs(ref.y1(x1) - y1))),
        n_azeotrope_roots=ref.n_roots,
        x_azeotrope_comp1=ref.x_azeotrope,
    )
    if ref.n_roots > 1:
        row["exclusion_reason"] = "curve_malformed"
        return row

    boot = reference.bootstrap_spread(ref, system_id=system_id, seed=seed)
    row.update(
        y1_bootstrap_sd=boot.y1_max_sd,
        x_azeotrope_sd=boot.x_azeotrope_sd,
        azeotrope_agreement=boot.azeotrope_agreement,
    )
    if boot.y1_max_sd > MAX_Y1_BOOTSTRAP_SD:
        row["exclusion_reason"] = "reference_unstable"
        return row

    azeotropic = ref.x_azeotrope is not None
    row["azeotropic"] = azeotropic
    if azeotropic and (
        boot.azeotrope_agreement < MIN_AZEOTROPE_AGREEMENT
        or not np.isfinite(boot.x_azeotrope_sd)
        or boot.x_azeotrope_sd > MAX_AZEOTROPE_SD
    ):
        row["exclusion_reason"] = "azeotrope_unstable"
        return row

    fit = nrtl_refit.fit_nrtl(
        x1, T_K,
        table[schema.LN_GAMMA1].to_numpy(dtype=float)[rows],
        table[schema.LN_GAMMA2].to_numpy(dtype=float)[rows],
    )
    row.update(
        nrtl_rmse=fit.rmse,
        nrtl_max_abs_resid=fit.max_abs_resid,
        nrtl_form=fit.form,
        nrtl_a12=fit.params.a12,
        nrtl_a21=fit.params.a21,
        nrtl_b12_K=fit.params.b12_K,
        nrtl_b21_K=fit.params.b21_K,
        nrtl_alpha=fit.params.alpha,
        nrtl_success=fit.success,
        nrtl_dof=fit.dof,
        # A fit that stopped on its own bound reproduces the data without
        # identifying the parameters: `a` and `b` trade off along the boundary,
        # so the curve is right and the numbers are arbitrary. Harmless for the
        # selection criterion, which reads the residual -- but it matters for
        # step 5, where these parameters *are* the reference thermodynamics the
        # simulator runs on, and for any extrapolation beyond the fitted range.
        nrtl_at_bound=bool(
            max(abs(fit.params.a12), abs(fit.params.a21))
            >= nrtl_refit.TAU_BOUND - 1e-6
            or max(abs(fit.params.b12_K), abs(fit.params.b21_K))
            >= nrtl_refit.TAU_B_BOUND_K - 1e-3
        ),
    )
    if fit.rmse > MAX_NRTL_RMSE or not fit.success:
        row["exclusion_reason"] = "nrtl_misfit"
        return row

    T_equimolar = float(ref.bubble_T(np.array([0.5]))[0])
    lk = spec.light_key_index(
        psat_pa(cas1, np.array([T_equimolar]))[0],
        psat_pa(cas2, np.array([T_equimolar]))[0],
    )
    problem = spec.separation_spec(light_key=lk, x_azeotrope_comp1=ref.x_azeotrope)
    row.update(
        T_equimolar_K=T_equimolar,
        light_key=problem.light_key,
        x_azeotrope_lk=problem.x_azeotrope,
        x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms,
        z_feed=problem.z_feed,
    )
    if not problem.feasible:
        row["exclusion_reason"] = problem.reason
        return row

    row["selected"] = True
    return row


def screen(table: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    """Every criterion on every mixture in a split. One row per mixture.

    Only the base ordering is screened: the swapped twin is the same physics
    and is carried as ``system_id_swapped`` for the hold-out.
    """
    base = table[~table[schema.SYSTEM_ID].str.endswith("_swapped")]
    cas_cache: dict[str, str | None] = {}
    rows = [
        evaluate_system(str(sid), group, cas_cache=cas_cache, seed=seed)
        for sid, group in base.groupby(schema.SYSTEM_ID, sort=True)
    ]
    frame = pd.DataFrame(rows).sort_values("system_id").reset_index(drop=True)
    unknown = set(frame["exclusion_reason"].dropna()) - set(EXCLUSION_ORDER)
    if unknown:
        raise AssertionError(f"exclusion reasons not in EXCLUSION_ORDER: {sorted(unknown)}")
    return frame


def funnel(screened: pd.DataFrame) -> pd.DataFrame:
    """Where the candidates went, in the order the criteria were applied."""
    counts = screened["exclusion_reason"].value_counts()
    remaining = int(len(screened))
    rows = [{"stage": "candidates", "excluded": 0, "remaining": remaining}]
    for reason in EXCLUSION_ORDER:
        n = int(counts.get(reason, 0))
        remaining -= n
        rows.append({"stage": reason, "excluded": n, "remaining": remaining})
    rows.append(
        {"stage": "selected", "excluded": 0, "remaining": int(screened["selected"].sum())}
    )
    return pd.DataFrame(rows)


def selected_ids(screened: pd.DataFrame) -> list[str]:
    """Both orderings of every selected mixture, which is what to withhold."""
    kept = screened[screened["selected"]]
    return sorted(
        kept["system_id"].tolist() + kept["system_id_swapped"].tolist()
    )
