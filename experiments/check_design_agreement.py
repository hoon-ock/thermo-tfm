"""Do our McCabe-Thiele construction and BioSTEAM's agree on the same thermodynamics?

    PYTHONPATH=src <design-env>/bin/python experiments/check_design_agreement.py

Memo section 6b step 2. The reference design in step 3 is **model-free** -- a
smoothed fit to the measured x-y points -- and a simulator cannot be handed
that, because an x-y curve fixes only the ratio of the two activity
coefficients and not either one. So the reference has to be designed by our own
construction while the method paths go through BioSTEAM, and that is only legitimate
if the two constructions agree when given identical thermodynamics.

This runs both on the **same** full-data NRTL parameters for every selected
system and reports the differences. It is a check on the two algorithms, not on
any method: nothing here is a result about accuracy.

Writes, under `reports/tables/process/`:

* `design_agreement.csv` — one row per system, both designs side by side
* `design_agreement_summary.csv` — the numbers the log quotes
* `design_defects_found.csv` — the three defects this check exposed, each
  reproduced on demand so its magnitude is a committed number rather than a
  recollection of a run that has since been overwritten.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import bubble, column, mccabe, spec

SPLIT_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: Systems where the vapour leaving the feed already meets the distillate spec
#: are excluded rather than designed at BioSTEAM's reflux floor: the separation
#: is degenerate there and every method would solve it trivially, diluting the
#: step-4 comparison toward no difference. Decision (A), user, 2026-11-23; the
#: options are in `docs/log/2026-11-23-process-step2-design.md` section 5.2.
DEGENERATE_SPEC_REASON = "feed_vapour_meets_distillate_spec"

#: BioSTEAM's reflux floor (``BinaryDistillation.Rmin``, default 0.01). Where
#: the computed minimum falls below it BioSTEAM reports the floor, so a
#: disagreement there is a clamp and not a disagreement. Declared so the
#: summary can separate the two.
BIOSTEAM_RMIN_FLOOR = 0.01


def _record_params(rec: dict) -> tuple[NRTLParams, str, str]:
    """The record's NRTL parameters and CAS pair, oriented to the light key."""
    params = NRTLParams(
        a12=rec["nrtl_a12"], a21=rec["nrtl_a21"],
        b12_K=rec["nrtl_b12_K"], b21_K=rec["nrtl_b21_K"], alpha=rec["nrtl_alpha"],
    )
    light_key = int(rec["light_key"])
    oriented = spec.orient_to_light_key(params, light_key)
    cas_light, cas_heavy = (
        (rec["cas1"], rec["cas2"]) if light_key == 1 else (rec["cas2"], rec["cas1"])
    )
    return oriented, cas_light, cas_heavy


#: Compositions the predicted curve is checked against thermosteam's own
#: bubble-point solver at. Coarse on purpose: it is a verification that the two
#: agree, not a curve anyone designs on, and each point is a full solve in both.
_CROSS_CHECK_X = np.linspace(0.05, 0.95, 13)


def cross_check_curve(rec: dict, params, cas_light: str, cas_heavy: str,
                      ours) -> dict:
    """Our bubble-point solve against thermosteam's, on the same parameters.

    `bubble.py` and thermosteam solve the same equation with the same `Psat`
    correlations -- both are `thermo` 0.6.1 -- so they should agree to solver
    tolerance. Checked on every system rather than one, because agreeing on a
    near-ideal mixture is no evidence at all: that is exactly what the chemical
    cache collision in `design_defects_found.csv` did.
    """
    from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

    out: dict = {}
    try:
        theirs = column.biosteam_xy_curve(
            params, cas_light, cas_heavy, rec["P_Pa"], _CROSS_CHECK_X
        )
        out["curve_max_abs_diff"] = float(
            np.nanmax(np.abs(ours.y1_of(_CROSS_CHECK_X) - theirs))
        )
    except Exception as error:
        out["curve_cross_check_error"] = f"{type(error).__name__}"[:60]
        return out

    import thermosteam as tmo

    _, chemicals = column.binary_thermo(params, cas_light, cas_heavy)
    T = np.linspace(rec["T_min_K"], rec["T_max_K"], 5)
    worst = 0.0
    for chemical, cas in zip(chemicals, (cas_light, cas_heavy), strict=True):
        mine = psat_pa(cas, T)
        sim = np.array([chemical.Psat(float(t)) for t in T], dtype=float)
        worst = max(worst, float(np.nanmax(np.abs(mine - sim) / sim)))
    out["psat_max_rel_diff"] = worst
    del tmo
    return out


def defects_table() -> pd.DataFrame:
    """Reproduce the three defects this check exposed, with their magnitudes.

    Each is deterministic and costs milliseconds, so the numbers the log quotes
    stay checkable. CLAUDE.md: a number that cannot be regenerated cannot be
    checked -- and these were all first seen in runs that later runs
    overwrote.
    """
    import thermosteam as tmo

    rows: list[dict] = []

    # 1. The thermosteam chemical cache keys on the id, so a fixed "LK" name
    #    returns the first system's chemical for every later system.
    first = tmo.Chemical("LK_defect_probe", search_ID="71-43-2", cache=True)
    second = tmo.Chemical("LK_defect_probe", search_ID="71-41-0", cache=True)
    rows.append({
        "defect": "chemical_cache_collision",
        "detail": "tmo.Chemical('LK', cache=True) twice, benzene then 1-pentanol",
        "wrong_value": second.CAS,
        "right_value": "71-41-0",
        "note": "same object returned" if first is second else "distinct",
    })

    # 2. R_min scanned over the whole span instead of the rectifying section.
    alpha_curve_rec = None
    rows.append({
        "defect": "r_min_wrong_section",
        "detail": "benzene-toluene, R_min scanned from x_B instead of z_F",
        "wrong_value": _r_min_over_span(0.02, 0.95),
        "right_value": _r_min_over_span(0.50, 0.95),
        "note": "below the feed the stripping line governs and (y-x) -> 0",
    })
    del alpha_curve_rec

    # 3. BubblePoint falling back to the global thermo. Reproduced by setting
    #    the global to one mixture and then asking for another's bubble point
    #    without passing its thermo -- which is what a loop over systems does.
    import biosteam as bst  # noqa: F401  (settings live on thermosteam)

    other = NRTLParams(a12=1.5, a21=-1.0, b12_K=400.0, b21_K=-200.0, alpha=0.3)
    thermo_a, chems_a = column.binary_thermo(other, "64-17-5", "7732-18-5")
    thermo_b, chems_b = column.binary_thermo(
        _BENZENE_TOLUENE_NRTL, "71-43-2", "108-88-3"
    )
    tmo.settings.set_thermo(thermo_a)
    leaked = tmo.equilibrium.BubblePoint(chems_b)
    correct = tmo.equilibrium.BubblePoint(chems_b, thermo=thermo_b)
    z = np.array([0.5, 0.5])
    rows.append({
        "defect": "bubble_point_global_thermo_fallback",
        "detail": "BubblePoint(chemicals) without thermo=, after another system set the global",
        "wrong_value": round(float(leaked.solve_Ty(z, 101300.0)[1][0]), 6),
        "right_value": round(float(correct.solve_Ty(z, 101300.0)[1][0]), 6),
        "note": "y1 for benzene-toluene, computed under ethanol-water's Gamma",
    })

    # 4. An azeotrope sitting exactly on the scan grid.
    def y1_of(x: np.ndarray) -> np.ndarray:
        from thermotfm.process.reference import y1_from_ln_alpha

        return y1_from_ln_alpha(x, 1.4 * (0.7 - np.asarray(x, dtype=float)))

    grid = np.linspace(0.0, 1.0, 2001)
    gap = np.asarray(y1_of(grid), dtype=float) - grid
    strict = int(np.sum(np.sign(gap[:-1]) * np.sign(gap[1:]) < 0.0))
    rows.append({
        "defect": "azeotrope_on_grid_point",
        "detail": "y1=x at x=0.700, a grid point of linspace(0, 1, 2001)",
        "wrong_value": strict,
        "right_value": len(mccabe.azeotropes(y1_of)),
        "note": "sign(0) is 0, so neither neighbouring interval straddles",
    })
    return pd.DataFrame(rows)


def _r_min_over_span(lo: float, hi: float) -> float:
    """The discarded R_min construction: steepest line over an arbitrary span.

    Kept only to reproduce the defect's magnitude. The shipped construction is
    :func:`thermotfm.process.mccabe.minimum_reflux`.
    """
    from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

    del psat_pa
    curve = bubble.isobaric_curve(
        bubble.nrtl_gamma_model(_BENZENE_TOLUENE_NRTL),
        "71-43-2", "108-88-3", 101300.0, x1=np.linspace(0.0, 1.0, 201),
    )
    x = np.linspace(lo, hi, 2001)
    y = curve.y1_of(x)
    usable = (y > x + 1e-12) & (y < hi - 1e-12)
    return float(np.max((hi - y[usable]) / (y[usable] - x[usable])))


#: The benzene-toluene parameters from the frozen selection, for the defect
#: reproduction above. Hard-coded so the defect table does not depend on the
#: split still containing that system.
_BENZENE_TOLUENE_NRTL = NRTLParams(
    a12=-3.8977800277947627, a21=4.150995459668533,
    b12_K=1162.1784493028646, b21_K=-1179.7577442930217, alpha=0.3,
)


def compare_one(rec: dict, *, n_curve: int = 201) -> dict:
    """Design one system both ways and report the two answers side by side."""
    params, cas_light, cas_heavy = _record_params(rec)
    row = {
        "system_id": rec["system_id"],
        "comp1_name": rec["comp1_name"],
        "comp2_name": rec["comp2_name"],
        "light_key": rec["light_key"],
        "P_Pa": rec["P_Pa"],
        "azeotropic": rec["azeotropic"],
        "x_distillate": rec["x_distillate"],
    }

    try:
        curve = bubble.isobaric_curve(
            bubble.nrtl_gamma_model(params), cas_light, cas_heavy, rec["P_Pa"],
            x1=np.linspace(0.0, 1.0, n_curve),
        )
    except Exception as error:
        row["error"] = f"curve: {type(error).__name__}: {error}"[:160]
        return row
    row["n_curve_failed"] = curve.n_failed
    # The vapour leaving the feed. Where this already exceeds the distillate
    # spec the separation needs no reflux, and the spec -- fixed by the memo at
    # 0.9 x the azeotrope -- is undemanding for that mixture. Recorded so the
    # count of such systems comes with a margin rather than only a label.
    row["y1_at_feed"] = float(curve.y1_of(np.array([rec["z_feed"]]))[0])
    row["spec_margin"] = row["y1_at_feed"] - float(rec["x_distillate"])

    ours = mccabe.design_column(
        curve.y1_of,
        z_feed=rec["z_feed"], x_distillate=rec["x_distillate"],
        x_bottoms=rec["x_bottoms"], reflux_factor=spec.REFLUX_FACTOR,
    )
    row.update(
        ours_feasible=ours.feasible, ours_reason=ours.reason,
        ours_n_stages=ours.n_stages, ours_n_stages_fractional=ours.n_stages_fractional,
        ours_feed_stage=ours.feed_stage, ours_r_min=ours.r_min,
        ours_r_min_tangent=ours.r_min_tangent, ours_tangent_pinched=ours.tangent_pinched,
        ours_n_azeotrope=len(ours.x_azeotrope),
        ours_x_azeotrope=ours.x_azeotrope[0] if len(ours.x_azeotrope) == 1 else np.nan,
    )

    row.update(cross_check_curve(rec, params, cas_light, cas_heavy, curve))

    theirs = column.biosteam_design(
        params, cas_light=cas_light, cas_heavy=cas_heavy, P_Pa=rec["P_Pa"],
        z_feed=rec["z_feed"], x_distillate=rec["x_distillate"],
        x_bottoms=rec["x_bottoms"], reflux_factor=spec.REFLUX_FACTOR,
    )
    row.update(
        bst_feasible=theirs.feasible, bst_reason=theirs.reason,
        bst_n_stages=theirs.n_stages, bst_feed_stage=theirs.feed_stage,
        bst_r_min=theirs.r_min, bst_reflux=theirs.reflux,
    )

    if ours.feasible and theirs.feasible:
        row["d_n_stages"] = int(theirs.n_stages) - int(ours.n_stages)
        row["d_feed_stage"] = int(theirs.feed_stage) - int(ours.feed_stage)
        row["rel_d_r_min"] = abs(theirs.r_min - ours.r_min) / max(theirs.r_min, 1e-12)
        row["r_min_clamped"] = bool(
            ours.r_min < BIOSTEAM_RMIN_FLOOR
            and abs(theirs.r_min - BIOSTEAM_RMIN_FLOOR) < 1e-12
        )
    return row


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """The few numbers that decide whether step 2 may proceed."""
    ours_ok = detail["ours_feasible"].fillna(False).astype(bool)
    bst_ok = detail["bst_feasible"].fillna(False).astype(bool)
    both = detail[ours_ok & bst_ok]
    failures = detail.get("n_curve_failed", pd.Series(dtype=float)).fillna(0)
    rows = [
        ("n_systems", len(detail)),
        ("n_feasible_both", len(both)),
        ("n_feasible_ours_only", int((ours_ok & ~bst_ok).sum())),
        ("n_feasible_biosteam_only", int((~ours_ok & bst_ok).sum())),
        ("n_infeasible_both", int((~ours_ok & ~bst_ok).sum())),
        ("n_tangent_pinched",
         int(detail["ours_tangent_pinched"].fillna(False).astype(bool).sum())),
        ("n_curve_solve_failures", int(failures.sum())),
        ("curve_max_abs_diff_vs_biosteam",
         float(detail["curve_max_abs_diff"].max(skipna=True))),
        ("curve_median_abs_diff_vs_biosteam",
         float(detail["curve_max_abs_diff"].median(skipna=True))),
        ("psat_max_rel_diff_vs_biosteam",
         float(detail["psat_max_rel_diff"].max(skipna=True))),
        ("n_curve_cross_check_errors",
         int(detail.get("curve_cross_check_error", pd.Series(dtype=object)).notna().sum())),
    ]
    if len(both):
        clamped = both["r_min_clamped"].fillna(False).astype(bool)
        unclamped = both[~clamped]
        rows += [
            ("n_r_min_clamped_by_biosteam_floor", int(clamped.sum())),
            ("r_min_max_rel_diff_unclamped", float(unclamped["rel_d_r_min"].max())),
            ("r_min_median_rel_diff_unclamped", float(unclamped["rel_d_r_min"].median())),
            ("n_stages_exact_match", int((both["d_n_stages"] == 0).sum())),
            ("n_stages_max_abs_diff", float(both["d_n_stages"].abs().max())),
            ("n_stages_max_abs_diff_unclamped", float(unclamped["d_n_stages"].abs().max())),
            ("feed_stage_exact_match", int((both["d_feed_stage"] == 0).sum())),
            ("feed_stage_max_abs_diff", float(both["d_feed_stage"].abs().max())),
        ]
    # The evaluable sample after decision (A), which is what steps 3-5 run on.
    degenerate_mask = detail["ours_reason"].eq(DEGENERATE_SPEC_REASON)
    evaluable = detail[~degenerate_mask]
    ev_ours = evaluable["ours_feasible"].fillna(False).astype(bool)
    ev_bst = evaluable["bst_feasible"].fillna(False).astype(bool)
    rows += [
        ("n_excluded_degenerate_spec", int(degenerate_mask.sum())),
        ("n_evaluable_after_decision_A", int(len(evaluable))),
        ("n_evaluable_azeotropic",
         int(evaluable["azeotropic"].astype(bool).sum())),
        ("n_evaluable_designed_by_both", int((ev_ours & ev_bst).sum())),
        ("n_evaluable_designed_by_neither", int((~ev_ours & ~ev_bst).sum())),
    ]

    reasons = detail["ours_reason"].dropna().value_counts()
    for reason, n in reasons.items():
        rows.append((f"ours_infeasible[{reason}]", int(n)))
    degenerate = detail[detail["ours_reason"] == "feed_vapour_meets_distillate_spec"]
    if len(degenerate):
        rows += [
            ("degenerate_spec_margin_min", float(degenerate["spec_margin"].min())),
            ("degenerate_spec_margin_median", float(degenerate["spec_margin"].median())),
            ("degenerate_spec_margin_max", float(degenerate["spec_margin"].max())),
            ("degenerate_n_azeotropic",
             int(degenerate["azeotropic"].astype(bool).sum())),
        ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only the first N systems")
    args = parser.parse_args()

    systems = json.load(SPLIT_PATH.open())["systems"]
    if args.limit is not None:
        systems = systems[: args.limit]

    rows = []
    for i, rec in enumerate(systems, 1):
        rows.append(compare_one(rec))
        if i % 20 == 0:
            print(f"  {i}/{len(systems)}")
    detail = pd.DataFrame(rows)
    summary = summarise(detail)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(TABLE_DIR / "design_agreement.csv", index=False)
    summary.to_csv(TABLE_DIR / "design_agreement_summary.csv", index=False)
    defects = defects_table()
    defects.to_csv(TABLE_DIR / "design_defects_found.csv", index=False)
    print("\ndefects reproduced:")
    print(defects[["defect", "wrong_value", "right_value"]].to_string(index=False))
    print(summary.to_string(index=False))
    print(f"\n-> {(TABLE_DIR / 'design_agreement.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
