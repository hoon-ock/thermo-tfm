"""Step 3: the reference design for every evaluable system, and its uncertainty.

    python experiments/build_reference_designs.py

Memo section 6b step 3. Produces the ground truth step 4 scores against, which
is the one quantity in this comparison that must not come from a thermodynamic
model -- otherwise whichever method shares that model's functional form is
flattered.

Writes, under `reports/tables/process/`:

* `reference_designs.csv` -- one row per evaluable system: the model-free
  design, its bootstrap spread, and how far the spec reaches outside the
  measured composition range
* `reference_agreement.csv` -- the same design from three independent curves
  (measured-smoothed, full-data NRTL, full-data Redlich-Kister), which is memo
  section 2's cross-check
* `reference_shot_sensitivity.csv` -- the design with the k context points
  removed from the curve they define, which prices the one approximation in
  the construction
* `reference_profile.csv` -- the aggregates the log quotes

and freezes `data/splits/process_d1_reference.json`.

Runs in the frozen environment: the model-free path touches no simulator, and
the two cross-check curves need only `thermo`'s vapour pressures.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d1_thermoml as d1
from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import (
    bubble,
    importance,
    isobar,
    mccabe,
    reference,
    spec,
)
from thermotfm.process import reference_design as rd

SPLIT_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
AGREEMENT = TABLE_DIR / "design_agreement.csv"

#: Step 2's decision (A) exclusion.
DEGENERATE_SPEC_REASON = "feed_vapour_meets_distillate_spec"

#: Tolerances for memo section 2's cross-check: the model-free reference is
#: called **corroborated** on a system when both model-based curves land within
#: these of it, and agree on whether there is an azeotrope.
#:
#: Stated as a flag rather than used as a filter, on purpose. The model-free
#: curve is the primary truth -- it is the measurement -- and a parametric
#: model disagreeing with it is at least as likely to mean the model is
#: inadequate for that mixture as that the reference is unreliable; S1.7b and
#: S3.6d both measured parametric models failing on real systems. So step 4
#: reports on the full set and repeats the headline on the corroborated subset.
CORROBORATION_R_MIN_RTOL = 0.10
CORROBORATION_STAGE_TOL = 1

#: Shot counts the sensitivity check removes. The memo's step 4 ladder stops at
#: k = 2, so this covers it.
SENSITIVITY_K = (1, 2)

#: Draws per k in the sensitivity check. The shots are chosen by the same
#: spread rule step 4 will use, so this is not a random ablation: it removes
#: exactly the points a method would have been given.
SENSITIVITY_DRAWS = 5


def _spread_positions(n: int, k: int) -> np.ndarray:
    """``k`` positions spread across a series of ``n`` ordered rows.

    The same rule as :meth:`thermotfm.tasks.cross_system.CrossSystemTask._spread_positions`
    in spirit -- evenly spaced interior points -- restated here because this
    operates on a composition-ordered isobar rather than on a task's table.
    """
    if k <= 0:
        return np.empty(0, dtype=int)
    return np.unique(
        np.clip(np.round(np.linspace(0, n - 1, k + 2)[1:-1]).astype(int), 0, n - 1)
    )


def _series(table: pd.DataFrame, system_id: str):
    """The chosen isobar of one system, as ``(x1, y1, T_K, ln_gamma1, ln_gamma2)``."""
    rows_of = table[table["system_id"] == system_id]
    series = isobar.select_isobar(rows_of)
    assert series is not None, system_id
    idx = series.rows
    return (
        rows_of["x1"].to_numpy()[idx],
        rows_of["y1"].to_numpy()[idx],
        rows_of["T_K"].to_numpy()[idx],
        rows_of["ln_gamma1"].to_numpy()[idx],
        rows_of["ln_gamma2"].to_numpy()[idx],
    )


def _design_row(design: mccabe.ColumnDesign, prefix: str) -> dict:
    return {
        f"{prefix}_feasible": design.feasible,
        f"{prefix}_reason": design.reason,
        f"{prefix}_n_stages": design.n_stages,
        f"{prefix}_n_stages_fractional": design.n_stages_fractional,
        f"{prefix}_feed_stage": design.feed_stage,
        f"{prefix}_r_min": design.r_min,
        f"{prefix}_tangent_pinched": design.tangent_pinched,
        f"{prefix}_n_azeotrope": len(design.x_azeotrope),
        f"{prefix}_x_azeotrope": (
            design.x_azeotrope[0] if len(design.x_azeotrope) == 1 else np.nan
        ),
    }


def reference_for(rec: dict, table: pd.DataFrame, *, seed: int,
                  n_bootstrap: int) -> tuple[dict, dict, list[dict]]:
    """The model-free design, the three-curve cross-check, and the sensitivity rows."""
    sid = rec["system_id"]
    x1, y1, T_K, g1, g2 = _series(table, sid)
    ref = reference.fit_reference(x1, y1, T_K)
    problem = spec.separation_spec(
        light_key=int(rec["light_key"]), x_azeotrope_comp1=rec["x_azeotrope_comp1"]
    )
    entry = importance.lookup(rec["comp1_name"], rec["comp2_name"])

    # How far the spec reaches outside the measured range, in light-key terms.
    x_lk = spec.to_light_key(x1, problem.light_key)
    below = float(max(0.0, x_lk.min() - problem.x_bottoms))
    above = float(max(0.0, problem.x_distillate - x_lk.max()))

    curve = rd.light_key_curve(ref.y1, problem.light_key)
    design = rd.design_from_curve(curve, problem)
    sp = rd.bootstrap_design(
        ref, problem, system_id=sid, n_bootstrap=n_bootstrap, seed=seed
    )

    row = {
        "system_id": sid,
        "comp1_name": rec["comp1_name"],
        "comp2_name": rec["comp2_name"],
        "tier_a": entry is not None,
        "category": entry.category if entry else None,
        "light_key": rec["light_key"],
        "P_Pa": rec["P_Pa"],
        "n_points": rec["n_points"],
        "azeotropic": rec["azeotropic"],
        "x_distillate": problem.x_distillate,
        "x_lk_measured_min": float(x_lk.min()),
        "x_lk_measured_max": float(x_lk.max()),
        "extrapolation_below": below,
        "extrapolation_above": above,
        "spec_needs_extrapolation": bool(below > 0.0 or above > 0.0),
        "reference_order": ref.order,
        "reference_resid_sd": ref.resid_sd,
        # The same residual in the units a design consumes.
        "reference_y1_max_err": float(np.max(np.abs(ref.y1(x1) - y1))),
        **_design_row(design, "ref"),
        "boot_n_feasible": sp.n_feasible,
        "boot_n_total": sp.n_total,
        "boot_n_stages_p05": sp.n_stages_p05,
        "boot_n_stages_p50": sp.n_stages_p50,
        "boot_n_stages_p95": sp.n_stages_p95,
        "boot_r_min_p05": sp.r_min_p05,
        "boot_r_min_p50": sp.r_min_p50,
        "boot_r_min_p95": sp.r_min_p95,
        "boot_r_min_sd": sp.r_min_sd,
        "boot_x_azeotrope_sd": sp.x_azeotrope_sd,
    }

    # --- cross-check: the same design from two model-based curves ----------- #
    agree: dict = {
        "system_id": sid,
        "comp1_name": rec["comp1_name"],
        "comp2_name": rec["comp2_name"],
        "tier_a": entry is not None,
        "azeotropic": rec["azeotropic"],
        **_design_row(design, "free"),
        "boot_r_min_sd": sp.r_min_sd,
    }
    params = spec.orient_to_light_key(
        NRTLParams(a12=rec["nrtl_a12"], a21=rec["nrtl_a21"],
                   b12_K=rec["nrtl_b12_K"], b21_K=rec["nrtl_b21_K"],
                   alpha=rec["nrtl_alpha"]),
        int(rec["light_key"]),
    )
    cas_light, cas_heavy = (
        (rec["cas1"], rec["cas2"]) if int(rec["light_key"]) == 1
        else (rec["cas2"], rec["cas1"])
    )
    try:
        nrtl_curve = rd.nrtl_curve(
            params, cas_light=cas_light, cas_heavy=cas_heavy, P_Pa=rec["P_Pa"]
        )
        agree.update(_design_row(rd.design_from_curve(nrtl_curve.y1_of, problem), "nrtl"))
        agree["nrtl_curve_failed"] = nrtl_curve.n_failed
    except Exception as error:
        agree["nrtl_error"] = f"{type(error).__name__}: {error}"[:120]

    try:
        # Fitted in component-1 terms, then the whole curve is flipped, so the
        # Redlich-Kister coefficients never need reindexing.
        rk_fit = rd.fit_rk_gamma(x1, T_K, g1, g2)
        rk_c1 = bubble.isobaric_curve(
            rd.rk_gamma_model(rk_fit), rec["cas1"], rec["cas2"], rec["P_Pa"],
            x1=np.linspace(0.0, 1.0, 201),
        )
        rk_lk = rd.light_key_curve(rk_c1.y1_of, int(rec["light_key"]))
        agree.update(_design_row(rd.design_from_curve(rk_lk, problem), "rk"))
        agree["rk_rmse"] = rk_fit.rmse
        agree["rk_order"] = rk_fit.order
        agree["rk_curve_failed"] = rk_c1.n_failed
    except Exception as error:
        agree["rk_error"] = f"{type(error).__name__}: {error}"[:120]

    # --- sensitivity: the curve without the points a method would be shown -- #
    sensitivity: list[dict] = []
    order = np.argsort(x1)
    for k in SENSITIVITY_K:
        rng = np.random.default_rng(reference.stable_seed(sid, base=100 + k))
        for draw in range(SENSITIVITY_DRAWS):
            base = _spread_positions(x1.size, k)
            jitter = rng.integers(-1, 2, size=base.size)
            take = np.unique(np.clip(base + jitter, 0, x1.size - 1))
            keep = np.setdiff1d(np.arange(x1.size), order[take])
            if keep.size < 8:
                continue
            try:
                thin = reference.fit_reference(x1[keep], y1[keep], T_K[keep])
            except ValueError:
                continue
            thin_design = rd.design_from_curve(
                rd.light_key_curve(thin.y1, problem.light_key), problem
            )
            sensitivity.append({
                "system_id": sid,
                "tier_a": entry is not None,
                "k": k,
                "draw": draw,
                "n_points_full": int(x1.size),
                "n_points_thinned": int(keep.size),
                "full_r_min": design.r_min,
                "thin_r_min": thin_design.r_min,
                "full_n_stages": design.n_stages,
                "thin_n_stages": thin_design.n_stages,
                "thin_feasible": thin_design.feasible,
                "boot_r_min_sd": sp.r_min_sd,
            })
    return row, agree, sensitivity


def _mark_corroboration(agreement: pd.DataFrame) -> pd.DataFrame:
    """Flag the systems where all three curves give the same design."""
    out = agreement.copy()
    both = (
        out["free_feasible"].fillna(False).astype(bool)
        & out["nrtl_feasible"].fillna(False).astype(bool)
        & out["rk_feasible"].fillna(False).astype(bool)
    )
    for model in ("nrtl", "rk"):
        out[f"rel_r_min_{model}"] = (
            (out[f"{model}_r_min"] - out["free_r_min"]).abs() / out["free_r_min"]
        )
        out[f"d_n_stages_{model}"] = (
            out[f"{model}_n_stages"] - out["free_n_stages"]
        ).abs()
        out[f"azeotrope_agrees_{model}"] = out["free_n_azeotrope"].gt(0).eq(
            out[f"{model}_n_azeotrope"].gt(0)
        )
    out["corroborated"] = (
        both
        & out["rel_r_min_nrtl"].le(CORROBORATION_R_MIN_RTOL)
        & out["rel_r_min_rk"].le(CORROBORATION_R_MIN_RTOL)
        & out["d_n_stages_nrtl"].le(CORROBORATION_STAGE_TOL)
        & out["d_n_stages_rk"].le(CORROBORATION_STAGE_TOL)
        & out["azeotrope_agrees_nrtl"]
        & out["azeotrope_agrees_rk"]
    )
    return out


def _n_exceeding_band(agreement: pd.DataFrame, *, tier_a_only: bool = False,
                      corroborated_only: bool = False) -> int:
    """Mixtures where a re-derivation misses the reference by more than its band.

    The band is that mixture's own bootstrap spread in ``R_min``, so this is the
    count the phrase "the pass band is narrower than the reference's own
    uncertainty" stands on. ``corroborated_only`` restricts it to the subset the
    paper repeats its headline on, which is how the subset is shown to narrow
    the gap without closing it.
    """
    g = agreement
    if tier_a_only:
        g = g[g["tier_a"].astype(bool)]
    if corroborated_only:
        g = g[g["corroborated"].fillna(False).astype(bool)]
    band = g["boot_r_min_sd"] / g["free_r_min"]
    worst = g[["rel_r_min_nrtl", "rel_r_min_rk"]].max(axis=1)
    return int((worst > band).sum())


def _profile(designs: pd.DataFrame, agreement: pd.DataFrame,
             sensitivity: pd.DataFrame) -> pd.DataFrame:
    """Every aggregate the log quotes, written by the script that produced them."""
    feasible = designs[designs["ref_feasible"].astype(bool)]
    tier = designs[designs["tier_a"].astype(bool)]
    both = agreement[agreement["corroborated"].notna()]
    three = both[
        both["free_feasible"].fillna(False).astype(bool)
        & both["nrtl_feasible"].fillna(False).astype(bool)
        & both["rk_feasible"].fillna(False).astype(bool)
    ]
    rel = sensitivity.assign(
        rel=lambda f: (f["thin_r_min"] - f["full_r_min"]).abs() / f["full_r_min"],
        ratio=lambda f: (f["thin_r_min"] - f["full_r_min"]).abs() / f["boot_r_min_sd"],
    )
    rows = [
        ("n_evaluable", len(designs)),
        ("n_reference_feasible", len(feasible)),
        ("n_tier_a", len(tier)),
        ("n_tier_a_feasible", int(tier["ref_feasible"].astype(bool).sum())),
        ("n_spec_needs_extrapolation", int(designs["spec_needs_extrapolation"].sum())),
        ("n_extrapolation_below", int((designs["extrapolation_below"] > 0).sum())),
        ("n_extrapolation_above", int((designs["extrapolation_above"] > 0).sum())),
        ("extrapolation_median_when_nonzero", float(
            designs[["extrapolation_below", "extrapolation_above"]]
            .max(axis=1).pipe(lambda c: c[c > 0]).median())),
        ("n_spec_needs_extrapolation_tier_a",
         int(designs.loc[designs["tier_a"].astype(bool),
                         "spec_needs_extrapolation"].sum())),
        ("reference_y1_max_err_median",
         float(feasible["reference_y1_max_err"].median())),
        ("reference_y1_max_err_max", float(feasible["reference_y1_max_err"].max())),
        ("n_extrapolation_above_0p05",
         int(((designs["extrapolation_below"] > 0.05)
              | (designs["extrapolation_above"] > 0.05)).sum())),
        ("extrapolation_max", float(designs[["extrapolation_below",
                                             "extrapolation_above"]].max().max())),
        ("boot_r_min_rel_sd_median",
         float((feasible["boot_r_min_sd"] / feasible["ref_r_min"]).median())),
        ("boot_r_min_rel_sd_p95",
         float((feasible["boot_r_min_sd"] / feasible["ref_r_min"]).quantile(0.95))),
        ("boot_n_stages_p05_p95_width_median",
         float((feasible["boot_n_stages_p95"]
                - feasible["boot_n_stages_p05"]).median())),
        ("boot_min_feasible_fraction",
         float((feasible["boot_n_feasible"] / feasible["boot_n_total"]).min())),
        ("n_three_curves_feasible", len(three)),
        ("rel_r_min_nrtl_median", float(three["rel_r_min_nrtl"].median())),
        ("rel_r_min_nrtl_p90", float(three["rel_r_min_nrtl"].quantile(0.90))),
        ("rel_r_min_rk_median", float(three["rel_r_min_rk"].median())),
        ("rel_r_min_rk_p90", float(three["rel_r_min_rk"].quantile(0.90))),
        ("n_azeotrope_agrees_nrtl", int(three["azeotrope_agrees_nrtl"].sum())),
        ("n_azeotrope_agrees_rk", int(three["azeotrope_agrees_rk"].sum())),
        ("n_corroborated", int(three["corroborated"].sum())),
        ("n_corroborated_tier_a",
         int(three.loc[three["corroborated"], "tier_a"].astype(bool).sum())),
        # The pass band a design is judged inside is each mixture's own bootstrap
        # spread, and it is narrower than the disagreement between two
        # independent re-derivations of the same reference. Counted here rather
        # than at a terminal, because the paper quotes both numbers: the
        # corroborated subset narrows the gap and does not close it.
        ("n_tier_a_exceeding_band", _n_exceeding_band(three, tier_a_only=True)),
        ("n_corroborated_exceeding_band",
         _n_exceeding_band(three, tier_a_only=True, corroborated_only=True)),
        ("shot_sensitivity_rows", len(rel)),
        ("shot_sensitivity_rel_median", float(rel["rel"].median())),
        ("shot_sensitivity_rel_p90", float(rel["rel"].quantile(0.90))),
        ("shot_sensitivity_rel_max", float(rel["rel"].max())),
        ("shot_sensitivity_vs_bootstrap_median_ratio", float(rel["ratio"].median())),
        ("shot_sensitivity_stage_changes",
         int((rel["thin_n_stages"] != rel["full_n_stages"]).sum())),
        ("shot_sensitivity_infeasible",
         int((~rel["thin_feasible"].astype(bool)).sum())),
        ("corroboration_r_min_rtol", CORROBORATION_R_MIN_RTOL),
        ("corroboration_stage_tol", CORROBORATION_STAGE_TOL),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


#: Systems the temperature-dependence check is run on. A sample, because the
#: check costs two extra bubble-curve solves per system and its purpose is to
#: establish the size of an effect, not to measure it per mixture.
RK_CHECK_SAMPLE = 30


def _rk_temperature_check(records: list[dict], table: pd.DataFrame) -> pd.DataFrame:
    """Price the temperature term in the Redlich-Kister cross-check.

    Fitted without it -- which is how a Redlich-Kister ``G^E`` is normally
    written -- the cross-check disagreed with the model-free reference badly
    enough to have discarded good systems under the memo's "all three agree"
    rule. This reproduces both fits so the size of that is a committed number
    rather than a recollection of a run since overwritten.
    """
    from thermotfm.process.reference_design import rk_coupled_design

    rows: list[dict] = []
    for rec in records[:RK_CHECK_SAMPLE]:
        sid = rec["system_id"]
        x1, y1, T_K, g1, g2 = _series(table, sid)
        ref = reference.fit_reference(x1, y1, T_K)
        problem = spec.separation_spec(
            light_key=int(rec["light_key"]), x_azeotrope_comp1=rec["x_azeotrope_comp1"]
        )
        free = rd.design_from_curve(
            rd.light_key_curve(ref.y1, problem.light_key), problem
        )
        if not free.feasible:
            continue
        target = np.concatenate([g1, g2])
        row = {"system_id": sid, "free_r_min": free.r_min}
        for label, order in (("t_independent", 4), ("t_dependent", None)):
            if order is not None:
                design = rk_coupled_design(x1, order)
                if design.shape[1] > target.size - 2:
                    continue
                coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
                rmse = float(np.sqrt(np.mean((design @ coeffs - target) ** 2)))
                model = _rk_t_independent_model(coeffs, order)
            else:
                fit = rd.fit_rk_gamma(x1, T_K, g1, g2)
                rmse, model = fit.rmse, rd.rk_gamma_model(fit)
                row["t_dependent_order"] = fit.order
            row[f"{label}_rmse"] = rmse
            try:
                curve = bubble.isobaric_curve(
                    model, rec["cas1"], rec["cas2"], rec["P_Pa"],
                    x1=np.linspace(0.0, 1.0, 201),
                )
                design_here = rd.design_from_curve(
                    rd.light_key_curve(curve.y1_of, problem.light_key), problem
                )
                row[f"{label}_r_min"] = design_here.r_min
                row[f"{label}_rel"] = (
                    abs(design_here.r_min - free.r_min) / free.r_min
                    if design_here.feasible else np.nan
                )
            except Exception:
                row[f"{label}_rel"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _rk_t_independent_model(coeffs: np.ndarray, order: int):
    """The discarded form: Redlich-Kister with no temperature dependence."""
    from thermotfm.process.reference_design import rk_coupled_design

    def model(x1: float, T_K: float) -> tuple[float, float]:
        values = rk_coupled_design(np.array([float(x1)]), order) @ coeffs
        return float(values[0]), float(values[1])

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-bootstrap", type=int, default=rd.DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    frozen = json.loads(SPLIT_PATH.read_text())
    design_table = pd.read_csv(AGREEMENT)
    degenerate = set(
        design_table.loc[
            design_table["ours_reason"].eq(DEGENERATE_SPEC_REASON), "system_id"
        ]
    )
    records = [r for r in frozen["systems"] if r["system_id"] not in degenerate]
    if args.limit is not None:
        records = records[: args.limit]

    table = d1.load()
    rows, agreements, sensitivities = [], [], []
    for i, rec in enumerate(records, 1):
        row, agree, sens = reference_for(
            rec, table, seed=args.seed, n_bootstrap=args.n_bootstrap
        )
        rows.append(row)
        agreements.append(agree)
        sensitivities.extend(sens)
        if i % 40 == 0:
            print(f"  {i}/{len(records)}")

    designs = pd.DataFrame(rows)
    agreement = _mark_corroboration(pd.DataFrame(agreements))
    sensitivity = pd.DataFrame(sensitivities)
    designs = designs.merge(
        agreement[["system_id", "corroborated", "rel_r_min_nrtl", "rel_r_min_rk"]],
        on="system_id", how="left",
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    designs.to_csv(TABLE_DIR / "reference_designs.csv", index=False)
    agreement.to_csv(TABLE_DIR / "reference_agreement.csv", index=False)
    sensitivity.to_csv(TABLE_DIR / "reference_shot_sensitivity.csv", index=False)
    profile = _profile(designs, agreement, sensitivity)
    profile.to_csv(TABLE_DIR / "reference_profile.csv", index=False)
    rk_check = _rk_temperature_check(records, table)
    rk_check.to_csv(TABLE_DIR / "reference_rk_temperature.csv", index=False)

    feasible = designs[designs["ref_feasible"].astype(bool)]
    REFERENCE_PATH.write_text(
        json.dumps(
            {
                "split": "process_d1_reference",
                "source_split": "process_d1",
                "step": "memo 6b step 3",
                "seed": args.seed,
                "n_bootstrap": args.n_bootstrap,
                "excluded_degenerate_spec": sorted(degenerate),
                "n_evaluable": len(designs),
                "n_reference_feasible": int(len(feasible)),
                "designs": json.loads(
                    feasible.where(pd.notna(feasible), None).to_json(orient="records")
                ),
            },
            indent=2,
        )
        + "\n"
    )

    print(f"\nevaluable {len(designs)}, reference design feasible {len(feasible)}")
    print(f"  tier A feasible {int(feasible['tier_a'].astype(bool).sum())} of "
          f"{int(designs['tier_a'].astype(bool).sum())}")
    if len(feasible):
        print(f"  R_min bootstrap sd  median {feasible['boot_r_min_sd'].median():.4f} "
              f"p95 {feasible['boot_r_min_sd'].quantile(0.95):.4f}")
        print(f"  spec needs extrapolation in "
              f"{int(designs['spec_needs_extrapolation'].sum())} systems")
        print(f"  corroborated by both model curves "
              f"{int(agreement['corroborated'].sum())} of "
              f"{int(agreement['corroborated'].notna().sum())}")
    print()
    print(profile.to_string(index=False))
    if len(rk_check):
        print("\nRedlich-Kister cross-check, with and without the b/T term "
              f"({len(rk_check)} systems):")
        for label in ("t_independent", "t_dependent"):
            print(f"  {label:15s} |dR_min|/R_min median "
                  f"{rk_check[f'{label}_rel'].median():.3%}   "
                  f"fit rmse median {rk_check[f'{label}_rmse'].median():.4f}")
    print(f"\n-> {(TABLE_DIR / 'reference_designs.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
