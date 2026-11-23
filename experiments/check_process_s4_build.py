"""Reproduce the four defects the step-4 build exposed, with their magnitudes.

    python experiments/check_process_s4_build.py

CLAUDE.md: a number that cannot be regenerated cannot be checked. Each of these
was first seen in a validation run that a later run overwrote, so each is
re-derived here and written to `reports/tables/process/s4_build_checks.csv`.

Three of the four are **defects in the step-4 plumbing**, found by generating
activity-coefficient grids from each system's own full-data NRTL and checking
that the whole path reproduces the design that NRTL gives directly. The fourth
is a performance change that was load-bearing: without it the design half did
not finish.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.generators.nrtl import NRTLParams, ln_gammas
from thermotfm.process import bubble, isobar, mccabe, paths, shots, spec
from thermotfm.process.task import condition_grid, temperature_bracket

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: The discarded draw rule: evenly spaced row positions jittered by one.
def _row_jitter_positions(x1, k, placement, *, system_id, seed, draw):
    from thermotfm.process.reference import stable_seed

    order = np.argsort(x1, kind="stable")
    if placement == "spread":
        candidates = order
    else:
        take = max(k, int(round(shots.ONESIDED_FRACTION * order.size)))
        candidates = order[:take] if placement == "onesided_low" else order[-take:]
    if candidates.size <= k:
        return np.sort(candidates)
    base = np.round(np.linspace(0, candidates.size - 1, k + 2)[1:-1]).astype(int)
    rng = np.random.default_rng(
        stable_seed(f"{system_id}|{placement}|k{k}|d{draw}", base=seed)
    )
    jittered = np.clip(base + rng.integers(-1, 2, size=base.size),
                       0, candidates.size - 1)
    return np.sort(np.unique(candidates[jittered]))


def main() -> None:
    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    table = d2.load()
    base_all = table[~table["system_id"].str.endswith("_swapped")]
    rows: list[dict] = []

    # --- 1. the draw mechanism -------------------------------------------- #
    # Measured on the **Tier A** systems, which is the set step 4 runs on, and
    # counted the same way for both rules: distinct shot sets per
    # (system, k, placement) over 3 seeds x 5 draws. An earlier version of this
    # check compared the two rules on different sets and made the new one look
    # worse -- on a sparse 20-point isobar a 0.05 composition window offers
    # fewer choices than a row-index jitter, which always offers three.
    tier_a = pd.read_csv(TABLE_DIR / "tier_a_systems.csv")["system_id"].tolist()
    old_counts, new_counts = [], []
    collapsed_old = collapsed_new = n_k2 = 0
    for sid in tier_a:
        series = isobar.select_isobar(base_all[base_all["system_id"] == sid])
        x1 = base_all[base_all["system_id"] == sid]["x1"].to_numpy()[series.rows]
        for k in (1, 2):
            for placement in shots.PLACEMENTS:
                old, new = set(), set()
                for seed in (0, 1, 2):
                    for draw in range(5):
                        a = _row_jitter_positions(
                            x1, k, placement, system_id=sid, seed=seed, draw=draw)
                        b = shots.shot_positions(
                            x1, k, placement, system_id=sid, seed=seed, draw=draw)
                        old.add(tuple(a))
                        new.add(tuple(b))
                        if k == 2:
                            n_k2 += 1
                            collapsed_old += int(a.size == 1)
                            collapsed_new += int(b.size == 1)
                old_counts.append(len(old))
                new_counts.append(len(new))
    rows.append({
        "check": "draw_diversity",
        "detail": "distinct shot sets per (system, k, placement) over 3 seeds x 5 "
                  f"draws, median over the {len(old_counts)} Tier A cells",
        "before": float(np.median(old_counts)),
        "after": float(np.median(new_counts)),
        "note": "row-index jitter of one, versus drawing inside a 0.05 "
                "composition window",
    })
    rows.append({
        "check": "k2_collapsing_to_one_shot",
        "detail": "k = 2 configurations left with a single measurement",
        "before": float(collapsed_old),
        "after": float(collapsed_new),
        "note": f"out of {n_k2} Tier A k = 2 draws",
    })

    # --- 2. the light-key flip -------------------------------------------- #
    flipped_ok = unflipped_ok = 0
    for rec in list(selection.values())[:40]:
        if int(rec["light_key"]) != 2:
            continue
        problem = spec.separation_spec(
            light_key=2, x_azeotrope_comp1=rec["x_azeotrope_comp1"])
        params = NRTLParams(rec["nrtl_a12"], rec["nrtl_a21"], rec["nrtl_b12_K"],
                            rec["nrtl_b21_K"], rec["nrtl_alpha"])
        try:
            curve = bubble.isobaric_curve(
                bubble.nrtl_gamma_model(params), rec["cas1"], rec["cas2"],
                rec["P_Pa"], x1=np.linspace(0.0, 1.0, 101))
        except Exception:
            continue
        unflipped = mccabe.design_column(
            curve.y1_of, z_feed=problem.z_feed,
            x_distillate=problem.x_distillate, x_bottoms=problem.x_bottoms,
            reflux_factor=problem.reflux_factor)
        flipped = mccabe.design_column(
            spec.light_key_curve(curve.y1_of, 2), z_feed=problem.z_feed,
            x_distillate=problem.x_distillate, x_bottoms=problem.x_bottoms,
            reflux_factor=problem.reflux_factor)
        unflipped_ok += int(unflipped.feasible)
        flipped_ok += int(flipped.feasible)
    rows.append({
        "check": "light_key_flip",
        "detail": "designs that succeed on light-key-2 systems, unflipped vs flipped",
        "before": float(unflipped_ok),
        "after": float(flipped_ok),
        "note": "unflipped the component-1 diagram has y < x, so every design fails",
    })

    # --- 3. the refit window ---------------------------------------------- #
    glycol = next(
        (r for r in selection.values() if r["comp1_name"] == "1,2-butanediol"), None
    )
    if glycol is not None:
        params = NRTLParams(glycol["nrtl_a12"], glycol["nrtl_a21"],
                            glycol["nrtl_b12_K"], glycol["nrtl_b21_K"],
                            glycol["nrtl_alpha"])
        problem = spec.separation_spec(
            light_key=int(glycol["light_key"]),
            x_azeotrope_comp1=glycol["x_azeotrope_comp1"])
        bracket = temperature_bracket(glycol["cas1"], glycol["cas2"], glycol["P_Pa"])
        gx, gT = condition_grid(bracket)
        g1, g2 = ln_gammas(gx, *params.taus(gT), params.alpha)
        exact = paths.design_path(
            "exact", gamma=bubble.nrtl_gamma_model(params),
            cas1=glycol["cas1"], cas2=glycol["cas2"], P_Pa=glycol["P_Pa"],
            problem=problem, light_key=int(glycol["light_key"]))
        direct = paths.design_path(
            "direct", gamma=paths.gamma_from_grid(gx, gT, g1, g2),
            cas1=glycol["cas1"], cas2=glycol["cas2"], P_Pa=glycol["P_Pa"],
            problem=problem, light_key=int(glycol["light_key"]))
        out = {}
        for label, window in (("before", None), ("after", direct.T_window)):
            fit = paths.refit_grid_to_nrtl(gx, gT, g1, g2, T_window=window)
            refit = paths.design_path(
                "refit", gamma=bubble.nrtl_gamma_model(fit.params),
                cas1=glycol["cas1"], cas2=glycol["cas2"], P_Pa=glycol["P_Pa"],
                problem=problem, light_key=int(glycol["light_key"]))
            out[label] = (
                abs(refit.design.r_min - exact.design.r_min) / exact.design.r_min
                if refit.design and refit.design.feasible and exact.design else np.nan
            )
        rows.append({
            "check": "refit_temperature_window",
            "detail": "1,2-butanediol + 1,2-propanediol: |dR_min|/R_min of the refit "
                      "against the NRTL the grid was generated from",
            "before": out["before"],
            "after": out["after"],
            "note": "the whole query rectangle, versus only the operating band; "
                    f"the same grid used directly was "
                    f"{abs(direct.design.r_min - exact.design.r_min) / exact.design.r_min:.2%} off"
            if direct.design and exact.design else "",
        })

    # --- 4. the solver speed-up ------------------------------------------- #
    bench = next(r for r in selection.values() if r["comp1_name"] == "benzene")
    params = NRTLParams(bench["nrtl_a12"], bench["nrtl_a21"], bench["nrtl_b12_K"],
                        bench["nrtl_b21_K"], bench["nrtl_alpha"])
    model = bubble.nrtl_gamma_model(params)
    timings = {}
    original = bubble._NARROW_HALF_WIDTH_K
    for label, half_width in (("before", 1e9), ("after", original)):
        # A half-width larger than the bracket makes the narrow pass *be* the
        # full scan, which is exactly the behaviour being compared against.
        bubble._NARROW_HALF_WIDTH_K = half_width
        bubble._NARROW_SCAN = bubble._ROOT_SCAN if label == "before" else 41
        started = time.perf_counter()
        curve = bubble.isobaric_curve(model, bench["cas1"], bench["cas2"],
                                      bench["P_Pa"])
        timings[label] = time.perf_counter() - started
        timings[f"{label}_y"] = float(curve.y1_of(np.array([0.5]))[0])
    bubble._NARROW_HALF_WIDTH_K = original
    bubble._NARROW_SCAN = 41
    rows.append({
        "check": "bubble_solver_seconds_per_curve",
        "detail": "benzene + toluene, 201 compositions",
        "before": timings["before"],
        "after": timings["after"],
        "note": f"same answer: y1(0.5) = {timings['before_y']:.9f} vs "
                f"{timings['after_y']:.9f}",
    })

    frame = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE_DIR / "s4_build_checks.csv", index=False)
    print(frame.to_string(index=False))
    print(f"\n-> {(TABLE_DIR / 's4_build_checks.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
