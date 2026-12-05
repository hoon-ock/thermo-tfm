"""Design-level metrics: does it work, what does it cost, how much is luck.

    python experiments/report_design_metrics.py --only "methyl acetate"

``|dR_min|/R_min`` is a diagnostic, not an engineering quantity. Step 5 on one
mixture showed where an `R_min` error actually goes: not into purity -- 734 of
735 designs land inside the band the reference itself resolves to -- but into
**reboiler duty**, and into how much that duty depends on which measurements
happened to be taken. These are the three numbers that say so, plus a capital
proxy. Each answers one question and each is best at zero (or at 100%).

``M1 works_rate``
    Does the design meet the spec? The fraction of designs whose simulated
    purity sits within the reference design's own band. **A gate, not a
    score**: on the mixture measured so far every method passes 100% of the
    time, so it separates nothing -- but it is the only thing that catches an
    under-refluxed design, which would otherwise score *well* on M2 for being
    cheap. Needs step 5; left blank when `mesh_methods_<tag>.csv` is absent.
``M2 energy_error``
    ``|Q / Q_ref - 1|``, median. The operating cost, read directly as "this
    design boils 12% more than one built on the right answer". Absolute
    because below the reference means under-designed, not thrifty.
``M3 energy_risk``
    ``p90 - p10`` of ``Q / Q_ref`` over the repeats. How much the answer
    depends on *which* measurements were taken. On the mixture measured so
    far this is the axis that separates the methods -- their M2 medians sit
    within 2 points of each other while M3 runs from 0.0 to 0.13.
``M4 stage_error``
    ``|N / N_ref - 1|``, median. A capital proxy, secondary: it trades off
    against duty, and combining the two into one cost needs correlations and
    assumptions this does not have.

**The duty needs no simulator.** The reboiler boils ``V' = (R + 1) D`` and the
spec fixes ``D``, so duty is affine in the reflux ratio: measured on the 735
designs of one mixture, ``(R + 1) / (R_ref + 1)`` reproduces the MESH duty
ratio to a median 3.8e-04 and a worst 3.3e-02. So M2, M3 and M4 come off
`s4_designs_<run>.csv` alone and run on every system in seconds; only M1 needs
step 5. Where both are present the closed form is **checked against the
simulator** and the script refuses on a disagreement it cannot explain.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"

#: The reference designs' own absolute shortfall, median over the 159 that
#: converge (`mesh_profile.csv`). M1 passes a design whose simulated purity is
#: within this of the reference design's.
RESOLUTION = 0.0105

#: How far the closed-form duty ratio may sit from the simulated one before
#: this script stops. The measured worst case is 3.3e-02 on one mixture; a
#: larger gap means the affine relation has broken and M2 would be reporting
#: something other than energy.
DUTY_CHECK_TOL = 0.05

CELL = ["placement", "k", "method", "path"]


def _expand_draws(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per **requested** draw, as `report_process_designs` does.

    Deduplication dropped the repeats that landed on the same measurements,
    so a median over the stored rows is a median over distinct shot sets
    rather than over the distribution a practitioner samples from.
    """
    if "draws_represented" not in frame:
        raise KeyError(
            "the designs table has no `draws_represented` column; rescore "
            "with `experiments/score_process_designs.py --overwrite`"
        )
    out = frame.copy()
    out["draw_requested"] = out["draws_represented"].astype(str).str.split(",")
    out = out.explode("draw_requested", ignore_index=True)
    out["draw_requested"] = out["draw_requested"].astype(int)
    return out


def load(run: str, tag: str | None, only: str | None) -> pd.DataFrame:
    """Scored designs for the chosen systems, with the reference and M1 joined."""
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{run}.csv")
    reference = {
        d["system_id"]: d
        for d in json.loads(REFERENCE_PATH.read_text())["designs"]
    }
    if only:
        want = only.lower()
        keep = {
            sid for sid, d in reference.items()
            if want in f"{d['comp1_name']} {d['comp2_name']} {sid}".lower()
        }
        designs = designs[designs["system_id"].isin(keep)]
        if designs.empty:
            raise SystemExit(f"no scored design matches --only {only!r}")

    # Only designs that stepped a column have a stage count and a reflux, so
    # only those have an energy cost. The `R_min = 0` rows are scored in
    # `s4_headline` and counted in `s4_feasibility`; they are absent here and
    # `n_no_column` says how many.
    scored = designs[designs["feasible"].astype(bool)].copy()
    scored["ref_r_min"] = scored["system_id"].map(
        lambda s: reference[s]["ref_r_min"])
    scored["ref_n_stages"] = scored["system_id"].map(
        lambda s: reference[s]["ref_n_stages"])

    # Duty is affine in the reflux ratio; see the module docstring.
    scored["duty_ratio"] = (
        (1.5 * scored["r_min"] + 1.0) / (1.5 * scored["ref_r_min"] + 1.0)
    )
    scored["stage_ratio"] = scored["n_stages"] / scored["ref_n_stages"]

    if tag:
        mesh_path = TABLE_DIR / f"mesh_methods_{tag}.csv"
        if mesh_path.exists():
            mesh = pd.read_csv(mesh_path)
            key = ["system_id", "method", "path", "k", "placement", "seed",
                   "draw"]
            columns = [c for c in ("excess_shortfall", "reboiler_duty")
                       if c in mesh]
            scored = scored.merge(mesh[key + columns], on=key, how="left")
            scored = _check_duty(scored, TABLE_DIR / f"mesh_reference_{tag}.csv")
    return _expand_draws(scored)


def _check_duty(scored: pd.DataFrame, reference_path) -> pd.DataFrame:
    """Refuse if the closed-form duty disagrees with the simulated one.

    The reference's own duty lives in `mesh_reference_<tag>.csv` -- step 5
    writes it there, not into the split -- so the check is skipped rather
    than silently passed when that file is absent.
    """
    if "reboiler_duty" not in scored or not reference_path.exists():
        print("  (no simulated duty to check the closed form against)")
        return scored
    both = scored.dropna(subset=["reboiler_duty"]).copy()
    if both.empty:
        return scored
    ref_table = pd.read_csv(reference_path)
    if "reboiler_duty" not in ref_table:
        print("  (the step 5 reference predates the duty columns; "
              "closed form unchecked)")
        return scored
    ref_duty = both["system_id"].map(
        ref_table.set_index("system_id")["reboiler_duty"].to_dict())
    simulated = both["reboiler_duty"] / ref_duty
    gap = (simulated - both["duty_ratio"]).abs()
    worst = float(gap.max())
    print(f"  duty closed form vs simulator: median {gap.median():.2e}, "
          f"worst {worst:.2e} over {len(both)} designs")
    if worst > DUTY_CHECK_TOL:
        raise SystemExit(
            f"closed-form duty ratio differs from the simulated one by "
            f"{worst:.3f}, above the {DUTY_CHECK_TOL} this script will accept. "
            "M2 would not be reporting energy."
        )
    return scored


def metrics(scored: pd.DataFrame, designs_all: pd.DataFrame) -> pd.DataFrame:
    """M1 to M4 per cell, with the counts that bound them."""
    rows = []
    for key, g in scored.groupby(CELL, dropna=False):
        row = dict(zip(CELL, key, strict=True))
        row["n_designs"] = int(len(g))
        row["M2_energy_error"] = float((g["duty_ratio"] - 1.0).abs().median())
        row["M3_energy_risk"] = float(
            g["duty_ratio"].quantile(0.9) - g["duty_ratio"].quantile(0.1))
        row["M4_stage_error"] = float((g["stage_ratio"] - 1.0).abs().median())
        row["duty_ratio_median"] = float(g["duty_ratio"].median())
        if "excess_shortfall" in g and g["excess_shortfall"].notna().any():
            ok = g["excess_shortfall"].dropna()
            row["M1_works_rate"] = float((ok.abs() <= RESOLUTION).mean())
            row["n_simulated"] = int(len(ok))
        else:
            row["M1_works_rate"] = np.nan
            row["n_simulated"] = 0
        row["diag_rel_r_min"] = float(g["rel_r_min"].abs().median())
        rows.append(row)
    out = pd.DataFrame(rows)

    # Designs that have no column to cost, so are absent from every metric
    # above. Reported rather than dropped silently: they are not spread
    # evenly across the methods.
    missing = (
        designs_all[~designs_all["feasible"].astype(bool)]
        .groupby(["placement", "k", "method", "path"], dropna=False)
        .size().rename("n_no_column").reset_index()
    )
    out = out.merge(missing, on=CELL, how="left")
    out["n_no_column"] = out["n_no_column"].fillna(0).astype(int)
    return out.sort_values(CELL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4")
    parser.add_argument("--tag", default="smoke_methyl_acetate",
                        help="step 5 run whose purity gate supplies M1; "
                             "M2-M4 do not need it")
    parser.add_argument("--only", default=None,
                        help="restrict to systems whose names contain this")
    parser.add_argument("--out", default=None, help="output basename")
    args = parser.parse_args()

    scored = load(args.run, args.tag, args.only)
    designs_all = pd.read_csv(TABLE_DIR / f"s4_designs_{args.run}.csv")
    if args.only:
        want = args.only.lower()
        designs_all = designs_all[
            designs_all.apply(
                lambda r: want in f"{r.comp1_name} {r.comp2_name}".lower(),
                axis=1)
        ]
    table = metrics(scored, designs_all)

    if args.out:
        name = args.out
    elif args.only:
        name = f"design_metrics_{args.only.replace(' ', '_')}"
    else:
        name = f"design_metrics_{args.run}"
    path = TABLE_DIR / f"{name}.csv"
    table.to_csv(path, index=False)
    print(f"  {len(table)} cell(s) -> {path.relative_to(REPO_ROOT)}")

    show = table[table["path"].isin(["tfm_direct", "nrtl_k"])]
    columns = ["placement", "k", "method", "n_designs", "M1_works_rate",
               "M2_energy_error", "M3_energy_risk", "M4_stage_error",
               "diag_rel_r_min"]
    print()
    print(show[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
