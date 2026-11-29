"""Step 5: run finished designs in a rigorous MESH column and score what they reach.

    # the reference designs, which are the baseline everything else is scored against
    PYTHONPATH=src <design-env>/bin/python experiments/verify_process_designs.py

    # once step 4 has run, the method designs too
    PYTHONPATH=src <design-env>/bin/python experiments/verify_process_designs.py --methods

Memo section 6b step 5, which the memo marks **main, not optional**. Steps 2-4
produce designs from a constant-molar-overflow construction; this hands each one
to a column that solves the full MESH balances and reports the purity actually
reached.

Two things make the comparison mean something:

* **Every design is simulated under the same reference thermodynamics** -- the
  full-data NRTL from step 1. The question is whether a method's *design* works,
  so the column it is checked in has to use the truth.
* **Purity is scored against the reference design simulated the same way.** A
  McCabe-Thiele design never reaches its own spec exactly, because constant
  molar overflow and a real energy balance give different internal flows. That
  gap is a property of the construction, not of any method, so it is measured on
  the reference and subtracted.

Writes `reports/tables/process/mesh_reference.csv` (and `mesh_methods.csv` with
`--methods`), plus `mesh_profile.csv`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.generators.nrtl import NRTLParams
from thermotfm.process import mesh, spec

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"


def _reference_thermodynamics(record: dict) -> tuple[NRTLParams, str, str]:
    """The full-data NRTL, oriented so component 1 is the light key."""
    params = NRTLParams(
        a12=record["nrtl_a12"], a21=record["nrtl_a21"],
        b12_K=record["nrtl_b12_K"], b21_K=record["nrtl_b21_K"],
        alpha=record["nrtl_alpha"],
    )
    light_key = int(record["light_key"])
    cas_light, cas_heavy = (
        (record["cas1"], record["cas2"]) if light_key == 1
        else (record["cas2"], record["cas1"])
    )
    return spec.orient_to_light_key(params, light_key), cas_light, cas_heavy


def _problem(record: dict) -> spec.SeparationSpec:
    return spec.separation_spec(
        light_key=int(record["light_key"]),
        x_azeotrope_comp1=record["x_azeotrope_comp1"],
    )


def verify_one(record: dict, *, n_stages: int, feed_stage: int,
               reflux: float) -> dict:
    """Simulate one design under the reference thermodynamics."""
    params, cas_light, cas_heavy = _reference_thermodynamics(record)
    problem = _problem(record)
    result = mesh.simulate_design(
        params, cas_light=cas_light, cas_heavy=cas_heavy,
        P_Pa=record["P_Pa"], problem=problem,
        n_stages=n_stages, feed_stage=feed_stage, reflux=reflux,
    )
    return {
        "n_stages_simulated": result.n_stages,
        "feed_stage_simulated": result.feed_stage,
        "reflux": float(reflux),
        "x_distillate_spec": problem.x_distillate,
        "x_bottoms_spec": problem.x_bottoms,
        **mesh.shortfall(result, problem),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", action="store_true",
                        help="also simulate step 4's method designs")
    parser.add_argument("--run", default="process_s4",
                        help="step 4's run name, which is in its filename")
    parser.add_argument("--tier-a-only", action="store_true")
    parser.add_argument("--limit-systems", type=int, default=None)
    parser.add_argument("--only", default=None,
                        help="keep systems whose component names or id contain "
                             "this, case-insensitively; for a single-system "
                             "pipeline check")
    parser.add_argument("--tag", default=None,
                        help="suffix for the output filenames. **Required for "
                             "any partial run**: without it a one-system check "
                             "overwrites the committed whole-set tables")
    parser.add_argument("--reflux-factor", type=float, default=spec.REFLUX_FACTOR,
                        help="R / R_min; the spec's value unless deliberately varied")
    args = parser.parse_args()

    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    designs = json.loads(REFERENCE_PATH.read_text())["designs"]
    if args.tier_a_only:
        designs = [d for d in designs if d["tier_a"]]
    if args.only:
        want = args.only.lower()
        designs = [
            d for d in designs
            if want in f"{d['comp1_name']} {d['comp2_name']} "
                       f"{d['system_id']}".lower()
        ]
        if not designs:
            raise SystemExit(f"no system matches --only {args.only!r}")
    if args.limit_systems:
        designs = designs[: args.limit_systems]
    # A partial run must not land on the whole-set filenames. The scored
    # designs table was overwritten exactly this way during development --
    # two systems replacing thirty-three -- and only git had the original.
    partial = bool(args.only or args.limit_systems)
    if partial and not args.tag:
        raise SystemExit(
            f"this run covers {len(designs)} system(s), not the whole set. "
            "Pass --tag <name> so it writes its own files instead of "
            "overwriting mesh_reference.csv and mesh_profile.csv."
        )
    suffix = f"_{args.tag}" if args.tag else ""
    print(f"  {len(designs)} reference design(s)"
          + (f", writing *{suffix}.csv" if suffix else ""))

    rows: list[dict] = []
    started = time.time()
    for i, design in enumerate(designs, 1):
        sid = design["system_id"]
        record = {**selection[sid], **design}
        out = verify_one(
            record,
            n_stages=int(design["ref_n_stages"]),
            feed_stage=int(design["ref_feed_stage"]),
            reflux=args.reflux_factor * float(design["ref_r_min"]),
        )
        rows.append({
            "system_id": sid,
            "comp1_name": design["comp1_name"],
            "comp2_name": design["comp2_name"],
            "tier_a": design["tier_a"],
            "azeotropic": design["azeotropic"],
            "P_Pa": design["P_Pa"],
            "ref_n_stages": design["ref_n_stages"],
            "ref_feed_stage": design["ref_feed_stage"],
            "ref_r_min": design["ref_r_min"],
            "nrtl_at_bound": record.get("nrtl_at_bound"),
            **out,
        })
        if i % 20 == 0:
            print(f"  {i}/{len(designs)}  {(time.time() - started) / 60:5.1f} min")

    reference = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    reference.to_csv(TABLE_DIR / f"mesh_reference{suffix}.csv", index=False)

    methods = None
    if args.methods:
        methods = _verify_methods(selection, designs, reference,
                                  args.reflux_factor, run=args.run)
        methods.to_csv(TABLE_DIR / f"mesh_methods{suffix}.csv", index=False)

    profile = _profile(reference, methods)
    profile.to_csv(TABLE_DIR / f"mesh_profile{suffix}.csv", index=False)
    print()
    print(profile.to_string(index=False))
    print(f"\n-> {(TABLE_DIR / f'mesh_reference{suffix}.csv').relative_to(REPO_ROOT)}")


def _designs_path(run: str) -> pathlib.Path:
    """Step 4b's scored designs for `run`.

    **The run name is in the filename** and this function used to ignore it
    (fixed 2026-11-28). Step 4b started writing `s4_designs_<run>.csv` when
    more than one run came to exist -- the Tier A set, the full set, a wiring
    check -- so that a small run could not silently overwrite a large one, and
    this reader was left on the old unsuffixed name. `--methods` therefore
    exited with "not found" however complete step 4 was.
    """
    path = TABLE_DIR / f"s4_designs_{run}.csv"
    if path.exists():
        return path
    legacy = TABLE_DIR / "s4_designs.csv"
    if legacy.exists():
        print(f"  (no s4_designs_{run}.csv; reading the unsuffixed "
              f"{legacy.name}, which predates the per-run filenames)")
        return legacy
    available = sorted(q.name for q in TABLE_DIR.glob("s4_designs_*.csv"))
    raise SystemExit(
        f"{path.relative_to(REPO_ROOT)} not found"
        + (f"; this directory has {available}" if available else "")
        + ".\nRun step 4 first:\n"
        "  sbatch scripts/process_s4_predict.sbatch   (cluster)\n"
        f"  python experiments/score_process_designs.py --run {run}"
    )


def _verify_methods(selection, designs, reference, reflux_factor, *,
                    run: str) -> pd.DataFrame:
    """Simulate step 4's designs, scored against the reference simulated alike.

    **Only designs that stepped a column are simulated.** A design whose curve
    put `R_min` at zero -- the vapour at the feed already meeting the
    distillate spec -- has no stage count to hand a simulator, so it is scored
    in `s4_headline` and absent here. `mesh_profile` records how many rows
    that is, because a purity table silently missing a method's worst
    configurations would read as a better method.
    """
    s4 = pd.read_csv(_designs_path(run))
    feasible = s4[s4["feasible"].astype(bool)]
    degenerate = int((~s4["feasible"].astype(bool)
                      & s4["rel_r_min"].notna()).sum()) if "rel_r_min" in s4 else 0
    if degenerate:
        print(f"  {degenerate:,} scored design(s) have no stage count "
              "(R_min = 0) and are not simulated")
    by_system = {d["system_id"]: d for d in designs}
    floor = reference.set_index("system_id")["distillate_shortfall"].to_dict()
    duty = (
        reference.set_index("system_id")["reboiler_duty"].to_dict()
        if "reboiler_duty" in reference else {}
    )

    rows: list[dict] = []
    started = time.time()
    for i, row in enumerate(feasible.to_dict("records"), 1):
        sid = row["system_id"]
        if sid not in by_system:
            continue
        record = {**selection[sid], **by_system[sid]}
        out = verify_one(
            record,
            n_stages=int(row["n_stages"]),
            feed_stage=int(row["feed_stage"]),
            reflux=reflux_factor * float(row["r_min"]),
        )
        rows.append({
            **{k: row[k] for k in ("system_id", "comp1_name", "comp2_name", "tier_a",
                                   "azeotropic", "method", "path", "k", "placement",
                                   "seed", "draw", "r_min", "n_stages", "feed_stage")},
            **out,
            "reference_shortfall": floor.get(sid, np.nan),
            "reference_reboiler_duty": duty.get(sid, np.nan),
            # What the design costs to run, relative to the reference design
            # for the same mixture. The purity columns say whether a design
            # works; this says what it costs, and an `R_min` error moves this
            # one far more.
            "duty_vs_reference": (
                out["reboiler_duty"] / duty[sid]
                if duty.get(sid) else np.nan
            ),
            # The quantity the memo asks for: how much further than the
            # reference design this design falls, with the constant-molar-
            # overflow artefact removed.
            "excess_shortfall": out["distillate_shortfall"] - floor.get(sid, np.nan),
        })
        if i % 200 == 0:
            print(f"  methods {i}/{len(feasible)}  "
                  f"{(time.time() - started) / 60:5.1f} min")
    return pd.DataFrame(rows)


def _profile(reference: pd.DataFrame, methods: pd.DataFrame | None) -> pd.DataFrame:
    """The numbers the log quotes."""
    ok = reference[reference["mesh_converged"].astype(bool)]
    rows = [
        ("n_reference_designs", len(reference)),
        ("n_reference_converged", len(ok)),
        ("n_reference_azeotropic", int(reference["azeotropic"].astype(bool).sum())),
        ("n_azeotropic_converged", int(ok["azeotropic"].astype(bool).sum())),
    ]
    if len(ok):
        rows += [
            ("distillate_shortfall_median", float(ok["distillate_shortfall"].median())),
            ("distillate_shortfall_p90", float(ok["distillate_shortfall"].quantile(0.9))),
            ("distillate_shortfall_max", float(ok["distillate_shortfall"].max())),
            ("distillate_shortfall_min", float(ok["distillate_shortfall"].min())),
            ("bottoms_excess_median", float(ok["bottoms_excess"].median())),
            ("recovery_median", float(ok["recovery"].median())),
            ("distillate_split_median", float(ok["distillate_split"].median())),
            ("n_shortfall_above_0p02",
             int((ok["distillate_shortfall"] > 0.02).sum())),
            ("n_overshoot", int((ok["distillate_shortfall"] < 0).sum())),
            ("abs_shortfall_median",
             float(ok["distillate_shortfall"].abs().median())),
            ("abs_shortfall_p90",
             float(ok["distillate_shortfall"].abs().quantile(0.9))),
            ("n_no_separation",
             int((~ok["mesh_separated"].astype(bool)).sum())),
            # Counted over **all** designs, not just the converged ones: the
            # point is that a design needing this many stages is already
            # pathological, and the only non-convergence in the set is one of
            # them (cyclohexene + cyclohexane at 199 stages).
            ("n_designs_above_100_stages",
             int((reference["ref_n_stages"] > 100).sum())),
            ("n_designs_above_100_stages_converged",
             int((ok["ref_n_stages"] > 100).sum())),
            ("shortfall_median_zeotropic",
             float(ok.loc[~ok["azeotropic"].astype(bool),
                          "distillate_shortfall"].median())),
            ("shortfall_median_azeotropic",
             float(ok.loc[ok["azeotropic"].astype(bool),
                          "distillate_shortfall"].median())),
        ]
    if methods is not None and len(methods):
        done = methods[methods["mesh_converged"].astype(bool)]
        rows += [
            ("n_method_designs", len(methods)),
            ("duty_vs_reference_median",
             float(methods["duty_vs_reference"].median())
             if "duty_vs_reference" in methods else float("nan")),
            ("n_method_converged", len(done)),
            ("excess_shortfall_median", float(done["excess_shortfall"].median())),
        ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


if __name__ == "__main__":
    main()
