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
from thermotfm.process import mesh, scope, spec

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"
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
                             "one of these comma-separated patterns, "
                             "case-insensitively. `comp1 comp2` identifies a "
                             "mixture uniquely in this set, so "
                             "`--only \'benzene toluene,methanol "
                             "acetonitrile\'` names two of them.")
    parser.add_argument("--tag", default=None,
                        help="suffix for the output filenames. **Required for "
                             "any partial run**: without it a one-system check "
                             "overwrites the committed whole-set tables")
    parser.add_argument("--reflux-factor", type=float, default=spec.REFLUX_FACTOR,
                        help="R / R_min; the spec's value unless deliberately varied")
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="simulate only systems I, I+N, I+2N, ... of the "
                             "filtered set, so the sweep can run as N "
                             "processes. Interleaved rather than blocked, so "
                             "no shard collects all the expensive columns. "
                             "Requires --tag; join the parts with "
                             "--merge-shards.")
    parser.add_argument("--merge-shards", type=int, default=None, metavar="N",
                        help="join the N shard files written under --tag into "
                             "one set of tables, instead of simulating "
                             "anything.")
    args = parser.parse_args()

    if args.merge_shards is not None:
        if not args.tag:
            raise SystemExit("--merge-shards needs the --tag the shards used")
        _merge_shards(args.tag, args.merge_shards)
        return

    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    designs = json.loads(REFERENCE_PATH.read_text())["designs"]
    if args.tier_a_only:
        designs = [d for d in designs if d["tier_a"]]
    if args.only:
        wanted = [p.strip().lower() for p in args.only.split(",") if p.strip()]
        designs = [
            d for d in designs
            if any(w in f"{d['comp1_name']} {d['comp2_name']} "
                        f"{d['system_id']}".lower() for w in wanted)
        ]
        # A pattern that matches nothing is a typo, and silently dropping it
        # would report a four-system run as the five that were asked for.
        unmatched = [
            w for w in wanted
            if not any(w in f"{d['comp1_name']} {d['comp2_name']} "
                            f"{d['system_id']}".lower() for d in designs)
        ]
        if unmatched:
            raise SystemExit(f"--only matched no system for: {unmatched}")
    if args.limit_systems:
        designs = designs[: args.limit_systems]
    shard_suffix = ""
    if args.shard:
        index, count = _parse_shard(args.shard, len(designs))
        designs = designs[index::count]
        shard_suffix = f"_{index}of{count}"
    # A partial run must not land on the whole-set filenames. The scored
    # designs table was overwritten exactly this way during development --
    # two systems replacing thirty-three -- and only git had the original.
    partial = bool(args.only or args.limit_systems or args.shard)
    if partial and not args.tag:
        raise SystemExit(
            f"this run covers {len(designs)} system(s), not the whole set. "
            "Pass --tag <name> so it writes its own files instead of "
            "overwriting mesh_reference.csv and mesh_profile.csv."
        )
    suffix = (f"_{args.tag}" if args.tag else "") + shard_suffix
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


def _parse_shard(text: str, n_systems: int) -> tuple[int, int]:
    """`"2/6"` -> `(2, 6)`, checked against the set it will slice."""
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard wants `i/n`, got {text!r}") from None
    if not 0 < count:
        raise SystemExit(f"--shard count must be positive, got {count}")
    if not 0 <= index < count:
        raise SystemExit(f"--shard index must be in [0, {count}), got {index}")
    if count > n_systems:
        raise SystemExit(
            f"--shard asks for {count} parts of {n_systems} system(s); "
            "some would be empty"
        )
    return index, count


def _merge_shards(tag: str, count: int) -> None:
    """Join `--shard` parts into one set of tables, checking they tile the set.

    The parts are interleaved slices of the same filtered list, so their
    system sets must be **disjoint** and their union must be what a single
    unsharded run would have covered. Both are checked rather than assumed:
    a missing part would otherwise read as a smaller but complete run.

    The merged reference is also compared against the committed whole-set
    `mesh_reference.csv` on the columns they share. Nothing about a design
    changes when it is simulated in a different process, so any disagreement
    is a defect, not a shard.
    """
    references, methods = [], []
    for index in range(count):
        part = f"_{tag}_{index}of{count}"
        reference_path = TABLE_DIR / f"mesh_reference{part}.csv"
        if not reference_path.exists():
            raise SystemExit(
                f"{reference_path.name} is missing, so shard {index} of "
                f"{count} has not finished. Nothing merged."
            )
        references.append(pd.read_csv(reference_path))
        methods_path = TABLE_DIR / f"mesh_methods{part}.csv"
        if methods_path.exists():
            methods.append(pd.read_csv(methods_path))

    reference = pd.concat(references, ignore_index=True)
    repeated = reference["system_id"][reference["system_id"].duplicated()]
    if len(repeated):
        raise SystemExit(
            f"{len(repeated)} system(s) appear in more than one shard, so the "
            "parts are not disjoint slices of one list: "
            f"{sorted(set(repeated))[:3]}"
        )
    if methods and len(methods) != count:
        raise SystemExit(
            f"{len(methods)} of {count} shards wrote method designs; merging "
            "them would report a partial sweep as a whole one."
        )

    whole_set = TABLE_DIR / "mesh_reference.csv"
    if whole_set.exists():
        committed = pd.read_csv(whole_set).set_index("system_id")
        # Booleans are numeric to pandas but cannot be subtracted, and
        # `mesh_reason` is free text, so the two kinds are compared apart.
        shared = [
            c for c in reference.columns
            if c in committed.columns and c != "system_id"
            and pd.api.types.is_numeric_dtype(reference[c])
            and pd.api.types.is_numeric_dtype(committed[c])
            and not pd.api.types.is_bool_dtype(reference[c])
            and not pd.api.types.is_bool_dtype(committed[c])
        ]
        flags = [
            c for c in reference.columns
            if c in committed.columns
            and (pd.api.types.is_bool_dtype(reference[c])
                 or pd.api.types.is_bool_dtype(committed[c]))
        ]
        here = reference.set_index("system_id")
        common = here.index.intersection(committed.index)
        gap = (here.loc[common, shared] - committed.loc[common, shared]).abs()
        worst = float(gap.to_numpy(dtype=float).max()) if len(common) else 0.0
        flipped = int(
            (here.loc[common, flags] != committed.loc[common, flags]).sum().sum()
        ) if flags and len(common) else 0
        print(f"  reference vs the committed whole set: worst |diff| "
              f"{worst:.2e} over {len(common)} system(s) x {len(shared)} "
              f"column(s), {flipped} flag(s) changed")
        if flipped:
            raise SystemExit(
                "a reference design's convergence or separation flag differs "
                "from the committed whole-set run. The merge is refused."
            )
        if worst > 1e-9:
            raise SystemExit(
                "a reference design simulated in a shard does not match the "
                "committed whole-set run. The merge is refused: one of the "
                "two is wrong and this script cannot tell which."
            )

    merged = pd.concat(methods, ignore_index=True) if methods else None
    reference = reference.sort_values("system_id").reset_index(drop=True)
    reference.to_csv(TABLE_DIR / f"mesh_reference_{tag}.csv", index=False)
    if merged is not None:
        merged = merged.sort_values(
            ["system_id", "method", "path", "placement", "k", "seed", "draw"]
        ).reset_index(drop=True)
        merged.to_csv(TABLE_DIR / f"mesh_methods_{tag}.csv", index=False)
    profile = _profile(reference, merged)
    profile.to_csv(TABLE_DIR / f"mesh_profile_{tag}.csv", index=False)
    print()
    print(profile.to_string(index=False))
    print(f"\n  {count} shard(s) -> mesh_*_{tag}.csv "
          f"({len(reference)} reference, "
          f"{0 if merged is None else len(merged)} method designs)")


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
    s4 = scope.in_scope(pd.read_csv(_designs_path(run)))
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
