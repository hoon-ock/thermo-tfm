"""Step 4a: predict the activity-coefficient grids the column designs need.

    # check the whole run without calling a model
    python experiments/predict_process_curves.py --config configs/eval/process_s4.yaml --dry-run

    # the real thing (cluster; see scripts/process_s4_predict.sbatch)
    python experiments/predict_process_curves.py --config configs/eval/process_s4.yaml

Memo section 6b step 4, split in two. This half does the **inference** and
nothing else: for every (system, k, placement, seed, draw) it builds a
cross-system context plus the k measurements of the target mixture, asks each
method for ``ln gamma`` on a two-dimensional ``(T, x1)`` grid, and writes the
grid to disk. `score_process_designs.py` then refits, designs and scores from
those files, with no model involved.

The split is not organisational. Inference belongs on the cluster and the
design step needs a separate environment for BioSTEAM, and -- the reason that
matters -- every table in this project has to be regeneratable from saved
results without re-running a model.

**Why a grid on both axes.** At fixed pressure the bubble temperature moves
with composition, so the design needs ``gamma`` at temperatures that are not
known until the bubble-point solve runs. Predicting on a rectangle and
interpolating inside the solve keeps one saved artifact per configuration;
calling the model inside the root-find would not.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.models.registry import build_method
from thermotfm.process import isobar
from thermotfm.process.task import ProcessHoldoutTask
from thermotfm.tasks.featurize import CrossSystemFeaturizer
from thermotfm.utils.seeding import rng_for

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"
OUTPUT_ROOT = REPO_ROOT / "results" / "process"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"


def _plain(value):
    """Recursively turn `Config` mappings into plain dicts for serialisation."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _configurations(ks, placements, seeds, draws) -> list[dict]:
    """Every (k, placement, seed, draw) to run.

    ``k = 0`` has no shots, so placement and draw do not apply to it and it is
    emitted once per seed rather than once per placement -- otherwise the same
    prediction would be computed, stored and averaged several times, and a
    rung's seed scatter would be understated.
    """
    out = [
        {"k": 0, "placement": "spread", "seed": seed, "draw": 0}
        for seed in seeds
    ] if 0 in ks else []
    for k in sorted(set(ks) - {0}):
        for placement in placements:
            for seed in seeds:
                for draw in range(draws):
                    out.append(
                        {"k": k, "placement": placement, "seed": seed, "draw": draw}
                    )
    return out


def _plan_table(shots_frame, methods, configurations, task, duplicates):
    """What step 4 will run, and the checks that say the design is sound."""
    counts = [v for v in shots_frame["shot_x1"].fillna("")]
    lo = [min(float(z) for z in str(v).split(",") if z) if str(v) else np.nan
          for v in counts]
    hi = [max(float(z) for z in str(v).split(",") if z) if str(v) else np.nan
          for v in counts]
    frame = shots_frame.assign(shot_x1_min=lo, shot_x1_max=hi)
    with_shots = frame[frame["k"] > 0]
    rows = [
        ("n_systems", shots_frame["system_id"].nunique()),
        ("n_configurations_requested",
         len(configurations) * shots_frame["system_id"].nunique()),
        ("n_configurations_distinct", len(shots_frame)),
        ("n_configurations_duplicate", duplicates),
        ("n_methods", len(methods)),
        ("n_query_points_per_call", task.n_x * task.n_t),
        ("n_inference_calls", 2 * len(shots_frame) * len(methods)),
        ("n_context_rows_median", float(shots_frame["n_context"].median())),
        ("n_k2_collapsed_to_one_shot",
         int(((frame["k"] == 2) & (frame["n_target_shots"] == 1)).sum())),
    ]
    if len(with_shots):
        diversity = with_shots.groupby(
            ["system_id", "k", "placement"]
        ).size()
        rows += [
            ("distinct_draws_per_cell_median", float(diversity.median())),
            ("distinct_draws_per_cell_min", float(diversity.min())),
            ("distinct_draws_per_cell_max", float(diversity.max())),
        ]
    plan = pd.DataFrame(rows, columns=["quantity", "value"])
    if len(with_shots):
        by_placement = (
            with_shots.groupby("placement")
            .agg(shot_x1_min_median=("shot_x1_min", "median"),
                 shot_x1_max_median=("shot_x1_max", "median"),
                 n=("k", "size"))
            .reset_index()
        )
        plan = pd.concat([
            plan,
            pd.DataFrame({
                "quantity": [
                    f"placement[{r.placement}].{field}"
                    for r in by_placement.itertuples()
                    for field in ("x1_min_median", "x1_max_median", "n")
                ],
                "value": [
                    getattr(r, name)
                    for r in by_placement.itertuples()
                    for name in ("shot_x1_min_median", "shot_x1_max_median", "n")
                ],
            }),
        ], ignore_index=True)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="build every context and query, call no model")
    parser.add_argument("--limit-systems", type=int, default=None)
    parser.add_argument("--methods", default=None,
                        help="comma-separated subset of the config's method names")
    args = parser.parse_args()

    config = load_config(args.config)
    run_name = str(config["run_name"])
    out_dir = OUTPUT_ROOT / run_name
    process = config["process"]

    # Two frozen files, joined on the system id, because they answer different
    # questions: step 1's selection defines the *system* and the separation
    # problem put to it (components, CAS, pressure, spec), step 3's reference
    # defines the *truth* for that problem. Duplicating the first into the
    # second would create two places for a CAS number to be wrong.
    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    reference = json.loads(REFERENCE_PATH.read_text())
    designs = reference["designs"]
    if process.get("tier_a_only", True):
        designs = [d for d in designs if d["tier_a"]]
    if args.limit_systems:
        designs = designs[: args.limit_systems]
    missing = [d["system_id"] for d in designs if d["system_id"] not in selection]
    if missing:
        raise SystemExit(
            f"{len(missing)} reference systems are absent from the selection: "
            f"{missing[:3]} -- the two frozen files disagree"
        )
    wanted = {d["system_id"]: {**selection[d["system_id"]], **d} for d in designs}

    table = d2.load()
    base = table[~table["system_id"].str.endswith("_swapped")]
    isobar_rows = {}
    for sid in wanted:
        series = isobar.select_isobar(base[base["system_id"] == sid])
        assert series is not None, sid
        isobar_rows[sid] = series.rows

    featurizer = CrossSystemFeaturizer()
    task = ProcessHoldoutTask(
        holdout_systems=list(wanted),
        isobar_rows=isobar_rows,
        n_x=int(process.get("n_x", 51)),
        n_t=int(process.get("n_t", 11)),
        n_context=int(process.get("n_context", 1000)),
        k=0,
        featurizer=featurizer,
    )

    methods = [build_method(spec) for spec in config["methods"]]
    if args.methods:
        keep = {m.strip() for m in args.methods.split(",")}
        methods = [(label, factory) for label, factory in methods if label in keep]
        if not keep <= {label for label, _ in methods}:
            raise SystemExit(f"unknown method names: {keep - {m for m, _ in methods}}")

    configurations = _configurations(
        process["k"], process["placements"], config["seeds"], int(process["draws"])
    )
    print(f"run           {run_name}")
    print(f"systems       {len(wanted)}")
    print(f"methods       {[label for label, _ in methods]}")
    print(f"configs/system {len(configurations)}  "
          f"(k={sorted(process['k'])}, placements={list(process['placements'])}, "
          f"seeds={list(config['seeds'])}, draws={process['draws']})")
    print(f"grid          {task.n_x} x {task.n_t} = {task.n_x * task.n_t} query rows")
    total = len(wanted) * len(configurations) * len(methods)
    print(f"inference calls {total:,} (x2 orderings = {2 * total:,})")
    print(f"output        {out_dir.relative_to(REPO_ROOT)}")

    # One context pool per seed, shared by every system and configuration at
    # that seed -- the same economy `CrossSystemTask.instances` makes, and the
    # reason the partition must not depend on the seed here.
    pools: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in config["seeds"]:
        rng = rng_for(seed, f"process/{run_name}")
        train_ids, held = task._partition(base, rng)
        train = base[base["system_id"].isin(train_ids)]
        pool = task._context_pool(train, np.random.default_rng(
            rng.bit_generator.seed_seq.spawn(1)[0]))
        pools[seed] = featurizer.transform(pool)
        if seed == config["seeds"][0]:
            print(f"context pool  {pools[seed][0].shape[0]} rows x "
                  f"{pools[seed][0].shape[1]} features, held out {len(held)} systems")

    rows: list[dict] = []
    shot_log: list[dict] = []
    started = time.time()
    done = 0
    duplicates = 0
    for sid, record in wanted.items():
        seen: set[tuple] = set()
        base_table = base[base["system_id"] == sid].reset_index(drop=True)
        swapped_table = table[table["system_id"] == f"{sid}_swapped"].reset_index(drop=True)
        for cfg in configurations:
            query = task.build_query(
                sid, base_table, swapped_table, pools[cfg["seed"]],
                cas1=record["cas1"], cas2=record["cas2"], P_Pa=record["P_Pa"],
                k=cfg["k"], placement=cfg["placement"],
                seed=cfg["seed"], draw=cfg["draw"],
            )
            # Two draws that land on the same measurements are the same
            # experiment, and running one of them twice would inflate the
            # apparent number of repeats while adding nothing. Deduplicated
            # per seed, because the seed also fixes the context pool.
            fingerprint = (cfg["seed"], cfg["k"], cfg["placement"],
                           tuple(query.shot_rows.tolist()))
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            shot_log.append({
                "system_id": sid, **cfg,
                "n_target_shots": int(query.shot_rows.size),
                "shot_x1": ",".join(
                    f"{v:.4f}" for v in
                    base_table["x1"].to_numpy()[query.shot_rows]
                ),
                "n_context": int(query.base.n_context),
            })
            if args.dry_run:
                done += 1
                continue
            for label, factory in methods:
                for ordering, inst in (("base", query.base), ("swapped", query.swapped)):
                    model = factory(cfg["seed"])
                    # The same three preparation hooks `eval.runner` calls
                    # before fitting. They are not optional: UNIFAC refuses to
                    # predict without its components, and a model reading T and
                    # x1 by position needs the layout, which is 42 features
                    # wide in Framing B rather than 2.
                    model.set_target_shots(int(inst.meta.get("n_target_shots", 0)))
                    model.set_feature_layout(
                        int(inst.meta.get("t_index", 0)),
                        int(inst.meta.get("x_index", 1)),
                    )
                    model.set_system(inst.meta.get("comp1", ""),
                                     inst.meta.get("comp2", ""))
                    model.fit(inst.X_ctx, inst.y_ctx)
                    mean = model.predict_dist(inst.X_qry).mean
                    rows.extend(
                        {
                            "method": label, "system_id": sid, "ordering": ordering,
                            **cfg,
                            "x1": float(query.x1[i]), "T_K": float(query.T_K[i]),
                            "ln_gamma": float(mean[i]),
                        }
                        for i in range(query.x1.size)
                    )
                done += 1
        elapsed = time.time() - started
        print(f"  {sid[-28:]:28s} {done:6d} configs  {duplicates:5d} dup  "
              f"{elapsed / 60:6.1f} min")

    out_dir.mkdir(parents=True, exist_ok=True)
    shots_frame = pd.DataFrame(shot_log)
    shots_frame.to_csv(out_dir / "shots.csv", index=False)
    # The plan is a committed artifact -- a reader needs it to check that the
    # placements place what they claim and that the draws are not mostly
    # repeats, and `results/` is not in git.
    #
    # **Written only on a dry run.** A real run produces the same table, but a
    # real run happens on the cluster, and writing into a tracked `reports/`
    # path there leaves the clone with a local modification that blocks the
    # next `git pull`. It did exactly that. The dry run is also where the plan
    # belongs: it is what the run is *going* to do.
    if args.dry_run:
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        # Named after the run. An unnamed `s4_plan.csv` was silently
        # overwritten by a two-system wiring check, and the committed artifact
        # then disagreed with the log quoting it.
        _plan_table(shots_frame, methods, configurations, task, duplicates).to_csv(
            TABLE_DIR / f"s4_plan_{run_name}.csv", index=False
        )
    # `Config` is a Mapping, not a dict, and `default=str` quietly turned the
    # whole object into one JSON *string* -- which made the saved config
    # unreadable and crashed the scorer's missing-method check. Unwrap it.
    (out_dir / "config.json").write_text(
        json.dumps(_plain(config), indent=2, default=str) + "\n"
    )
    if args.dry_run:
        print(f"\nDRY RUN: {done:,} distinct configurations built, no model called.")
        print(f"  {duplicates:,} dropped as duplicate shot sets within a seed")
        print(f"shots -> {(out_dir / 'shots.csv').relative_to(REPO_ROOT)}")
        print(f"plan  -> reports/tables/process/s4_plan_{run_name}.csv")
        return
    frame = pd.DataFrame(rows)
    # **Named after the methods this task ran.** The array job runs one method
    # per task, all sharing a run name, so a single `grids.parquet` meant seven
    # tasks overwriting one file and only the last finisher surviving -- which
    # is what happened on the first submission: six of seven methods were lost
    # silently, every task reporting COMPLETED. It is the same mistake the
    # first S3.4 eval made, and the warning was in this script's sbatch header
    # without the fix being in the script.
    stem = "grids_" + "-".join(label for label, _ in methods)
    path = out_dir / f"{stem}.parquet"
    frame.to_parquet(path, index=False)
    print(f"\n{len(frame):,} grid rows -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
