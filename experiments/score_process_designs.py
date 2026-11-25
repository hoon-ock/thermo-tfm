"""Step 4b: refit, design and score, from the saved grids alone.

    python experiments/score_process_designs.py --run process_s4

Memo section 6b step 4, second half. Reads the activity-coefficient grids
`predict_process_curves.py` wrote and **calls no model**: every path from here
to a stage count is a fit, a bubble-point solve and a McCabe-Thiele
construction, so the tables below regenerate from disk, which is what CLAUDE.md
requires of every number in a log.

Four paths per method, and the pairs that matter:

* ``unifac`` versus ``nrtl_k`` is current practice with and without
  measurements -- practice is the better of the two at each rung, as S3.6
  defined it.
* ``tfm_refit`` versus ``tfm_direct`` is what thermodynamic inconsistency costs
  **at the design level**. NRTL is consistent at any parameters, so the refit
  projects the violation out; the direct path keeps it. No property-level
  metric in this project could price that.

Writes `reports/tables/process/s4_designs_<run>.csv`, one row per method, path,
system and configuration. The run name is in the filename because more than one
run exists -- the Tier A set, the full set, and any wiring check -- and a shared
filename lets a small run silently overwrite a large one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.process import bubble, isobar, nrtl_refit, paths, spec

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"
RESULT_ROOT = REPO_ROOT / "results" / "process"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

CONFIG_KEYS = ["k", "placement", "seed", "draw"]

#: Default worker count. Two cores are left for the rest of the machine, and
#: the work is one independent column design after another, so it scales until
#: it runs out of cores.
DEFAULT_JOBS = max(1, min(6, (os.cpu_count() or 2) - 2))


def _checkpoint_path(designs_dir, index: int, system_id: str):
    """One file per system. Its name has to survive a filesystem.

    A D2 ``system_id`` carries ``::`` and ``|``, so it is hashed rather than
    used directly; the readable index keeps the directory sortable and the id
    itself is a column inside the file.
    """
    digest = hashlib.sha1(system_id.encode()).hexdigest()[:10]
    return designs_dir / f"{index:03d}_{digest}.csv"


def _score_one_system(payload: dict) -> str:
    """Score every configuration of one system and write its checkpoint.

    Runs in a worker process, so it returns a short status string rather than
    a frame -- the rows go straight to disk. **That is the point**: a three-hour
    run that writes only at the end loses everything to one interruption, and
    this one is resumable to the last completed system.
    """
    path = payload["path"]
    rows = _score_system(
        payload["record"], payload["series"], payload["grids"], payload["shots"]
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return f"{payload['label']}  {len(frame)} rows"


def _spec_for(record: dict) -> spec.SeparationSpec:
    return spec.separation_spec(
        light_key=int(record["light_key"]),
        x_azeotrope_comp1=record["x_azeotrope_comp1"],
    )


def _nrtl_k_path(
    record: dict, series: dict, shot_rows: np.ndarray, problem: spec.SeparationSpec
) -> paths.PathResult:
    """Current practice with measurements: NRTL fitted to the k points.

    At ``k = 0`` there is nothing to fit, and at ``k = 1`` or ``2`` the fit has
    one or zero degrees of freedom -- which is not a defect of the baseline but
    the reason practice is defined as the *better* of this and UNIFAC at each
    rung. S3.6 measured the same pathology at k = 2 on D2, where a two-parameter
    NRTL on two points reached the accuracy of predicting a constant.
    """
    if shot_rows.size == 0:
        return paths.PathResult("nrtl_k", None, 0, float("nan"), "no_measurements")
    try:
        fit = nrtl_refit.fit_nrtl(
            series["x1"][shot_rows], series["T_K"][shot_rows],
            series["ln_gamma1"][shot_rows], series["ln_gamma2"][shot_rows],
        )
    except ValueError as error:
        return paths.PathResult("nrtl_k", None, 0, float("nan"), str(error)[:60])
    result = paths.design_path(
        "nrtl_k",
        gamma=bubble.nrtl_gamma_model(fit.params),
        cas1=record["cas1"], cas2=record["cas2"], P_Pa=record["P_Pa"],
        problem=problem, light_key=int(record["light_key"]),
    )
    return paths.PathResult(
        "nrtl_k", result.design, result.n_curve_failed, fit.rmse, result.reason
    )


def _score_system(record: dict, series: dict, here: pd.DataFrame,
                  shot_log: pd.DataFrame) -> list[dict]:
    """Every configuration of one system, scored against its reference."""
    sid = record["system_id"]
    problem = _spec_for(record)
    ref_row = paths.reference_curve_design(record)
    out: list[dict] = []

    for cfg, cfg_grid in here.groupby(CONFIG_KEYS, sort=True):
        cfg = dict(zip(CONFIG_KEYS, cfg, strict=True))
        match = shot_log[
            (shot_log["k"] == cfg["k"])
            & (shot_log["placement"] == cfg["placement"])
            & (shot_log["seed"] == cfg["seed"])
            & (shot_log["draw"] == cfg["draw"])
        ]
        shot_x1 = (
            [float(v) for v in str(match["shot_x1"].iloc[0]).split(",") if v]
            if len(match) and isinstance(match["shot_x1"].iloc[0], str) else []
        )
        shot_rows = np.array(
            [int(np.argmin(np.abs(series["x1"] - v))) for v in shot_x1], dtype=int
        )

        common = {"system_id": sid, "comp1_name": record["comp1_name"],
                  "comp2_name": record["comp2_name"], "tier_a": record["tier_a"],
                  "azeotropic": record["azeotropic"], **cfg,
                  "n_target_shots": int(shot_rows.size)}

        out.append({**common, "method": "practice",
                    **paths.score_against_reference(
                        _nrtl_k_path(record, series, shot_rows, problem), ref_row)})

        for method, method_grid in cfg_grid.groupby("method", sort=True):
            wide = method_grid.pivot_table(
                index=["x1", "T_K"], columns="ordering", values="ln_gamma"
            )
            if "base" not in wide or "swapped" not in wide:
                continue
            x1 = wide.index.get_level_values("x1").to_numpy()
            T_K = wide.index.get_level_values("T_K").to_numpy()
            g1 = wide["base"].to_numpy()
            g2 = wide["swapped"].to_numpy()

            try:
                direct = paths.design_path(
                    "tfm_direct", gamma=paths.gamma_from_grid(x1, T_K, g1, g2),
                    cas1=record["cas1"], cas2=record["cas2"],
                    P_Pa=record["P_Pa"], problem=problem,
                    light_key=int(record["light_key"]),
                )
            except ValueError as error:
                direct = paths.PathResult(
                    "tfm_direct", None, 0, float("nan"), str(error)[:60])
            out.append({**common, "method": method,
                        **paths.score_against_reference(direct, ref_row)})

            try:
                fit = paths.refit_grid_to_nrtl(
                    x1, T_K, g1, g2, T_window=direct.T_window
                )
                refit = paths.design_path(
                    "tfm_refit", gamma=bubble.nrtl_gamma_model(fit.params),
                    cas1=record["cas1"], cas2=record["cas2"],
                    P_Pa=record["P_Pa"], problem=problem,
                    light_key=int(record["light_key"]),
                )
                rmse = fit.rmse
            except ValueError as error:
                refit = paths.PathResult(
                    "tfm_refit", None, 0, float("nan"), str(error)[:60])
                rmse = float("nan")
            out.append({**common, "method": method,
                        **paths.score_against_reference(refit, ref_row),
                        "refit_rmse": rmse})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4")
    parser.add_argument("--limit-systems", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                        help="worker processes; the systems are independent")
    parser.add_argument("--overwrite", action="store_true",
                        help="rescore systems that already have a checkpoint")
    args = parser.parse_args()

    run_dir = RESULT_ROOT / args.run
    # One file per method: the array job runs them as separate tasks. Globbed
    # rather than assumed, and the methods found are printed, so a task that
    # died shows up as a missing method instead of a quietly smaller table.
    grid_paths = sorted(run_dir.glob("grids_*.parquet"))
    legacy = run_dir / "grids.parquet"
    if legacy.exists():
        grid_paths.append(legacy)
    if not grid_paths:
        raise SystemExit(
            f"no grids_*.parquet in {run_dir.relative_to(REPO_ROOT)}. "
            "Run step 4a first:\n"
            f"  sbatch scripts/process_s4_predict.sbatch   (cluster)"
        )

    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    reference = {
        d["system_id"]: d for d in json.loads(REFERENCE_PATH.read_text())["designs"]
    }
    grids = pd.concat([pd.read_parquet(p) for p in grid_paths], ignore_index=True)
    found = sorted(grids["method"].unique())
    print(f"{len(grid_paths)} grid file(s), {len(grids):,} rows, "
          f"methods: {found}")
    # A reporting nicety must not be able to stop the scoring. An early run
    # wrote `config.json` as a quoted string rather than an object, and this
    # check took the whole job down on an AttributeError after it had already
    # read 14.8 million rows.
    try:
        expected = json.loads((run_dir / "config.json").read_text())["methods"]
        missing = [
            m["name"] for m in expected
            if isinstance(m, dict) and m.get("name") not in set(found)
        ]
    except Exception as error:
        print(f"  (could not read the run's method list: {type(error).__name__})")
        missing = []
    if missing:
        print(f"  WARNING missing from the run: {missing}")
    shot_log = pd.read_csv(run_dir / "shots.csv")

    table = d2.load()
    base_all = table[~table["system_id"].str.endswith("_swapped")]
    series_of: dict[str, dict] = {}
    for sid in grids["system_id"].unique():
        rows_of = base_all[base_all["system_id"] == sid].reset_index(drop=True)
        found = isobar.select_isobar(rows_of)
        assert found is not None, sid
        idx = found.rows
        series_of[sid] = {
            "rows": idx,
            "x1": rows_of["x1"].to_numpy()[idx],
            "T_K": rows_of["T_K"].to_numpy()[idx],
            "ln_gamma1": rows_of["ln_gamma1"].to_numpy()[idx],
            "ln_gamma2": rows_of["ln_gamma2"].to_numpy()[idx],
        }

    systems = sorted(grids["system_id"].unique())
    if args.limit_systems:
        systems = systems[: args.limit_systems]

    designs_dir = run_dir / "designs"
    designs_dir.mkdir(parents=True, exist_ok=True)

    work = []
    for index, sid in enumerate(systems):
        path = _checkpoint_path(designs_dir, index, sid)
        if path.exists() and not args.overwrite:
            continue
        here = grids[grids["system_id"] == sid]
        work.append({
            "path": path,
            "label": sid[-26:],
            "record": {**selection[sid], **reference[sid]},
            "series": series_of[sid],
            "grids": here,
            "shots": shot_log[shot_log["system_id"] == sid],
        })

    done_already = len(systems) - len(work)
    if done_already:
        print(f"  resuming: {done_already} system(s) already checkpointed")
    print(f"  scoring {len(work)} system(s) on {args.jobs} worker(s)")

    started = time.time()
    if work:
        if args.jobs == 1:
            for n_done, payload in enumerate(work, 1):
                print(f"  {n_done:3d}/{len(work)}  {_score_one_system(payload)}  "
                      f"{(time.time() - started) / 60:5.1f} min")
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                futures = {pool.submit(_score_one_system, p): p for p in work}
                for n_done, future in enumerate(as_completed(futures), 1):
                    print(f"  {n_done:3d}/{len(work)}  {future.result()}  "
                          f"{(time.time() - started) / 60:5.1f} min")

    parts = []
    for index, sid in enumerate(systems):
        path = _checkpoint_path(designs_dir, index, sid)
        if path.exists():
            parts.append(pd.read_csv(path))
    out = pd.concat(parts, ignore_index=True).to_dict("records") if parts else []

    designs = pd.DataFrame(out)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLE_DIR / f"s4_designs_{args.run}.csv"
    designs.to_csv(out_path, index=False)
    print(f"\n{len(designs):,} rows -> {out_path.relative_to(REPO_ROOT)}")
    print(f"\nheadline tables:  python experiments/report_process_designs.py "
          f"--run {args.run}")


if __name__ == "__main__":
    main()
