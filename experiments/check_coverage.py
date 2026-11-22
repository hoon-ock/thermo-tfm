"""Can the prediction step produce everything the analysis reads?

    python experiments/check_coverage.py

Each analysis family needs particular runs: a dataset, a shot rule, a context
size, a measurement rung, a method, and -- for anything that differentiates or
integrates -- a curve on a named axis. This walks the configs, works out what
they would write, and checks that against what each family consumes.

**It is a check on the configs, not on the results.** It answers "would a
complete run of the prediction step cover this?", so it can be run before any
inference and will not pass merely because a directory exists. Whether the
cells are *on disk* is :func:`thermotfm.reports.grid.available`; whether a
regenerated table still matches what was published is
``check_reproduction.py``.

The requirement list below is the one thing here that is written by hand, so
it is the one thing that can be wrong. Each entry names the family, what it
needs, and which script consumes it -- so a reader can check an entry against
that script rather than against this comment.
"""

from __future__ import annotations

import itertools

import pandas as pd

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.reports.grid import DATASETS, RULES, SIZES, run_name

CONFIG_DIR = REPO_ROOT / "configs" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"

#: What each family consumes, as (family, requirement, consumer).
#:
#: ``kind`` is what has to exist:
#:   ``cell``    a grid cell: dataset x rule x context size
#:   ``rung``    a measurement rung inside a cell's tasks
#:   ``curve``   a predicted curve on an axis, inside a cell's dense grid
#:   ``method``  a method the cell scores
#:   ``run``     a run outside the grid, by config name
REQUIREMENTS = [
    # --- parity -----------------------------------------------------------
    ("parity", "cell", {"dataset": "*", "rule": "spread", "size": "*"},
     "report_learning_curves.py, report_context_size.py"),
    ("parity", "rung", {"dataset": "d1", "rungs": (0, 1, 2, 5)},
     "report_learning_curves.py KS"),
    ("parity", "rung", {"dataset": "d2", "rungs": (0, 1, 2, 5)},
     "report_learning_curves.py KS"),
    ("parity", "rung", {"dataset": "d3", "rungs": (0, 1, 2, 5)},
     "report_learning_curves.py KS"),
    ("parity", "run", {"name": "ood_d2"},
     "report_learning_curves.py one_sided_predictions"),
    ("parity", "run", {"name": "ood_d1"}, "report_learning_curves.py"),
    ("parity", "run", {"name": "ood_d3"}, "report_learning_curves.py"),
    ("parity", "run", {"name": "variant_d2"},
     "report_learning_curves.py VARIANTS"),
    # --- balance ----------------------------------------------------------
    ("balance", "cell", {"dataset": "*", "rule": "*", "size": "*"},
     "report_balance.py SIZES x RULES"),
    ("balance", "method", {"names": ("tabpfn", "tabicl", "causilo", "tabdpt",
                                     "fb_three", "xgboost", "unifac",
                                     "nrtl_fit_target", "constant")},
     "report_balance.py INTRINSIC, FLAT"),
    # --- demo -------------------------------------------------------------
    ("demo", "curve", {"dataset": "d2", "axis": "x", "rule": "spread"},
     "report_consistency.py"),
    ("demo", "curve", {"dataset": "d2", "axis": "x", "rule": "onesided"},
     "report_consistency.py DEMO_RUNS_ONESIDED"),
    ("demo", "curve", {"dataset": "d1", "axis": "T", "rule": "spread"},
     "report_shot_placement.py DEMOS"),
    ("demo", "curve", {"dataset": "d1", "axis": "T", "rule": "onesided"},
     "report_shot_placement.py DEMOS"),
    ("demo", "curve", {"dataset": "d3", "axis": "T", "rule": "spread"},
     "report_shot_placement.py DEMOS"),
    ("demo", "curve", {"dataset": "d3", "axis": "T", "rule": "onesided"},
     "report_shot_placement.py DEMOS"),
    ("demo", "curve", {"dataset": "d3", "axis": "x", "rule": "spread"},
     "report_shot_placement.py DEMOS"),
    ("demo", "curve", {"dataset": "d3", "axis": "x", "rule": "onesided"},
     "report_shot_placement.py DEMOS"),
    # --- gibbs_duhem ------------------------------------------------------
    ("gibbs_duhem", "curve", {"dataset": "d2", "axis": "x", "rule": "spread"},
     "report_gibbs_duhem.py"),
    ("gibbs_duhem", "curve", {"dataset": "d2", "axis": "x", "rule": "onesided"},
     "report_gibbs_duhem.py ONE_SIDED_RUNS"),
    ("gibbs_duhem", "curve", {"dataset": "d2", "axis": "x", "rule": "spread",
                              "rungs": (0, 2, 5)},
     "report_gibbs_duhem.py KS -- the grid's own rungs, not the ladder's"),
    ("gibbs_duhem", "run", {"name": "variant_d2"},
     "report_gibbs_duhem.py PASSES"),
    # --- pxy --------------------------------------------------------------
    ("pxy", "curve", {"dataset": "d2", "axis": "x", "rule": "spread"},
     "report_vle.py PXY_RUNS"),
    ("pxy", "curve", {"dataset": "d2", "axis": "x", "rule": "onesided"},
     "report_vle.py PXY_RUNS_ONESIDED"),
    ("pxy", "cell", {"dataset": "d2", "rule": "spread", "size": "*"},
     "report_vle.py CONTEXT_FAMILY"),
    ("pxy", "run", {"name": "variant_d2"}, "report_vle.py VARIANT_FROM_FAMILY"),
]


def _config(dataset: str, rule: str) -> dict | None:
    path = CONFIG_DIR / f"{dataset}_{rule}.yaml"
    if not path.exists():
        return None
    return load_config(path).to_dict()


def _declared() -> dict[tuple[str, str], dict]:
    """Every grid config, resolved, keyed by (dataset, rule)."""
    out = {}
    for ds, rule in itertools.product(DATASETS, RULES):
        cfg = _config(ds, rule)
        if cfg is not None:
            out[(ds, rule)] = cfg
    return out


def _rungs(cfg: dict) -> set[int]:
    return {int(t["k"]) for t in cfg.get("tasks") or [] if "k" in t}


def _curve_rungs(cfg: dict) -> set[int]:
    """The rungs the *grid* runs, which is its context's k and not `tasks`."""
    ctx = cfg.get("cross_system_context") or {}
    k = ctx.get("k", [])
    return {int(k)} if isinstance(k, (int, float)) else {int(v) for v in k}


def _curve_axes(cfg: dict) -> set[str]:
    grid = cfg.get("dense_grid")
    if not grid:
        return set()
    axis = grid.get("axis", "x")
    return {axis} if isinstance(axis, str) else {str(a) for a in axis}


def _methods(cfg: dict) -> set[str]:
    return {m["name"] for m in cfg.get("methods") or []}


#: Combinations no run can execute. Each is enforced at run time by the code
#: named beside it; checking them here moves the failure from "six cells
#: computed their predictions and then raised" to "before submission".
def impossible(name: str, cfg: dict) -> list[str]:
    """Why this config could not run, or an empty list."""
    bad = []
    grid_cfg = cfg.get("dense_grid")
    ctx = cfg.get("cross_system_context") or {}

    if grid_cfg and ctx.get("shot_rule") == "random":
        bad.append("shot_rule 'random' with a dense_grid: a drawn shot set "
                   "differs between the two conditionings of a pair "
                   "(eval/runner.run_consistency)")
    if grid_cfg and not ctx:
        bad.append("dense_grid with no cross_system_context: the grid would "
                   "condition on the system's own rows, which is not what "
                   "these figures measure")
    if ctx and not grid_cfg:
        bad.append("cross_system_context with no dense_grid: the context "
                   "would be built and never used")
    if ctx and cfg.get("dense_grid") and grid_cfg.get("framing_b") is False:
        bad.append("framing_b: false with a context (run_inference)")

    rungs = _curve_rungs(cfg)
    floor = ctx.get("min_rows")
    if rungs and floor is not None and max(rungs) >= int(floor):
        bad.append(f"grid k up to {max(rungs)} against min_rows {floor}: a "
                   "system cannot supply k shots and still have a query row "
                   "(tasks.CrossSystemTask)")
    for t in cfg.get("tasks") or []:
        if "k" in t and "min_rows" in t and int(t["k"]) >= int(t["min_rows"]):
            bad.append(f"task k={t['k']} against min_rows={t['min_rows']}")

    # The paired path sweeps composition; its metrics are defined there only.
    axes = _curve_axes(cfg) if grid_cfg else set()
    paired = any(sp == "d2_thermoml" for sp in cfg.get("splits") or [])
    if paired and axes - {"x"}:
        bad.append(f"axis {sorted(axes - {'x'})} on a split with "
                   "component-swapped twins (run_inference)")
    if grid_cfg and not paired and "x" in axes and ctx.get("shot_rule") == "onesided" \
            and ctx.get("shot_axis") not in (None, "T", "x"):
        bad.append(f"shot_axis {ctx.get('shot_axis')!r} is not an axis")
    return [f"{name}: {b}" for b in bad]


def check() -> pd.DataFrame:
    declared = _declared()
    rows = []
    for family, kind, need, consumer in REQUIREMENTS:
        detail, ok = "", False

        if kind == "cell":
            wanted = [
                (ds, rule, n)
                for ds in (DATASETS if need["dataset"] == "*" else (need["dataset"],))
                for rule in (RULES if need["rule"] == "*" else (need["rule"],))
                for n in (SIZES if need["size"] == "*" else (need["size"],))
            ]
            absent = [run_name(d, r, n) for d, r, n in wanted
                      if (d, r) not in declared]
            ok = not absent
            detail = (f"{len(wanted)} cells"
                      if ok else f"no config for {len(absent)} cells")

        elif kind == "rung":
            cfg = declared.get((need["dataset"], "spread"))
            have = _rungs(cfg) if cfg else set()
            missing = sorted(set(need["rungs"]) - have)
            ok = cfg is not None and not missing
            detail = (f"k = {sorted(have)}" if ok
                      else f"k {missing} absent; config has {sorted(have)}")

        elif kind == "curve":
            cfg = declared.get((need["dataset"], need["rule"]))
            axes = _curve_axes(cfg) if cfg else set()
            rungs = _curve_rungs(cfg) if cfg else set()
            missing_k = sorted(set(need.get("rungs", ())) - rungs)
            ok = need["axis"] in axes and not missing_k
            if need["axis"] not in axes:
                detail = (f"axis {need['axis']} not drawn; config draws "
                          f"{sorted(axes) or 'nothing'}")
            elif missing_k:
                detail = (f"axis {need['axis']} drawn, but grid rungs "
                          f"{missing_k} absent; it runs {sorted(rungs)}")
            else:
                detail = f"axis {need['axis']}, grid rungs {sorted(rungs)}"

        elif kind == "method":
            have = set.intersection(*(_methods(c) for c in declared.values())) \
                if declared else set()
            missing = sorted(set(need["names"]) - have)
            ok = not missing
            detail = (f"{len(need['names'])} methods in every cell" if ok
                      else f"{missing} missing from at least one cell")

        elif kind == "run":
            path = CONFIG_DIR / f"{need['name']}.yaml"
            ok = path.exists()
            detail = f"configs/eval/{need['name']}.yaml" + ("" if ok else " absent")

        rows.append({"family": family, "kind": kind, "covered": ok,
                     "detail": detail, "consumer": consumer})
    return pd.DataFrame(rows)


def main() -> None:
    # Validity first: a config that cannot run makes its coverage moot.
    broken = []
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        name = path.stem
        if not (name.startswith(("d1_", "d2_", "d3_", "ood_", "variant_"))):
            continue
        broken += impossible(name, load_config(path).to_dict())
    if broken:
        print(f"{len(broken)} config(s) could not run:")
        for b in broken:
            print(f"      {b}")
        print()
    else:
        print(f"ok  {'configs':12s} every pipeline config can run\n")

    table = check()
    for family, sub in table.groupby("family", sort=True):
        n = int(sub["covered"].sum())
        mark = "ok  " if n == len(sub) else "GAP "
        print(f"{mark}{family:12s} {n}/{len(sub)} requirements covered")
        for row in sub[~sub["covered"]].itertuples():
            print(f"      {row.kind:7s} {row.detail}   <- {row.consumer}")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "pipeline_coverage.csv"
    table.to_csv(out, index=False)
    gaps = int((~table["covered"]).sum())
    print(f"\n{len(table) - gaps} of {len(table)} covered -> {out}")
    if broken:
        raise SystemExit(
            f"{len(broken)} config(s) would fail at run time. They raise "
            "*after* computing their predictions, so the cost is paid before "
            "the error appears."
        )
    if gaps:
        raise SystemExit(
            f"{gaps} requirement(s) no config can satisfy. Close them before "
            "the analysis is read as complete."
        )


if __name__ == "__main__":
    main()
