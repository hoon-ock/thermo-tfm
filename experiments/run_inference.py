"""Run every method on every task, split and seed; write predictions to disk."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from thermotfm.config import REPO_ROOT, Config, load_config, run_is_current
from thermotfm.eval.runner import Method, run_paired_curves, run_predictions, write_results
from thermotfm.models.registry import build_method
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.tasks.featurize import CrossSystemFeaturizer
from thermotfm.tasks.registry import build_tasks

RESULTS = REPO_ROOT / "results" / "eval"
#: Method types whose weights `--model-path` may replace. Only the frozen
#: TabICL wrapper takes a `model_path`; the others load fixed released
#: weights or have none.
MODEL_PATH_TYPES = ("tabicl",)


def _rungs(context: dict) -> list[int]:
    """``cross_system_context.k`` as a list, however the config spells it."""
    k = context.get("k", 0)
    return [int(k)] if isinstance(k, (int, float)) else [int(v) for v in k]


def _with_device(cfg, device: str):
    """Move every method that takes a device onto `device`.

    One config then serves a laptop and a GPU node, and the choice lands in the
    resolved config rather than in a shell variable nobody saved. Methods with
    no device -- UNIFAC, the NRTL fit, XGBoost -- are untouched:
    they are arithmetic, and silently handing them a `device` key would make
    the resolved config claim something that was not true of the run.

    **A device is a reproducibility claim, not only a speed one.** Published
    numbers in this project come from CPU because Apple Metal falls back
    silently for unsupported ops; CUDA has not been checked against CPU here.
    Compare a cell both ways before mixing devices within one grid.
    """
    data = cfg.to_dict()
    methods = [dict(m) for m in data.get("methods", [])]
    moved = 0
    for spec in methods:
        if "device" in spec:
            spec["device"] = device
            moved += 1
    if not moved:
        raise SystemExit(
            f"--device {device} was given but no method in "
            f"{cfg.get('run_name', '?')} takes one, so it would have been "
            "ignored."
        )
    data["methods"] = methods
    print(f"--device applied to {moved} method(s): {device}")
    return Config(data)


def _with_model_path(cfg, model_path: str):
    """Point the config's `tabicl` methods at a specific checkpoint."""
    path = Path(model_path)
    if not path.exists():
        raise SystemExit(f"--model-path {path} does not exist")
    data = cfg.to_dict()
    methods = [dict(m) for m in data.get("methods", [])]
    matched = 0
    for spec in methods:
        if str(spec.get("type")) in MODEL_PATH_TYPES:
            spec["model_path"] = str(path)
            matched += 1
    if not matched:
        raise SystemExit(
            f"--model-path was given but no method in {cfg.get('run_name', '?')} has "
            f"type in {list(MODEL_PATH_TYPES)}, so the checkpoint would have been "
            "ignored and the released weights scored instead."
        )
    data["methods"] = methods
    print(f"--model-path applied to {matched} method(s): {path}")
    return Config(data)


def _resolve(args) -> tuple[Config, str]:
    """The config a run will actually use, and its output directory name.

    One definition, because two would diverge: the staleness check compares
    what is on disk against *this*, and a resolution that forgot `--device`
    would call every GPU run stale and re-run it forever.
    """
    cfg = load_config(REPO_ROOT / args.config)
    if args.n_context is not None:
        # Per task, because `tasks` is a list and `_deep_merge` cannot reach
        # into one. Only cross_system tasks have the knob.
        tasks = [
            {**t, "n_context": int(args.n_context)}
            if str(t.get("type", "")).startswith("cross_system") else t
            for t in cfg.tasks
        ]
        cfg = cfg.merged({"tasks": tasks})
        if cfg.to_dict().get("cross_system_context"):
            cfg = cfg.merged(
                {"cross_system_context": {"n_context": int(args.n_context)}}
            )
    if args.model_path is not None:
        cfg = _with_model_path(cfg, args.model_path)
    if args.device is not None:
        cfg = _with_device(cfg, args.device)
    return cfg, (args.run_name if args.run_name is not None else cfg.run_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-systems", type=int, default=None, help="override the system cap")
    parser.add_argument("--skip-curves", action="store_true",
                        help="skip the dense-grid curves and write predictions only")
    parser.add_argument(
        "--model-path",
        default=None,
        help="checkpoint for the `tabicl` methods in the config. Continued "
             "pretraining produces one set of weights per variant on the "
             "cluster, so the path cannot be static in a config file.",
    )
    parser.add_argument(
        "--device", default=None,
        help="move every method that takes one onto this device, e.g. `cuda` "
             "on a GPU node. Overrides what the config says; the resolved "
             "config records what was used.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="override the config's run_name, which is the output directory. "
             "Required whenever an array runs several cells against one config, "
             "or they overwrite each other.",
    )
    parser.add_argument(
        "--n-context",
        type=int,
        default=None,
        help="override `n_context`, the number of context rows drawn from "
             "other mixtures. The task name does not carry it, so each point "
             "of a sweep needs its own --run-name.",
    )
    parser.add_argument(
        "--check-current", action="store_true",
        help="do not run: exit 0 if the output directory already holds a run "
             "produced by this exact config, 3 if it does not. 'Does "
             "config.json exist' is the wrong question -- a cell finished "
             "before a field changed would be skipped and keep what it wrote "
             "then.",
    )
    args = parser.parse_args()

    cfg, run_name = _resolve(args)
    if args.check_current:
        # Before any model is constructed: the question is about configs.
        current, reason = run_is_current(RESULTS / run_name, cfg.to_dict())
        print(f"{run_name}: {reason}")
        raise SystemExit(0 if current else 3)
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)
    max_systems = args.max_systems if args.max_systems is not None else cfg.get("max_systems")
    max_curves = (
        args.max_systems if args.max_systems is not None else cfg.get("max_systems_consistency")
    )

    methods = [Method(*build_method(dict(m))) for m in cfg.methods]
    tasks = build_tasks([dict(t) for t in cfg.tasks])
    splits = list(cfg.splits)

    print(f"the evaluation [{run_name}]: {len(methods)} methods x {len(tasks)} "
          f"tasks x {len(splits)} splits x {len(seeds)} seeds")

    t0 = time.time()
    print("\n-- predictions")
    unavailable: list[dict] = []
    predictions = run_predictions(
        methods, tasks, splits, seeds, max_systems=max_systems,
        unavailable_out=unavailable,
    )

    grid_cfg = cfg.to_dict().get("dense_grid")
    if args.skip_curves or not grid_cfg:
        # No dense grid: the split has no composition curve to predict. Only
        # the binary VLE set has both activity coefficients of a mixture.
        curves = pd.DataFrame()
    else:
        print("\n-- dense-grid curves")
        context = dict(cfg.to_dict().get("cross_system_context") or {})
        if not context:
            raise SystemExit("dense_grid needs a cross_system_context block")
        # The context carries descriptor columns, so the grid has to featurize
        # the same way.
        grid_task = DenseGridTask(**grid_cfg, featurizer=CrossSystemFeaturizer())
        frames = []
        # One task per rung, with `k` as a column, so one run carries the
        # whole ladder and the artifact describes itself.
        for k in _rungs(context):
            print(f"\n== dense grid, k = {k} ==")
            c = run_paired_curves(
                methods, splits, seeds,
                cross_system=CrossSystemTask(**{**context, "k": k}),
                task=grid_task, max_systems=max_curves,
            )
            if len(c):
                c["k"] = k
            frames.append(c)
        curves = pd.concat(frames, ignore_index=True)

    out_dir = RESULTS / run_name
    resolved = cfg.to_dict()
    resolved.update(
        {
            "run_name": run_name,
            "splits": splits,
            # What each task *resolved to*, not only what the config asked for.
            "tasks_resolved": [t.describe() for t in tasks],
            "seeds_run": seeds,
            "max_systems": max_systems,
            "max_systems_consistency": max_curves,
            "elapsed_seconds": time.time() - t0,
        }
    )
    write_results(out_dir, predictions, resolved, curves=curves)
    # Cells a method could not serve. Written always, even when empty, so its
    # absence never has to be interpreted.
    pd.DataFrame(unavailable).to_csv(out_dir / "unavailable.csv", index=False)

    print(f"\nwrote {len(predictions):,} prediction rows, {len(curves):,} "
          f"curve rows and {len(unavailable):,} unavailable cells to "
          f"{out_dir.relative_to(REPO_ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
