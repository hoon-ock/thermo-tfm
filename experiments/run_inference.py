"""Run every method on every task, split and seed; write predictions to disk."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from thermotfm import schema
from thermotfm.archive.cross_prior import cross_prior_losses, crossover_holds, summarise
from thermotfm.archive.prior_difficulty import prior_difficulty
from thermotfm.config import REPO_ROOT, Config, load_config, run_is_current
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.eval.curve_sweep import run_curve_sweep
from thermotfm.eval.runner import Method, run_consistency, run_predictions, write_results
from thermotfm.models.registry import build_method
from thermotfm.tasks.dense_grid import DenseGridTask
from thermotfm.tasks.registry import build_tasks
from thermotfm.train.build import build_prior
from thermotfm.train.priors import TableSpec

RESULTS = REPO_ROOT / "results" / "eval"
PRETRAIN_DIR = REPO_ROOT / "results" / "pretrain"


def _spec_from_pretrain_config(name: str) -> TableSpec:
    return TableSpec.from_mapping(
        load_config(REPO_ROOT / f"configs/pretrain/{name}.yaml").table_spec.to_dict()
    )


def _table_spec_for(block) -> TableSpec:
    """The table shape the arms in `block` actually pretrained with."""
    override = block.get("table_spec_config") if hasattr(block, "get") else None
    if override:
        return _spec_from_pretrain_config(str(override))

    specs = {run_name: _spec_from_pretrain_config(run_name)
             for run_name in dict(block.arms).values()}
    widths = {s.n_features for s in specs.values()}
    if len(widths) != 1:
        detail = ", ".join(f"{k}: {v.n_features}" for k, v in sorted(specs.items()))
        raise ValueError(
            "cross_prior arms disagree about table width, so one of them would "
            f"be scored on tables it never saw ({detail}). Split the matrix."
        )
    return next(iter(specs.values()))


def run_cross_prior(cfg, seeds: list[int]) -> dict:
    """Each checkpoint on both priors: does the specialisation crossover hold?"""
    block = cfg.cross_prior
    if block is None:
        # A config with no toy-TFM arms has nothing to say here -- the
        # diagnostic is a property of the two priors, not of the split.
        return {}
    checkpoints = {}
    for arm_label, run_name in block.arms.items():
        paths = [
            PRETRAIN_DIR / f"{run_name}_seed{seed}" / "model.pt"
            for seed in seeds
            if (PRETRAIN_DIR / f"{run_name}_seed{seed}" / "model.pt").exists()
        ]
        if paths:
            checkpoints[arm_label] = paths
    if len(checkpoints) < 2:
        return {"skipped": "fewer than two pretrained arms found"}

    records = cross_prior_losses(
        checkpoints,
        dict(block.priors),
        _table_spec_for(block),
        batch_size=block.batch_size,
        n_batches=block.n_batches,
        seed=block.seed,
        device=block.get("device", "cpu"),
    )
    summary = summarise(records)
    return {
        "records": records,
        "summary": summary,
        "crossover_holds": crossover_holds(summary),
        "note": (
            "Losses are comparable across arms WITHIN an evaluation prior only; "
            "different priors have different intrinsic entropy."
        ),
    }


def run_prior_difficulty(cfg) -> list[dict]:
    """GP reference error on each prior's tables -- the fairness diagnostic."""
    block = cfg.prior_difficulty
    if block is None:
        return []
    # No arms to derive the shape from, so this one names its config.
    table_spec = _spec_from_pretrain_config(
        str(block.get("table_spec_config", "_base"))
    )
    out = []
    for prior_path in block.priors:
        prior_cfg = load_config(REPO_ROOT / prior_path).to_dict()
        loader = build_prior(
            prior_cfg,
            table_spec,
            batch_size=8,
            num_steps=max(1, block.n_tables // 8 + 1),
            seed=block.seed,
            device="cpu",
        )
        result = prior_difficulty(
            loader, n_tables=block.n_tables, context_frac=block.context_frac
        )
        result["prior_config"] = prior_path
        out.append(result)
    return out


#: Method types whose weights `--model-path` may replace. Only the frozen
#: TabICL wrapper takes a `model_path`; the others load fixed released
#: weights or have none.
MODEL_PATH_TYPES = ("tabicl",)


def _rungs(context: dict) -> list[int]:
    """``cross_system_context.k`` as a list, however the config spells it."""
    k = context.get("k", 0)
    return [int(k)] if isinstance(k, (int, float)) else [int(v) for v in k]


def _cross_system_task(context: dict, k: int):
    from thermotfm.tasks.cross_system import CrossSystemTask

    return CrossSystemTask(**{**context, "k": k})


def _with_device(cfg, device: str):
    """Move every method that takes a device onto `device`.

    One config then serves a laptop and a GPU node, and the choice lands in the
    resolved config rather than in a shell variable nobody saved. Methods with
    no device -- UNIFAC, the NRTL fit, XGBoost, the constant -- are untouched:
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
    if args.context_k is not None:
        cfg = cfg.merged({"cross_system_context": {"k": int(args.context_k)}})
    if args.curve_systems is not None:
        cfg = cfg.merged({"dense_grid": {"n_curve_systems": int(args.curve_systems)}})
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
    parser.add_argument("--config", default="configs/eval/s14_toy_synth.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-systems", type=int, default=None, help="override the system cap")
    parser.add_argument("--skip-consistency", action="store_true")
    parser.add_argument(
        "--model-path",
        default=None,
        help="checkpoint for the `tabicl` methods in the config. the continued-pretraining run produces one "
             "set of weights per (arm, seed) on the cluster, so the path cannot be "
             "static in a config file.",
    )
    parser.add_argument(
        "--device", default=None,
        help="move every method that takes one onto this device, e.g. `cuda` "
             "on a GPU node. Overrides what the config says; the resolved "
             "config records what was used.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="override the config's split list. the out-of-distribution study scores one config across "
             "twelve synthetic splits; serially that is a day in one job, so "
             "the array picks the split and --run-name keeps the outputs apart.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="override the config's run_name, which is the output directory. "
             "Required whenever an array runs several tasks against one config: "
             "the continued-pretraining run's first eval ran three seeds concurrently against a config "
             "with a fixed run_name and they overwrote each other, leaving one "
             "seed where there should have been three.",
    )
    parser.add_argument(
        "--context-k",
        type=int,
        default=None,
        help="override `cross_system_context.k`. The consistency grid takes k "
             "from that block rather than from `tasks`, so a k ladder over the "
             "dense grid would otherwise need one near-identical config per "
             "rung. the consistency-against-k run varies it from the array instead.",
    )
    parser.add_argument(
        "--n-context",
        type=int,
        default=None,
        help="override `n_context` on every cross_system task. The context "
             "size has never been swept -- `DEFAULT_N_CONTEXT` is 1,000 "
             "because TabPFN warns above that on CPU, not because anything "
             "measured it -- and the task name does not carry it, so each "
             "point of a sweep needs its own --run-name.",
    )
    parser.add_argument(
        "--curve-systems",
        type=int,
        default=None,
        help="override `dense_grid.n_curve_systems`, how many systems keep "
             "their full predicted curves. Retention only -- the curves are "
             "computed either way -- so raising it costs nothing but disk and "
             "is what lets the bubble-point step read a bubble point off more than 8 systems.",
    )
    parser.add_argument(
        "--check-current", action="store_true",
        help="do not run: exit 0 if the output directory already holds a run "
             "produced by this exact config, 3 if it does not. 'Does "
             "config.json exist' is the wrong question -- a cell finished "
             "before a field changed would be skipped and keep what it wrote "
             "then. Eight D1 cells were skipped that way after a curve axis "
             "was added, each reporting success with no curve on disk.",
    )
    args = parser.parse_args()

    cfg, run_name = _resolve(args)
    if args.check_current:
        # Before any model is constructed: the question is about configs.
        current, reason = run_is_current(RESULTS / run_name, cfg.to_dict())
        print(f"{run_name}: {reason}")
        raise SystemExit(0 if current else 3)
    split_override = args.splits if args.splits else None
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)
    max_systems = args.max_systems if args.max_systems is not None else cfg.get("max_systems")
    max_consistency = (
        args.max_systems if args.max_systems is not None else cfg.get("max_systems_consistency")
    )

    methods = [Method(*build_method(dict(m))) for m in cfg.methods]
    tasks = build_tasks([dict(t) for t in cfg.tasks])
    splits = split_override if split_override is not None else list(cfg.splits)

    print(f"the evaluation [{run_name}]: {len(methods)} methods x {len(tasks)} "
          f"tasks x {len(splits)} splits x {len(seeds)} seeds")

    t0 = time.time()
    print("\n-- predictions")
    unavailable: list[dict] = []
    predictions = run_predictions(
        methods, tasks, splits, seeds, max_systems=max_systems,
        unavailable_out=unavailable,
    )

    import pandas as pd

    if args.skip_consistency or cfg.dense_grid is None:
        # A null dense_grid means the split has no composition curve to score:
        consistency = curves = pd.DataFrame()
    else:
        print("\n-- consistency (dense grid)")
        grid_cfg = cfg.dense_grid.to_dict()
        # Retention knobs belong to `run_consistency`, not to the task that
        # builds the grid, so they come out before the task is constructed.
        consistency_kwargs = {
            k: grid_cfg.pop(k)
            for k in ("n_curve_systems", "curve_seed", "shot_x_range")
            if k in grid_cfg
        }
        # The axes to sweep. A list, like `k`, so one run carries both and the
        # column says which -- D3 has a curve on each.
        axes = grid_cfg.pop("axis", None)
        axes = ["x"] if axes is None else (
            [axes] if isinstance(axes, str) else [str(a) for a in axes])
        if consistency_kwargs.get("shot_x_range") is not None:
            # YAML gives a list; the task compares against a 2-tuple.
            lo, hi = consistency_kwargs["shot_x_range"]
            consistency_kwargs["shot_x_range"] = (float(lo), float(hi))
        # A cross-system context *is* descriptor columns, so the grid has to
        # featurize the same way. This used to be the separate `framing_b`
        # flag, and a config that supplied a context without setting it built
        # a 42-column context against a 2-column query: at k = 0 nothing is
        # concatenated, so nothing raised, and a method that ignores its
        # features reported success. Deriving it removes the way to be wrong.
        context = dict(cfg.to_dict().get("cross_system_context") or {})
        framing_b = grid_cfg.pop("framing_b", None)
        if context and framing_b is False:
            raise SystemExit(
                "framing_b: false with a cross_system_context: the context "
                "carries descriptors, so the grid cannot featurize without "
                "them. Drop one of the two."
            )
        if context:
            from thermotfm.tasks.featurize import CrossSystemFeaturizer

            grid_cfg["featurizer"] = CrossSystemFeaturizer()
        # `cross_system_context.k` may be a list. The grid builds one task per
        # rung, so a run used to mean one k and the rung lived in the run name
        # -- which is why the curve analyses parsed names to recover it. Here
        # the rungs are looped and `k` becomes a column, so one run carries the
        # whole ladder and the artifact describes itself.
        # Which path the grid takes is a property of the data, not a knob.
        # The paired path conditions each system twice -- on it and on its
        # component-swapped twin -- because the coupling metrics need both
        # activity coefficients on one grid. A split with no twins cannot take
        # it: every system would be dropped at the lookup. So D2 is scored and
        # D1/D3 are drawn, and neither config has to say so.
        paired = any(
            load_split(name)[schema.SYSTEM_ID].str.endswith("_swapped").any()
            for name in splits
        )
        rungs = _rungs(context)
        scores, curve_frames = [], []
        for k in rungs:
            cross = _cross_system_task(context, k) if framing_b or not paired else None
            for axis in axes:
                if len(rungs) > 1 or len(axes) > 1:
                    print(f"\n== dense grid, k = {k}, {axis} axis ==")
                if paired:
                    if axis != "x":
                        raise SystemExit(
                            f"dense_grid.axis: {axis} with a split that has "
                            "component-swapped twins: the paired path sweeps "
                            "composition, and its metrics are defined on that "
                            "axis only."
                        )
                    s, c = run_consistency(
                        methods, splits, seeds,
                        task=DenseGridTask(**grid_cfg),
                        max_systems=max_consistency,
                        cross_system=cross,
                        **consistency_kwargs,
                    )
                else:
                    s = pd.DataFrame()
                    c = run_curve_sweep(
                        methods, splits, seeds,
                        task=DenseGridTask(**grid_cfg),
                        cross_system=cross, axis=axis,
                        n_curve_systems=consistency_kwargs.get(
                            "n_curve_systems", 6),
                    )
                for frame in (s, c):
                    if len(frame) and "k" not in frame:
                        frame["k"] = k
                scores.append(s)
                curve_frames.append(c)
        consistency = pd.concat(scores, ignore_index=True)
        curves = pd.concat(curve_frames, ignore_index=True)

    print("\n-- prior difficulty diagnostic")
    difficulty = run_prior_difficulty(cfg)
    for row in difficulty:
        print(
            f" {row['prior']:8s} GP held-out MAE {row['gp_mae_mean']:.4f} "
            f"(median {row['gp_mae_median']:.4f}) on z-scored targets, n={row['n_tables']}"
        )

    print("\n-- cross-prior specialisation diagnostic")
    cross = run_cross_prior(cfg, seeds)
    if "summary" in cross:
        for arm, priors in sorted(cross["summary"].items()):
            cells = " ".join(
                f"{p}: {s['mean']:.4f}+/-{s['std']:.4f}" for p, s in sorted(priors.items())
            )
            print(f" {arm:16s} {cells}")
        print(f" crossover holds (each arm wins on its own prior): {cross['crossover_holds']}")
    else:
        print(f" skipped: {cross.get('skipped')}")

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
            "max_systems_consistency": max_consistency,
            "elapsed_seconds": time.time() - t0,
        }
    )
    write_results(out_dir, predictions, consistency, resolved, curves=curves)
    (out_dir / "prior_difficulty.json").write_text(json.dumps(difficulty, indent=2))
    (out_dir / "cross_prior.json").write_text(json.dumps(cross, indent=2, default=str))
    # Cells a method could not serve. Written always, even when empty, so its
    # absence never has to be interpreted.
    pd.DataFrame(unavailable).to_csv(out_dir / "unavailable.csv", index=False)

    print(f"\nwrote {len(predictions):,} prediction rows, {len(consistency):,} "
          f"consistency rows and {len(unavailable):,} unavailable cells to "
          f"{out_dir.relative_to(REPO_ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
