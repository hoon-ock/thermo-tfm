"""S1.4 step 2: run every method on every task, split and seed.

    python experiments/s14_eval.py --config configs/eval/s14_toy_synth.yaml

Writes ``results/eval/<run_name>/`` containing ``predictions.parquet``,
``consistency.parquet``, ``prior_difficulty.json`` and the resolved
``config.json``. It computes **no summaries** -- ``experiments/s17_report.py``
regenerates every table and figure from these files alone, so a reported
number can always be traced back to the prediction behind it.

Requires the S1.3 checkpoints:

    python experiments/s13_pretrain.py --config configs/pretrain/toy_thermo.yaml
    python experiments/s13_pretrain.py --config configs/pretrain/toy_general.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from thermotfm.config import REPO_ROOT, Config, load_config
from thermotfm.eval.cross_prior import cross_prior_losses, crossover_holds, summarise
from thermotfm.eval.prior_difficulty import prior_difficulty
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
    """The table shape the arms in `block` actually pretrained with.

    Derived from the arms' own pretrain configs rather than pinned to one file.
    The old version hardcoded `_base.yaml` (Framing A, 2 features), so the
    42-feature Framing B arms could not be evaluated at all -- which is why
    S3.3 shipped with `cross_prior: null` and the diagnostic went unused on
    every arm it was built for.

    A mismatch between the evaluation shape and the training shape produces a
    finite, meaningless loss rather than an error, so the arms are required to
    agree and a mixed Framing A/B matrix raises instead of returning numbers.
    `table_spec_config` overrides, for a caller with no arms to ask.
    """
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


def _with_model_path(cfg, model_path: str):
    """Point the config's `tabicl` methods at a specific checkpoint.

    Applied before the config is resolved and written beside the results, so
    `config.json` records which weights produced the numbers.

    **Refuses when it matches nothing.** If the override quietly applied to
    no method, `tabicl` would fall back to the *released* checkpoint and the
    run would finish, look healthy, and report the baseline under a label
    saying it was the continued-pretrained model. That is the one failure
    here that produces a wrong number instead of no number.
    """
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval/s14_toy_synth.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-systems", type=int, default=None, help="override the system cap")
    parser.add_argument("--skip-consistency", action="store_true")
    parser.add_argument(
        "--model-path",
        default=None,
        help="checkpoint for the `tabicl` methods in the config. S3.4 produces one "
             "set of weights per (arm, seed) on the cluster, so the path cannot be "
             "static in a config file.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="override the config's split list. S3.5 scores one config across "
             "twelve synthetic splits; serially that is a day in one job, so "
             "the array picks the split and --run-name keeps the outputs apart.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="override the config's run_name, which is the output directory. "
             "Required whenever an array runs several tasks against one config: "
             "S3.4's first eval ran three seeds concurrently against a config "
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
             "rung. S3.6b varies it from the array instead.",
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
             "is what lets S3.6c read a bubble point off more than 8 systems.",
    )
    args = parser.parse_args()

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
    run_name = args.run_name if args.run_name is not None else cfg.run_name
    split_override = args.splits if args.splits else None
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)
    max_systems = args.max_systems if args.max_systems is not None else cfg.get("max_systems")
    max_consistency = (
        args.max_systems if args.max_systems is not None else cfg.get("max_systems_consistency")
    )

    methods = [Method(*build_method(dict(m))) for m in cfg.methods]
    tasks = build_tasks([dict(t) for t in cfg.tasks])
    splits = split_override if split_override is not None else list(cfg.splits)

    print(f"S1.4 evaluation [{run_name}]: {len(methods)} methods x {len(tasks)} "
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
        # the consistency metrics need both activity coefficients on a dense
        # grid, which D1 and D3 do not have (they sit at x1 -> 0). Skipping is
        # correct there; pretending otherwise would report zeros as passes.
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
        if consistency_kwargs.get("shot_x_range") is not None:
            # YAML gives a list; the task compares against a 2-tuple.
            lo, hi = consistency_kwargs["shot_x_range"]
            consistency_kwargs["shot_x_range"] = (float(lo), float(hi))
        # `framing_b: true` runs the consistency grid with descriptor columns
        # and a cross-system context, which is what makes the question fair --
        # S2.1 measured the violations on Framing A's worst case.
        cross = None
        if grid_cfg.pop("framing_b", False):
            from thermotfm.tasks.cross_system import CrossSystemTask
            from thermotfm.tasks.featurize import FramingBFeaturizer

            grid_cfg["featurizer"] = FramingBFeaturizer()
            cross = CrossSystemTask(**(cfg.to_dict().get("cross_system_context") or {}))
        consistency, curves = run_consistency(
            methods,
            splits,
            seeds,
            task=DenseGridTask(**grid_cfg),
            max_systems=max_consistency,
            cross_system=cross,
            **consistency_kwargs,
        )

    print("\n-- prior difficulty diagnostic")
    difficulty = run_prior_difficulty(cfg)
    for row in difficulty:
        print(
            f"  {row['prior']:8s} GP held-out MAE {row['gp_mae_mean']:.4f} "
            f"(median {row['gp_mae_median']:.4f}) on z-scored targets, n={row['n_tables']}"
        )

    print("\n-- cross-prior specialisation diagnostic")
    cross = run_cross_prior(cfg, seeds)
    if "summary" in cross:
        for arm, priors in sorted(cross["summary"].items()):
            cells = "  ".join(
                f"{p}: {s['mean']:.4f}+/-{s['std']:.4f}" for p, s in sorted(priors.items())
            )
            print(f"  {arm:16s} {cells}")
        print(f"  crossover holds (each arm wins on its own prior): {cross['crossover_holds']}")
    else:
        print(f"  skipped: {cross.get('skipped')}")

    out_dir = RESULTS / run_name
    resolved = cfg.to_dict()
    resolved.update(
        {
            "run_name": run_name,
            "splits": splits,
            # What each task *resolved to*, not only what the config asked for.
            # A condition-extrapolation task's cutoff is computed from the
            # training frame, so without this the only record of where the
            # context ended is the config's quantile -- and recovering the
            # kelvin value afterwards means replaying the partition. Same
            # lesson as S3.4's `_slice_*.json`, which stored a config path and
            # not the config.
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
