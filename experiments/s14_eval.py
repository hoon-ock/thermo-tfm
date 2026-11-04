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

from thermotfm.config import REPO_ROOT, load_config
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


def _base_table_spec() -> TableSpec:
    """The shared table shape both arms pretrained with."""
    return TableSpec.from_mapping(
        load_config(REPO_ROOT / "configs/pretrain/_base.yaml").table_spec.to_dict()
    )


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
        _base_table_spec(),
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
    table_spec = _base_table_spec()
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval/s14_toy_synth.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-systems", type=int, default=None, help="override the system cap")
    parser.add_argument("--skip-consistency", action="store_true")
    args = parser.parse_args()

    cfg = load_config(REPO_ROOT / args.config)
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)
    max_systems = args.max_systems if args.max_systems is not None else cfg.get("max_systems")
    max_consistency = (
        args.max_systems if args.max_systems is not None else cfg.get("max_systems_consistency")
    )

    methods = [Method(*build_method(dict(m))) for m in cfg.methods]
    tasks = build_tasks([dict(t) for t in cfg.tasks])
    splits = list(cfg.splits)

    print(f"S1.4 evaluation: {len(methods)} methods x {len(tasks)} tasks x "
          f"{len(splits)} splits x {len(seeds)} seeds")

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

    out_dir = RESULTS / cfg.run_name
    resolved = cfg.to_dict()
    resolved.update(
        {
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
