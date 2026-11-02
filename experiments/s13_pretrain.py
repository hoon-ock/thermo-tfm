"""S1.3: pretrain the toy TFM on one prior, for every configured seed.

Run both arms of the controlled comparison::

    python experiments/s13_pretrain.py --config configs/pretrain/toy_thermo.yaml
    python experiments/s13_pretrain.py --config configs/pretrain/toy_general.yaml

Each (config, seed) writes ``results/pretrain/<run_name>_seed<k>/`` containing
``model.pt``, the resolved ``config.yaml``, ``history.json`` and
``prior_stats.json``.

Before training, the script verifies that the two pretraining configs differ
only in ``run_name`` and ``prior_config``. If anything else has drifted, the
thermo-vs-general comparison is no longer controlled and the run is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from thermotfm.config import REPO_ROOT, Config, controlled_diff, load_config, save_config
from thermotfm.models.toy_tfm import NanoTabPFNRegressor
from thermotfm.train.build import build_prior
from thermotfm.train.pretrain import TrainConfig, materialize_validation, pretrain
from thermotfm.train.priors import TableSpec
from thermotfm.utils.device import resolve_device
from thermotfm.utils.seeding import set_seed

ALLOWED_DIFFERENCES = {"run_name", "prior_config"}
RESULTS = REPO_ROOT / "results" / "pretrain"


def sibling_arm(config_path: Path) -> Path | None:
    """The other arm of the same controlled pair, found by filename.

    Arms are named ``<something>_thermo.yaml`` and ``<something>_general.yaml``.
    Deriving the sibling rather than hardcoding one pair means every scale in a
    scaling study is guarded by the same check, instead of only the original
    1x configs being verified while larger runs quietly skip it.
    """
    name = config_path.name
    for a, b in (("_thermo", "_general"), ("_general", "_thermo")):
        if a in name:
            candidate = config_path.with_name(name.replace(a, b))
            return candidate if candidate.exists() else None
    return None


def assert_controlled(config_path: Path) -> None:
    """Refuse to run if the two arms differ anywhere but the prior."""
    other = sibling_arm(config_path)
    if other is None:
        print(
            f"  [warning] no sibling arm found for {config_path.name}; "
            "the controlled-comparison check was skipped"
        )
        return
    a, b = load_config(config_path), load_config(other)
    diff = controlled_diff(a, b, allowed=ALLOWED_DIFFERENCES)
    if diff:
        raise SystemExit(
            f"{config_path.name} and {other.name} differ outside the prior, so the "
            "thermo-vs-general comparison would not be controlled.\n"
            f"Differing keys: {json.dumps(diff, indent=2, default=str)}\n"
            "Put shared settings in the base config they both inherit."
        )


def run_one_seed(cfg: Config, seed: int, *, verbose: bool = True) -> Path:
    """Pretrain one model and return its output directory."""
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    table_spec = TableSpec.from_mapping(cfg.table_spec.to_dict())
    prior_cfg = load_config(REPO_ROOT / cfg.prior_config).to_dict()
    pre = cfg.pretrain

    prior = build_prior(
        prior_cfg,
        table_spec,
        batch_size=pre.batch_size,
        num_steps=pre.num_steps,
        seed=seed,
        device=device,
    )
    # Disjoint seed stream: validation systems can never appear in training.
    validation_prior = build_prior(
        prior_cfg,
        table_spec,
        batch_size=pre.batch_size,
        num_steps=pre.validation_batches,
        seed=seed + pre.validation_seed_offset,
        device=device,
    )
    validation = materialize_validation(validation_prior)

    regressor = NanoTabPFNRegressor.build(
        cfg.model.arch.to_dict(),
        cfg.model.head.to_dict(),
        device=device,
        name=f"{cfg.run_name}_seed{seed}",
        default_sigma=cfg.model.get("default_sigma", 0.5),
    )

    out_dir = RESULTS / f"{cfg.run_name}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        n_params = sum(p.numel() for p in regressor.model.parameters())
        print(f"\n=== {cfg.run_name} seed {seed} | {device} | {n_params:,} parameters")

    history = pretrain(
        regressor,
        prior,
        train_config=TrainConfig.from_mapping(cfg.train.to_dict()),
        validation=validation,
        output_dir=out_dir,
        verbose=verbose,
    )
    regressor.save(out_dir / "model.pt")

    # The run directory must be self-describing: store the fully resolved
    # config, with the prior file expanded inline.
    resolved = cfg.to_dict()
    resolved["prior"] = prior_cfg
    resolved["seed"] = seed
    resolved["device_resolved"] = str(device)
    resolved["final_eval_loss"] = history.eval_loss[-1] if history.eval_loss else None
    resolved["total_train_seconds"] = history.wall_clock_s[-1] if history.wall_clock_s else None
    save_config(resolved, out_dir)

    if verbose and history.eval_loss:
        print(
            f"  done: held-out loss {history.eval_loss[0]:.4f} -> "
            f"{history.eval_loss[-1]:.4f} in {history.wall_clock_s[-1]:.0f}s"
        )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="override config seeds")
    parser.add_argument("--steps", type=int, default=None, help="override num_steps (smoke tests)")
    parser.add_argument(
        "--skip-control-check",
        action="store_true",
        help="skip the controlled-comparison assertion (smoke tests only)",
    )
    args = parser.parse_args()

    config_path = REPO_ROOT / args.config
    if not args.skip_control_check:
        assert_controlled(config_path)

    cfg = load_config(config_path)
    if args.steps is not None:
        cfg = cfg.merged({"pretrain": {"num_steps": args.steps}})
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)

    for seed in seeds:
        run_one_seed(cfg, seed)
    print(f"\nall seeds complete for {cfg.run_name}: {seeds}")


if __name__ == "__main__":
    main()
