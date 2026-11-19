"""Did the thermodynamic prior specialise the model, or just improve it?"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.models.toy_tfm import NanoTabPFNRegressor
from thermotfm.train.build import build_prior
from thermotfm.train.pretrain import evaluate, materialize_validation
from thermotfm.train.priors import TableSpec


def cross_prior_losses(
    checkpoints: dict[str, list[Path]],
    prior_configs: dict[str, str],
    table_spec: TableSpec,
    *,
    batch_size: int = 32,
    n_batches: int = 24,
    seed: int = 888000,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Evaluate every checkpoint on every prior's held-out tables.

    Args:
        checkpoints: arm label -> checkpoint paths, one per seed.
        prior_configs: prior label -> config path.
        table_spec: the shared table shape, so both evaluation sets have the
            same shapes as training did.
        batch_size, n_batches: size of each frozen evaluation set.
        seed: must be disjoint from every pretraining and split stream.
        device: where to run.

    Returns:
        One record per (arm, seed, evaluation prior) holding the head loss.
        Losses are only comparable across arms **within** an evaluation prior:
        different priors have different intrinsic entropy.
    """
    # Build the evaluation sets once, so every checkpoint sees identical tables.
    validation: dict[str, list] = {}
    for prior_label, prior_path in prior_configs.items():
        loader = build_prior(
            load_config(REPO_ROOT / prior_path).to_dict(),
            table_spec,
            batch_size=batch_size,
            num_steps=n_batches,
            seed=seed,
            device="cpu",
        )
        validation[prior_label] = materialize_validation(loader)

    records: list[dict[str, Any]] = []
    for arm, paths in checkpoints.items():
        for path in paths:
            model = NanoTabPFNRegressor.load(path, device=device)
            seed_label = int(str(Path(path).parent.name).rsplit("seed", 1)[-1])
            for prior_label, batches in validation.items():
                moved = [
                    {
                        k: (v.to(model.device) if hasattr(v, "to") else v)
                        for k, v in batch.items()
                    }
                    for batch in batches
                ]
                records.append(
                    {
                        "arm": arm,
                        "seed": seed_label,
                        "eval_prior": prior_label,
                        "loss": evaluate(model.model, model.head, moved, model.device),
                    }
                )
    return records


def summarise(records: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    """Mean and std of the loss over seeds, as ``{arm: {eval_prior: stats}}``."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for record in records:
        arm, prior = record["arm"], record["eval_prior"]
        out.setdefault(arm, {}).setdefault(prior, {"values": []})["values"].append(record["loss"])
    for priors in out.values():
        for stats in priors.values():
            values = np.array(stats.pop("values"), dtype=float)
            stats["mean"] = float(values.mean())
            stats["std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            stats["n_seeds"] = int(values.size)
    return out


def crossover_holds(summary: dict[str, dict[str, dict[str, float]]]) -> bool | None:
    """True when each arm wins on its own prior -- the specialisation signature."""
    arms = sorted(summary)
    if len(arms) != 2:
        return None
    priors = sorted(summary[arms[0]])
    if len(priors) != 2:
        return None
    wins = []
    for prior in priors:
        best = min(arms, key=lambda a: summary[a][prior]["mean"])
        wins.append((prior, best))
    # Each prior should be won by the arm trained on it.
    return all(prior.split("_")[0] in arm for prior, arm in wins)
