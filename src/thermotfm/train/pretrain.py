"""Pretraining loop for the toy TFM.

Written fresh rather than vendored -- upstream's ``train.py`` is cross-entropy
only and coupled to an HDF5 prior dump -- but it follows the same structure:
schedule-free AdamW, gradient-norm clipping at 1.0, and one train/test split
index shared by each batch.

Everything a run needs to be reproducible is written to its output directory:
the resolved config, the loss history, the prior's generation and filter
statistics, and the final checkpoint.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from schedulefree import AdamWScheduleFree

from thermotfm.models.heads import RegressionHead
from thermotfm.models.toy_tfm import NanoTabPFNRegressor
from thermotfm.train.priors import PriorLoader


@dataclass
class TrainConfig:
    """Optimiser and schedule settings. Identical across both pretraining arms."""

    lr: float = 4e-3
    weight_decay: float = 0.0
    warmup_steps: int = 50
    grad_clip: float = 1.0
    steps_per_eval: int = 100
    log_every: int = 25
    #: Also write the weights at each evaluation. Off by default (Stage 1 runs
    #: finish in minutes), on for cluster runs: a SLURM wall-clock limit sends
    #: SIGTERM, which the KeyboardInterrupt handler below does not catch, so
    #: without this a run cancelled at 5h59m leaves nothing at all.
    checkpoint_at_eval: bool = False

    @classmethod
    def from_mapping(cls, data: Any) -> TrainConfig:
        if data is None:
            return cls()
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data).items() if k in fields})


@dataclass
class TrainHistory:
    """Per-step training loss and periodic held-out loss.

    ``wall_clock_s`` is cumulative time spent inside the optimisation step. On
    an asynchronous backend (CUDA, MPS) that is dispatch time, not completion
    time, so it understates real compute and should not be used to compare
    arms. The quantity that *is* controlled between the two arms is the number
    of gradient steps, which ``configs/pretrain/_base.yaml`` fixes and
    ``experiments/s13_pretrain.py`` asserts cannot differ. ``wall_clock_s`` is
    kept only as a rough progress signal; note also that it excludes prior
    generation, which is on CPU and is several times more expensive for the
    thermodynamic prior than for the random-MLP one.
    """

    steps: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    eval_steps: list[int] = field(default_factory=list)
    eval_loss: list[float] = field(default_factory=list)
    wall_clock_s: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "train_loss": self.train_loss,
            "eval_steps": self.eval_steps,
            "eval_loss": self.eval_loss,
            "wall_clock_s": self.wall_clock_s,
        }


def materialize_validation(prior: PriorLoader) -> list[dict[str, Any]]:
    """Freeze a prior's batches into a fixed list, so eval loss is comparable.

    The validation prior must be constructed with a seed that no training
    stream uses (see :func:`thermotfm.utils.seeding.rng_for`).
    """
    return [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()} for b in prior]


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    head: RegressionHead,
    batches: list[dict[str, Any]],
    device: torch.device,
) -> float:
    """Mean head loss over frozen validation batches, in z-scored target units."""
    model.eval()
    losses = []
    for batch in batches:
        split = batch["train_test_split_index"]
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        logits = model((x, y[:, :split]), train_test_split_index=split)
        losses.append(float(head.loss(logits, y[:, split:]).item()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def pretrain(
    regressor: NanoTabPFNRegressor,
    prior: PriorLoader,
    *,
    train_config: TrainConfig | None = None,
    validation: list[dict[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> TrainHistory:
    """Pretrain ``regressor`` in place on ``prior``.

    Args:
        regressor: a freshly built :class:`NanoTabPFNRegressor`. Its head
            defines the loss; its model is trained in place.
        prior: the data-generating process. Its length sets the step count, so
            both arms of the comparison see the same number of batches.
        train_config: optimiser settings, identical across arms.
        validation: frozen batches from :func:`materialize_validation`.
        output_dir: where to write ``history.json``; the caller writes the
            checkpoint and resolved config.
        verbose: print progress lines.

    Returns:
        The :class:`TrainHistory`.

    Note:
        schedule-free AdamW keeps a separate averaged iterate. ``optimizer.eval()``
        must be called before evaluating *or saving* weights, and ``optimizer.train()``
        before resuming; getting this wrong silently evaluates the wrong
        parameters. The loop does it at every switch and once at the end.
    """
    cfg = train_config or TrainConfig()
    device = regressor.device
    model = regressor.model.to(device)
    head = regressor.head

    optimizer = AdamWScheduleFree(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
    )
    history = TrainHistory()
    model.train()
    optimizer.train()

    train_time = 0.0
    try:
        for step, batch in enumerate(prior):
            t0 = time.time()
            split = batch["train_test_split_index"]
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            logits = model((x, y[:, :split]), train_test_split_index=split)
            loss = head.loss(logits, y[:, split:])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            train_time += time.time() - t0

            history.steps.append(step)
            history.train_loss.append(float(loss.item()))
            history.wall_clock_s.append(train_time)

            is_last = step == len(prior) - 1
            if validation and ((step + 1) % cfg.steps_per_eval == 0 or is_last):
                optimizer.eval()
                eval_loss = evaluate(model, head, validation, device)
                optimizer.train()
                history.eval_steps.append(step)
                history.eval_loss.append(eval_loss)
                if cfg.checkpoint_at_eval and output_dir is not None:
                    # Inside the optimizer.eval() bracket on purpose: that is
                    # where the schedule-free averaged iterate is in the
                    # weights, which is what `save` must capture. Written to a
                    # temporary name and renamed, so a kill mid-write cannot
                    # leave a truncated checkpoint behind.
                    out = Path(output_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    tmp = out / "model.pt.partial"
                    regressor.save(tmp)
                    tmp.replace(out / "model.pt")
                    (out / "history.json").write_text(
                        json.dumps(history.as_dict(), indent=2)
                    )
                if verbose:
                    print(
                        f"  step {step + 1:5d}/{len(prior)} | {train_time:6.1f}s | "
                        f"train {float(loss.item()):7.4f} | heldout {eval_loss:7.4f}"
                    )
            elif verbose and (step + 1) % cfg.log_every == 0:
                recent = float(np.mean(history.train_loss[-cfg.log_every:]))
                print(
                    f"  step {step + 1:5d}/{len(prior)} | {train_time:6.1f}s | train {recent:7.4f}"
                )
    except KeyboardInterrupt:
        print("  interrupted; keeping the weights trained so far")

    # Leave the averaged (evaluation) iterate in the weights before returning,
    # so whatever the caller saves is what inference should use.
    optimizer.eval()
    model.eval()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "history.json").write_text(json.dumps(history.as_dict(), indent=2))
        (output_dir / "prior_stats.json").write_text(json.dumps(prior.describe(), indent=2))
    return history
