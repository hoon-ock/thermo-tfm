"""S3.1: can continued pretraining on a custom prior actually be run?

    python experiments/s31_pretraining_access.py            # ~2 min, CPU
    python experiments/s31_pretraining_access.py --no-train  # inventory only

The Stage 3 gate. Stage 2 established the target -- frozen TFMs violate
Gibbs-Duhem by ~10^4, and on D2's negative-deviation band they resolve about
half the signal and fill the rest in with the context mean, which S2.5a showed
the context cannot fix. The remedy left is a thermodynamic prior, and S3.4 is
where it gets tested. This asks whether S3.4 is possible at all.

Reading a package's source is not evidence that it runs, so this script does
not stop at an inventory. For the one viable candidate it proves four things,
each of which can fail independently:

1. the released architecture round-trips under a **strict** state-dict load,
2. a custom prior written by us is readable by **TabICL's own** loader,
3. continued pretraining actually steps, with a finite loss,
4. the trainer's checkpoint loads back into the Stage 2 wrapper and predicts,
   so whatever S3.4 produces is evaluable by the existing harness.

Step time is measured too: on 8 CPU cores it is what decides whether S3.4 is
feasible on this machine or needs a GPU, and an honest "needs a GPU" is a
useful gate outcome.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.metadata as md
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s31"

#: Framing B's width: 20 RDKit descriptors x 2 components + T_K + x1.
N_FEATURES = 42

#: Verdicts, in the vocabulary the plan's Tier 2 question asks for.
#: A  continued pretraining on a custom prior is runnable from the wheel
#: C  only downstream fine-tuning on one labelled table
#: D  no training code at all -- would need the authors' research repo
INVENTORY = [
    {
        "package": "tabicl",
        "verdict": "A",
        "entrypoint": "python -m tabicl.train --checkpoint_path ... --only_load_model True --prior_dir ...",
        "has_training_code": True,
        "has_custom_prior_hook": True,
        "supports_regression": True,
        "blocker": "wandb and transformers are imported but undeclared; install separately",
        "evidence": "tabicl/train/_run.py (Trainer.load_checkpoint), tabicl/prior/_genload.py (LoadPriorDataset)",
    },
    {
        "package": "tabpfn",
        "verdict": "C",
        "entrypoint": "FinetunedTabPFNRegressor.fit(X, y)",
        "has_training_code": True,
        "has_custom_prior_hook": False,
        "supports_regression": True,
        "blocker": "no prior module ships; fit() takes one labelled table, not a stream of prior tables",
        "evidence": "tabpfn/finetuning/finetuned_regressor.py; no prior/ or synthetic generator in the wheel",
    },
    {
        "package": "causilo",
        "verdict": "D",
        "entrypoint": "",
        "has_training_code": False,
        "has_custom_prior_hook": False,
        "supports_regression": True,
        "blocker": "inference only; no optimizer, loss or backward() in the wheel",
        "evidence": "causilo/__init__.py 'Tabular prediction with fixed pretrained context models.'",
    },
    {
        "package": "tabdpt",
        "verdict": "D",
        "entrypoint": "",
        "has_training_code": False,
        "has_custom_prior_hook": False,
        "supports_regression": True,
        "blocker": "inference only; every estimator path is @torch.inference_mode()",
        "evidence": "tabdpt/estimator.py, tabdpt/model.py (model.eval(); no optimizer or loss)",
    },
]

#: The released v2 regressor's architecture, which the trainer does NOT read
#: from the checkpoint -- `build_model` reconstructs it from CLI args whose
#: defaults are v1-flavoured. Every flag here differs from a default or is
#: load-bearing; getting one wrong fails the strict load in check 1.
V2_FLAGS = [
    "--regression_method", "quantile", "--num_quantiles", "999",
    "--norm_type", "layernorm_nobias",
    "--embed_dim", "128",
    "--col_num_blocks", "3", "--col_nhead", "8", "--col_num_inds", "128",
    "--col_affine", "False", "--col_feature_group", "same",
    "--col_feature_group_size", "3", "--col_target_aware", "True",
    "--col_ssmax", "True",
    "--row_num_blocks", "3", "--row_nhead", "8", "--row_num_cls", "4",
    "--row_rope_base", "100000", "--row_rope_interleaved", "False",
    "--icl_num_blocks", "12", "--icl_nhead", "8", "--icl_ssmax", "True",
    "--ssmax_type", "qassmax-mlp-elementwise",
    "--ff_factor", "2", "--dropout", "0.0", "--activation", "gelu",
    "--norm_first", "True",
]


def _version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except Exception:
        return "?"


def inventory() -> pd.DataFrame:
    """Per-package verdict, with the installed version resolved live."""
    rows = []
    for entry in INVENTORY:
        row = dict(entry)
        row["version"] = _version(entry["package"])
        row["importable"] = importlib.util.find_spec(entry["package"]) is not None
        rows.append(row)
    cols = [
        "package", "version", "verdict", "importable", "has_training_code",
        "has_custom_prior_hook", "supports_regression", "entrypoint", "blocker",
        "evidence",
    ]
    return pd.DataFrame(rows)[cols]


def released_checkpoint() -> Path | None:
    hits = sorted(
        glob.glob(
            str(Path.home() / ".cache/huggingface/hub/models--jingang--TabICL"
                / "snapshots/*/tabicl-regressor-v2-*.ckpt")
        )
    )
    return Path(hits[-1]) if hits else None


def check_strict_load(ckpt: Path) -> dict:
    """Check 1: the architecture round-trips under strict=True.

    A non-strict load that silently skipped tensors would look like success
    and leave a model that is not the released one, so this asserts the count.
    """
    from tabicl._model.tabicl import TabICL

    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = TabICL(**blob["config"])
    model.load_state_dict(blob["state_dict"])  # strict=True by default
    return {
        "n_tensors_checkpoint": len(blob["state_dict"]),
        "n_tensors_model": len(model.state_dict()),
        "strict_load_ok": True,
        "checkpoint_is_regressor": blob["config"].get("max_classes") == 0,
        "num_quantiles": blob["config"].get("num_quantiles"),
    }


def write_prior(out_dir: Path, *, n_batches=24, batch_size=2, seq_len=256) -> dict:
    """Check 2: our prior files are readable by TabICL's own loader.

    Random tables on purpose. S3.1 proves the pipe holds at the right shape;
    filling it with thermodynamics is S3.2.
    """
    from tabicl.prior._genload import LoadPriorDataset

    from thermotfm.train.tabicl_prior import write_prior_batches

    rng = np.random.default_rng(0)

    def tables():
        for _ in range(n_batches):
            X = rng.normal(size=(batch_size, seq_len, N_FEATURES)).astype(np.float32)
            w = rng.normal(size=N_FEATURES).astype(np.float32)
            y = (X @ w + 0.1 * rng.normal(size=(batch_size, seq_len))).astype(np.float32)
            yield X, y

    first = None
    written = write_prior_batches(tables(), out_dir, train_size=seq_len * 3 // 4)
    loader = LoadPriorDataset(data_dir=out_dir, batch_size=batch_size, device="cpu")
    X, y, d, seq_lens, train_sizes, bsz = loader._load_batch_file()
    first = {
        "prior_batches": len(written),
        "prior_roundtrip_ok": tuple(X.shape) == (batch_size, seq_len, N_FEATURES),
        "prior_n_features": int(d[0]),
        "prior_seq_len": int(seq_lens[0]),
        "prior_train_size": int(train_sizes[0]),
        "prior_y_dtype": str(y.dtype),
    }
    return first


def run_training(prior_dir: Path, ckpt_dir: Path, released: Path, *, steps: int) -> dict:
    """Check 3: continued pretraining steps, with a finite loss.

    CPU, not MPS: tabicl's own `_torch_devices.py` warns that virtualised
    Apple Silicon can silently corrupt `F.linear` on 3D inputs.
    """
    cmd = [
        sys.executable, "-u", "-m", "tabicl.train",
        "--device", "cpu", "--amp", "False",
        "--prior_dir", str(prior_dir),
        "--batch_size", "2", "--micro_batch_size", "2", "--batch_size_per_gp", "2",
        "--max_seq_len", "256", "--max_features", str(N_FEATURES),
        "--checkpoint_path", str(released), "--only_load_model", "True",
        "--checkpoint_dir", str(ckpt_dir),
        "--max_steps", str(steps), "--lr", "1e-5",
        "--save_temp_every", "2",
        "--wandb_mode", "disabled",
        *V2_FLAGS,
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd, capture_output=True, text=True,
        env={**__import__("os").environ, "WANDB_MODE": "disabled", "OMP_NUM_THREADS": "8"},
    )
    elapsed = time.time() - t0
    out = proc.stdout + proc.stderr
    losses = [float(m) for m in re.findall(r"pinball=([0-9.eE+-]+)", out)]
    # tqdm reports the trainer's own per-step time. `wall_clock_s` includes
    # interpreter start, checkpoint load and prior warm-up, which at 4 steps
    # dominates it -- quoting that as a step cost would overstate S3.4 by ~3x.
    step_times = [float(m) for m in re.findall(r"train_time=([0-9.eE+-]+)", out)]
    return {
        "train_exit_code": proc.returncode,
        "steps": steps,
        "loaded_released_weights": "Only loading model weights" in out,
        "loss_first": losses[0] if losses else float("nan"),
        "loss_last": losses[-1] if losses else float("nan"),
        "loss_finite": bool(losses) and all(np.isfinite(losses)),
        "wall_clock_s": round(elapsed, 1),
        "seconds_per_step_incl_startup": round(elapsed / steps, 2) if steps else float("nan"),
        "median_train_time_s": round(float(np.median(step_times)), 2) if step_times else float("nan"),
        "batch_size": 2,
        "seq_len": 256,
        # Throughput, so S3.4 can be sized without re-deriving it from a
        # step time that is tied to this batch size.
        "tables_per_second": round(2 / float(np.median(step_times)), 2) if step_times else float("nan"),
        "device": "cpu",
    }


def check_reload(ckpt_dir: Path) -> dict:
    """Check 4: the trainer's checkpoint predicts through the Stage 2 wrapper.

    Without this, whatever S3.4 produces would not be evaluable by the harness
    that produced every Stage 2 number.
    """
    from thermotfm.models.frozen.tabicl import TabICLFrozenRegressor

    saved = sorted(ckpt_dir.glob("step-*.ckpt"))
    if not saved:
        return {"checkpoint_written": False, "checkpoint_reload_ok": False}
    blob = torch.load(saved[-1], map_location="cpu", weights_only=True)
    reg = TabICLFrozenRegressor(device="cpu", model_path=str(saved[-1]))
    rng = np.random.default_rng(0)
    X_ctx = rng.normal(size=(64, N_FEATURES))
    y_ctx = X_ctx[:, 0] * 0.5 + rng.normal(scale=0.1, size=64)
    reg.fit(X_ctx, y_ctx)
    dist = reg.predict_dist(rng.normal(size=(8, N_FEATURES)))
    return {
        "checkpoint_written": True,
        "checkpoint_keys": "|".join(sorted(blob)),
        "checkpoint_n_tensors": len(blob["state_dict"]),
        "checkpoint_reload_ok": bool(np.isfinite(dist.mean).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-train", action="store_true", help="inventory and load checks only")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    path = TABLE_DIR / f"{PREFIX}_pretraining_access.csv"
    inv.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)} ({len(inv)} rows)")

    released = released_checkpoint()
    smoke: dict = {"released_checkpoint_found": released is not None}
    if released is None:
        print("WARNING: released TabICL regressor checkpoint not cached; skipping smoke")
    else:
        smoke.update(check_strict_load(released))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            smoke.update(write_prior(tmp / "prior"))
            if not args.no_train:
                smoke.update(
                    run_training(tmp / "prior", tmp / "ckpt", released, steps=args.steps)
                )
                smoke.update(check_reload(tmp / "ckpt"))

    smoke_df = pd.DataFrame([smoke])
    path = TABLE_DIR / f"{PREFIX}_tabicl_smoke.csv"
    smoke_df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)} ({len(smoke_df)} rows)")
    print(json.dumps(smoke, indent=2, default=str))


if __name__ == "__main__":
    main()
