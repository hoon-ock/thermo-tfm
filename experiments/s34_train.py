"""Continued pretraining of TabICLv2 on our prior (S3.4, stage 2).

    python experiments/s34_train.py --prior-dir DIR --out DIR --max-steps N

A thin wrapper around ``python -m tabicl.train``. Thin on purpose: TabICL's
loop handles gradient accumulation, AMP, micro-batch padding and OOM skips,
and reimplementing any of that would be worse than calling it.

What the wrapper is actually for:

* **The architecture flags.** ``tabicl.train`` rebuilds the model from CLI
  arguments, *not* from ``checkpoint["config"]``, and its defaults are
  v1-flavoured -- so the released v2 weights fail a strict load unless every
  flag is restated. That set is already pinned as ``V2_FLAGS`` in
  ``experiments/s31_pretraining_access.py`` where it was verified to load all
  347 tensors, and is imported from there rather than retyped.
* **``--only_load_model True``**, which is the difference between *continued*
  pretraining and starting over: weights load, optimizer and step counter do
  not.
* Resolving the released checkpoint, downloading it if the cache is cold.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from thermotfm.config import REPO_ROOT

#: HuggingFace repo and file for the v2 regressor. Ungated.
HF_REPO = "jingang/TabICL"
CKPT_GLOB = "tabicl-regressor-v2-*.ckpt"


def v2_flags() -> list[str]:
    """The architecture flag set, imported from the S3.1 gate script."""
    path = REPO_ROOT / "experiments" / "s31_pretraining_access.py"
    spec = importlib.util.spec_from_file_location("s31", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["s31"] = module
    spec.loader.exec_module(module)
    return list(module.V2_FLAGS)


def released_checkpoint() -> Path:
    """The cached v2 regressor, downloading it if the cache is cold."""
    cached = sorted(
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        .glob(f"hub/models--jingang--TabICL/snapshots/*/{CKPT_GLOB}")
    )
    if cached:
        return cached[-1]
    from huggingface_hub import hf_hub_download

    name = "tabicl-regressor-v2-20260212.ckpt"
    print(f"checkpoint not cached; downloading {HF_REPO}/{name}")
    return Path(hf_hub_download(repo_id=HF_REPO, filename=name))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dir", required=True)
    p.add_argument("--out", required=True, help="checkpoint directory")
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-5,
                   help="small by default: this continues a trained model rather "
                        "than starting one, and a large step undoes what it knows")
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    prior = Path(args.prior_dir)
    files = sorted(prior.glob("batch_*.pt"))
    if len(files) < args.max_steps:
        raise SystemExit(
            f"{prior} holds {len(files)} batch files but --max-steps is "
            f"{args.max_steps}. LoadPriorDataset waits on a missing file and "
            "then times out, so this would hang mid-run rather than fail now."
        )

    ckpt = released_checkpoint()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", "-m", "tabicl.train",
        "--device", args.device,
        "--prior_dir", str(prior),
        "--batch_size", str(args.batch_size),
        "--micro_batch_size", str(args.micro_batch_size),
        "--batch_size_per_gp", str(min(4, args.batch_size)),
        "--max_seq_len", "1024",
        "--max_features", "42",
        "--checkpoint_path", str(ckpt),
        "--only_load_model", "True",
        "--checkpoint_dir", args.out,
        "--max_steps", str(args.max_steps),
        "--save_temp_every", str(args.save_every),
        "--lr", str(args.lr),
        # Not `--seed`: the trainer takes the two separately, and probing for
        # the wrong name is how this nearly shipped unseeded. Both are offset
        # by ours so a run is reproducible and the three seeds genuinely
        # differ in more than their prior directory.
        "--np_seed", str(1000 + args.seed),
        "--torch_seed", str(2000 + args.seed),
        "--wandb_mode", "disabled",
        *v2_flags(),
    ]
    print("prior   :", prior, f"({len(files)} files)")
    print("from    :", ckpt)
    print("command :", " ".join(cmd))
    if args.dry_run:
        return
    env = {**os.environ, "WANDB_MODE": "disabled"}
    raise SystemExit(subprocess.run(cmd, env=env).returncode)


if __name__ == "__main__":
    main()
