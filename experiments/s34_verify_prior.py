"""Identify which prior config produced a prior directory on disk (S3.4).

    python experiments/s34_verify_prior.py \
        --prior-dir results/s34_prior/thermo_s0 --arm thermo --seed 0 \
        --candidate configs/prior/s34_thermo.yaml \
        --candidate configs/prior/fb_three.yaml

``s34_make_prior.py`` records only the *path* of the config it read, not the
resolved values, so "what did this run actually use" cannot be answered from
the run's own artifacts -- only from git history, which does not prove the
file was unmodified at submit time. This script answers it from the data.

Table generation is deterministic: file ``index`` holds ``batch_size`` tables
drawn with ``rng_for(seed, f"s34/{arm}/table/{index}/{b}")`` and a shape from
``shape_for(index)``. So regenerating index 0 under a candidate config and
comparing against the file on disk identifies the config that wrote it.

The reference file is decoded with **TabICL's own reader**, the same
discipline ``tests/test_tabicl_prior.py`` applies, rather than by inverting
the sparse encoding here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from s34_make_prior import N_FEATURES, shape_for
from tabicl.prior._genload import LoadPriorDataset

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.train.build import build_prior
from thermotfm.train.priors import TableSpec
from thermotfm.utils.seeding import rng_for


def regenerate(config: Path, *, arm: str, seed: int, index: int,
               batch_size: int, rows: tuple[int, int],
               context_frac: tuple[float, float]):
    """Reproduce file ``index`` exactly as ``s34_make_prior.py`` would."""
    cfg = load_config(config).to_dict()
    spec = TableSpec(n_features=N_FEATURES, n_rows=rows)
    loader = build_prior(cfg, spec, batch_size=1, num_steps=1, seed=seed)

    n_rows, train_size = shape_for(index, rows, context_frac)
    X = np.empty((batch_size, n_rows, N_FEATURES), dtype=np.float32)
    y = np.empty((batch_size, n_rows), dtype=np.float32)
    for b in range(batch_size):
        rng = rng_for(seed, f"s34/{arm}/table/{index}/{b}")
        xb, yb = loader.sample_table(rng, n_rows)
        X[b], y[b] = xb, yb
    return X, y, train_size, cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dir", required=True)
    p.add_argument("--arm", required=True, choices=("thermo", "general"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--index", type=int, default=0,
                   help="file index; 0 is the one the reader lands on first")
    p.add_argument("--candidate", action="append", required=True,
                   help="prior config to test; repeatable")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rows", type=int, nargs=2, default=(448, 576))
    p.add_argument("--context-frac", type=float, nargs=2, default=(0.3, 0.8))
    p.add_argument("--out-csv", default=None,
                   help="append the verdicts here, so the finding is a saved artifact")
    args = p.parse_args()

    prior_dir = Path(args.prior_dir)
    # The reference file's mtime dates the row. A prior directory is addressed
    # by name and so can be regenerated in place, which makes an append-only
    # provenance file ambiguous about *which* generation a row describes unless
    # each row carries this.
    ref_file = prior_dir / f"batch_{args.index:06d}.pt"
    ref_mtime = (
        pd.Timestamp(ref_file.stat().st_mtime, unit="s", tz="UTC").isoformat()
        if ref_file.exists()
        else None
    )
    ref = LoadPriorDataset(data_dir=prior_dir, batch_size=args.batch_size, device="cpu")
    X_ref, y_ref, d, seq_lens, train_sizes, batch_size = ref._load_batch_file()
    print(f"reference  {prior_dir}/batch_{args.index:06d}.pt")
    print(f"  X {tuple(X_ref.shape)}  y {tuple(y_ref.shape)}  d={set(d.tolist())} "
          f"seq_len={set(seq_lens.tolist())} train_size={set(train_sizes.tolist())}")

    verdicts: list[tuple[str, bool]] = []
    rows: list[dict] = []
    for cand in args.candidate:
        path = Path(cand)
        X, y, train_size, cfg = regenerate(
            path if path.is_absolute() else REPO_ROOT / path,
            arm=args.arm, seed=args.seed, index=args.index,
            batch_size=args.batch_size, rows=tuple(args.rows),
            context_frac=tuple(args.context_frac),
        )
        Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
        shape_ok = tuple(Xt.shape) == tuple(X_ref.shape)
        exact = shape_ok and torch.equal(Xt, X_ref) and torch.equal(yt, y_ref)
        dx = float((Xt - X_ref).abs().max()) if shape_ok else float("nan")
        dy = float((yt - y_ref).abs().max()) if shape_ok else float("nan")
        weights = cfg.get("thermo", {}).get("weights")
        print(f"\ncandidate  {cand}")
        print(f"  thermo_frac={cfg.get('thermo_frac')}  weights={weights}")
        print(f"  shapes {'match' if shape_ok else 'DIFFER'}  train_size {train_size} "
              f"vs {set(train_sizes.tolist())}")
        print(f"  max|dX|={dx:.3e}  max|dy|={dy:.3e}")
        print(f"  VERDICT: {'EXACT MATCH' if exact else 'different'}")
        verdicts.append((cand, exact))
        rows.append({
            "prior_dir": str(prior_dir), "arm": args.arm, "seed": args.seed,
            "batch_index": args.index, "reference_mtime_utc": ref_mtime,
            "candidate_config": cand,
            "thermo_frac": cfg.get("thermo_frac"),
            "weights": ";".join(f"{k}={v}" for k, v in (weights or {}).items()),
            "shapes_match": int(shape_ok), "max_abs_dX": dx, "max_abs_dy": dy,
            "exact_match": int(exact),
        })

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        header = not out.exists()
        df.to_csv(out, mode="a" if out.exists() else "w", header=header, index=False)
        print(f"\nappended {len(rows)} rows to {out}")

    matched = [c for c, ok in verdicts if ok]
    print("\n=== RESULT ===")
    if len(matched) == 1:
        print(f"the prior on disk was written by {matched[0]}")
    elif not matched:
        print("no candidate reproduces the file: the prior came from something else")
    else:
        # Not a contradiction: two configs carrying the same knobs produce the
        # same tables, and naming both is how a suspected duplicate is proven.
        print(f"{len(matched)} candidates match, so they are the same prior: "
              + ", ".join(matched))


if __name__ == "__main__":
    main()
