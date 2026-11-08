"""Write one slice of a TabICL prior directory (S3.4, stage 1).

    python experiments/s34_make_prior.py --arm thermo --seed 0 \
        --start 0 --count 250 --out /work/.../prior/thermo_s0

TabICL's trainer reads pre-generated batches from ``--prior_dir``; its
built-in generators are a closed enum with no hook for ours. So the prior is
written to disk first and trained on second, rather than racing a producer
against the GPU inside one allocation. At 32 tables x 512 rows x 42 features
a file is 2.8 MB, so a 2000-step prior is ~5.5 GB -- small enough that
pre-generating is simpler, restartable, and leaves the prior as an
inspectable artifact instead of something that existed only in flight.

**Numbering is global, not per task.** ``LoadPriorDataset`` indexes files by
position and *waits then times out* on a gap rather than wrapping, so an
array has to tile ``0 .. steps_total-1`` exactly. Each task writes
``[start, start+count)`` and nothing else.

**Shapes come from a shared stream.** File ``i`` has the same row count and
context split in the thermo arm and in the general control, because the two
arms are a controlled comparison and must differ in content only -- the same
discipline ``PriorLoader.SHAPE_STREAM`` enforces for the toy model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.train.build import build_prior
from thermotfm.train.priors import TableSpec
from thermotfm.train.tabicl_prior import write_prior_batch
from thermotfm.utils.seeding import rng_for

#: Framing B width: 20 descriptors x 2 components + T_K + x1.
N_FEATURES = 42

#: Shapes are drawn from this stream, shared by both arms so file i has the
#: same geometry in each. Independent of the arm and of the seed.
SHAPE_STREAM = "s34/prior/shapes"


def shape_for(index: int, rows: tuple[int, int], context_frac: tuple[float, float]):
    """``(n_rows, train_size)`` for file ``index``, identical across arms."""
    rng = rng_for(index, SHAPE_STREAM)
    n_rows = int(rng.integers(rows[0], rows[1] + 1))
    frac = float(rng.uniform(*context_frac))
    train_size = int(np.clip(round(frac * n_rows), 1, n_rows - 1))
    return n_rows, train_size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=("thermo", "general"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--start", type=int, required=True, help="first batch index")
    p.add_argument("--count", type=int, required=True, help="how many files")
    p.add_argument("--out", required=True, help="prior directory")
    p.add_argument("--steps-total", type=int, required=True,
                   help="files the finished directory must hold; recorded in metadata")
    p.add_argument("--batch-size", type=int, default=32, help="tables per file")
    p.add_argument("--rows", type=int, nargs=2, default=(448, 576))
    p.add_argument("--context-frac", type=float, nargs=2, default=(0.3, 0.8))
    args = p.parse_args()

    cfg = load_config(REPO_ROOT / f"configs/prior/s34_{args.arm}.yaml").to_dict()
    spec = TableSpec(n_features=N_FEATURES, n_rows=tuple(args.rows))
    # The loader is used only for `sample_table`; batching and the on-disk
    # layout are TabICL's, not ours.
    loader = build_prior(cfg, spec, batch_size=1, num_steps=1, seed=args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for index in range(args.start, args.start + args.count):
        if index >= args.steps_total:
            break
        n_rows, train_size = shape_for(index, tuple(args.rows), tuple(args.context_frac))
        X = np.empty((args.batch_size, n_rows, N_FEATURES), dtype=np.float32)
        y = np.empty((args.batch_size, n_rows), dtype=np.float32)
        for b in range(args.batch_size):
            # Keyed on the global file index, so a task boundary cannot change
            # what any file contains and a failed task can be re-run alone.
            rng = rng_for(args.seed, f"s34/{args.arm}/table/{index}/{b}")
            xb, yb = loader.sample_table(rng, n_rows)
            X[b], y[b] = xb, yb
        write_prior_batch(
            out / f"batch_{index:06d}.pt", X, y,
            train_size=train_size, n_features=N_FEATURES,
        )
        written += 1

    (out / f"_slice_{args.start:06d}.json").write_text(
        json.dumps(
            {
                "arm": args.arm, "seed": args.seed, "start": args.start,
                "count": written, "steps_total": args.steps_total,
                "batch_size": args.batch_size, "rows": list(args.rows),
                "prior_config": f"configs/prior/s34_{args.arm}.yaml",
                # The path alone is not provenance. The first S3.4 run recorded
                # only the path, the file's `weights` were still the
                # placeholder, and answering "what did this train on?"
                # afterwards took a byte-compare against regenerated tables
                # (experiments/s34_verify_prior.py). Record the resolved values
                # so the question is answered by the artifact.
                "prior_config_resolved": cfg,
            },
            indent=2,
        )
    )
    print(f"wrote {written} batch files to {out} "
          f"[{args.start}, {args.start + written}) of {args.steps_total}")


if __name__ == "__main__":
    main()
