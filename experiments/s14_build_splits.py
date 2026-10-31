"""S1.4 step 1: build the frozen synthetic evaluation splits.

Run once. Every later experiment loads the files this writes; nothing
regenerates them (CLAUDE.md).

    python experiments/s14_build_splits.py
"""

from __future__ import annotations

import argparse
import json

from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import SPLIT_DIR, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260101)
    args = parser.parse_args()

    paths = write_splits(seed=args.seed)
    for name, path in paths.items():
        manifest = json.loads((SPLIT_DIR / f"{name}.manifest.json").read_text())
        print(f"{name}: {path.relative_to(REPO_ROOT)}")
        print(
            f"  {manifest['n_systems_including_swapped']} systems "
            f"({manifest['n_base_systems']} base + swapped), {manifest['rows']} rows, "
            f"models={manifest['models_present']}, "
            f"rejection_rate={manifest['generation_stats']['rejection_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
