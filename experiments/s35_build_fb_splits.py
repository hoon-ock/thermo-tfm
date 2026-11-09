"""Build the frozen Framing B evaluation splits (S3.5).

    python experiments/s35_build_fb_splits.py

Writes `data/splits/synth_fb_*.{parquet,manifest.json,params.json}` and the
summary table `reports/tables/s35_fb_split_manifest.csv`.

Splits are built once and reused (CLAUDE.md), so this is not part of any
experiment's run path. The summary carries the per-model rejection counts and
what the cross-model alignment cost, because "UNIQUAC rejected where NRTL did
not" is a statement about model-form distance and the intersection biases the
set toward systems that are benign under every model form.
"""

from __future__ import annotations

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import synthetic_splits_fb as fb

TABLE_DIR = REPO_ROOT / "reports" / "tables"


def main() -> None:
    summary = fb.write_fb_splits()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "s35_fb_split_manifest.csv"
    summary.to_csv(path, index=False)
    print(summary.to_string(index=False))
    print(f"\nwrote {path.relative_to(REPO_ROOT)} ({len(summary)} rows)")
    print(f"wrote {len(summary)} splits to {fb.SPLIT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
