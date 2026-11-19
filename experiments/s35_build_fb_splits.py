"""Build the frozen cross-system evaluation splits."""

from __future__ import annotations

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import synthetic_splits_cross as fb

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
