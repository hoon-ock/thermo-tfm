"""Build the frozen D2 split: infinite-dilution activity coefficients."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from thermotfm import schema
from thermotfm.datasets import d2_brouwer as d2
from thermotfm.datasets import sources
from thermotfm.datasets.splits import SPLIT_DIR

#: Figures the research plan quotes for D2 (Section 6). Asserted, not assumed.
EXPECTED = {
    "n_rows": 20870,
    "n_systems": 6416,
    "n_solutes": 373,
    "n_solvents": 349,
    "T_min_K": 250.0,
    "T_max_K": 555.6,
}


def check(table: pd.DataFrame, report: d2.BuildReport) -> list[str]:
    """Return a list of problems; empty means the split matches the plan."""
    problems = []
    for key, want in EXPECTED.items():
        got = getattr(report, key)
        if isinstance(want, float):
            if abs(got - want) > 0.1:
                problems.append(f"{key}: expected ~{want}, got {got}")
        elif got != want:
            problems.append(f"{key}: expected {want}, got {got}")

    # Swapping is not a symmetry at infinite dilution (see the module docstring
    # of datasets/d2_brouwer.py). Nothing may have created a mirrored row.
    if table[schema.SYSTEM_ID].str.endswith("_swapped").any():
        problems.append("found _swapped system ids; D2 has no component-order symmetry")

    # ln_gamma2 must stay missing, or every both-component metric collects a
    # free perfect score.
    if table[schema.LN_GAMMA2].notna().any():
        problems.append("ln_gamma2 is populated; it must be NaN for D2")

    if not (table[schema.X1] == 0.0).all():
        problems.append("x1 must be exactly 0 (the infinite-dilution limit)")

    from thermotfm.datasets.descriptors import descriptor_columns

    cols = descriptor_columns("c1") + descriptor_columns("c2")
    if table[cols].isna().any().any():
        problems.append("descriptor columns contain NaN")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="print the saved manifest and exit")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; compare the rebuild with the tracked split")
    parser.add_argument("--allow-other-raw", action="store_true",
                        help="build from a file other than the pinned one")
    args = parser.parse_args()

    manifest = SPLIT_DIR / f"{d2.SPLIT_NAME}.manifest.json"
    if args.report:
        if not manifest.exists():
            raise SystemExit(f"{manifest} not found; build it first")
        print(manifest.read_text())
        return

    if not args.allow_other_raw:
        sources.verify(sources.BROUWER)
    table, report = d2.build()
    problems = check(table, report)

    print(f"rows {report.n_rows:,} (raw {report.n_rows_raw:,})")
    print(f"systems {report.n_systems:,} "
          f"({report.n_solutes} solutes x {report.n_solvents} solvents)")
    print(f"temperature {report.T_min_K} - {report.T_max_K} K")
    print(f"molecules {report.n_molecules} "
          f"(unparsable {report.n_unparsable_smiles}, "
          f"rows dropped {report.n_dropped_missing_descriptors})")
    print(f"replicates {report.n_replicate_groups:,} groups, "
          f"median sigma {report.noise_sigma_median:.4f} in ln gamma")
    print(f" {report.n_systems_without_replicates:,} systems use the global median")
    print("\nfamilies (both components pooled):")
    for family, n in sorted(report.family_counts.items(), key=lambda kv: -kv[1]):
        print(f" {family:18s} {n:,}")

    if problems:
        print("\nFAILED:")
        for p in problems:
            raise SystemExit("\n".join(f" - {p}" for p in problems))
    print("\nall checks pass")

    if args.check:
        sources.report_comparison(table, d2.SPLIT_NAME)
        return
    path = d2.write_split(table, report)
    print(f"\nsplit -> {path.relative_to(path.parents[2])}")
    print(f"manifest -> {json.loads(manifest.read_text())['split']}.manifest.json")


if __name__ == "__main__":
    main()
