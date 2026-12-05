"""Mark the industrially significant subset of the selected systems.

    python experiments/select_tier_a.py

A second axis on top of step 1's selection: step 1 chose systems on data
quality, which says nothing about whether anyone separates these mixtures.
This matches the frozen selection against
:mod:`thermotfm.process.importance` -- a catalogue taken from the separations
literature, with a citation per entry -- and writes the subset out.

Reads only the frozen selection and step 2's design table, so **no method's
score can influence it**, and it is fixed before step 4 runs. Writes
`reports/tables/process/tier_a_systems.csv` and `tier_a_coverage.csv`.
"""

from __future__ import annotations

import json

import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.process import importance

SPLIT_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
AGREEMENT = TABLE_DIR / "design_agreement.csv"

#: Step 2's exclusion, decision (A). Kept in sync by the test that asserts
#: every catalogue entry is designable.
DEGENERATE_SPEC_REASON = "feed_vapour_meets_distillate_spec"


def main() -> None:
    frozen = json.loads(SPLIT_PATH.read_text())
    design = pd.read_csv(AGREEMENT)

    evaluable = design[~design["ours_reason"].eq(DEGENERATE_SPEC_REASON)]
    designable = evaluable[
        evaluable["ours_feasible"].fillna(False).astype(bool)
        & evaluable["bst_feasible"].fillna(False).astype(bool)
    ].copy()

    rows = []
    for record in frozen["systems"]:
        entry = importance.lookup(record["comp1_name"], record["comp2_name"])
        if entry is None:
            continue
        in_designable = record["system_id"] in set(designable["system_id"])
        matched = designable[designable["system_id"] == record["system_id"]]
        rows.append({
            "system_id": record["system_id"],
            "system_id_swapped": record["system_id_swapped"],
            "comp1_name": record["comp1_name"],
            "comp2_name": record["comp2_name"],
            "category": entry.category,
            "reason": entry.reason,
            "citation": entry.citation,
            "P_Pa": record["P_Pa"],
            "azeotropic": record["azeotropic"],
            "n_points": record["n_points"],
            "designable": in_designable,
            "nrtl_at_bound": bool(record.get("nrtl_at_bound", False)),
            "n_stages": (
                float(matched["ours_n_stages"].iloc[0]) if len(matched) else float("nan")
            ),
            "r_min": (
                float(matched["ours_r_min"].iloc[0]) if len(matched) else float("nan")
            ),
            "tangent_pinched": (
                bool(matched["ours_tangent_pinched"].iloc[0]) if len(matched) else False
            ),
        })
    tier_a = pd.DataFrame(rows).sort_values(["category", "comp1_name"]).reset_index(drop=True)

    uncatalogued = len(importance.IMPORTANT_SYSTEMS) - len(tier_a)
    coverage = pd.DataFrame(
        [
            ("n_catalogue_entries", len(importance.IMPORTANT_SYSTEMS)),
            ("n_matched_in_selection", len(tier_a)),
            ("n_catalogue_entries_unmatched", uncatalogued),
            ("n_designable", int(tier_a["designable"].sum()) if len(tier_a) else 0),
            ("n_azeotropic", int(tier_a["azeotropic"].astype(bool).sum()) if len(tier_a) else 0),
            ("n_nrtl_at_parameter_bound",
             int(tier_a["nrtl_at_bound"].astype(bool).sum()) if len(tier_a) else 0),
            ("n_evaluable_total", len(evaluable)),
            ("n_designable_total", len(designable)),
            ("tier_a_share_of_designable",
             round(len(tier_a) / max(len(designable), 1), 4)),
        ],
        columns=["quantity", "value"],
    )
    by_category = (
        tier_a.groupby("category")
        .agg(n_systems=("system_id", "size"),
             n_azeotropic=("azeotropic", lambda s: int(s.astype(bool).sum())),
             n_stages_min=("n_stages", "min"), n_stages_max=("n_stages", "max"))
        .reset_index()
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tier_a.to_csv(TABLE_DIR / "tier_a_systems.csv", index=False)
    pd.concat(
        [coverage,
         by_category.assign(quantity=lambda f: "category[" + f["category"] + "]",
                            value=lambda f: f["n_systems"])[["quantity", "value"]]],
        ignore_index=True,
    ).to_csv(TABLE_DIR / "tier_a_coverage.csv", index=False)

    print(coverage.to_string(index=False))
    print()
    print(by_category.to_string(index=False))
    if uncatalogued:
        print(f"\nWARNING {uncatalogued} catalogue entries matched no selected system")
    print(f"\n-> {(TABLE_DIR / 'tier_a_systems.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
