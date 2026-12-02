"""Step 1 of the process-modelling comparison: choose and freeze the D2 systems.

    python experiments/select_process_systems.py

Writes, and nothing else:

* ``data/splits/process_d2.json`` -- the frozen selection: the chosen isobar
  per mixture, the separation spec it implies, the thresholds that chose it,
  and both orderings of every selected ``system_id`` for the hold-out.
* ``reports/tables/process/selection_systems.csv`` -- one row per candidate
  mixture, selected or not, with every criterion's measured value.
* ``reports/tables/process/selection_funnel.csv`` -- where the candidates went.
* ``reports/tables/process/selection_thresholds.csv`` -- the thresholds, so a
  reader can see what was fixed without reading the source.
* ``reports/tables/process/selection_profile.csv`` -- the aggregates quoted in
  the log, so none of them is a number typed at a terminal.
* ``reports/tables/process/selection_psat_spread.csv`` -- per component, how
  far its vapour-pressure correlations disagree over the selected systems'
  temperature range. Not a criterion (see :mod:`thermotfm.process.selection`),
  but the bubble-temperature solve in step 2 reads ``Psat``, so this is the
  risk register for it.

The selection reads measured data only. No method is run here and no method's
score is consulted, which is what the memo's "never select on any method's
score" requires -- so this script cannot be influenced by a result, and running
it again on the same split reproduces the same selection bit for bit.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.process import selection

SPLIT_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: Columns of the frozen record, per selected mixture. Narrower than the
#: screening table on purpose: this file is an input to later steps, so it
#: carries the decision and the design problem, not the diagnostics.
RECORD_COLUMNS = [
    "system_id", "system_id_swapped", "comp1", "comp2", "comp1_name", "comp2_name",
    "cas1", "cas2", "P_Pa", "n_points", "x1_span", "T_min_K", "T_max_K",
    "T_equimolar_K", "light_key", "azeotropic", "x_azeotrope_comp1",
    "x_azeotrope_lk", "x_azeotrope_sd", "z_feed", "x_bottoms", "x_distillate",
    "reference_order", "reference_resid_sd", "reference_y1_max_err",
    "y1_bootstrap_sd",
    "nrtl_a12", "nrtl_a21", "nrtl_b12_K", "nrtl_b21_K", "nrtl_alpha",
    "nrtl_form", "nrtl_rmse", "nrtl_at_bound",
]


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _profile_table(screened: pd.DataFrame, kept: pd.DataFrame) -> pd.DataFrame:
    """Every aggregate the log quotes, computed here and committed.

    CLAUDE.md: a number that cannot be regenerated cannot be checked. These are
    one-line summaries of ``selection_systems.csv``, written by the script that
    wrote it rather than derived afterwards by hand.
    """
    az = kept["azeotropic"].astype(bool) if len(kept) else pd.Series(dtype=bool)
    rows: list[dict] = [
        ("n_candidates", len(screened)),
        ("n_selected", len(kept)),
        ("n_selected_azeotropic", int(az.sum())),
        ("n_selected_zeotropic", int((~az).sum())),
        ("n_holdout_ids", 2 * len(kept)),
        ("n_near_atmospheric_90_110kPa",
         int(((kept["P_Pa"] > 9e4) & (kept["P_Pa"] < 1.1e5)).sum())),
        ("n_light_key_is_component2", int((kept["light_key"] == 2).sum())),
        ("n_multi_pressure_level_mixtures", int((kept["n_pressure_levels"] > 1).sum())),
        ("n_psat_spread_above_10pct",
         int(((kept["psat_spread1"] > 0.10) | (kept["psat_spread2"] > 0.10)).sum())),
        ("n_distinct_components",
         int(pd.concat([kept["comp1_name"], kept["comp2_name"]]).nunique())),
        ("n_nrtl_form_temperature", int((kept["nrtl_form"] == "temperature").sum())),
        ("n_nrtl_at_parameter_bound",
         int(kept["nrtl_at_bound"].astype(bool).sum())),
    ]
    for order in sorted(kept["reference_order"].dropna().astype(int).unique()):
        rows.append((f"n_reference_order_{order}",
                     int((kept["reference_order"] == order).sum())))
    at_bound = kept["nrtl_at_bound"].astype(bool)
    rows += [
        # A bound-hitting fit is non-identifiable, not inaccurate, and the two
        # residuals say so. Quoted in the step 3 log, so it is computed here.
        ("nrtl_rmse_median_at_bound", float(kept.loc[at_bound, "nrtl_rmse"].median())),
        ("nrtl_rmse_median_not_at_bound",
         float(kept.loc[~at_bound, "nrtl_rmse"].median())),
    ]

    frame = pd.DataFrame(rows, columns=["quantity", "value"]).astype({"value": float})

    spans: list[dict] = []
    for column in ("n_points", "x1_span", "T_spread_K", "P_Pa", "nrtl_rmse",
                   "reference_resid_sd", "reference_y1_max_err",
                   "y1_bootstrap_sd", "max_ln_gamma_conflict"):
        values = kept[column].astype(float)
        spans.append({"quantity": column, "min": values.min(),
                      "median": values.median(), "max": values.max()})
    for label, mask in (("azeotropic", az), ("zeotropic", ~az)):
        values = kept.loc[mask, "x_distillate"].astype(float)
        spans.append({"quantity": f"x_distillate_{label}", "min": values.min(),
                      "median": values.median(), "max": values.max()})
    values = kept.loc[az, "x_azeotrope_sd"].astype(float)
    spans.append({"quantity": "x_azeotrope_sd_selected", "min": values.min(),
                  "median": values.median(), "max": values.max()})
    # The multi-source contradiction behind the NRTL exclusions, for the named
    # classics as well as the kept set -- it is the evidence the fork rests on.
    for name in ("ethanol|water", "methanol|water", "acetone|methanol"):
        a, b = name.split("|")
        hit = screened[
            ((screened["comp1_name"] == a) & (screened["comp2_name"] == b))
            | ((screened["comp1_name"] == b) & (screened["comp2_name"] == a))
        ]
        if len(hit):
            spans.append({
                "quantity": f"max_ln_gamma_conflict[{a}+{b}]",
                "min": float("nan"), "median": float("nan"),
                "max": float(hit["max_ln_gamma_conflict"].max()),
            })
    return pd.concat(
        [frame.assign(min=frame["value"], median=frame["value"]).rename(
            columns={"value": "max"})[["quantity", "min", "median", "max"]],
         pd.DataFrame(spans)],
        ignore_index=True,
    )


def _psat_spread_table(kept: pd.DataFrame) -> pd.DataFrame:
    """Per component, the worst correlation disagreement over its systems."""
    halves = [
        kept[[f"comp{i}_name", f"cas{i}", f"psat_spread{i}"]].rename(
            columns={
                f"comp{i}_name": "component",
                f"cas{i}": "cas",
                f"psat_spread{i}": "psat_spread",
            }
        )
        for i in (1, 2)
    ]
    stacked = pd.concat(halves, ignore_index=True)
    out = (
        stacked.groupby(["component", "cas"], as_index=False)
        .agg(max_psat_spread=("psat_spread", "max"), n_systems=("psat_spread", "size"))
        .sort_values("max_psat_spread", ascending=False)
        .reset_index(drop=True)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the reference bootstrap (per-system and stable)")
    parser.add_argument("--limit", type=int, default=None,
                        help="screen only the first N mixtures (for a smoke test)")
    args = parser.parse_args()

    table = d2.load()
    if args.limit is not None:
        keep = sorted(table["system_id"].unique())[: args.limit * 2]
        table = table[table["system_id"].isin(keep)]

    screened = selection.screen(table, seed=args.seed)
    stages = selection.funnel(screened)
    kept = screened[screened["selected"]].copy()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    screened.to_csv(TABLE_DIR / "selection_systems.csv", index=False)
    stages.to_csv(TABLE_DIR / "selection_funnel.csv", index=False)
    pd.DataFrame(
        [{"threshold": k, "value": v} for k, v in selection.thresholds().items()]
    ).to_csv(TABLE_DIR / "selection_thresholds.csv", index=False)

    if len(kept):
        _profile_table(screened, kept).to_csv(
            TABLE_DIR / "selection_profile.csv", index=False
        )
        _psat_spread_table(kept).to_csv(
            TABLE_DIR / "selection_psat_spread.csv", index=False
        )

    records = [
        {c: _jsonable(r.get(c)) for c in RECORD_COLUMNS}
        for r in kept.to_dict("records")
    ]
    SPLIT_PATH.write_text(
        json.dumps(
            {
                "split": "process_d2",
                "source_split": "d2_thermoml",
                "step": "memo 6b step 1",
                "seed": args.seed,
                "thresholds": {k: _jsonable(v) for k, v in selection.thresholds().items()},
                "exclusion_order": list(selection.EXCLUSION_ORDER),
                "n_candidates": int(len(screened)),
                "n_selected": int(len(kept)),
                "n_azeotropic": int(kept["azeotropic"].sum()) if len(kept) else 0,
                "n_zeotropic": int((~kept["azeotropic"].astype(bool)).sum()) if len(kept) else 0,
                "excluded_by_reason": {
                    reason: int((screened["exclusion_reason"] == reason).sum())
                    for reason in selection.EXCLUSION_ORDER
                },
                "holdout_system_ids": selection.selected_ids(screened),
                "systems": records,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"candidates {len(screened):,}")
    print(stages.to_string(index=False))
    if len(kept):
        n_az = int(kept["azeotropic"].sum())
        print(f"\nselected {len(kept)}: {n_az} azeotropic, {len(kept) - n_az} zeotropic")
        print(f"light key = component 2 in {int((kept['light_key'] == 2).sum())}")
        print(f"points/system  min {int(kept['n_points'].min())} "
              f"median {int(kept['n_points'].median())} max {int(kept['n_points'].max())}")
        print(f"pressure  {kept['P_Pa'].min() / 1e3:.1f} - {kept['P_Pa'].max() / 1e3:.1f} kPa "
              f"({int(((kept['P_Pa'] > 9e4) & (kept['P_Pa'] < 1.1e5)).sum())} near atmospheric)")
        print(f"NRTL rmse  median {kept['nrtl_rmse'].median():.4f} "
              f"max {kept['nrtl_rmse'].max():.4f}")
        print(f"y1 bootstrap sd  median {kept['y1_bootstrap_sd'].median():.4f} "
              f"max {kept['y1_bootstrap_sd'].max():.4f}")
        print(f"NRTL on a parameter bound  {int(kept['nrtl_at_bound'].astype(bool).sum())} "
              "systems (non-identifiable, still accurate)")
        touched = ((kept["psat_spread1"] > 0.10) | (kept["psat_spread2"] > 0.10)).sum()
        print(f"Psat disagreement > 10%  in {int(touched)} systems (reported, not gated)")
    print(f"\nfrozen selection -> {SPLIT_PATH.relative_to(REPO_ROOT)}")
    print(f"tables           -> {TABLE_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
