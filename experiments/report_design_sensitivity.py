"""How accurate must the x-y curve be before the design it gives is believable?

    python experiments/report_design_sensitivity.py

Bends each system's reference curve by a known amount, redesigns, and reports
how far the design moves. Reads only the frozen reference designs and the D2
split; calls no model and solves no bubble point, because the bend is applied
to the model-free curve directly.

The number this exists for is the **resolution limit** of the whole
process-level comparison. Two quantities set it:

* the design's **sensitivity** -- how much ``R_min`` moves per one per cent of
  curve error, which turns out to be an amplification rather than a damping;
* the reference's **own uncertainty** -- the bootstrap spread step 3 measured,
  which is what a difference has to clear before it is a difference at all.

Their ratio is the tolerance: the curve error at which the resulting design
first becomes distinguishable from the design the truth gives. Anything inside
it is noise, however the method got there.

Writes `reports/tables/process/design_sensitivity.csv` (one row per system) and
`design_sensitivity_summary.csv`.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.process import isobar, reference, spec
from thermotfm.process import reference_design as rd

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: Size of the bend used to measure the slope, as a fraction of ``ln alpha``.
#: Small enough to be a local derivative, large enough to clear the stage
#: construction's own numerical noise.
PROBE = 0.01


def bent_curve(ref: reference.XYReference, light_key: int, bend: float):
    """The reference curve made uniformly easier or harder by ``bend``.

    Scaling ``ln alpha`` leaves its zero crossing in place, so this moves **how
    hard the separation is** without moving **where the azeotrope is**. That is
    one slice of error space, deliberately: a real prediction also misplaces
    the azeotrope, and that failure is counted separately as a verdict and an
    infeasible rate rather than as a small number.
    """

    def curve(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        inner = spec.to_light_key(x, light_key) if light_key == 2 else x
        y1 = reference.y1_from_ln_alpha(inner, ref.ln_alpha(inner) * (1.0 + bend))
        return 1.0 - y1 if light_key == 2 else y1

    return curve


def sensitivity_for(record: dict, table: pd.DataFrame) -> dict | None:
    """Slope and tolerance for one system, or ``None`` if it cannot be probed."""
    sid = record["system_id"]
    rows = table[table["system_id"] == sid].reset_index(drop=True)
    series = isobar.select_isobar(rows)
    if series is None:
        return None
    idx = series.rows
    ref = reference.fit_reference(
        rows["x1"].to_numpy()[idx], rows["y1"].to_numpy()[idx],
        rows["T_K"].to_numpy()[idx],
    )
    problem = spec.separation_spec(
        light_key=int(record["light_key"]),
        x_azeotrope_comp1=record["x_azeotrope_comp1"],
    )
    light_key = int(record["light_key"])

    base = rd.design_from_curve(bent_curve(ref, light_key, 0.0), problem)
    up = rd.design_from_curve(bent_curve(ref, light_key, PROBE), problem)
    down = rd.design_from_curve(bent_curve(ref, light_key, -PROBE), problem)
    if not (base.feasible and up.feasible and down.feasible):
        return None

    # dR_min per one percentage point of curve error.
    slope = (down.r_min - up.r_min) / 2.0
    band = float(record["boot_r_min_sd"])
    out = {
        "system_id": sid,
        "comp1_name": record["comp1_name"],
        "comp2_name": record["comp2_name"],
        "tier_a": record["tier_a"],
        "azeotropic": record["azeotropic"],
        "r_min": base.r_min,
        "n_stages": base.n_stages,
        "boot_r_min_sd": band,
        "reference_rel_uncertainty": band / base.r_min,
        "d_r_min_per_percent": slope,
        # The amplification: one per cent of curve error becomes this much
        # relative error in the design.
        "amplification": abs(slope) / base.r_min * 100.0 / 100.0,
        "rel_r_min_per_percent": abs(slope) / base.r_min,
        "tolerance_percent": band / abs(slope) if slope else np.nan,
    }
    # Stage counts move in steps, so the smallest bend that changes one is a
    # different and coarser question. Reported because it is what a reader
    # pictures when they hear "the design changed".
    for probe in (0.02, 0.05, 0.10):
        hi = rd.design_from_curve(bent_curve(ref, light_key, probe), problem)
        lo = rd.design_from_curve(bent_curve(ref, light_key, -probe), problem)
        out[f"d_n_stages_at_{int(100 * probe)}pct"] = (
            (hi.n_stages - lo.n_stages) if hi.feasible and lo.feasible else np.nan
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    selection = {
        r["system_id"]: r for r in json.loads(SELECTION_PATH.read_text())["systems"]
    }
    designs = json.loads(REFERENCE_PATH.read_text())["designs"]
    if args.limit:
        designs = designs[: args.limit]
    table = d2.load()

    rows = []
    for design in designs:
        got = sensitivity_for({**selection[design["system_id"]], **design}, table)
        if got is not None:
            rows.append(got)
    frame = pd.DataFrame(rows)

    tier = frame[frame["tier_a"].astype(bool)]
    summary = pd.DataFrame(
        [
            ("n_systems", len(frame)),
            ("n_tier_a", len(tier)),
            ("rel_r_min_per_percent_median",
             float(frame["rel_r_min_per_percent"].median())),
            ("rel_r_min_per_percent_p90",
             float(frame["rel_r_min_per_percent"].quantile(0.9))),
            ("reference_rel_uncertainty_median",
             float(frame["reference_rel_uncertainty"].median())),
            ("tolerance_percent_median", float(frame["tolerance_percent"].median())),
            ("tolerance_percent_p10", float(frame["tolerance_percent"].quantile(0.1))),
            ("tolerance_percent_p90", float(frame["tolerance_percent"].quantile(0.9))),
            ("n_tolerance_below_1pct",
             int((frame["tolerance_percent"] < 1.0).sum())),
            ("tolerance_percent_median_tier_a",
             float(tier["tolerance_percent"].median()) if len(tier) else np.nan),
            ("tolerance_percent_median_azeotropic",
             float(frame.loc[frame["azeotropic"].astype(bool),
                             "tolerance_percent"].median())),
            ("tolerance_percent_median_zeotropic",
             float(frame.loc[~frame["azeotropic"].astype(bool),
                             "tolerance_percent"].median())),
            ("probe_fraction", PROBE),
        ],
        columns=["quantity", "value"],
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE_DIR / "design_sensitivity.csv", index=False)
    summary.to_csv(TABLE_DIR / "design_sensitivity_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\n-> {(TABLE_DIR / 'design_sensitivity.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
