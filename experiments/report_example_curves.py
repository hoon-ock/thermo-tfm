"""Curve-level numbers for the two worked example mixtures of the paper.

    PYTHONPATH=src python experiments/report_example_curves.py

The 'Two example mixtures' paragraphs quote quantities read off the drawn
curves -- how far each x-y curve is from the reference, how much
``ln alpha_12`` moves across composition, its value at the feed, its slope,
and where each method puts the azeotrope. The chain figure draws them and no
table carried them. This writes them, one row per (mixture, curve), from the
same `report_process_chain.collect` call the figure uses, so the numbers
describe exactly the repeat that is drawn.

**Calls no model.** Writes
`reports/tables/process/example_curves_<tag>.csv`.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.process import reference, spec

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
DEFAULT_MIXTURES = "m-xylene styrene,dimethyl carbonate isopropanol"

#: The grid the figure's curve panels are drawn on, in light-key terms.
GRID = np.linspace(0.0, 1.0, 401)[1:-1]


def _load_chain():
    path = Path(__file__).with_name("report_process_chain.py")
    module_spec = importlib.util.spec_from_file_location("report_process_chain", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _zero_crossings(x: np.ndarray, v: np.ndarray) -> list[float]:
    """Compositions where ``v`` changes sign, by linear interpolation."""
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return [float(x[i] - v[i] * (x[i + 1] - x[i]) / (v[i + 1] - v[i])) for i in idx]


def curve_row(y_lk_of, ref_y: np.ndarray, ref_ln_alpha: np.ndarray,
              z_feed: float, x_d: float,
              span: tuple[float, float]) -> dict[str, float]:
    """Everything the prose reads off one x-y curve.

    ``span`` is the measured composition range. The ``*_measured_span``
    columns restrict to it, because outside it the reference is an
    extrapolated polynomial and a distance from it means little.
    """
    y = np.asarray(y_lk_of(GRID), dtype=float)
    ln_alpha = reference.ln_alpha_measured(GRID, y)
    y_star = float(np.asarray(y_lk_of(np.array([z_feed])))[0])
    feed_ln_alpha = float(
        reference.ln_alpha_measured(np.array([z_feed]), np.array([y_star]))[0]
    )
    d_alpha = np.abs(ln_alpha - ref_ln_alpha)
    low = GRID <= 0.5
    inside = (GRID >= span[0]) & (GRID <= span[1])
    roots = _zero_crossings(GRID, ln_alpha)
    return {
        "ln_alpha_min": float(ln_alpha.min()),
        "ln_alpha_max": float(ln_alpha.max()),
        "ln_alpha_range": float(np.ptp(ln_alpha)),
        "ln_alpha_slope_lstsq": float(np.polyfit(GRID, ln_alpha, 1)[0]),
        "ln_alpha_at_feed": feed_ln_alpha,
        "y_star": y_star,
        "x_d_minus_y_star": float(x_d - y_star),
        "r_min_from_curve": (
            float((x_d - y_star) / (y_star - z_feed))
            if y_star > z_feed else float("nan")
        ),
        "max_abs_dy_vs_reference": float(np.max(np.abs(y - ref_y))),
        "max_abs_dlnalpha_x_le_0p5": float(d_alpha[low].max()),
        "max_abs_dlnalpha_x_gt_0p5": float(d_alpha[~low].max()),
        "ln_alpha_range_measured_span": float(np.ptp(ln_alpha[inside])),
        "max_abs_dy_vs_reference_measured_span": float(
            np.max(np.abs(y - ref_y)[inside])),
        "max_abs_dlnalpha_x_le_0p5_measured_span": float(
            d_alpha[low & inside].max()),
        "max_abs_dlnalpha_x_gt_0p5_measured_span": float(
            d_alpha[~low & inside].max()),
        "n_azeotrope_crossings": len(roots),
        "x_azeotrope": roots[0] if roots else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="process_tiera")
    parser.add_argument("--placement", default="spread")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--only", default=DEFAULT_MIXTURES)
    args = parser.parse_args()

    chain = _load_chain()
    cases, _config, _resolution = chain.collect(
        None, args.tag, args.placement, args.k, args.only)

    rows = []
    for case in cases:
        record, problem, obs = case["record"], case["problem"], case["obs"]
        lk = problem.light_key
        ref_of = spec.light_key_curve(case["xy_ref"].y1, lk)
        ref_y = np.asarray(ref_of(GRID), dtype=float)
        ref_ln_alpha = reference.ln_alpha_measured(GRID, ref_y)

        x_obs = spec.to_light_key(obs["x1"], lk)
        y_obs = spec.to_light_key(obs["y1"], lk)
        measured = reference.ln_alpha_measured(x_obs, y_obs)
        shots = case["shot_rows"]
        common = {
            "system": f"{record['comp1_name']} + {record['comp2_name']}",
            "system_id": case["sid"],
            "light_key": record[f"comp{lk}_name"],
            "P_kPa": record["P_Pa"] / 1000.0,
            "k": args.k, "placement": args.placement,
            "drawn_seed": case["seed"], "drawn_draw": case["draw"],
            "z_feed": problem.z_feed, "x_distillate_spec": problem.x_distillate,
            "x_azeotrope_measured": problem.x_azeotrope,
            "x_measured_min": float(x_obs.min()),
            "x_measured_max": float(x_obs.max()),
            "shot_x_light_key": ";".join(f"{v:.4f}" for v in x_obs[shots]),
            "measured_ln_alpha_slope_lstsq": float(np.polyfit(x_obs, measured, 1)[0]),
            "measured_ln_alpha_mean": float(measured.mean()),
        }
        curves = {"reference": ref_of}
        for method, _path, _label in chain.LINES:
            curve = case["curves"].get(method)
            if curve is not None:
                curves[method] = spec.light_key_curve(curve.y1_of, lk)
        for name, y_of in curves.items():
            rows.append({**common, "curve": name,
                         **curve_row(y_of, ref_y, ref_ln_alpha,
                                     problem.z_feed, problem.x_distillate,
                                     (float(x_obs.min()), float(x_obs.max())))})

    out = pd.DataFrame(rows)
    # Spread between the three methods at the feed, which the prose quotes.
    methods = out[out["curve"] != "reference"]
    for column in ("ln_alpha_at_feed", "y_star", "r_min_from_curve"):
        span = methods.groupby("system_id")[column].agg(np.ptp)
        out[f"{column}_method_span"] = out["system_id"].map(span)

    path = TABLE_DIR / f"example_curves_{args.tag}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)}  ({len(out)} rows)")
    print(out.drop(columns=["system_id"]).T.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
