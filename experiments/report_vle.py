"""The predicted coefficients as a VLE table: pressure, vapour composition, volatility.

    python experiments/report_vle.py

Modified Raoult run forward on the saved curves, gated by the round-trip
identity. Writes the `pxy` figure family.
"""

from __future__ import annotations

import json
import re
import textwrap

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.eval import guards, vle
from thermotfm.reports.figures import (FIGURE_DIR, PXY_FIGURE_DIR,
                                       TYPE, panel_tag,
                                       PXY_TABLE_DIR, _color, _style,
                                       method_label, mixture_label,
                                       pxy_name)
from thermotfm.tasks.cross_system import DEFAULT_N_CONTEXT
from thermotfm.tasks.dense_grid import DEFAULT_N_GRID

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36c"

SPLIT = "d1_thermoml"

#: The window `DenseGridTask` itself uses when an exact temperature match is
#: too thin. Reused rather than chosen, so this step inherits an argument the
#: project already made instead of inventing a looser one.
WINDOW_K = 8.0

#: Reconstructing the measured pressure from the measured gamma is an identity,
#: so anything above rounding here means the Psat path is wrong rather than the
#: model. Kept generous: it is a wiring check, not a result.
ROUND_TRIP_TOL_PCT = 0.05

#: The same wiring check for the vapour composition, in mole fraction. Looser
#: in spirit than it looks: a closing loop lands at 1e-15, and the measured
#: `y1` are reported to four decimals, so anything above this is arithmetic
#: rather than rounding.
ROUND_TRIP_TOL_Y1 = 1e-4


#: The validated SMILES -> CAS lookup, the saturation-pressure path and the
#: modified-Raoult relation all live in `thermotfm.eval.vle`; this step is the
#: driver that reads saved curves and reports.
CAS_OVERRIDES = vle.CAS_OVERRIDES
_canonical = vle.canonical_smiles
_cas_lookup = vle.cas_lookup


def _psat(cas: str, T_K: np.ndarray) -> np.ndarray:
    return vle.psat_pa(cas, T_K)


def runs_with_curves() -> list[str]:
    """Every eval directory that kept dense-grid curves, newest naming first."""
    return sorted(
        d.name for d in EVAL_DIR.glob("*") if (d / "curves.parquet").exists()
    )


def shot_rows(table: pd.DataFrame, T_grid: float, k: int,
              x_range: tuple[float, float] | None = None,
              x_fraction: float | None = None) -> np.ndarray:
    """Positional indices of the rows handed to the model as its k measurements.

    Reconstructed rather than recorded, which is sound because the selection is
    deterministic: `DenseGridTask.select_rows` picks the window around the grid
    temperature and `CrossSystemTask._spread_positions` picks k positions in
    it, and neither draws a random number.

    **This is the correction that matters.** The shots come from the rows
    around the grid temperature and the bubble point is scored on the rows
    around the grid temperature, so without this the model is graded partly on
    its own inputs. Measured on the k = 5 ladder: **195 of 571 scored rows
    (34.2%)** were shots, a median of 5 of 11 per system.
    """
    return guards.shot_row_indices(
        table, T_grid, k, window_K=WINDOW_K, n_grid=DEFAULT_N_GRID,
        x_range=x_range, x_fraction=x_fraction,
    )


def bubble_point(
    curves: pd.DataFrame,
    measured: pd.DataFrame,
    cas_cache: dict[str, str | None],
    k: int,
    x_range: tuple[float, float] | None = None,
    x_fraction: float | None = None,
) -> pd.DataFrame:
    """One row per (method, seed, system): pressure error and the azeotrope call.

    The gamma curve is interpolated onto each measured composition rather than
    the measurement being snapped to the grid: the grid is ours and dense, the
    measurements are the data.

    **Rows given to the model as shots are excluded from the score.** They sit
    in the same temperature window the grid was built on, so scoring them would
    grade the model on its own context -- 34.2% of the rows at k = 5.
    `P_mape_pct_with_shots` keeps the contaminated figure beside the clean one
    so the size of that effect stays visible rather than being quietly removed.

    ``k`` is an argument and not a column read off ``curves`` because the first
    version read it off the frame, the runner never writes it there, and the
    exclusion silently did nothing -- the same shape of failure as the knob it
    exists to correct for.
    """
    rows: list[dict] = []
    for (method, seed, sid), g in curves.groupby(["method", "seed", schema.SYSTEM_ID]):
        g = g.sort_values("x1")
        T_grid = float(g["T_K"].iloc[0])
        sys_rows = measured[measured[schema.SYSTEM_ID] == sid]
        if sys_rows.empty:
            continue
        near = sys_rows[(sys_rows[schema.T_K] - T_grid).abs() <= WINDOW_K]
        if near.empty:
            continue

        c1, c2 = str(near["comp1"].iloc[0]), str(near["comp2"].iloc[0])
        cas1, cas2 = _cas_lookup(c1, cas_cache), _cas_lookup(c2, cas_cache)
        if cas1 is None or cas2 is None:
            rows.append(
                {
                    "method": method, "seed": int(seed), "system_id": sid,
                    "n_rows": 0, "unresolved_component": True,
                }
            )
            continue

        # Drop the rows the model was handed. `sys_rows` is reset so the
        # positional indices `shot_rows` returns line up with it.
        sys_reset = sys_rows.reset_index(drop=True)
        shots = shot_rows(sys_reset, T_grid, int(k), x_range=x_range,
                          x_fraction=x_fraction)
        in_window = np.flatnonzero(
            (sys_reset[schema.T_K] - T_grid).abs().to_numpy() <= WINDOW_K
        )
        held_out = np.setdiff1d(in_window, shots)
        n_shot_excluded = int(in_window.size - held_out.size)
        if held_out.size == 0:
            rows.append(
                {
                    "method": method, "seed": int(seed), "system_id": sid,
                    "n_rows": 0, "n_rows_shot_excluded": n_shot_excluded,
                    "all_rows_were_shots": True, "unresolved_component": False,
                }
            )
            continue
        scored = sys_reset.iloc[held_out]
        with_shots = sys_reset.iloc[in_window]

        x1 = scored["x1"].to_numpy()
        T = scored[schema.T_K].to_numpy()
        P_meas = scored["P_Pa"].to_numpy()
        p1, p2 = _psat(cas1, T), _psat(cas2, T)

        # The model's curve, read at the measured compositions.
        l1 = np.interp(x1, g["x1"].to_numpy(), g["ln_gamma1"].to_numpy())
        l2 = np.interp(x1, g["x1"].to_numpy(), g["ln_gamma2"].to_numpy())
        point = vle.vle_from_gamma(x1, l1, l2, p1, p2)
        P_pred = point.P_Pa
        err = 100.0 * (P_pred - P_meas) / P_meas

        # The two companions a VLE table always reports beside the pressure.
        #
        # `y1` is read against the measurement directly. The relative
        # volatility is read against the measured gamma rather than against
        # The measured `y1`, because `alpha = (y1/x1)/(y2/x2)` divides by a
        # mole fraction twice and blows up at both ends, while
        # `alpha = gamma1 Psat1 / (gamma2 Psat2)` is finite everywhere and is
        # The same number -- D1's gamma were inverted out of the measured
        # `(T, P, x, y)` through exactly this relation.
        #
        # **Why alpha is the quantity the coupling should hurt.** The pressure
        # Is a mole-fraction-weighted *sum* of the two gamma, so an error in
        # The dilute one is multiplied by a small weight before it reaches the
        # answer. The volatility is their *ratio*: ln alpha = ln gamma1 -
        # ln gamma2 + ln(Psat1/Psat2), the Psat term cancels between predicted
        # and measured, and what is left is exactly the error in the
        # *difference* of the two coefficients -- which is what a pair that
        # disagrees with itself gets wrong.
        y1_pred = point.y1
        ln_alpha_pred = point.ln_alpha
        ln_alpha_meas = vle.ln_alpha_from_gamma(
            scored["ln_gamma1"].to_numpy(), scored["ln_gamma2"].to_numpy(), p1, p2
        )
        d_ln_alpha = ln_alpha_pred - ln_alpha_meas
        finite_alpha = np.isfinite(d_ln_alpha)
        if "y1" in scored:
            y1_meas = scored["y1"].to_numpy()
            ok_y = np.isfinite(y1_meas) & (y1_meas > 0.0) & (y1_meas < 1.0)
        else:
            y1_meas = np.full_like(x1, np.nan)
            ok_y = np.zeros_like(x1, dtype=bool)
        dy = y1_pred - y1_meas

        # The same quantity on every window row, shots included -- what this
        # script reported before the contamination was found.
        xw = with_shots["x1"].to_numpy()
        Tw = with_shots[schema.T_K].to_numpy()
        Pw = with_shots["P_Pa"].to_numpy()
        lw1 = np.interp(xw, g["x1"].to_numpy(), g["ln_gamma1"].to_numpy())
        lw2 = np.interp(xw, g["x1"].to_numpy(), g["ln_gamma2"].to_numpy())
        Pw_pred = vle.vle_from_gamma(
            xw, lw1, lw2, _psat(cas1, Tw), _psat(cas2, Tw)
        ).P_Pa
        err_with_shots = 100.0 * (Pw_pred - Pw) / Pw

        # The azeotrope, from the dense grid rather than the few measured rows:
        # A sign change of y1 - x1 anywhere the curve covers.
        gx = g["x1"].to_numpy()
        p1g = _psat(cas1, np.full_like(gx, T_grid))
        p2g = _psat(cas2, np.full_like(gx, T_grid))
        pred_az = vle.has_azeotrope(
            gx, g["ln_gamma1"].to_numpy(), g["ln_gamma2"].to_numpy(), p1g, p2g
        )

        # The measurement's own answer, where the rows bracket it at all.
        meas_delta = scored["y1"].to_numpy() - x1 if "y1" in scored else np.array([])
        meas_az = bool(np.any(np.diff(np.sign(meas_delta)) != 0)) if meas_delta.size > 1 else None

        exact = np.isclose(T, T_grid)
        rows.append(
            {
                "method": method,
                "seed": int(seed),
                "system_id": sid,
                "T_grid_K": T_grid,
                "n_rows": int(len(x1)),
                "n_rows_shot_excluded": n_shot_excluded,
                "all_rows_were_shots": False,
                "n_rows_exact_T": int(exact.sum()),
                "median_abs_dT_K": float(np.median(np.abs(T - T_grid))),
                "P_mape_pct": float(np.mean(np.abs(err))),
                "P_mape_pct_with_shots": float(np.mean(np.abs(err_with_shots))),
                "P_mape_pct_exact_T": float(np.mean(np.abs(err[exact]))) if exact.any() else np.nan,
                "P_bias_pct": float(np.mean(err)),
                "P_rmse_kPa": float(np.sqrt(np.mean((P_pred - P_meas) ** 2)) / 1000.0),
                "P_meas_median_kPa": float(np.median(P_meas) / 1000.0),
                "y1_aad": float(np.mean(np.abs(dy[ok_y]))) if ok_y.any() else np.nan,
                "y1_bias": float(np.mean(dy[ok_y])) if ok_y.any() else np.nan,
                "y1_max_abs": float(np.max(np.abs(dy[ok_y]))) if ok_y.any() else np.nan,
                "n_rows_y1": int(ok_y.sum()),
                "ln_alpha_mae": (
                    float(np.mean(np.abs(d_ln_alpha[finite_alpha])))
                    if finite_alpha.any() else np.nan
                ),
                "ln_alpha_bias": (
                    float(np.mean(d_ln_alpha[finite_alpha]))
                    if finite_alpha.any() else np.nan
                ),
                "alpha_mape_pct": (
                    float(np.mean(np.abs(np.expm1(d_ln_alpha[finite_alpha])))) * 100.0
                    if finite_alpha.any() else np.nan
                ),
                "n_rows_alpha": int(finite_alpha.sum()),
                "azeotrope_predicted": pred_az,
                "azeotrope_measured": meas_az,
                "unresolved_component": False,
            }
        )
    return pd.DataFrame(rows)


def run_shot_window(run: str) -> dict:
    """How this run restricted its k shots, as kwargs for :func:`shot_rows`.

    Read from the run's own resolved config rather than from a map kept by
    hand. `bubble_point` excludes the handed-over rows from the score by
    *reconstructing* which ones they were, and the reconstruction returns
    spread positions unless it is told the restriction -- so a map that fell
    behind a config would exclude the wrong rows and the error would look like
    an accuracy.

    The one-sided rule confines the shots to the lower fraction of each
    system's *own* range, which is not an absolute band: a system spanning
    0.2-0.6 has rows below 0.5 but its own lower half ends at 0.4.
    """
    path = EVAL_DIR / run / "config.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text())
    ctx = cfg.get("cross_system_context") or {}
    if ctx.get("shot_rule") != "onesided":
        return {}
    if ctx.get("shot_axis", "x") != "x":
        return {}
    return {"x_fraction": float(ctx.get("shot_fraction", 0.5))}


def run_family(run: str) -> str:
    """``s24b_s0`` -> ``s24b``; the seed is a column, the run family is not.

    the consistency-against-k run's names carry the rung too (``s36b_base_d1_k2_s1``), and `k` is
    pulled out separately so the ladder reads as a column rather than as three
    unrelated families.

    **The seed is optional in the same way the rung is.** the out-of-distribution study's one-sided
    runs are named ``s36bx_d1_k2`` -- rung, no seed -- and the stricter
    pattern left the rung glued to the family, which filed `s36bx_d1_k2` and
    `s36bx_d1_k5` as two unrelated families and, worse, made
    :func:`run_shot_window` miss them: their shots were then reconstructed as
    spread positions, so the *wrong* rows were excluded from their score.
    """
    return re.sub(r"(_k\d+)?(_s\d+)?$", "", str(run))


def run_k(run: str) -> int:
    """The rung a run scored, from its name. 0 for runs that predate the ladder.

    the dense-grid consistency run, the Gaussian-process comparison, the prior ablations
    and the continued-pretraining run all conditioned on other mixtures alone, which
    is k = 0 -- and that is not an assumption about their names: every one of
    their configs sets `cross_system_context.k: 0`.
    """
    # The seed suffix is optional: the out-of-distribution study's one-sided runs are named
    # `s36bx_d1_k2`, with the rung and no seed, and the stricter pattern
    # returned 0 for them -- which filed a k = 2 run as zero-shot.
    m = re.search(r"_k(\d+)(?:_s\d+)?$", str(run))
    return int(m.group(1)) if m else 0


def run_overlap(detail: pd.DataFrame) -> pd.DataFrame:
    """Cells scored by more than one run family, and how far apart they land.

    These are **not duplicates**. The same system under two runs is the same
    system conditioned on two different cross-system context pools, which is
    why the Gaussian-process comparison recorded that it is not poolable with the cross-
    system benchmark. Measured here, the two
    pools move a system's bubble-point error by up to several points -- so the
    run family stays in the key rather than being averaged away, and this table
    is the evidence for that choice.
    """
    rows = []
    for k, g in detail.groupby(["method", "k", "seed", schema.SYSTEM_ID], sort=False):
        fams = sorted(set(g["run_family"]))
        if len(fams) < 2:
            continue
        v = g["P_mape_pct"].to_numpy()
        rows.append(
            {
                "method": k[0], "k": int(k[1]), "seed": int(k[2]), "system_id": k[3],
                "run_families": " | ".join(fams),
                "P_mape_pct_min": float(np.nanmin(v)),
                "P_mape_pct_max": float(np.nanmax(v)),
                "P_mape_pct_spread": float(np.nanmax(v) - np.nanmin(v)),
            }
        )
    return pd.DataFrame(rows)


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Median over systems, then mean +/- std over seeds -- the k-ladder study's statistic.

    Per-system first for the reason the k-ladder study states: D1 systems differ by an order
    of magnitude in row count, and a row-weighted mean lets the largest few
    decide the comparison.
    """
    ok = detail[~detail["unresolved_component"].astype(bool)]
    if "all_rows_were_shots" in ok:
        ok = ok[~ok["all_rows_were_shots"].astype(bool)]
    if ok.empty:
        return pd.DataFrame()
    per_seed = (
        ok.groupby(["run_family", "k", "method", "seed"])
        .agg(
            median_P_mape_pct=("P_mape_pct", "median"),
            median_P_mape_pct_with_shots=("P_mape_pct_with_shots", "median"),
            n_rows_shot_excluded=("n_rows_shot_excluded", "sum"),
            median_P_mape_pct_exact_T=("P_mape_pct_exact_T", "median"),
            median_P_bias_pct=("P_bias_pct", "median"),
            median_P_rmse_kPa=("P_rmse_kPa", "median"),
            median_y1_aad=("y1_aad", "median"),
            median_y1_bias=("y1_bias", "median"),
            median_ln_alpha_mae=("ln_alpha_mae", "median"),
            median_alpha_mape_pct=("alpha_mape_pct", "median"),
            worst_y1_aad=("y1_aad", "max"),
            n_rows_y1=("n_rows_y1", "sum"),
            worst_P_mape_pct=("P_mape_pct", "max"),
            best_P_mape_pct=("P_mape_pct", "min"),
            n_systems=("system_id", "nunique"),
            n_rows=("n_rows", "sum"),
        )
        .reset_index()
    )
    # Agreement needs two columns at once, which `agg` cannot see, so it is a
    # second pass joined on. Systems whose measured rows never bracket an
    # azeotrope are dropped rather than scored as agreement: an absent
    # crossing is not evidence of no azeotrope.
    agree = (
        ok.dropna(subset=["azeotrope_measured"])
        .assign(hit=lambda f: f["azeotrope_predicted"].astype(bool)
                == f["azeotrope_measured"].astype(bool))
        .groupby(["run_family", "k", "method", "seed"])
        .agg(azeotrope_agreement=("hit", "mean"), n_azeotrope_scored=("hit", "size"))
        .reset_index()
    )
    per_seed = per_seed.merge(agree, on=["run_family", "k", "method", "seed"], how="left")

    out = (
        per_seed.groupby(["run_family", "k", "method"])
        .agg(
            P_mape_pct_mean=("median_P_mape_pct", "mean"),
            P_mape_pct_std=("median_P_mape_pct", "std"),
            P_mape_pct_with_shots_mean=("median_P_mape_pct_with_shots", "mean"),
            n_rows_shot_excluded=("n_rows_shot_excluded", "max"),
            P_mape_pct_exact_T_mean=("median_P_mape_pct_exact_T", "mean"),
            P_bias_pct_mean=("median_P_bias_pct", "mean"),
            P_rmse_kPa_mean=("median_P_rmse_kPa", "mean"),
            y1_aad_mean=("median_y1_aad", "mean"),
            y1_aad_std=("median_y1_aad", "std"),
            y1_bias_mean=("median_y1_bias", "mean"),
            worst_system_y1_aad=("worst_y1_aad", "mean"),
            ln_alpha_mae_mean=("median_ln_alpha_mae", "mean"),
            ln_alpha_mae_std=("median_ln_alpha_mae", "std"),
            alpha_mape_pct_mean=("median_alpha_mape_pct", "mean"),
            alpha_mape_pct_std=("median_alpha_mape_pct", "std"),
            n_rows_y1=("n_rows_y1", "max"),
            worst_system_P_mape_pct=("worst_P_mape_pct", "mean"),
            best_system_P_mape_pct=("best_P_mape_pct", "mean"),
            azeotrope_agreement_mean=("azeotrope_agreement", "mean"),
            n_azeotrope_scored=("n_azeotrope_scored", "max"),
            n_systems=("n_systems", "max"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
        .sort_values(["k", "P_mape_pct_mean"])
    )
    return out


# -- figure ----------------------------------------------------------------- #


#: The consistency-against-k run writes the two continued-pretraining variants under
#: their own names; here they both
#: arrive as `tabicl_s34` and the run family says which.
VARIANT_FROM_FAMILY = {
    "variant_thermo_d1_n1000": "tabicl_thermo",
    "variant_general_d1_n1000": "tabicl_general",
}

#: The run whose rows carry the frozen methods and the baselines.
LADDER_FAMILY = "d1_spread_n1000"

#: Left out of the two error figures (user, 2026-11-17). `constant` predicts
#: The dataset mean, so on a pressure-error axis it sits an order of
#: magnitude above everything and sets the range the real methods are then
#: squeezed into. The two the continued-pretraining run checkpoints are this project's own proposals
#: and have their own figures -- F3, F5 and the continued-pretraining run report. All three stay
#: in `report_vle.csv` and `s36c_per_system.csv`.
NOT_DRAWN_ERROR = ("constant", "tabicl_general", "tabicl_thermo")

#: **Current practice has two halves and both are drawn** (user, 2026-12-07).
#: `nrtl_fit_target` was missing from this tuple, and the figure log recorded
#: the absence as a data gap -- "`pxy_vle_d1_k_ladder.csv` has no rows for
#: it". It is not: the rows are in `s36c_bubble_point.csv` under the ladder
#: family, on the same 40/40/36 systems and the same three seeds as the
#: frozen models, and this tuple is what dropped them before the table was
#: written. So the ladder compared against the half of practice that cannot
#: read a measurement and left out the half that can -- which is the stronger
#: half at k = 1 (1.26% against the released models' 1.40-1.80%) and still
#: within a factor of 1.4 at k = 5.
#:
#: **k = 0 is genuinely absent and stays absent**: a two-parameter fit to
#: zero points is not defined, so the series starts at k = 1 rather than
#: being drawn flat or interpolated. Every panel here reaches
#: `g[col].isna().all()`/`g.empty` by method, so a short series is drawn
#: short.
DRAWN = (
    "tabicl", "tabpfn", "causilo", "tabdpt",
    "tabicl_general", "tabicl_thermo", "xgboost", "unifac",
    "nrtl_fit_target", "constant",
)

#: `constant` is kept off the diagnostic panel **by name**, not by a test for a
#: zero residual. Its Gibbs-Duhem is 2.99e-14, not 0, so a `y > 0` filter lets
#: it through -- and at 1e-14 it stretches a log axis over fourteen decades and
#: crushes the four that carry the result. The first render did exactly that
#: while the caption said it had been omitted.
LEFT_DRAWN = tuple(m for m in DRAWN if m != "constant")


def _save_fig(fig_, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


def _ladder_keep(frame: pd.DataFrame) -> pd.DataFrame:
    """The consistency-against-k run ladder: the base family, plus each the continued-
    pretraining run checkpoint renamed.

    The two checkpoints each ride in their own run family, under whatever
    method name the config gave the tabicl-typed row, because
    ``--model-path`` rewrites every tabicl-typed method in a config. They
    have to be renamed to the variant to appear at all.

    **A variant family carries more than its checkpoint**, and that is what
    the previous version of this got wrong. `s36b_s34_*_d1` runs its config's
    `constant` row as well, because the collapse detector is in every pass.
    Renaming *by family* renamed that too, so the mean-predictor's 17% was
    drawn a second time under the variant's name -- the vertical spikes in
    F5's right-hand panel, which read as a line jumping rather than as a
    stray series. The `dup` filter meant to catch it tested the name after
    the rename, by which point no row was called `constant` any more.

    The rule here does not hardcode the checkpoint's method name: in a
    variant family, keep exactly the methods the base family does **not**
    already have. Those are the checkpoint rows; anything else is a second
    copy of a baseline that is already drawn once.
    """
    base = frame[frame["run_family"] == LADDER_FAMILY]
    shared = set(base["method"])
    var = frame[frame["run_family"].isin(VARIANT_FROM_FAMILY)
                & ~frame["method"].isin(shared)].copy()
    var["method"] = var["run_family"].map(VARIANT_FROM_FAMILY)
    return pd.concat([base, var], ignore_index=True)


def _ladder_detail(detail: pd.DataFrame) -> pd.DataFrame:
    """:func:`_ladder_keep` on the per-system rows."""
    return _ladder_keep(detail)


def _ladder_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """:func:`_ladder_keep` on the summary rows, which is what F5 draws."""
    return _ladder_keep(summary)


def decoupling_figure(summary: pd.DataFrame, consistency_path):
    """The point of the consistency-against-k run and the bubble-point step together, on one k axis.

    Left: the Gibbs-Duhem residual barely moves and stays four decades above a
    parametric model. Right: the bubble-point error computed **from those very
    curves** falls by a factor of six and passes UNIFAC.

    Two tables cannot make that comparison; the reader has to hold one column
    in their head while reading the other, and the whole claim is the contrast.
    One figure, same x, same models, same 40 systems.
    """
    if summary.empty or not consistency_path.exists():
        return None
    cons = pd.read_csv(consistency_path)
    right = _ladder_frame(summary)
    if right.empty:
        return None

    ks = sorted(set(right["k"]) & set(cons["k"]))
    if len(ks) < 2:
        return None
    pos = {int(k): i for i, k in enumerate(ks)}
    fig_, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))

    # Left: what the diagnostic says.
    for method in LEFT_DRAWN:
        g = cons[(cons["method"] == method) & (cons["k"].isin(ks))].sort_values("k")
        if g.empty or "gd_residual_norm_mean" not in g:
            continue
        y = g["gd_residual_norm_mean"].to_numpy()
        if not np.all(y > 0):
            continue
        ls, marker = _style(method)
        axes[0].plot([pos[int(k)] for k in g["k"]], y, color=_color(method),
                     label=method, ls=ls, marker=marker,
                     lw=2.4 if method == "unifac" else 1.7, ms=5.5,
                     zorder=4 if method == "unifac" else 3)

    # Right: what it costs.
    #
    # **Only methods the left panel can also draw.** The whole figure is one
    # model's diagnostic beside the same model's cost, so a line with no
    # counterpart on the left has no contrast to contribute and invites the
    # reader to pair it with whatever is nearest. `nrtl_fit_target` is the
    # case that forced the rule: it joined `DRAWN` for the k ladder
    # (2026-12-07) and the consistency run never scored it, so it would
    # appear on the right alone. `constant` and the two continued-pretrained
    # checkpoints are in `s36b_ladder.csv` and stay on both sides.
    diagnosed = set(cons["method"])
    for method in DRAWN:
        if method not in diagnosed:
            continue
        # Both panels are drawn on the shared rungs -- `pos` is built from the
        # intersection, so a rung only one side carries has no x position.
        # The left panel filtered and this one did not, which never showed
        # while every family happened to carry the same ladder.
        g = right[(right["method"] == method)
                  & right["k"].isin(ks)].sort_values("k")
        if g.empty:
            continue
        y = g["P_mape_pct_mean"].to_numpy()
        e = g["P_mape_pct_std"].fillna(0.0).to_numpy()
        x = [pos[int(k)] for k in g["k"]]
        ls, marker = _style(method)
        axes[1].plot(x, y, color=_color(method), label=method, ls=ls, marker=marker,
                     lw=2.4 if method == "unifac" else 1.7, ms=5.5,
                     zorder=4 if method == "unifac" else 3)
        if np.all(y - e > 0):
            axes[1].fill_between(x, y - e, y + e, color=_color(method),
                                 alpha=0.13, lw=0, zorder=1)

    for ax, title in zip(
        axes,
        ("the diagnostic: Gibbs-Duhem residual",
         "what it costs: bubble-point error [% of P]"),
        strict=True,
    ):
        ax.set_yscale("log")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(int(k)) for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        ax.set_xlabel("k measurements on the target system")
        ax.set_ylabel(title)
        ax.grid(alpha=0.22, which="both")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig_.tight_layout(rect=(0, 0.30, 1, 0.91))
    fig_.legend(handles, labels, frameon=False, ncol=5,
                loc="upper center", bbox_to_anchor=(0.5, 0.275))
    return _save_fig(fig_, "s36c_decoupling.png")


def _system_strip(ax, per: pd.DataFrame, order, at_label: str,
                  extra: dict | None = None) -> pd.DataFrame:
    """One dot per system, so a median has its distribution behind it.

    The median is what every table in this step reports, and on this quantity
    it is not the whole answer: a method sitting at half a percent in the
    median can still be several percent out on an individual mixture, which
    is the number a process engineer would feel.
    """
    per = per[~per["unresolved_component"].astype(bool)]
    if "all_rows_were_shots" in per:
        per = per[~per["all_rows_were_shots"].astype(bool)]
    # **One dot per system, which means averaging the seeds first.** The
    # per-system rows are one per (method, seed, system), so plotting them
    # raw puts a dot on every mixture once per seed and the axis label --
    # with the `n_systems` column beside it -- would be counting cells.
    #
    # The seeds a system is averaged over are **not three**: the held-out
    # partition is drawn per seed, so the three seeds score overlapping but
    # different sets, and the union is far larger than any one seed's 40.
    # `n_seeds_min`/`n_seeds_max` carry that, and the captions print it
    # rather than leaving "averaged over seeds" to be read as all of them.
    per = (per.groupby(["method", schema.SYSTEM_ID], as_index=False)
              .agg(P_mape_pct=("P_mape_pct", "mean"),
                   n_seeds=("seed", "nunique")))
    rows = []
    for i, method in enumerate(order):
        g = per[per["method"] == method]
        if g.empty:
            continue
        v = g["P_mape_pct"].to_numpy()
        jitter = np.linspace(-0.17, 0.17, v.size)
        ax.plot(v, np.full_like(v, i, dtype=float) + jitter, "o", ms=3.4,
                mfc=_color(method), mec="none", alpha=0.45, ls="none", zorder=2)
        ax.plot([np.median(v)], [i], "|", ms=22, mew=2.4, color=_color(method),
                zorder=4)
        rows.append({
            "method": method, **(extra or {}), "n_systems": int(v.size),
            "n_seeds_min": int(g["n_seeds"].min()),
            "n_seeds_max": int(g["n_seeds"].max()),
            "median_pct": float(np.median(v)),
            "p90_pct": float(np.percentile(v, 90)),
            "max_pct": float(v.max()),
            "n_systems_over_5pct": int((v > 5.0).sum()),
        })
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([method_label(m) for m in order])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Bubble-point error [% of measured $P$]")
    ax.set_title(f"One dot per system, {at_label}")
    ax.grid(alpha=0.25, lw=0.5, axis="x", which="both")
    return pd.DataFrame(rows)


def _error_undrawn_note(summary: pd.DataFrame) -> str:
    """Names what the tables carry and the error figures leave out."""
    gone = [m for m in NOT_DRAWN_ERROR if m in set(summary["method"])
            or m in set(VARIANT_FROM_FAMILY.values())]
    if not gone:
        return ""
    return (", ".join(method_label(m) for m in gone)
            + (" is" if len(gone) == 1 else " are")
            + " measured and in report_vle.csv, but not drawn here: "
              "the mean-predictor sets the axis range rather than the "
              "comparison, and the two continued-pretrained checkpoints have "
              "their own figures.")


def _k_ladder_panel(ax, summary: pd.DataFrame):
    """The k ladder into `ax`. Returns `(frame, order, last_rung)` or None.

    The median over systems against k, with the seed band. The strip beside
    it carries the distribution the median summarises -- see
    :func:`error_figure`.

    Reads the same table this script writes, so the figure cannot disagree
    with `report_vle.csv`.
    """
    lad = _ladder_frame(summary)
    lad = lad[lad["method"].isin(DRAWN) & ~lad["method"].isin(NOT_DRAWN_ERROR)]
    if lad.empty:
        return None
    ks = sorted(lad["k"].unique())
    last = ks[-1]
    order = (lad[lad["k"] == last].sort_values("P_mape_pct_mean")["method"].tolist()
             or sorted(lad["method"].unique()))
    for method in order:
        g = lad[lad["method"] == method].sort_values("k")
        if g.empty:
            continue
        colour, (ls, marker) = _color(method), _style(method)
        y = g["P_mape_pct_mean"].to_numpy()
        e = g["P_mape_pct_std"].fillna(0.0).to_numpy()
        ax.plot(g["k"], y, marker=marker, ms=6, color=colour, lw=2.0, ls=ls,
                label=method_label(method), zorder=3)
        ax.fill_between(g["k"], y - e, y + e, color=colour, alpha=0.12, lw=0,
                        zorder=1)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of measurements, $k$")
    ax.set_ylabel("Bubble-point error [% of measured $P$]")
    ax.set_title("Median over systems")
    ax.grid(alpha=0.25, lw=0.5, which="both")
    return lad, order, int(last)


#: The three panels of the VLE figure: the column in `report_vle.csv`,
#: The axis label, and whether the axis is logarithmic.
VLE_PANELS = (
    ("P_mape_pct_mean", "Bubble-point error\n[% of measured $P$]", True),
    ("y1_aad_mean",
     "Vapour composition\n" + r"[$|\Delta y_1|$, mol/mol]", True),
    ("ln_alpha_mae_mean",
     "Relative volatility\n" + r"[$|\Delta \ln \alpha_{12}|$]", True),
)


#: The two halves of current practice, as the k ladder draws them. `unifac`
#: cannot read a measurement; `nrtl_fit_target` is the same NRTL fitted to
#: the k shots on the target mixture and has no k = 0, because two
#: parameters on zero points is not a fit.
PRACTICE = ("unifac", "nrtl_fit_target")

#: The released models R4's claim is about. XGBoost and `constant` are on
#: the figure as controls, not as the claim, so a ratio against practice
#: would read as if they were.
RELEASED = ("tabpfn", "tabicl", "causilo", "tabdpt")


def _vs_practice(lad: pd.DataFrame, quantities) -> pd.DataFrame:
    """Each released model over each half of practice, per quantity and rung.

    **Written because the ratio is the claim and the claim was being typed.**
    R4 says the models beat practice by some factor, and until this table
    existed that factor lived in a caption -- computed by hand off the
    ladder, which is exactly the move this project has three recorded
    errors from. The ladder holds the levels; this holds the comparison, so
    a reader can check "1.0-1.4x at k = 5" against a file.

    A missing rung is a missing row, not a 1.0: `nrtl_fit_target` has no
    k = 0 and `ratio` is only defined where both sides scored the rung.
    """
    rows = []
    for col, _label, _logy in quantities:
        std_col = col.replace("_mean", "_std")
        for k in sorted(lad["k"].unique()):
            at = lad[lad["k"] == k]
            for model in RELEASED:
                m = at[at["method"] == model]
                if m.empty or pd.isna(m[col].iloc[0]):
                    continue
                for ref in PRACTICE:
                    r = at[at["method"] == ref]
                    if r.empty or pd.isna(r[col].iloc[0]):
                        continue
                    mv, rv = float(m[col].iloc[0]), float(r[col].iloc[0])
                    rows.append({
                        "quantity": col, "k": int(k), "model": model,
                        "practice": ref, "model_value": mv,
                        "practice_value": rv,
                        "model_std": float(m[std_col].iloc[0])
                        if std_col in m else float("nan"),
                        "practice_std": float(r[std_col].iloc[0])
                        if std_col in r else float("nan"),
                        "ratio": rv / mv if mv else float("nan"),
                        "model_better": bool(mv < rv),
                        "n_systems": int(m["n_systems"].iloc[0]),
                        "n_seeds": int(m["n_seeds"].iloc[0]),
                    })
    return pd.DataFrame(rows)


def vle_ladder_figure(summary: pd.DataFrame):
    """The three quantities a VLE table reports together, against k.

    The pressure alone understates what an inconsistent curve pair costs, and
    the reason is arithmetic rather than rhetorical. ``P`` is a
    mole-fraction-weighted **sum** of the two coefficients, so the dilute
    one's error is multiplied by a small weight before it reaches the answer.
    The relative volatility is their **ratio**::

        ln alpha_12 = ln gamma1 - ln gamma2 + ln(Psat1 / Psat2)

    and the ``Psat`` term is identical for the prediction and the measurement,
    so it cancels exactly: ``|D ln alpha|`` **is** the error in the difference
    of the two coefficients, which is precisely what a pair that disagrees
    with itself gets wrong. A model whose pressure is excellent and whose
    volatility is not has not been caught out by a harder metric; it has been
    read in the variable where its two answers stop cancelling.

    ``y1`` sits between the two -- it is a ratio of one partial pressure to
    the sum -- and it is here because no VLE paper reports a pressure without
    it.

    Same methods and the same seed band as `pxy_error_d1_kcontext`'s top
    row, so the three panels can be read against that figure directly.
    """
    lad = _ladder_frame(summary)
    lad = lad[lad["method"].isin(DRAWN) & ~lad["method"].isin(NOT_DRAWN_ERROR)]
    have = [p for p in VLE_PANELS if p[0] in lad.columns and lad[p[0]].notna().any()]
    if lad.empty or not have:
        return None
    ks = sorted(lad["k"].unique())
    last = ks[-1]
    order = (lad[lad["k"] == last].sort_values("P_mape_pct_mean")["method"].tolist()
             or sorted(lad["method"].unique()))

    fig_, axes = plt.subplots(1, len(have), figsize=(4.6 * len(have), 4.6),
                              squeeze=False)
    rows = []
    for ax, (col, label, logy) in zip(axes[0], have):
        for method in order:
            g = lad[lad["method"] == method].sort_values("k")
            if g.empty or g[col].isna().all():
                continue
            colour, (ls, marker) = _color(method), _style(method)
            y = g[col].to_numpy(float)
            std_col = col.replace("_mean", "_std")
            e = (g[std_col] if std_col in g else
                 pd.Series(np.zeros(len(g)), index=g.index)).fillna(0.0).to_numpy()
            ax.plot(g["k"], y, marker=marker, ms=6, color=colour, lw=2.0, ls=ls,
                    label=method_label(method), zorder=3)
            ax.fill_between(g["k"], y - e, y + e, color=colour, alpha=0.12, lw=0,
                            zorder=1)
            rows.extend(
                {"method": method, "k": int(kk), "quantity": col,
                 "value": float(vv), "std": float(ee),
                 "n_seeds": int(ns), "n_systems": int(nsys)}
                for kk, vv, ee, ns, nsys in zip(
                    g["k"], y, e, g["n_seeds"], g["n_systems"])
            )
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(ks)
        ax.set_xlabel("Number of measurements, $k$")
        ax.set_ylabel(label)
        ax.set_title(panel_tag(have.index((col, label, logy))),
                     loc="left", fontsize=TYPE["title"])
        ax.grid(alpha=0.25, lw=0.5, which="both")
    # Below the panels rather than inside the first one, where it sat on
    # top of the curves it was naming.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig_.legend(handles, labels, frameon=False, ncol=len(labels),
                loc="lower center", bbox_to_anchor=(0.5, 0.0))

    fig_.tight_layout(rect=(0, 0.1, 1, 1.0))
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    name = pxy_name("vle", SPLIT, "k")
    pd.DataFrame(rows).assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_ladder.csv", index=False)
    _vs_practice(lad, have).assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_vs_practice.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


#: The grid cells, one per context size, each carrying a dense grid. The
#: context size is the directory because a task name does not carry it; the
#: rung is a column. Point predictions could not answer this: they carry one
#: orientation only -- `ln gamma1` and no `ln gamma2` -- so no pressure can be
#: computed from them, and the dense grid is the only place both coefficients
#: sit on one composition axis.
CONTEXT_FAMILY = re.compile(r"^d1_spread_n(\d+)$")

#: The rung this figure holds fixed. It used to be inferred -- "there is only
#: one rung here, so that is the one" -- which was true only because the rung
#: was being read off the directory name and every row of a grid cell came
#: back as k = 0. With the rung taken from the curves (fixed 2026-12-05) a
#: grid cell carries the whole ladder, so the figure has to say which rung it
#: means. 2, the same rung `report_balance.PRACTICE_K` and
#: `report_learning_curves.PAPER_CONTEXT_RUNG` hold fixed, and the one the
#: published `pxy_error_d1_kcontext_context_curve.csv` was drawn at.
CONTEXT_K = 2


def _context_panel(ax, summary: pd.DataFrame, detail: pd.DataFrame):
    """The context sweep into `ax`. `(frame, per-system frame, k, sizes)` or None.

    The k ladder answers "how many measurements of *this* mixture". This
    answers the other axis: how many rows of *other* mixtures the model needs
    before its pressure is worth anything, with k held fixed.

    Returns ``None`` until the sweep exists, so the figure degrades to the
    k row rather than failing.
    """
    fam = summary["run_family"].astype(str).str.extract(CONTEXT_FAMILY)[0]
    lad = summary[fam.notna()].copy()
    if lad.empty:
        return None
    lad["n_context"] = fam[fam.notna()].astype(int)
    lad = lad[lad["method"].isin(DRAWN) & ~lad["method"].isin(NOT_DRAWN_ERROR)]
    sizes = sorted(lad["n_context"].unique())
    if len(sizes) < 2:
        return None
    ks = sorted(lad["k"].unique())
    if CONTEXT_K not in ks:
        raise SystemExit(
            f"the context sweep carries rungs {ks} and this figure is drawn "
            f"at k = {CONTEXT_K}; run that rung or change CONTEXT_K"
        )
    lad = lad[lad["k"] == CONTEXT_K]
    k_fixed, last = CONTEXT_K, sizes[-1]

    # The curve is void if the sizes scored different systems: the Gaussian-process
    # comparison put the
    # movement from a partition change alone at 0.045 in MAE, and the same
    # applies here. Checked rather than assumed, as `report_context_size.pairing` does.
    dfam = detail["run_family"].astype(str).str.extract(CONTEXT_FAMILY)[0]
    per_all = detail[dfam.notna()].copy()
    per_all["n_context"] = dfam[dfam.notna()].astype(int)
    per_all = per_all[per_all["k"] == CONTEXT_K]
    sets = {n: frozenset(g[g["method"] == "unifac"][schema.SYSTEM_ID])
            for n, g in per_all.groupby("n_context")}
    if len({v for v in sets.values()}) > 1:
        raise SystemExit(
            "the context sweep is not paired -- the sizes scored different "
            "systems, so the curve would be sampling noise: "
            + ", ".join(f"n={n}: {len(v)}" for n, v in sorted(sets.items()))
        )

    order = (lad[lad["n_context"] == last]
             .sort_values("P_mape_pct_mean")["method"].tolist()
             or sorted(lad["method"].unique()))
    for method in order:
        g = lad[lad["method"] == method].sort_values("n_context")
        if g.empty:
            continue
        colour, (ls, marker) = _color(method), _style(method)
        y = g["P_mape_pct_mean"].to_numpy()
        e = g["P_mape_pct_std"].fillna(0.0).to_numpy()
        ax.plot(g["n_context"], y, marker=marker, ms=6, color=colour, lw=2.0,
                ls=ls, label=method_label(method), zorder=3)
        ax.fill_between(g["n_context"], y - e, y + e, color=colour, alpha=0.12,
                        lw=0, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(sizes); ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Number of context rows")
    ax.set_ylabel("Bubble-point error [% of measured $P$]")
    ax.grid(alpha=0.25, lw=0.5, which="both")
    return lad, per_all, order, int(k_fixed), int(last)


def error_figure(summary: pd.DataFrame, detail: pd.DataFrame):
    """What the bubble point costs, on both axes at once.

    One figure where there were two (user, 2026-11-20). They had the same
    shape -- a median curve beside the per-system spread at its last point --
    and differed only in what the curve was swept over, which is exactly the
    comparison a reader wants side by side: k measurements of *this* mixture
    against rows of *other* mixtures.

    Rows are what each one holds fixed, as in the balance practice figure:
    the k ladder runs at `DEFAULT_N_CONTEXT` rows of context, and the context
    sweep runs at one rung of k. Neither row is a rung of the other, so
    neither header pretends to be.

    The right column is every system at the last point of its own row, one
    dot each, so the median has its distribution behind it and the tail is
    visible rather than summarised: the medians are tenths of a percent at
    k = 5 while individual systems are still several percent out.

    Degrades to the k row alone when the context sweep is absent, rather
    than failing -- `scripts/s36nc_context.sbatch` may not have run.
    """
    # Each panel is drawn twice: once into a figure nobody sees, to learn
    # whether it has anything to draw, then into the real grid whose height
    # depends on that answer. Cheaper than threading a "would this draw"
    # predicate through two functions that already decide it.
    if _probe(_k_ladder_panel, summary) is None:
        return None
    has_context = _probe(_context_panel, summary, detail) is not None
    nrow = 2 if has_context else 1

    fig_, axes = plt.subplots(nrow, 2, figsize=(13.4, 6.0 * nrow),
                              squeeze=False,
                              gridspec_kw={"width_ratios": [1.0, 1.25]})
    heads, frames = [], {}

    lad, order, last = _k_ladder_panel(axes[0][0], summary)
    per = _ladder_detail(detail)
    spread = _system_strip(axes[0][1], per[per["k"] == last], order,
                           f"$k$ = {last}", extra={"k": last})
    frames["k_ladder"] = lad
    frames["k_spread"] = spread
    heads.append(f"{DEFAULT_N_CONTEXT:,} context rows")

    if has_context:
        clad, per_all, corder, k_fixed, csize = _context_panel(
            axes[1][0], summary, detail)
        cspread = _system_strip(
            axes[1][1], per_all[per_all["n_context"] == csize], corder,
            f"{csize:,} context rows",
            extra={"k": k_fixed, "n_context": csize})
        frames["context_curve"] = clad
        frames["context_spread"] = cspread
        heads.append(f"$k$ = {k_fixed}")

    # Both rows measure one quantity on one dataset, and the reason to put
    # them in one figure is to read them against each other -- so they share
    # a range, by the same argument as the balance ladder's (user,
    # 2026-11-20). The curves share the error axis; the strips share theirs.
    if nrow > 1:
        for col, setter in ((0, "set_ylim"), (1, "set_xlim")):
            getter = "get_ylim" if col == 0 else "get_xlim"
            lo = min(getattr(axes[r][col], getter)()[0] for r in range(nrow))
            hi = max(getattr(axes[r][col], getter)()[1] for r in range(nrow))
            for r in range(nrow):
                getattr(axes[r][col], setter)(lo, hi)

    # Row headers, outside the y-axis label, as everywhere else in this set.
    for r, head in enumerate(heads):
        axes[r][0].annotate(head, xy=(0.0, 0.5), xytext=(-46.0, 0.0),
                            xycoords=axes[r][0].yaxis.label,
                            textcoords="offset points", rotation=90,
                            ha="center", va="center", fontsize=17.0,
                            color="#333333")
    # Only the top-left panel carries labels, and both rows draw the same
    # methods in the same colours, so one legend serves the figure.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig_.legend(handles, labels, frameon=False, ncol=len(labels),
                loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig_.tight_layout(rect=(0, 0.06 / nrow, 1, 1.0))

    name = pxy_name("error", SPLIT, "kcontext")
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, frame in frames.items():
        frame.assign(figure=name).to_csv(
            PXY_TABLE_DIR / f"{name}_{suffix}.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


def _probe(panel, *args):
    """Run `panel` against a figure nobody sees, to learn whether it draws."""
    fig_ = plt.figure()
    try:
        return panel(fig_.add_subplot(111), *args)
    finally:
        plt.close(fig_)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    measured = load_split(SPLIT)
    measured = measured[~measured[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    cas_cache: dict[str, str | None] = {}

    frames = []
    for run in runs_with_curves():
        c = pd.read_parquet(EVAL_DIR / run / "curves.parquet")
        if "split" in c and not (c["split"] == SPLIT).any():
            continue
        c = c[c["split"] == SPLIT] if "split" in c else c
        if c.empty:
            continue
        window = run_shot_window(run)
        # One run carries the whole ladder, so the rung comes from the curves
        # themselves. It used to come from the directory name, which is why
        # every figure here once needed a run per rung. A run that predates
        # the column is k = 0, which is what those runs were.
        rungs = sorted(c["k"].unique()) if "k" in c else [run_k(run)]
        for k in rungs:
            g = c[c["k"] == k] if "k" in c else c
            # A composition curve only; a temperature sweep has no x1 axis to
            # read a bubble point along.
            if "axis" in g and not (g["axis"] == "x").any():
                continue
            g = g[g["axis"] == "x"] if "axis" in g else g
            d = bubble_point(g, measured, cas_cache, int(k), **window)
            if d.empty:
                continue
            d["run"] = run
            # The rung these curves *are*, carried with them. See the note on
            # `detail["k"]` below for why this is not read back off the name.
            d["k"] = int(k)
            frames.append(d)
    if not frames:
        raise SystemExit(
            f"no {SPLIT} dense-grid curves found under {EVAL_DIR}. "
            "Run a config with `dense_grid` set, or rsync results/eval/ back."
        )
    detail = pd.concat(frames, ignore_index=True)
    detail["run_family"] = detail["run"].map(run_family)
    # **The rung stays the one the curves carried** (fixed 2026-12-05). This
    # line used to be `detail["k"] = detail["run"].map(run_k)`, which read the
    # rung back off the directory name and so contradicted the comment at the
    # loop above: a directory that holds the whole ladder has no rung in its
    # name, and `run_k` answers 0 for all of it. While every multi-rung run
    # was also one-rung-per-directory (`s36b_base_d1_k2_s0`) the two agreed
    # and the bug was dormant; once `d1_spread_n1000/curves.parquet` carried
    # k = 0, 1, 2 and 5 in one directory it relabelled every rung of that run
    # as k = 0, which polluted the k = 0 pool the P-x-y demo ranks over and
    # left its k = 2 and k = 5 cells with nothing to look up -- "nan% in P"
    # on F1.

    # The guard, as a row rather than a test: the dataset's own gamma must
    # return the measured pressure. Scoped to the systems the curves cover --
    # The guard is about this comparison, and `VaporPressure` is constructed
    # per component.
    covered = set(detail[schema.SYSTEM_ID].astype(str))
    rt = round_trip(
        measured[measured[schema.SYSTEM_ID].astype(str).isin(covered)], cas_cache
    )
    rt.to_csv(TABLE_DIR / f"{PREFIX}_round_trip.csv", index=False)
    n_nan = int(rt["P_mape_pct"].isna().sum())
    worst = float(rt["P_mape_pct"].max()) # skips NaN, which is why n_nan is checked
    print("-- round trip: dataset gamma -> measured P")
    print(f" worst system MAPE {worst:.4f}% over {len(rt) - n_nan} of {len(rt)} systems")
    if n_nan:
        # A NaN here is a Psat the correlation could not produce, and `max()`
        # steps over it -- which is how two mis-resolved components passed the
        # gate unnoticed.
        bad = rt[rt["P_mape_pct"].isna()]["system_id"].tolist()
        raise SystemExit(
            f"{n_nan} system(s) have an undefined round trip, so the gate cannot "
            f"vouch for them: {', '.join(str(b) for b in bad[:4])}"
            f"{' ...' if n_nan > 4 else ''}. That is a component whose Psat is "
            "missing, not a model error."
        )
    guards.require_round_trip(rt, tolerances={"P_mape_pct": ROUND_TRIP_TOL_PCT})
    # The same gate for the vapour composition, which this step now scores.
    # `y1` is a *ratio* of partial pressures, so a Psat error that cancels in
    # The sum need not cancel here -- a `y1` number may not be printed on the
    # strength of the pressure's gate alone.
    worst_y = float(rt["y1_max_abs_err"].max())
    n_nan_y = int(rt["y1_max_abs_err"].isna().sum())
    print(f" worst system |dy1| {worst_y:.2e} "
          f"over {len(rt) - n_nan_y} of {len(rt)} systems")
    guards.require_round_trip(rt, tolerances={"y1_max_abs_err": ROUND_TRIP_TOL_Y1})

    detail.to_csv(TABLE_DIR / f"{PREFIX}_per_system.csv", index=False)
    overlap = run_overlap(detail)
    if len(overlap):
        overlap.to_csv(TABLE_DIR / f"{PREFIX}_run_overlap.csv", index=False)
        print(
            f"\n-- {len(overlap)} cells scored by two run families; "
            f"median spread {overlap['P_mape_pct_spread'].median():.2f} pp, "
            f"max {overlap['P_mape_pct_spread'].max():.2f} pp "
            "(different context pools, not a disagreement about the same input)"
        )
    summary = summarise(detail)
    summary.to_csv(TABLE_DIR / f"{PREFIX}_bubble_point.csv", index=False)

    print("\n-- bubble-point error on D1 (median over systems, mean over seeds)")
    print(summary.to_string(index=False))

    for rule in PXY_VARIANTS:
        pxy = pxy_demo_figure(detail, measured, cas_cache, rule=rule)
        print(f"\nwrote figure {pxy}" if pxy is not None else
              f"\n(no {rule} P-x-y demo: a rung's dense-grid curves are absent)")

    err = error_figure(summary, detail)
    print(f"\nwrote figure {err}" if err is not None else
          "\n(no error figure: the consistency-against-k run family is absent)")

    vle = vle_ladder_figure(summary)
    print(f"\nwrote figure {vle}" if vle is not None else
          "\n(no VLE ladder: the consistency-against-k run family is absent, or no system in it "
          "reports a vapour composition)")

    path = decoupling_figure(summary, TABLE_DIR / "s36b_ladder.csv")
    if path is not None:
        print(f"\nwrote figure {path}")
    else:
        print("\n(no decoupling figure: s36b_ladder.csv absent -- run report_consistency.py)")
    print(f"wrote 3 tables to {TABLE_DIR}")


#: The identity itself is `thermotfm.eval.vle.round_trip`; the gate that refuses
#: on it is `thermotfm.eval.guards.require_round_trip`.
round_trip = vle.round_trip


# --------------------------------------------------------------------------- #
# The P-x-y demonstration.
#
# `bubble_point` already builds the pressure and the vapour composition on the
# dense grid and then throws both away, keeping only the per-system error. The
# headline number that survives -- 3.5% falling to 0.56% -- is the thing a
# process engineer would act on, and it is the one quantity in this project
# that has never been drawn. F7 does this for `ln gamma`; this is the same
# demonstration in the variable a flash calculation consumes.
# --------------------------------------------------------------------------- #

#: The rungs each pressure demonstration draws, at seed 0. One run carries
#: all of them; the one-sided cell borrows the shared k = 0, because with no
#: measurements there is nothing to confine.
PXY_RUNGS = (0, 2, 5)
PXY_SEED = 0

#: ``shot rule`` for every pressure demonstration. The restriction each run
#: applied is read from its own config by :func:`run_shot_window`, so there is
#: nothing to keep in step here.
PXY_VARIANTS = ("spread", "onesided")

#: The model drawn, and the parametric control. The same pair the `ln gamma`
#: demonstrations use, so the two figures can be read against each other.
PXY_METHOD = "tabicl"
PXY_REFERENCE = "unifac"

#: A P-x-y diagram is isothermal, and **most of D1 is not**: ThermoML VLE is
#: predominantly isobaric, so the rows inside the grid's temperature window
#: sit at one pressure and varying T. Drawn against such a system the measured
#: points are a horizontal line and the diagram is meaningless -- the median
#: system in the pool has a *relative pressure spread of 0.00* inside the
#: window. These three conditions select the systems where the data is
#: genuinely isothermal, so the measurements can be read against the curve.
PXY_MAX_DT_K = 1.0
PXY_MIN_P_SPREAD = 0.15
PXY_MIN_X1_SPAN = 0.5
PXY_MIN_ROWS = 5


def _pxy_grid(g: pd.DataFrame, cas1: str, cas2: str, T_grid: float):
    """Bubble pressure and vapour composition along one predicted curve.

    The same two lines `bubble_point` computes for the azeotrope test, lifted
    out so the figure and the metric cannot drift apart.
    """
    x = g["x1"].to_numpy()
    g1, g2 = np.exp(g["ln_gamma1"].to_numpy()), np.exp(g["ln_gamma2"].to_numpy())
    p1 = _psat(cas1, np.full_like(x, T_grid))
    p2 = _psat(cas2, np.full_like(x, T_grid))
    P = x * g1 * p1 + (1.0 - x) * g2 * p2
    return x, P, x * g1 * p1 / P


def pxy_demo_figure(detail: pd.DataFrame, measured: pd.DataFrame,
                    cas_cache: dict[str, str | None], *,
                    rule: str = "spread"):
    """Three systems x three rungs of the predicted P-x-y diagram.

    **Ranked, not chosen.** The systems are the best, median and worst of the
    pool by this model's own k = 0 pressure error, the device F1 uses, so the
    selection carries no judgement about which curve flatters the model. The
    pool is the systems all three rungs scored, which keeps a row comparable
    left to right.

    What each panel carries: the measured bubble points (x1, P) and, where the
    dataset has a vapour composition, the measured dew points (y1, P); the
    model's bubble curve and its dew curve at the grid temperature; UNIFAC's
    bubble curve as the parametric control; and a ring on the rows the model
    was handed as its k measurements, reconstructed by `shot_rows` -- the same
    function that excludes them from the score.

    **The temperature caveat is on the figure, not in a footnote.** The curve
    is isothermal at the grid temperature; the measured rows lie within
    `WINDOW_K` of it, because most ThermoML VLE is isobaric. Each panel prints
    the median |dT| it is stretching over, and the pressure axis is the
    measurement's own.
    """
    run = f"d1_{rule}_n1000"
    path = EVAL_DIR / run / "curves.parquet"
    if not path.exists():
        return None
    drawn = pd.read_parquet(path)
    drawn = drawn[drawn["split"] == SPLIT] if "split" in drawn else drawn
    if "axis" in drawn:
        drawn = drawn[drawn["axis"] == "x"]
    if rule != "spread":
        # The shared k = 0 lives in the spread cell: with no shots the rule
        # cannot act, so repeating it would buy a number identical by
        # construction.
        shared = pd.read_parquet(EVAL_DIR / "d1_spread_n1000" / "curves.parquet")
        shared = shared[shared["split"] == SPLIT] if "split" in shared else shared
        if "axis" in shared:
            shared = shared[shared["axis"] == "x"]
        drawn = pd.concat([shared[shared["k"] == 0], drawn], ignore_index=True)
    window = run_shot_window(run)
    frames = {k: drawn[(drawn["k"] == k) & (drawn["seed"] == PXY_SEED)]
              for k in PXY_RUNGS}
    if any(not len(f) for f in frames.values()):
        return None
    ks = sorted(frames)

    # Scope to the runs this figure draws from. Other runs also carry a k = 0
    # `tabicl` row -- the variant runs and legacy families do -- and on a
    # machine holding the full results they would enter the ranking alongside
    # these, so the figure would rank over a pool it did not produce.
    sources = {run} | ({"d1_spread_n1000"} if rule != "spread" else set())
    detail = detail[detail["run"].isin(sources) & detail["k"].isin(PXY_RUNGS)]
    scored_all = set.intersection(*(
        set(f[f["method"] == PXY_METHOD][schema.SYSTEM_ID]) for f in frames.values()
    ))
    # Isothermal data only -- see the constants above for why.
    shape = []
    for sid in scored_all:
        g = frames[ks[0]]
        row = g[(g["method"] == PXY_METHOD) & (g[schema.SYSTEM_ID] == sid)]
        if row.empty:
            continue
        T_grid = float(row["T_K"].iloc[0])
        w = measured[(measured[schema.SYSTEM_ID] == sid)
                     & ((measured[schema.T_K] - T_grid).abs() <= WINDOW_K)]
        if len(w) < PXY_MIN_ROWS:
            continue
        P = w["P_Pa"].to_numpy()
        shape.append({
            schema.SYSTEM_ID: sid, "n_window_rows": len(w),
            "dT_span_K": float(w[schema.T_K].max() - w[schema.T_K].min()),
            "P_rel_spread": float((P.max() - P.min()) / P.mean()),
            "x1_span": float(w["x1"].max() - w["x1"].min()),
        })
    shape = pd.DataFrame(shape)
    if shape.empty:
        return None
    iso = shape[(shape["dT_span_K"] <= PXY_MAX_DT_K)
                & (shape["P_rel_spread"] >= PXY_MIN_P_SPREAD)
                & (shape["x1_span"] >= PXY_MIN_X1_SPAN)]
    pool = set(iso[schema.SYSTEM_ID])
    base = detail[(detail["method"] == PXY_METHOD) & (detail["k"] == ks[0])
                  & detail[schema.SYSTEM_ID].isin(pool)
                  & (detail["n_rows"] > 0) & ~detail["unresolved_component"]]
    base = base.sort_values("P_mape_pct")
    if len(base) < 3:
        return None
    picks = {"best": base.iloc[0], "median": base.iloc[len(base) // 2],
             "worst": base.iloc[-1]}

    fig, axes = plt.subplots(len(picks), len(ks), figsize=(4.6 * len(ks), 10.6),
                             squeeze=False)
    curve_rows, point_rows, system_rows = [], [], []
    for r, (label, row) in enumerate(picks.items()):
        sid = str(row[schema.SYSTEM_ID])
        sys_rows = measured[measured[schema.SYSTEM_ID] == sid].reset_index(drop=True)
        cas1 = _cas_lookup(str(sys_rows["comp1"].iloc[0]), cas_cache)
        cas2 = _cas_lookup(str(sys_rows["comp2"].iloc[0]), cas_cache)
        name = mixture_label(sys_rows["comp1_name"].iloc[0],
                             sys_rows["comp2_name"].iloc[0]) \
            if "comp1_name" in sys_rows else sid.split("::")[-1]
        for c, k in enumerate(ks):
            ax = axes[r][c]
            g_all = frames[k]
            g = g_all[(g_all["method"] == PXY_METHOD)
                      & (g_all[schema.SYSTEM_ID] == sid)].sort_values("x1")
            if g.empty:
                ax.set_axis_off()
                continue
            T_grid = float(g["T_K"].iloc[0])
            in_win = (sys_rows[schema.T_K] - T_grid).abs() <= WINDOW_K
            pts = sys_rows[in_win]
            shots = shot_rows(sys_rows, T_grid, int(k), **window)

            x, P, y1 = _pxy_grid(g, cas1, cas2, T_grid)
            # Named, not called "model": the panel beside it says UNIFAC,
            # and one of the two curves being anonymous invites the reader
            # to wonder which model it is while they are reading the other.
            ax.plot(x, P / 1e3, "-", color=_color(PXY_METHOD), lw=2.0,
                    zorder=4, label=f"{method_label(PXY_METHOD)}, bubble")
            ax.plot(y1, P / 1e3, "-", color=_color(PXY_METHOD), lw=1.5,
                    alpha=0.45, zorder=3, label=f"{method_label(PXY_METHOD)}, dew")
            u = g_all[(g_all["method"] == PXY_REFERENCE)
                      & (g_all[schema.SYSTEM_ID] == sid)].sort_values("x1")
            if not u.empty:
                xu, Pu, yu = _pxy_grid(u, cas1, cas2, T_grid)
                ax.plot(xu, Pu / 1e3, ls=(0, (4, 2)), color=_color(PXY_REFERENCE),
                        lw=1.8, zorder=2,
                        label=f"{method_label(PXY_REFERENCE)}, bubble")
                ax.plot(yu, Pu / 1e3, ls=(0, (4, 2)), color=_color(PXY_REFERENCE),
                        lw=1.2, alpha=0.45, zorder=2,
                        label=f"{method_label(PXY_REFERENCE)}, dew")
                curve_rows.append(pd.DataFrame({
                    "rank_label": label, "system_id": sid, "k": k,
                    "method": PXY_REFERENCE, "x1": xu, "P_kPa": Pu / 1e3,
                    "y1_pred": yu,
                    "ln_gamma1": u["ln_gamma1"].to_numpy(),
                    "ln_gamma2": u["ln_gamma2"].to_numpy()}))
            # **The two coefficients travel with the curve they produced.**
            # F1 draws the pipeline from the predicted `ln gamma` to the
            # column, and without these columns its first stage would have to
            # be a sketch while every stage after it was the real mixture.
            curve_rows.append(pd.DataFrame({
                "rank_label": label, "system_id": sid, "k": k,
                "method": PXY_METHOD, "x1": x, "P_kPa": P / 1e3, "y1_pred": y1,
                "ln_gamma1": g["ln_gamma1"].to_numpy(),
                "ln_gamma2": g["ln_gamma2"].to_numpy()}))

            ax.plot(pts["x1"], pts["P_Pa"] / 1e3, "o", mfc="white", mec="#1a1a1a",
                    mew=1.1, ms=5.5, ls="none", zorder=5, label=r"measured, $x_1$")
            if "y1" in pts:
                ax.plot(pts["y1"], pts["P_Pa"] / 1e3, "s", mfc="white",
                        mec="#777777", mew=1.1, ms=5.0, ls="none", zorder=5,
                        label=r"measured, $y_1$")
            if shots.size:
                s = sys_rows.iloc[shots]
                ax.plot(s["x1"], s["P_Pa"] / 1e3, "o", mfc="none", mec="#1a1a1a",
                        mew=1.6, ms=14, ls="none", zorder=6,
                        label="given to the model")
            point_rows.append(pd.DataFrame({
                "rank_label": label, "system_id": sid, "k": k,
                "x1": pts["x1"].to_numpy(),
                "y1": pts["y1"].to_numpy() if "y1" in pts else np.nan,
                "P_kPa": pts["P_Pa"].to_numpy() / 1e3,
                "T_K": pts[schema.T_K].to_numpy(),
                "is_shot": [i in set(shots) for i in pts.index]}))

            cell = detail[(detail["method"] == PXY_METHOD)
                          & (detail["k"] == k)
                          & (detail[schema.SYSTEM_ID] == sid)]
            mape = float(cell["P_mape_pct"].iloc[0]) if len(cell) else np.nan
            az = bool(np.any(np.diff(np.sign(y1 - x)) != 0))
            # The rung is a column header, written once on the top row.
            if r == 0:
                ax.set_title(f"k = {k}")
            if c == 0:
                ax.set_ylabel("P [kPa]")
                # The system was annotated inside the axes and covered the
                # curves on every row -- on `worst` it ran straight through
                # the measured points. It is a row header now: same text,
                # outside the panel, where it cannot hide what it names.
                head = "\n".join([
                    *textwrap.wrap(name, 20),
                    f"{T_grid:.1f} K",
                    f"({label})",
                ])
                ax.annotate(head, xy=(0.0, 0.5), xytext=(-14.0, 0.0),
                            xycoords=ax.yaxis.label,
                            textcoords="offset points", ha="right",
                            va="center", fontsize=11.5, color="#333333",
                            linespacing=1.35)
            if r == len(picks) - 1:
                ax.set_xlabel(r"$x_1$, $y_1$")
            if "x_fraction" in window and k > 0:
                # The band is per system, not absolute: the shots came from
                # the lower fraction of *this* mixture's own measured range.
                lo = float(np.nanmin(sys_rows[schema.X1]))
                hi = lo + window["x_fraction"] * (
                    float(np.nanmax(sys_rows[schema.X1])) - lo)
                ax.axvspan(lo, hi, color="#1a1a1a", alpha=0.045, lw=0, zorder=0)
            ax.set_xlim(0, 1)
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            shape_row = shape[shape[schema.SYSTEM_ID] == sid]
            system_rows.append({
                "rank_label": label, "system_id": sid, "system": name, "k": k,
                "T_grid_K": T_grid, "P_mape_pct": mape,
                "dT_span_K": float(shape_row["dT_span_K"].iloc[0]),
                "P_rel_spread": float(shape_row["P_rel_spread"].iloc[0]),
                "x1_span": float(shape_row["x1_span"].iloc[0]),
                "n_rows_in_window": int(len(pts)), "n_shots_marked": int(shots.size),
                "median_abs_dT_K": float((pts[schema.T_K] - T_grid).abs().median()),
                "azeotrope_predicted": az,
                "unifac_available": bool(not u.empty),
            })

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0.115))
    sysf = pd.DataFrame(system_rows)
    fig.tight_layout(rect=(0, 0.17, 1, 0.96))

    name = pxy_name("demo", SPLIT, rule)
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(curve_rows, ignore_index=True).assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_curves.csv", index=False)
    pd.concat(point_rows, ignore_index=True).assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_points.csv", index=False)
    sysf.assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_systems.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

if __name__ == "__main__":
    main()
