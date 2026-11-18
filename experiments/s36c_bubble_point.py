"""S3.6c: what the Gibbs-Duhem violation costs, in pressure.

    python experiments/s36c_bubble_point.py

Stage 2 measured the frozen TFMs' Gibbs-Duhem residual at **12,122x** the
parametric reference (`reports/tables/stage2_rq1_verdict.csv`, verdict
``failed``) and **5,294-47,144x** an exact analytic curve
(`s35_c5_consistency_vs_truth.csv`). Those are ratios on a diagnostic metric.
A chemical engineer cannot act on them, and the project's own framing -- a
foundation model as a thermodynamic *engine* -- is a claim about a quantity
nobody here had ever computed: **no pressure and no phase equilibrium has ever
been produced in this repository**, only ``ln gamma``.

This closes that. For every saved dense-grid curve it evaluates the bubble
point under the same modified-Raoult relation the D2 loader used in reverse::

    P = x1 * gamma1 * Psat1(T) + x2 * gamma2 * Psat2(T)
    y1 = x1 * gamma1 * Psat1(T) / P

**Why this is a closed loop rather than a new approximation.** D2's
``ln gamma`` were *derived* from measured ``(T, P, x, y)`` by inverting exactly
this relation, with ``Psat`` from the same `thermo.VaporPressure` correlations
(`src/thermotfm/datasets/thermoml/vle_to_gamma.py`). So feeding the dataset's
own gamma back through it must return the measured pressure, and it does --
**0.000% on the first system tested**. That identity is run every time and
written to `s36c_round_trip.csv`, and this script **refuses to print a single
pressure number if it does not close**, because a broken Psat path would
otherwise be reported as model error. Any error under a model's name is
therefore attributable to that model's gamma and to nothing else: not to the
vapour-phase assumption, not to the Psat correlation, both of which cancel.

**The temperature window.** The dense grid is built at one temperature per
system, while most ThermoML VLE is isobaric -- an exact match leaves 1 measured
row for 5 of the 8 pilot systems. `DenseGridTask` already faces this and
answers it with ``max_window_K = 8``; the same window is used here, Psat is
evaluated at each row's **own** temperature, and the gamma curve is the one
built at the grid temperature. ``median_abs_dT_K`` reports how far that
approximation was stretched, and every statistic is also computed on the
exact-temperature subset so the window can be shown not to change the answer.

**Azeotropes, because that is what the reader looks at first.** A predicted
curve implies an azeotrope wherever ``y1 - x1`` changes sign. S2.5 recorded the
frozen TFMs getting the *sign* of ``ln gamma`` wrong on 39-58% of rows in the
negative-deviation band, so a qualitatively wrong VLE diagram is the expected
failure there, and a pressure error alone would hide it.
"""

from __future__ import annotations

import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.tasks.cross_system import CrossSystemTask
from thermotfm.reports.figures import (FIGURE_DIR, PXY_FIGURE_DIR,
                                       PXY_TABLE_DIR, _color, _style,
                                       method_label, pxy_name)
from thermotfm.tasks.dense_grid import DEFAULT_N_GRID, DenseGridTask

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36c"

SPLIT = "d2_thermoml"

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


#: Single- and two-atom SMILES that `chemicals.CAS_from_any` reads as the
#: **element** rather than the molecule. All four are ordinary VLE components.
#:
#: Two of them fail loudly enough to notice -- atomic oxygen and atomic
#: nitrogen have no vapour-pressure correlation and return NaN, which dropped
#: two of this step's forty systems without a word. ``CO`` is the dangerous
#: one: it resolves to **carbon monoxide** and returns a perfectly finite
#: 8.2e11 Pa at 330 K where methanol is 74 kPa, so a NaN check never sees it
#: and the error lands under a model's name.
CAS_OVERRIDES = {
    "O": "7732-18-5",    # water, not atomic oxygen (17778-80-2)
    "N": "7664-41-7",    # ammonia, not atomic nitrogen (17778-88-0)
    "C": "74-82-8",      # methane, not carbon (7440-44-0)
    "CO": "67-56-1",     # methanol, not carbon monoxide (630-08-0)
}


def _canonical(smiles: str) -> str | None:
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def _cas_lookup(smiles: str, cache: dict[str, str | None]) -> str | None:
    """SMILES -> CAS, memoised and **validated**. ``None`` if it cannot be trusted.

    The lookup is checked by asking the resolved CAS for its own structure and
    comparing canonical SMILES. That round trip catches every mis-resolution
    found on D2 -- `O`, `N`, `C` and `CO` -- and passes every correct one, so
    it is a general guard rather than a list of known bad cases. The list in
    `CAS_OVERRIDES` exists only to *rescue* four common components that would
    otherwise be refused; anything else that fails validation is refused, which
    is the safe direction: a dropped system is visible in `n_systems`, a
    silently wrong Psat is not.
    """
    if smiles in cache:
        return cache[smiles]
    cas = None
    if smiles in CAS_OVERRIDES:
        cas = CAS_OVERRIDES[smiles]
    else:
        try:
            from chemicals import CAS_from_any, search_chemical

            candidate = str(CAS_from_any(smiles))
            back = getattr(search_chemical(candidate), "smiles", None)
            if back is not None and _canonical(back) == _canonical(smiles):
                cas = candidate
        except Exception:
            cas = None
    cache[smiles] = cas
    return cas


def _psat(cas: str, T_K: np.ndarray) -> np.ndarray:
    from thermotfm.datasets.thermoml.vle_to_gamma import psat_pa

    return psat_pa(cas, T_K)


def runs_with_curves() -> list[str]:
    """Every eval directory that kept dense-grid curves, newest naming first."""
    return sorted(
        d.name for d in EVAL_DIR.glob("*") if (d / "curves.parquet").exists()
    )


def shot_rows(table: pd.DataFrame, T_grid: float, k: int,
              x_range: tuple[float, float] | None = None) -> np.ndarray:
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
    if int(k) <= 0:
        return np.array([], dtype=int)
    task = DenseGridTask(n_grid=DEFAULT_N_GRID, max_window_K=WINDOW_K)
    try:
        at_T, _ = task.select_rows(table, T_grid)
    except Exception:
        return np.array([], dtype=int)
    if at_T.size == 0:
        return np.array([], dtype=int)
    if x_range is not None:
        # The one-sided dense grid draws its shots from a window. Without
        # this the reconstruction returns the spread positions and a figure
        # marks rows at x1 = 0.97 as "given" when the run never gave them.
        lo, hi = x_range
        x1 = table.iloc[at_T][schema.X1].to_numpy()
        at_T = np.asarray(at_T)[(x1 >= lo) & (x1 <= hi)]
        if at_T.size == 0:
            return np.array([], dtype=int)
    picks = CrossSystemTask._spread_positions(table.iloc[at_T], int(k))
    return np.asarray(at_T)[picks]


def bubble_point(
    curves: pd.DataFrame,
    measured: pd.DataFrame,
    cas_cache: dict[str, str | None],
    k: int,
    x_range: tuple[float, float] | None = None,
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
        shots = shot_rows(sys_reset, T_grid, int(k), x_range=x_range)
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
        g1 = np.exp(np.interp(x1, g["x1"].to_numpy(), g["ln_gamma1"].to_numpy()))
        g2 = np.exp(np.interp(x1, g["x1"].to_numpy(), g["ln_gamma2"].to_numpy()))
        P_pred = x1 * g1 * p1 + (1.0 - x1) * g2 * p2
        err = 100.0 * (P_pred - P_meas) / P_meas

        # The two companions a VLE table always reports beside the pressure.
        #
        # `y1` is read against the measurement directly. The relative
        # volatility is read against the measured gamma rather than against
        # the measured `y1`, because `alpha = (y1/x1)/(y2/x2)` divides by a
        # mole fraction twice and blows up at both ends, while
        # `alpha = gamma1 Psat1 / (gamma2 Psat2)` is finite everywhere and is
        # the same number -- D2's gamma were inverted out of the measured
        # `(T, P, x, y)` through exactly this relation.
        #
        # **Why alpha is the quantity the coupling should hurt.** The pressure
        # is a mole-fraction-weighted *sum* of the two gamma, so an error in
        # the dilute one is multiplied by a small weight before it reaches the
        # answer. The volatility is their *ratio*: ln alpha = ln gamma1 -
        # ln gamma2 + ln(Psat1/Psat2), the Psat term cancels between predicted
        # and measured, and what is left is exactly the error in the
        # *difference* of the two coefficients -- which is what a pair that
        # disagrees with itself gets wrong.
        y1_pred = x1 * g1 * p1 / P_pred
        ln_alpha_pred = np.log(g1) - np.log(g2) + np.log(p1) - np.log(p2)
        ln_alpha_meas = (
            scored["ln_gamma1"].to_numpy() - scored["ln_gamma2"].to_numpy()
            + np.log(p1) - np.log(p2)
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
        gw1 = np.exp(np.interp(xw, g["x1"].to_numpy(), g["ln_gamma1"].to_numpy()))
        gw2 = np.exp(np.interp(xw, g["x1"].to_numpy(), g["ln_gamma2"].to_numpy()))
        Pw_pred = xw * gw1 * _psat(cas1, Tw) + (1.0 - xw) * gw2 * _psat(cas2, Tw)
        err_with_shots = 100.0 * (Pw_pred - Pw) / Pw

        # The azeotrope, from the dense grid rather than the few measured rows:
        # a sign change of y1 - x1 anywhere the curve covers.
        gx = g["x1"].to_numpy()
        gg1 = np.exp(g["ln_gamma1"].to_numpy())
        gg2 = np.exp(g["ln_gamma2"].to_numpy())
        p1g, p2g = _psat(cas1, np.full_like(gx, T_grid)), _psat(cas2, np.full_like(gx, T_grid))
        P_grid = gx * gg1 * p1g + (1.0 - gx) * gg2 * p2g
        y1_grid = gx * gg1 * p1g / P_grid
        pred_az = bool(np.any(np.diff(np.sign(y1_grid - gx)) != 0))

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


#: Runs whose k shots came from a restricted composition band, by family.
#: `bubble_point` has to know: it excludes the handed-over rows from the
#: score by *reconstructing* which ones they were, and the reconstruction
#: returns the spread positions unless it is told the band. Source of truth
#: is `configs/eval/s36bx_d2.yaml`, `cross_system.shot_x_range`.
SHOT_WINDOW_BY_FAMILY = {"s36bx_d2": (0.0, 0.5)}


def run_shot_window(run: str) -> tuple[float, float] | None:
    return SHOT_WINDOW_BY_FAMILY.get(run_family(run))


def run_family(run: str) -> str:
    """``s24b_s0`` -> ``s24b``; the seed is a column, the run family is not.

    S3.6b's names carry the rung too (``s36b_base_d2_k2_s1``), and `k` is
    pulled out separately so the ladder reads as a column rather than as three
    unrelated families.

    **The seed is optional in the same way the rung is.** S3.5's one-sided
    runs are named ``s36bx_d2_k2`` -- rung, no seed -- and the stricter
    pattern left the rung glued to the family, which filed `s36bx_d2_k2` and
    `s36bx_d2_k5` as two unrelated families and, worse, made
    :func:`run_shot_window` miss them: their shots were then reconstructed as
    spread positions, so the *wrong* rows were excluded from their score.
    """
    return re.sub(r"(_k\d+)?(_s\d+)?$", "", str(run))


def run_k(run: str) -> int:
    """The rung a run scored, from its name. 0 for runs that predate the ladder.

    S2.4b, S2.6, S3.3 and S3.4 all conditioned on other mixtures alone, which
    is k = 0 -- and that is not an assumption about their names: every one of
    their configs sets `cross_system_context.k: 0`.
    """
    # The seed suffix is optional: S3.5's one-sided runs are named
    # `s36bx_d2_k2`, with the rung and no seed, and the stricter pattern
    # returned 0 for them -- which filed a k = 2 run as zero-shot.
    m = re.search(r"_k(\d+)(?:_s\d+)?$", str(run))
    return int(m.group(1)) if m else 0


def run_overlap(detail: pd.DataFrame) -> pd.DataFrame:
    """Cells scored by more than one run family, and how far apart they land.

    These are **not duplicates**. The same system under two runs is the same
    system conditioned on two different cross-system context pools, which is
    why S2.6 recorded that it is not poolable with S2.4. Measured here, the two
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
    """Median over systems, then mean +/- std over seeds -- S3.6's statistic.

    Per-system first for the reason S3.6 states: D2 systems differ by an order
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


#: S3.6b writes the two S3.4 variants under their own names; here they both
#: arrive as `tabicl_s34` and the run family says which.
VARIANT_FROM_FAMILY = {
    "s36b_s34_thermo_d2": "tabicl_thermo",
    "s36b_s34_general_d2": "tabicl_general",
}

#: The family whose rows carry the frozen methods and the baselines.
LADDER_FAMILY = "s36b_base_d2"

#: Left out of the two error figures (user, 2026-11-17). `constant` predicts
#: the dataset mean, so on a pressure-error axis it sits an order of
#: magnitude above everything and sets the range the real methods are then
#: squeezed into. The two S3.4 checkpoints are this project's own proposals
#: and have their own figures -- F3, F5 and the S3.4 report. All three stay
#: in `s36c_bubble_point.csv` and `s36c_per_system.csv`.
NOT_DRAWN_ERROR = ("constant", "tabicl_general", "tabicl_thermo")

DRAWN = (
    "tabicl", "tabpfn", "causilo", "tabdpt",
    "tabicl_general", "tabicl_thermo", "xgboost", "unifac", "constant",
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
    """The S3.6b ladder: the base family, plus each S3.4 checkpoint renamed.

    The two checkpoints each ride in their own run family, under whatever
    method name the config gave the tabicl-typed row, because
    ``--model-path`` rewrites every tabicl-typed method in a config. They
    have to be renamed to the variant to appear at all.

    **A variant family carries more than its checkpoint**, and that is what
    the previous version of this got wrong. `s36b_s34_*_d2` runs its config's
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
    """The point of S3.6b and S3.6c together, on one k axis.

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
    for method in DRAWN:
        g = right[right["method"] == method].sort_values("k")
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
         "what it costs: bubble-point error  [% of P]"),
        strict=True,
    ):
        ax.set_yscale("log")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(int(k)) for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        ax.set_xlabel("k measurements on the target system")
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.22, which="both")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig_.tight_layout(rect=(0, 0.30, 1, 0.91))
    fig_.legend(handles, labels, frameon=False, fontsize=9, ncol=5,
                loc="upper center", bbox_to_anchor=(0.5, 0.275))
    fig_.suptitle(
        "S3.6b/c - the same measurements barely move the coupling and improve "
        "the pressure six-fold",
        fontsize=12, y=0.97,
    )
    fig_.text(
        0.5, 0.015,
        "Same models, same k ladder, same 40 D2 systems, same predicted curves: "
        "the left panel is scored on them and the right panel is computed from "
        "them.\nUNIFAC is the control on both -- it cannot use a measurement. "
        "Rows handed to the model as shots are excluded from the right panel "
        "(34.2% of them at k = 5);\nthe residual movement in UNIFAC's right-hand "
        "row, 0.09 points, is the size of that changing row set, against 2.8 "
        "points for the learned methods. `constant` is absent on the left: its\n"
        "Gibbs-Duhem residual is 3e-14 -- zero to the resolution of the "
        "finite-difference grid, which is what a flat prediction earns and why "
        "three of the five consistency metrics need a collapse guard.",
        ha="center", va="bottom", fontsize=7.8, color="#666666", linespacing=1.6,
    )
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
    ax.set_yticklabels([method_label(m) for m in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(f"bubble-point error at {at_label}, one dot per system   "
                  "[% of measured P]", fontsize=9.5)
    ax.set_title(f"the systems behind the median at {at_label}  "
                 "(vertical bar)", fontsize=10.5)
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
            + " measured and in s36c_bubble_point.csv, but not drawn here: "
              "the mean-predictor sets the axis range rather than the "
              "comparison, and the two continued-pretrained checkpoints have "
              "their own figures.")


def error_ladder_figure(summary: pd.DataFrame, detail: pd.DataFrame):
    """What the bubble point costs, as a figure rather than a table.

    F5's right panel carries this number beside the Gibbs-Duhem residual, to
    make one argument: the diagnostic barely moves while the pressure falls
    six-fold. **That figure cannot show the spread behind its own median**,
    and a reader asking "how wrong would my pressure be" needs it: the
    medians are tenths of a percent at k = 5 while individual systems are
    still several percent out.

    Left: the median over systems against k, with the seed band.
    Right: every system at the last rung, one dot each, so the median has its
    distribution behind it and the tail is visible rather than summarised.

    Both panels read the same two tables this script writes, so the figure
    cannot disagree with `s36c_bubble_point.csv`.
    """
    lad = _ladder_frame(summary)
    lad = lad[lad["method"].isin(DRAWN) & ~lad["method"].isin(NOT_DRAWN_ERROR)]
    if lad.empty:
        return None
    ks = sorted(lad["k"].unique())
    last = ks[-1]

    fig_, axes = plt.subplots(1, 2, figsize=(13.4, 6.0),
                              gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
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
    ax.set_xlabel("k measurements on the target system", fontsize=9.5)
    ax.set_ylabel("bubble-point error   [% of measured P]", fontsize=9.5)
    ax.set_title("median over systems, mean of three seeds", fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)

    # Right: the systems behind that median, at the last rung.
    per = _ladder_detail(detail)
    per = per[per["k"] == last]
    spread = _system_strip(axes[1], per, order, f"k = {last}",
                           extra={"k": int(last)})
    best = lad[lad["method"] == "tabicl"].sort_values("k")
    uni = lad[lad["method"] == "unifac"].sort_values("k")
    fig_.suptitle(
        "Bubble-point error against k, and the spread the median hides",
        fontsize=12.5)
    fig_.tight_layout(rect=(0, 0.17, 1, 0.94))
    note_tfm = spread[spread["method"].isin(("tabicl", "tabpfn", "causilo", "tabdpt"))]
    fig_.text(
        0.5, 0.015,
        "D2 held-out pairs, three seeds. The error compares the pressure the "
        "predicted activity coefficients imply, by modified Raoult at each "
        "row's own temperature, against the measured pressure of that row: "
        "mean |dP| / P over a system's rows, median over systems, mean over "
        "seeds. Rows handed to the model as its k measurements are excluded.\n"
        + (f"TabICL goes {best['P_mape_pct_mean'].iloc[0]:.2f}% to "
           f"{best['P_mape_pct_mean'].iloc[-1]:.2f}% over the ladder while "
           f"UNIFAC holds at {uni['P_mape_pct_mean'].iloc[0]:.2f}-"
           f"{uni['P_mape_pct_mean'].iloc[-1]:.2f}%, which is the control: it "
           "cannot read a measurement.\n" if len(best) and len(uni) else "")
        + (f"Each dot in the right panel is one system, averaged over the "
           f"{int(spread['n_seeds_min'].min())}-"
           f"{int(spread['n_seeds_max'].max())} seeds that scored it: the "
           "held-out partition is drawn per seed, so the three seeds score "
           f"overlapping but different sets and the union is "
           f"{int(spread['n_systems'].max())} systems against about 40 in "
           "any one seed.\n" if len(spread) else "")
        + ("The right panel is why the median is not the whole answer. At "
           f"k = {last} the released models sit at "
           f"{note_tfm['median_pct'].min():.2f}-{note_tfm['median_pct'].max():.2f}% "
           f"in the median but their 90th percentile is "
           f"{note_tfm['p90_pct'].min():.2f}-{note_tfm['p90_pct'].max():.2f}% "
           f"and their worst system "
           f"{note_tfm['max_pct'].min():.2f}-{note_tfm['max_pct'].max():.2f}%.\n"
           if len(note_tfm) else "")
        + _error_undrawn_note(summary) + "\n"
        + "Values: s36c_bubble_point.csv and s36c_per_system.csv; the right "
        "panel's quantiles: pxy/" + pxy_name("error", SPLIT, "k")
        + "_spread.csv.",
        ha="center", fontsize=7.6, color="#333333", linespacing=1.5)

    name = pxy_name("error", SPLIT, "k")
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    spread.assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_spread.csv", index=False)
    lad.assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_ladder.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


#: The three panels of the VLE figure: the column in `s36c_bubble_point.csv`,
#: the axis label, and whether the axis is logarithmic.
VLE_PANELS = (
    ("P_mape_pct_mean", "bubble-point error\n[% of measured $P$]", True),
    ("y1_aad_mean", "vapour composition\n" + r"[$|\Delta y_1|$, mole fraction]", True),
    ("ln_alpha_mae_mean",
     "relative volatility\n" + r"[$|\Delta \ln \alpha_{12}|$]", True),
)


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

    Same methods and the same seed band as `pxy_error_d2_k`, so the three
    panels can be read against that figure directly.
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
        ax.set_xlabel("k measurements on the target system", fontsize=9.5)
        ax.set_ylabel(label, fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5, which="both")
    axes[0][0].legend(frameon=False, fontsize=8.5, ncol=2)

    seeds = sorted(set(int(v) for v in lad["n_seeds"]))
    fig_.suptitle(
        "Pressure, vapour composition and relative volatility over the same "
        "ladder",
        fontsize=12.5,
    )
    fig_.tight_layout(rect=(0, 0.13, 1, 0.93))
    fig_.text(
        0.5, 0.015,
        "D2 held-out pairs; median over systems, mean over seeds "
        f"({'-'.join(str(s) for s in seeds)} seed"
        f"{'s' if max(seeds) > 1 else ''} present, "
        f"{int(lad['n_systems'].max())} systems). Rows handed to the model as "
        "its k measurements are excluded from all three.\n"
        r"$\ln\alpha_{12} = \ln\gamma_1 - \ln\gamma_2 + \ln(P^{sat}_1/P^{sat}_2)$, "
        "so the saturation pressures cancel between predicted and measured and "
        "the third panel is the error in the *difference* of the two "
        "coefficients -- the quantity a pressure, being their weighted sum, "
        "can hide.",
        ha="center", va="bottom", fontsize=8.2, color="#333333", wrap=True,
    )
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    name = pxy_name("vle", SPLIT, "k")
    pd.DataFrame(rows).assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_ladder.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


#: Runs of the context sweep with a dense grid: `s36nc_d2_n<N>_k<K>_s<seed>`,
#: so `run_family` leaves one family per context size and `run_k` still reads
#: the rung. S3.6n swept the context on *predictions*, which carry one
#: orientation only -- `ln gamma1` and no `ln gamma2` -- so no pressure could
#: be computed from them. This sweep re-runs the dense grid at each size,
#: which is the only way to get both coefficients on one composition axis.
CONTEXT_FAMILY = re.compile(r"^s36nc_d2_n(\d+)$")


def error_context_figure(summary: pd.DataFrame, detail: pd.DataFrame):
    """Bubble-point error against how much cross-system context was supplied.

    The k ladder answers "how many measurements of *this* mixture". This
    answers the other axis: how many rows of *other* mixtures the model needs
    before its pressure is worth anything, with k held fixed.

    Returns ``None`` until the sweep exists, so the step's other figures are
    unaffected by its absence.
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
    if len(ks) != 1:
        raise SystemExit(
            f"the context sweep carries {len(ks)} rungs ({ks}); this figure "
            "holds k fixed, so run one rung or filter before drawing"
        )
    k_fixed, last = ks[0], sizes[-1]

    # The curve is void if the sizes scored different systems: S2.6 put the
    # movement from a partition change alone at 0.045 in MAE, and the same
    # applies here. Checked rather than assumed, as `s36n_report.pairing` does.
    dfam = detail["run_family"].astype(str).str.extract(CONTEXT_FAMILY)[0]
    per_all = detail[dfam.notna()].copy()
    per_all["n_context"] = dfam[dfam.notna()].astype(int)
    sets = {n: frozenset(g[g["method"] == "unifac"][schema.SYSTEM_ID])
            for n, g in per_all.groupby("n_context")}
    if len({v for v in sets.values()}) > 1:
        raise SystemExit(
            "the context sweep is not paired -- the sizes scored different "
            "systems, so the curve would be sampling noise: "
            + ", ".join(f"n={n}: {len(v)}" for n, v in sorted(sets.items()))
        )

    fig_, axes = plt.subplots(1, 2, figsize=(13.4, 6.0),
                              gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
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
    ax.set_xlabel("rows of cross-system context (log)", fontsize=9.5)
    ax.set_ylabel("bubble-point error   [% of measured P]", fontsize=9.5)
    ax.set_title(f"k = {k_fixed} measurements of the mixture, held fixed",
                 fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)

    spread = _system_strip(axes[1], per_all[per_all["n_context"] == last],
                           order, f"{last} context rows",
                           extra={"k": int(k_fixed), "n_context": int(last)})

    uni = lad[lad["method"] == "unifac"].sort_values("n_context")
    fig_.suptitle(
        "Bubble-point error against the context the model was given, with k "
        "held fixed", fontsize=12.5)
    fig_.tight_layout(rect=(0, 0.17, 1, 0.94))
    fig_.text(
        0.5, 0.015,
        "D2 held-out pairs, dense grid at one temperature per system, "
        f"k = {k_fixed} throughout. Same error as the k ladder: the pressure "
        "the predicted activity coefficients imply against the measured "
        "pressure of each row, shots excluded.\n"
        "S3.6n swept this axis on predictions, which carry one orientation "
        "and therefore no second activity coefficient; a pressure needs both, "
        "so these are their own dense-grid runs.\n"
        + (f"UNIFAC is the instrument: it reads no context, so its "
           f"{uni['P_mape_pct_mean'].min():.2f}-"
           f"{uni['P_mape_pct_mean'].max():.2f}% must be flat, and a tilt in "
           "it would mean this sweep measures something other than context "
           "size.\n" if len(uni) else "")
        + (f"Each dot in the right panel is one system, averaged over the "
           f"{int(spread['n_seeds_min'].min())}-"
           f"{int(spread['n_seeds_max'].max())} seeds that scored it; the "
           "partition is drawn per seed, so the union is "
           f"{int(spread['n_systems'].max())} systems against about 40 in "
           "any one seed.\n" if len(spread) else "")
        + _error_undrawn_note(summary) + "\n"
        + "Every size scored the same systems, checked on the saved rows. "
        "Values: s36c_bubble_point.csv and s36c_per_system.csv; the right "
        "panel's quantiles: pxy/" + pxy_name("error", SPLIT, "context")
        + "_spread.csv.",
        ha="center", fontsize=7.6, color="#333333", linespacing=1.5)

    name = pxy_name("error", SPLIT, "context")
    PXY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PXY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    spread.assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_spread.csv", index=False)
    lad.assign(figure=name).to_csv(
        PXY_TABLE_DIR / f"{name}_curve.csv", index=False)
    path = PXY_FIGURE_DIR / f"{name}.png"
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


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
        d = bubble_point(c, measured, cas_cache, run_k(run),
                         x_range=run_shot_window(run))
        if d.empty:
            continue
        d["run"] = run
        frames.append(d)
    if not frames:
        raise SystemExit(
            f"no {SPLIT} dense-grid curves found under {EVAL_DIR}. "
            "Run a config with `dense_grid` set, or rsync results/eval/ back."
        )
    detail = pd.concat(frames, ignore_index=True)
    detail["run_family"] = detail["run"].map(run_family)
    detail["k"] = detail["run"].map(run_k)

    # The guard, as a row rather than a test: the dataset's own gamma must
    # return the measured pressure. Scoped to the systems the curves cover --
    # the guard is about this comparison, and `VaporPressure` is constructed
    # per component.
    covered = set(detail[schema.SYSTEM_ID].astype(str))
    rt = round_trip(
        measured[measured[schema.SYSTEM_ID].astype(str).isin(covered)], cas_cache
    )
    rt.to_csv(TABLE_DIR / f"{PREFIX}_round_trip.csv", index=False)
    n_nan = int(rt["P_mape_pct"].isna().sum())
    worst = float(rt["P_mape_pct"].max())  # skips NaN, which is why n_nan is checked
    print("-- round trip: dataset gamma -> measured P")
    print(f"  worst system MAPE {worst:.4f}%  over {len(rt) - n_nan} of {len(rt)} systems")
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
    if worst > ROUND_TRIP_TOL_PCT:
        raise SystemExit(
            f"the round trip does not close ({worst:.3f}% > {ROUND_TRIP_TOL_PCT}%). "
            "That is the Psat path, not the models: fix it before reading any "
            "pressure number below."
        )
    # The same gate for the vapour composition, which this step now scores.
    # `y1` is a *ratio* of partial pressures, so a Psat error that cancels in
    # the sum need not cancel here -- a `y1` number may not be printed on the
    # strength of the pressure's gate alone.
    worst_y = float(rt["y1_max_abs_err"].max())
    n_nan_y = int(rt["y1_max_abs_err"].isna().sum())
    print(f"  worst system |dy1| {worst_y:.2e}  "
          f"over {len(rt) - n_nan_y} of {len(rt)} systems")
    if worst_y > ROUND_TRIP_TOL_Y1:
        raise SystemExit(
            f"the vapour-composition round trip does not close "
            f"({worst_y:.2e} > {ROUND_TRIP_TOL_Y1:g} in mole fraction). No y1 "
            "or relative-volatility number below is attributable to a model."
        )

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

    print("\n-- bubble-point error on D2 (median over systems, mean over seeds)")
    print(summary.to_string(index=False))

    for rule, runs_, window in PXY_VARIANTS:
        pxy = pxy_demo_figure(detail, measured, cas_cache, rule=rule,
                              runs=runs_, shot_window=window)
        print(f"\nwrote figure {pxy}" if pxy is not None else
              f"\n(no {rule} P-x-y demo: a rung's dense-grid curves are absent)")

    ladder = error_ladder_figure(summary, detail)
    print(f"\nwrote figure {ladder}" if ladder is not None else
          "\n(no error ladder: the S3.6b family is absent)")

    vle = vle_ladder_figure(summary)
    print(f"\nwrote figure {vle}" if vle is not None else
          "\n(no VLE ladder: the S3.6b family is absent, or no system in it "
          "reports a vapour composition)")

    sweep = error_context_figure(summary, detail)
    print(f"\nwrote figure {sweep}" if sweep is not None else
          "\n(no context sweep figure: scripts/s36nc_context.sbatch has not "
          "run, or only one size is present)")

    path = decoupling_figure(summary, TABLE_DIR / "s36b_ladder.csv")
    if path is not None:
        print(f"\nwrote figure {path}")
    else:
        print("\n(no decoupling figure: s36b_ladder.csv absent -- run s36b_report.py)")
    print(f"wrote 3 tables to {TABLE_DIR}")


def round_trip(measured: pd.DataFrame, cas_cache: dict[str, str | None]) -> pd.DataFrame:
    """Feed the dataset's own gamma back through the relation it came from."""
    rows = []
    for sid, s in measured.groupby(schema.SYSTEM_ID):
        cas1 = _cas_lookup(str(s["comp1"].iloc[0]), cas_cache)
        cas2 = _cas_lookup(str(s["comp2"].iloc[0]), cas_cache)
        if cas1 is None or cas2 is None:
            continue
        x1 = s["x1"].to_numpy()
        T = s[schema.T_K].to_numpy()
        P_meas = s["P_Pa"].to_numpy()
        partial1 = x1 * np.exp(s["ln_gamma1"].to_numpy()) * _psat(cas1, T)
        P = partial1 + (1.0 - x1) * np.exp(s["ln_gamma2"].to_numpy()) * _psat(cas2, T)
        # The vapour composition closes the same loop, and has to be checked
        # separately: `P` is a sum of the two partial pressures and `y1` is
        # one of them over that sum, so a Psat error that cancels in the first
        # need not cancel in the second.
        y1_err = float("nan")
        if "y1" in s:
            y_meas = s["y1"].to_numpy()
            ok = np.isfinite(y_meas) & (y_meas > 0.0) & (y_meas < 1.0)
            if ok.any():
                y1_err = float(np.max(np.abs((partial1 / P)[ok] - y_meas[ok])))
        rows.append(
            {
                "system_id": sid,
                "n_rows": int(len(x1)),
                "P_mape_pct": float(np.mean(np.abs(100.0 * (P - P_meas) / P_meas))),
                "y1_max_abs_err": y1_err,
            }
        )
    return pd.DataFrame(rows)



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

#: One run per rung, all seed 0, all carrying dense-grid curves.
PXY_RUNS = {0: "s36b_base_d2_k0_s0", 2: "s36b_base_d2_k2_s0", 5: "s36b_base_d2_k5_s0"}

#: The same ladder with the k measurements confined to the lean half of the
#: composition axis, so the right half of every curve is extrapolation. The
#: k = 0 rung is shared: with no measurements there is nothing to confine.
PXY_RUNS_ONESIDED = {0: "s36b_base_d2_k0_s0", 2: "s36bx_d2_k2", 5: "s36bx_d2_k5"}

#: Where the one-sided runs drew their shots from. `shot_rows` needs it or it
#: reconstructs the spread positions and rings rows the run never handed over.
PXY_SHOT_WINDOW = (0.0, 0.5)

#: ``(stem suffix, runs, shot window)`` for every pressure demonstration.
PXY_VARIANTS = (("spread", PXY_RUNS, None),
                ("onesided", PXY_RUNS_ONESIDED, PXY_SHOT_WINDOW))

#: The model drawn, and the parametric control. The same pair the `ln gamma`
#: demonstrations use, so the two figures can be read against each other.
PXY_METHOD = "tabicl"
PXY_REFERENCE = "unifac"

#: A P-x-y diagram is isothermal, and **most of D2 is not**: ThermoML VLE is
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
                    rule: str = "spread",
                    runs: dict[int, str] | None = None,
                    shot_window: tuple[float, float] | None = None):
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
    runs = dict(PXY_RUNS if runs is None else runs)
    frames = {}
    for k, run in runs.items():
        path = EVAL_DIR / run / "curves.parquet"
        if not path.exists():
            return None
        c = pd.read_parquet(path)
        c = c[c["split"] == SPLIT] if "split" in c else c
        frames[k] = c
    ks = sorted(frames)

    # Scope to the runs this figure names. Other run families also carry a
    # k = 0 `tabicl` row -- S2.4b and S2.6 do -- and on a machine holding the
    # full results they would enter the ranking alongside these, so the
    # figure would rank over a pool its own three runs did not produce.
    detail = detail[detail["run"].isin(runs.values())]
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
    base = detail[(detail["method"] == PXY_METHOD) & (detail["run"] == runs[ks[0]])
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
        name = f"{sys_rows['comp1_name'].iloc[0]} + {sys_rows['comp2_name'].iloc[0]}" \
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
            shots = shot_rows(sys_rows, T_grid, int(k), x_range=shot_window)

            x, P, y1 = _pxy_grid(g, cas1, cas2, T_grid)
            ax.plot(x, P / 1e3, "-", color=_color(PXY_METHOD), lw=2.0,
                    zorder=4, label="model, bubble")
            ax.plot(y1, P / 1e3, "-", color=_color(PXY_METHOD), lw=1.5,
                    alpha=0.45, zorder=3, label="model, dew")
            u = g_all[(g_all["method"] == PXY_REFERENCE)
                      & (g_all[schema.SYSTEM_ID] == sid)].sort_values("x1")
            if not u.empty:
                xu, Pu, yu = _pxy_grid(u, cas1, cas2, T_grid)
                ax.plot(xu, Pu / 1e3, ls=(0, (4, 2)), color=_color(PXY_REFERENCE),
                        lw=1.8, zorder=2, label="UNIFAC, bubble")
                ax.plot(yu, Pu / 1e3, ls=(0, (4, 2)), color=_color(PXY_REFERENCE),
                        lw=1.2, alpha=0.45, zorder=2, label="UNIFAC, dew")
                curve_rows.append(pd.DataFrame({
                    "rank_label": label, "system_id": sid, "k": k,
                    "method": PXY_REFERENCE, "x1": xu, "P_kPa": Pu / 1e3,
                    "y1_pred": yu}))
            curve_rows.append(pd.DataFrame({
                "rank_label": label, "system_id": sid, "k": k,
                "method": PXY_METHOD, "x1": x, "P_kPa": P / 1e3, "y1_pred": y1}))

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
                          & (detail["run"] == runs[k])
                          & (detail[schema.SYSTEM_ID] == sid)]
            mape = float(cell["P_mape_pct"].iloc[0]) if len(cell) else np.nan
            all_shots = bool(len(cell)
                             and cell["all_rows_were_shots"].astype(bool).iloc[0])
            az = bool(np.any(np.diff(np.sign(y1 - x)) != 0))
            # A cell can be unscored because every window row was handed over
            # as a shot. "nan%" would read as a broken calculation; it is the
            # exclusion rule working.
            err_txt = (f"P error {mape:.2f}%" if np.isfinite(mape)
                       else "not scored: every row was a shot" if all_shots
                       else "not scored")
            ax.set_title(
                f"{label} · k = {k} · {err_txt}"
                + ("  · azeotrope predicted" if az else ""),
                fontsize=9.5)
            if c == 0:
                ax.set_ylabel("P  [kPa]", fontsize=9)
                ax.annotate(f"{name}\n{T_grid:.1f} K", xy=(0.02, 0.97),
                            xycoords="axes fraction", va="top", fontsize=8,
                            color="#555555",
                            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                      ec="none", alpha=0.85))
            if r == len(picks) - 1:
                ax.set_xlabel(r"$x_1$,  $y_1$", fontsize=9)
            if shot_window is not None and k > 0:
                ax.axvspan(*shot_window, color="#1a1a1a", alpha=0.045, lw=0,
                           zorder=0)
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
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0.115))
    sysf = pd.DataFrame(system_rows)
    base_err = sysf[sysf["k"] == ks[0]]["P_mape_pct"]
    last_err = sysf[sysf["k"] == ks[-1]]["P_mape_pct"]
    fig.suptitle(
        "The pressure these curves imply, before and after measurements of "
        "the mixture"
        + ("" if shot_window is None else
           f" -- all of them from $x_1 \\leq {shot_window[1]:g}$"),
        fontsize=13)
    fig.tight_layout(rect=(0, 0.17, 1, 0.96))
    fig.text(
        0.5, 0.012,
        f"D2 held-out pairs, seed 0, {PXY_METHOD} against UNIFAC, one "
        "temperature per system. "
        + ("" if shot_window is None else
           "The k measurements are drawn only from the shaded band "
           f"$x_1 \\leq {shot_window[1]:g}$, so the unshaded half of every "
           "curve is extrapolation -- and it is the half where the pressure "
           "is highest in two of these three systems. Only the shots are "
           "confined; the 1,000-row cross-system context still spans the "
           "whole range.\n")
        + "Bubble curve is P against the liquid "
        "composition; the fainter dew curve is the same P against the vapour "
        "composition the model implies.\n"
        "P follows from the predicted activity coefficients by modified "
        "Raoult -- the relation D2's own gamma were derived from by "
        "inversion, which is why feeding the measured gamma back returns the "
        "measured pressure to 8.8e-15% (`s36c_round_trip.csv`). Nothing here "
        "is fitted to pressure.\n"
        "A P-x-y diagram is isothermal and most of ThermoML VLE is isobaric: "
        f"of the {len(shape)} systems all three rungs scored, the median has a "
        "relative pressure spread of "
        f"{shape['P_rel_spread'].median():.2f} inside the temperature window, "
        f"so its measurements would plot as a horizontal line. The {len(iso)} "
        "drawn from are those with genuinely isothermal data "
        f"(span <= {PXY_MAX_DT_K:.0f} K, pressure spread >= "
        f"{PXY_MIN_P_SPREAD:.2f}, composition span >= {PXY_MIN_X1_SPAN:.1f}).\n"
        "Rows are the best, median and worst of that pool, ranked by this "
        "model's k = 0 error -- ranked, not chosen. Across them that error "
        "goes "
        f"{base_err.min():.2f}-{base_err.max():.2f}% at k = {ks[0]} to "
        f"{last_err.min():.2f}-{last_err.max():.2f}% at k = {ks[-1]}.\n"
        "The curve is at the grid temperature and the selected systems' rows "
        f"lie within {PXY_MAX_DT_K:.0f} K of it; the per-panel median |dT| is "
        "in the sidecar with every plotted point: pxy/"
        + pxy_name("demo", SPLIT, rule) + "_{curves,points,systems}.csv.",
        ha="center", fontsize=7.6, color="#333333", linespacing=1.5)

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
