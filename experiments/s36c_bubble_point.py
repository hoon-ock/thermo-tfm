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
from thermotfm.reports.figures import FIGURE_DIR, _color, _style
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
        shots = shot_rows(sys_reset, T_grid, int(k))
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
                "azeotrope_predicted": pred_az,
                "azeotrope_measured": meas_az,
                "unresolved_component": False,
            }
        )
    return pd.DataFrame(rows)


def run_family(run: str) -> str:
    """``s24b_s0`` -> ``s24b``; the seed is a column, the run family is not.

    S3.6b's names carry the rung too (``s36b_base_d2_k2_s1``), and `k` is
    pulled out separately so the ladder reads as a column rather than as three
    unrelated families.
    """
    return re.sub(r"(_k\d+)?_s\d+$", "", str(run))


def run_k(run: str) -> int:
    """The rung a run scored, from its name. 0 for runs that predate the ladder.

    S2.4b, S2.6, S3.3 and S3.4 all conditioned on other mixtures alone, which
    is k = 0 -- and that is not an assumption about their names: every one of
    their configs sets `cross_system_context.k: 0`.
    """
    m = re.search(r"_k(\d+)_s\d+$", str(run))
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


def _ladder_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """The S3.6b-family rows, with the two variants renamed to match S3.6b."""
    keep = summary[summary["run_family"].isin({LADDER_FAMILY, *VARIANT_FROM_FAMILY})]
    keep = keep.copy()
    mapped = keep["run_family"].map(VARIANT_FROM_FAMILY)
    keep["method"] = mapped.where(mapped.notna(), keep["method"])
    # `constant` rides in all three families; one copy is enough.
    dup = keep["method"].isin({"constant"}) & (keep["run_family"] != LADDER_FAMILY)
    return keep[~dup]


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
        d = bubble_point(c, measured, cas_cache, run_k(run))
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
        P = (
            x1 * np.exp(s["ln_gamma1"].to_numpy()) * _psat(cas1, T)
            + (1.0 - x1) * np.exp(s["ln_gamma2"].to_numpy()) * _psat(cas2, T)
        )
        rows.append(
            {
                "system_id": sid,
                "n_rows": int(len(x1)),
                "P_mape_pct": float(np.mean(np.abs(100.0 * (P - P_meas) / P_meas))),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
