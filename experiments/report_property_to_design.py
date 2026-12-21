"""Property error against design error, mixture by mixture.

    PYTHONPATH=src python experiments/report_property_to_design.py

The 'From property to design' section asserts a chain: an error in `ln gamma`
becomes an error in the relative volatility, which becomes an error in the
reflux ratio, which the duty follows and the purity largely does not. Every
link in that chain has been measured on its own and **none of them has been
measured against the next one**, so the sentence rests on two worked examples
and on the aggregate pass rates agreeing in direction.

This computes the links. For every design the process run produced it pairs

* the method's own `ln gamma` error on that mixture's measured isobar,
* the error in `ln alpha_12` on the same points,
* and the three design outcomes the scorer already committed,

and correlates them across mixtures. Pearson is the statistic asked for;
Spearman and a Pearson on log magnitudes are carried beside it because all
five quantities have long right tails and a single mixture can otherwise set
the coefficient.

**Calls no model.** The activity-coefficient grids are read from
`results/process/<run>/`, the measured curve from the D1 split, and the design
outcomes from `reports/tables/process/process_metrics_<tag>.csv` -- the same
file the viability figure and the paper's pass rates are read from, so a
correlation here cannot disagree with a pass rate there.

Writes `reports/tables/process/property_to_design_<tag>.csv` (one row per
design), `..._correlations_<tag>.csv` (one row per method, rung and metric
pair), `..._cancellation_<tag>.csv` (the share of the two coefficient errors
that survives in the volatility) and `reports/figures/process/property_to_design.png`.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d1_thermoml as d1
from thermotfm.process import bubble, curves, isobar, nrtl_refit, paths, scope
from thermotfm.reports import figures

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
RESULT_ROOT = REPO_ROOT / "results" / "process"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"

#: The five quantities of the chain, in the order the section walks them.
#: `(column, label, scale column or None)`. A design outcome is carried both
#: raw and in units of its own mixture's resolution, because the band differs
#: by two orders of magnitude across the set and dividing by it is not a
#: monotone rescaling of the whole column -- it changes the correlation, so
#: both are reported rather than one chosen here.
CHAIN = (
    ("ln_gamma_mae", r"$|\Delta\ln\gamma|$", None),
    ("ln_alpha_mae", r"$|\Delta\ln\alpha_{12}|$", None),
    ("rel_r_min", r"$\varepsilon_R$", "rel_r_min_resolution"),
    ("purity_excess", r"$\varepsilon_x$", "purity_resolution"),
    ("duty_error", r"$\varepsilon_Q$", "duty_resolution"),
)
CHAIN_COLUMNS = [c for c, _, _ in CHAIN]

#: Which path each method is read on. `tfm_direct` is the predicted curve
#: itself; `practice` has no grid at all and is refitted here from the same
#: shots the run gave it, which is the only way the baseline the section
#: compares against appears in the table.
DIRECT_PATH = "tfm_direct"
PRACTICE_PATH = "nrtl_k"


def measured_series(table: pd.DataFrame, system_ids) -> dict[str, dict]:
    """The chosen isobar per system, by the scorer's own route."""
    base = table[~table["system_id"].str.endswith("_swapped")]
    out: dict[str, dict] = {}
    for sid in system_ids:
        rows = base[base["system_id"] == sid].reset_index(drop=True)
        found = isobar.select_isobar(rows)
        if found is None:
            continue
        idx = found.rows
        out[sid] = {
            "x1": rows["x1"].to_numpy()[idx],
            "T_K": rows["T_K"].to_numpy()[idx],
            "ln_gamma1": rows["ln_gamma1"].to_numpy()[idx],
            "ln_gamma2": rows["ln_gamma2"].to_numpy()[idx],
        }
    return out


def property_errors(
    series: dict, keep: np.ndarray, ln_g1: np.ndarray, ln_g2: np.ndarray
) -> dict[str, float]:
    """``ln gamma`` and ``ln alpha`` error on the scored rows of one isobar.

    Both coefficients enter the first number, because a design consumes both.
    The second is the error in their **difference**::

        ln alpha_12 = ln gamma1 - ln gamma2 + ln(Psat1 / Psat2)

    and the saturation term is the same for the prediction and the
    measurement, so it cancels exactly and no `Psat` correlation is involved
    here. That is the identity S3.6d's volatility metric rests on, restated on
    the measured points rather than on a dense grid.
    """
    if keep.size == 0:
        return {"ln_gamma_mae": np.nan, "ln_gamma1_mae": np.nan,
                "ln_gamma2_mae": np.nan, "ln_alpha_mae": np.nan,
                "n_scored_rows": 0}
    d1_err = ln_g1[keep] - series["ln_gamma1"][keep]
    d2_err = ln_g2[keep] - series["ln_gamma2"][keep]
    both = np.concatenate([d1_err, d2_err])
    d_alpha = d1_err - d2_err
    finite = np.isfinite(both)
    finite_a = np.isfinite(d_alpha)
    return {
        "ln_gamma_mae": (
            float(np.mean(np.abs(both[finite]))) if finite.any() else np.nan
        ),
        "ln_gamma1_mae": _mean_abs(d1_err),
        "ln_gamma2_mae": _mean_abs(d2_err),
        "ln_alpha_mae": (
            float(np.mean(np.abs(d_alpha[finite_a]))) if finite_a.any() else np.nan
        ),
        "n_scored_rows": int(keep.size),
    }


def _mean_abs(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    return float(np.mean(np.abs(values[finite]))) if finite.any() else np.nan


def cancellation(joined: pd.DataFrame) -> pd.DataFrame:
    """How much of the two coefficient errors survives in their difference.

    ``ratio = eps_alpha / (eps_gamma1 + eps_gamma2)`` per design: 1 when the
    signed errors never cancel, 0 when they cancel completely. Reported per
    method, rung and placement as the median over mixtures of each mixture's
    median design (the unit of the correlation table), with the pooled ratio
    and the design-level median beside it.
    """
    frame = joined.copy()
    frame["ratio"] = frame["ln_alpha_mae"] / (
        frame["ln_gamma1_mae"] + frame["ln_gamma2_mae"]
    )
    rows = []
    subsets = {"all": frame}
    if "tier_a" in frame:
        subsets["tier_a"] = frame[frame["tier_a"].astype(bool)]
    for subset, part in subsets.items():
        for key, g in part.groupby(GROUP, dropna=False):
            per_mix = g.groupby("system_id")["ratio"].median()
            rows.append({
                "subset": subset, **dict(zip(GROUP, key, strict=True)),
                "ratio_median_over_mixtures": float(per_mix.median()),
                "ratio_min_over_mixtures": float(per_mix.min()),
                "ratio_max_over_mixtures": float(per_mix.max()),
                "ratio_median_over_designs": float(g["ratio"].median()),
                "ratio_pooled": float(
                    g["ln_alpha_mae"].sum()
                    / (g["ln_gamma1_mae"] + g["ln_gamma2_mae"]).sum()
                ),
                "n_mixtures": int(per_mix.notna().sum()),
                "n_designs": int(g["ratio"].notna().sum()),
            })
    return pd.DataFrame(rows)


def _shot_rows(shot_log: pd.DataFrame, series: dict, cfg: tuple) -> np.ndarray:
    k, placement, seed, draw = cfg
    if int(k) == 0:
        return np.empty(0, dtype=int)
    shots = curves.shot_compositions(
        shot_log, k=int(k), placement=str(placement), seed=int(seed), draw=int(draw)
    )
    return curves.shot_rows_for(series, shots)


def grid_property_errors(
    run_dir, series_of: dict[str, dict]
) -> pd.DataFrame:
    """One row per grid cell: the property error of that predicted surface.

    The shots are removed from the scored rows. A model graded partly on the
    measurements it was handed reads as more accurate the more it was given,
    which is the defect S3.6c found and fixed in the bubble-point step; the
    same rule applies here or the first link of the chain would strengthen
    with `k` for a reason that has nothing to do with the model.
    """
    shot_log = scope.in_scope(pd.read_csv(run_dir / "shots.csv"))
    rows = []
    for path in sorted(run_dir.glob("grids_*.parquet")):
        grids = scope.in_scope(pd.read_parquet(path))
        for (method, sid, k, placement, seed, draw), cell in grids.groupby(
            ["method", "system_id", "k", "placement", "seed", "draw"], sort=False
        ):
            series = series_of.get(sid)
            if series is None:
                continue
            wide = cell.pivot_table(
                index=["x1", "T_K"], columns="ordering", values="ln_gamma"
            )
            if "base" not in wide or "swapped" not in wide:
                continue
            gamma = paths.gamma_from_grid(
                wide.index.get_level_values("x1").to_numpy(),
                wide.index.get_level_values("T_K").to_numpy(),
                wide["base"].to_numpy(),
                wide["swapped"].to_numpy(),
            )
            shots = _shot_rows(
                shot_log[shot_log["system_id"] == sid], series,
                (k, placement, seed, draw),
            )
            keep = np.setdiff1d(np.arange(series["x1"].size), shots)
            predicted = np.array(
                [gamma(float(x), float(T))
                 for x, T in zip(series["x1"][keep], series["T_K"][keep],
                                 strict=True)]
            )
            if predicted.size == 0:
                continue
            errors = property_errors(
                series, keep, _scatter(predicted[:, 0], keep, series["x1"].size),
                _scatter(predicted[:, 1], keep, series["x1"].size),
            )
            rows.append({
                "system_id": sid, "method": method, "path": DIRECT_PATH,
                "k": int(k), "placement": str(placement), "seed": int(seed),
                "draw": int(draw), "n_shot_rows": int(shots.size), **errors,
            })
    return pd.DataFrame(rows)


def _scatter(values: np.ndarray, keep: np.ndarray, n: int) -> np.ndarray:
    """Put ``values`` back at their row positions, so indexing by ``keep`` works."""
    full = np.full(n, np.nan)
    full[keep] = values
    return full


def practice_property_errors(
    run_dir, series_of: dict[str, dict], configurations: pd.DataFrame
) -> pd.DataFrame:
    """The same two numbers for current practice, refitted from the same shots.

    Practice stores no grid -- its curve is a fit made at scoring time -- so
    without this the baseline the section is arguing against would be the one
    column of the figure left empty. The fit is
    `score_process_designs._nrtl_k_path`'s, on the same rows, so the parameters
    are the ones that produced the committed design.
    """
    shot_log = scope.in_scope(pd.read_csv(run_dir / "shots.csv"))
    rows = []
    for cfg in configurations.itertuples():
        series = series_of.get(cfg.system_id)
        if series is None:
            continue
        shots = _shot_rows(
            shot_log[shot_log["system_id"] == cfg.system_id], series,
            (cfg.k, cfg.placement, cfg.seed, cfg.draw),
        )
        if shots.size == 0:
            continue
        try:
            fit = nrtl_refit.fit_nrtl(
                series["x1"][shots], series["T_K"][shots],
                series["ln_gamma1"][shots], series["ln_gamma2"][shots],
            )
        except ValueError:
            continue
        model = bubble.nrtl_gamma_model(fit.params)
        keep = np.setdiff1d(np.arange(series["x1"].size), shots)
        predicted = np.array(
            [model(float(x), float(T))
             for x, T in zip(series["x1"][keep], series["T_K"][keep], strict=True)]
        )
        if predicted.size == 0:
            continue
        errors = property_errors(
            series, keep, _scatter(predicted[:, 0], keep, series["x1"].size),
            _scatter(predicted[:, 1], keep, series["x1"].size),
        )
        rows.append({
            "system_id": cfg.system_id, "method": "practice", "path": PRACTICE_PATH,
            "k": int(cfg.k), "placement": str(cfg.placement), "seed": int(cfg.seed),
            "draw": int(cfg.draw), "n_shot_rows": int(shots.size), **errors,
        })
    return pd.DataFrame(rows)


KEYS = ["system_id", "method", "path", "k", "placement", "seed", "draw"]


def join_designs(prop: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Attach the committed design outcomes to the property errors."""
    metrics = scope.in_scope(pd.read_csv(TABLE_DIR / f"process_metrics_{tag}.csv"))
    wanted = KEYS + [
        "comp1_name", "comp2_name", "tier_a", "azeotropic", "feasible",
        "reference_usable", "draw_multiplicity",
        "rel_r_min", "purity_excess", "duty_error",
        "rel_r_min_resolution", "purity_resolution", "duty_resolution",
    ]
    metrics = metrics[[c for c in wanted if c in metrics.columns]]
    joined = prop.merge(metrics, on=KEYS, how="inner")
    if joined.empty:
        raise SystemExit(
            "no design row matched a grid cell; the run and the tag are "
            "probably from different passes"
        )
    # **A mixture whose own reference column does not separate has no purity
    # and no duty to be compared against**, and leaving the numbers in is not
    # a rounding matter: 1-hexene + hexane's reference reboiler duty is
    # 1.2e-259 kJ/mol, so every duty *ratio* on that mixture is ~1e290 and one
    # row sets the Pearson coefficient of the whole column (it reads +1.00 at
    # k = 2 against a Spearman of 0.07--0.47). The viability report drops the
    # same mixture from the same two metrics by the same flag; the reflux is
    # kept, because it comes from the model-free construction and never
    # reaches the simulator.
    if "reference_usable" in joined:
        unusable = ~joined["reference_usable"].astype("boolean").fillna(False)
        joined.loc[unusable, ["purity_excess", "duty_error"]] = np.nan
    for column, _, band in CHAIN:
        if band is None:
            continue
        joined[f"{column}_in_band"] = (
            joined[column].abs() / joined[band].abs()
        )
    return joined


GROUP = ["method", "path", "k", "placement"]


def chain_frame(joined: pd.DataFrame, scale: str) -> pd.DataFrame:
    """``GROUP`` plus the five chain columns, at one scale, under plain names.

    Selected rather than renamed in place: at ``scale='resolution'`` the
    scaled name and the raw name both exist, and renaming one onto the other
    leaves two columns called ``rel_r_min`` and every later lookup returning a
    two-column frame.
    """
    columns = [_scaled(c, b, scale) for c, _, b in CHAIN]
    out = joined[[*GROUP, "system_id", *columns]].copy()
    out.columns = [*GROUP, "system_id", *CHAIN_COLUMNS]
    return out


def per_mixture(joined: pd.DataFrame, scale: str) -> pd.DataFrame:
    """Median over a mixture's stored designs, which is the figure's own unit.

    A correlation over every design would mix two things: how methods differ
    between mixtures, and how one method's answer moves when the measurement
    it was given moves. The section's claim is about mixtures, so the median
    per mixture is the primary unit -- the same median
    `report_process_chain.paper_selection_table` reports -- and the
    design-level correlation is written beside it under ``unit``.
    """
    return (
        chain_frame(joined, scale)
        .groupby([*GROUP, "system_id"], dropna=False)[CHAIN_COLUMNS]
        .median()
        .reset_index()
    )


def _scaled(column: str, band: str | None, scale: str) -> str:
    if band is None or scale == "raw":
        return column
    return f"{column}_in_band"


def correlations(frame: pd.DataFrame, *, unit: str, scale: str,
                 subset: str) -> pd.DataFrame:
    """Pearson, Pearson on log magnitudes, and Spearman for every chain pair."""
    from scipy.stats import pearsonr, spearmanr

    rows = []
    for (method, path, k, placement), g in frame.groupby(GROUP, dropna=False):
        for i, (a, _, _) in enumerate(CHAIN):
            for b, _, _ in CHAIN[i + 1:]:
                u = g[a].abs().to_numpy(float)
                v = g[b].abs().to_numpy(float)
                ok = np.isfinite(u) & np.isfinite(v)
                if ok.sum() < 8 or np.ptp(u[ok]) < 1e-12 or np.ptp(v[ok]) < 1e-12:
                    continue
                positive = ok & (u > 0) & (v > 0)
                rows.append({
                    "subset": subset, "unit": unit, "scale": scale,
                    "method": method, "path": path,
                    "k": int(k), "placement": placement,
                    "metric_a": a, "metric_b": b,
                    "pearson_r": float(pearsonr(u[ok], v[ok]).statistic),
                    "pearson_p": float(pearsonr(u[ok], v[ok]).pvalue),
                    "pearson_r_log": (
                        float(pearsonr(np.log10(u[positive]),
                                       np.log10(v[positive])).statistic)
                        if positive.sum() >= 8 else np.nan
                    ),
                    "spearman_rho": float(spearmanr(u[ok], v[ok]).statistic),
                    "n": int(ok.sum()),
                })
    return pd.DataFrame(rows)


def matrix_figure(corr: pd.DataFrame, *, k: int, placement: str, scale: str,
                  unit: str, subset: str, statistic: str = "pearson_r"):
    """One correlation matrix per method, drawn as the chain's lower triangle."""
    import matplotlib.pyplot as plt

    here = corr[(corr["k"] == k) & (corr["placement"] == placement)
                & (corr["scale"] == scale) & (corr["unit"] == unit)
                & (corr["subset"] == subset)]
    if here.empty:
        return None
    methods = figures.order_methods(here["method"].unique())
    labels = [label for _, label, _ in CHAIN]
    index = {c: i for i, (c, _, _) in enumerate(CHAIN)}
    n = len(CHAIN) - 1  # the strict lower triangle: no diagonal, no empty row

    fig, axes = plt.subplots(
        1, len(methods), figsize=(3.1 * len(methods) + 1.4, 4.0), squeeze=False
    )
    image = None
    for column, (ax, method) in enumerate(zip(axes[0], methods, strict=True)):
        grid = np.full((n, n), np.nan)
        rows = here[here["method"] == method]
        for r in rows.itertuples():
            i, j = index[r.metric_a], index[r.metric_b]
            grid[max(i, j) - 1, min(i, j)] = getattr(r, statistic)
        image = ax.imshow(grid, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
        ax.set_xticks(range(n), labels[:-1], rotation=45, ha="right",
                      fontsize=figures.TYPE["tick"] - 2)
        ax.set_yticks(range(n), labels[1:] if not column else [""] * n,
                      fontsize=figures.TYPE["tick"] - 2)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(n):
            for j in range(n):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}".replace("0.", "."),
                            ha="center", va="center",
                            fontsize=figures.TYPE["tick"] - 2,
                            color="white" if abs(grid[i, j]) > 0.6 else "#111111")
        ax.set_title(figures.method_label(method), fontsize=figures.TYPE["title"])
        counts = rows["n"]
        span = (f"{counts.min()}" if counts.min() == counts.max()
                else f"{counts.min()}–{counts.max()}")
        ax.set_xlabel(f"{span} mixtures", fontsize=figures.TYPE["tick"] - 2)
    if image is not None:
        fig.colorbar(image, ax=axes[0].tolist(), shrink=0.74,
                     label="Pearson $r$")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / "property_to_design.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4")
    parser.add_argument("--tag", default="process_tiera")
    parser.add_argument("--k", type=int, default=1, help="rung the figure draws")
    parser.add_argument("--placement", default="spread")
    parser.add_argument("--scale", default="resolution",
                        choices=("resolution", "raw"))
    parser.add_argument("--unit", default="per_mixture",
                        choices=("per_mixture", "per_design"))
    parser.add_argument("--subset", default="tier_a", choices=("tier_a", "all"))
    args = parser.parse_args()

    run_dir = RESULT_ROOT / args.run
    if not run_dir.exists():
        raise SystemExit(f"no run at {run_dir.relative_to(REPO_ROOT)}")

    selection = json.loads(SELECTION_PATH.read_text())["systems"]
    print(f"{len(selection)} selected systems; reading {args.run}")

    table = d1.load()
    ids = sorted({r["system_id"] for r in selection})
    series_of = measured_series(table, ids)
    print(f"  measured isobars for {len(series_of)} systems")

    prop = grid_property_errors(run_dir, series_of)
    print(f"  {len(prop):,} grid cells scored")
    practice = practice_property_errors(
        run_dir, series_of,
        prop[["system_id", "k", "placement", "seed", "draw"]].drop_duplicates(),
    )
    print(f"  {len(practice):,} practice fits scored")
    prop = pd.concat([prop, practice], ignore_index=True)

    joined = join_designs(prop, args.tag)
    unusable = int((~joined.get(
        "reference_usable", pd.Series(True, index=joined.index)
    ).astype("boolean").fillna(False)).sum())
    print(f"  {len(joined):,} designs joined "
          f"({int((~joined['feasible'].astype(bool)).sum()):,} infeasible, "
          f"{unusable:,} with no usable reference column)")
    joined.to_csv(TABLE_DIR / f"property_to_design_{args.tag}.csv", index=False)

    cancel = cancellation(joined)
    cancel.to_csv(
        TABLE_DIR / f"property_to_design_cancellation_{args.tag}.csv", index=False
    )
    print(f"  {len(cancel):,} cancellation rows")

    parts = []
    subsets = {"all": joined}
    if "tier_a" in joined:
        subsets["tier_a"] = joined[joined["tier_a"].astype(bool)]
    for subset, frame in subsets.items():
        for scale in ("resolution", "raw"):
            parts.append(correlations(per_mixture(frame, scale),
                                      unit="per_mixture", scale=scale,
                                      subset=subset))
            parts.append(correlations(chain_frame(frame, scale),
                                      unit="per_design", scale=scale,
                                      subset=subset))
    corr = pd.concat(parts, ignore_index=True)
    corr.to_csv(
        TABLE_DIR / f"property_to_design_correlations_{args.tag}.csv", index=False
    )
    print(f"  {len(corr):,} correlation rows")

    out = matrix_figure(corr, k=args.k, placement=args.placement,
                        scale=args.scale, unit=args.unit, subset=args.subset)
    print(f"  figure: {out}" if out else "  no figure: that cell is empty")

    show = corr[(corr["unit"] == args.unit) & (corr["scale"] == args.scale)
                & (corr["k"] == args.k) & (corr["placement"] == args.placement)
                & (corr["subset"] == args.subset)]
    if len(show):
        print(show[["method", "metric_a", "metric_b", "pearson_r",
                    "spearman_rho", "n"]].to_string(index=False,
                                                    float_format="%.3f"))


if __name__ == "__main__":
    main()
