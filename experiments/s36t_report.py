"""Curve demonstrations for D1 and D3, on the axis each of them has.

    python experiments/s36t_report.py

`demo_d2_*` draws `ln gamma1` and `ln gamma2` against x1 and reads the pair
as a Gibbs-Duhem check. Neither is available here. D1 sits at x1 = 0 in all
20,870 of its rows and D3's systems barely move in composition, and no row of
either carries a finite `ln gamma2` -- so this is **one curve against
temperature**, and the question it answers is narrower: does the drawn curve
go through the measurements, and what do two measurements of the system
change?

Reads `results/eval/s36t_*/curves.parquet`, written by
`experiments/s36t_curve_demo.py`. Writes to `reports/figures/demo/` with a
sidecar of every plotted value, as the composition demonstrations do.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from thermotfm import schema  # noqa: E402
from thermotfm.config import REPO_ROOT  # noqa: E402
from thermotfm.datasets.synthetic_splits import load_split  # noqa: E402
from thermotfm.reports.figures import (DEMO_FIGURE_DIR, DEMO_TABLE_DIR,  # noqa: E402
                                       _color, demo_name)

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: ``(label, split, {k: run})``. Both rungs of each dataset, so the figure is
#: a within-system contrast rather than two unrelated panels.
DEMOS = (
    ("D1", "d1_brouwer", {0: "s36t_d1_k0", 2: "s36t_d1_k2"}),
    ("D3", "d3_ilthermo", {0: "s36t_d3_k0", 2: "s36t_d3_k2"}),
)

DEMO_METHOD = "tabicl"
DEMO_REFERENCE = "unifac"
BANDS = (("best", "near-ideal"), ("median", "moderate"),
         ("worst", "strongly non-ideal"))


def _rank_pick(values: pd.Series) -> dict[str, str]:
    """Worst, median and best of a metric -- ranked, never chosen.

    The same convention as `s36b_report._rank_pick`, including the median
    being the upper of the two central ranks on an even count.
    """
    ordered = values.sort_values()
    return {"best": str(ordered.index[0]),
            "median": str(ordered.index[len(ordered) // 2]),
            "worst": str(ordered.index[-1])}


def _shot_positions(table: pd.DataFrame, k: int) -> np.ndarray:
    """The rows the task handed the model, reconstructed deterministically.

    Not read back from the prediction file -- it records only how many shots
    were used -- but rebuilt through the task's own selector, so the rings
    mark exactly the rows the model saw. On this axis the pool is the whole
    system at its fixed composition, which is what makes the two shots the
    ends of the curve rather than two points at its middle.

    **Positions, not temperatures.** Marking every row at the shot's
    temperature ringed three points for a k = 2 run on the D3 panel, because
    D3 replicates 3.7% of its conditions across literature sources. The
    frame handed here must therefore be in the split's own row order, which
    is what the task saw -- not sorted for plotting.
    """
    from thermotfm.tasks.cross_system import CrossSystemTask

    if k <= 0:
        return np.empty(0, dtype=int)
    return CrossSystemTask._spread_positions(table, k)


def _fit_ranks(curves: pd.DataFrame, measured: pd.DataFrame,
               method: str) -> dict[str, tuple[int, int, float]]:
    """Where each drawn system falls in the fit distribution of its pool.

    The panels are ranked on measured non-ideality, which involves no model.
    But "the rule is innocent" and "the three happen to be the ones it fits
    best" are different claims, and a reader can only check the second if it
    is measured.
    """
    rows = []
    for sid, g in curves[curves["method"] == method].groupby(schema.SYSTEM_ID):
        g = g.sort_values(schema.T_K)
        m = measured[measured[schema.SYSTEM_ID] == sid]
        if m.empty:
            continue
        err = float(np.abs(
            np.interp(m[schema.T_K].to_numpy(), g[schema.T_K].to_numpy(),
                      g["ln_gamma1"].to_numpy()) - m["ln_gamma1"].to_numpy()
        ).mean())
        rows.append((str(sid), err))
    rows.sort(key=lambda r: r[1])
    return {sid: (i + 1, len(rows), err) for i, (sid, err) in enumerate(rows)}


def demo_figure(label: str, split: str, runs: dict[int, str]):
    frames = {}
    for k, run in runs.items():
        path = EVAL_DIR / run / "curves.parquet"
        if not path.exists():
            print(f"({label}: {run} not on disk)")
            return None, pd.DataFrame(), pd.DataFrame()
        frames[k] = pd.read_parquet(path)

    measured = load_split(split)
    # Paired: only systems drawn at both rungs, so the left-right contrast is
    # within-system. The eligibility filter is k-dependent (`size > k + 2`),
    # so the two rungs do not draw identical sets.
    shared = set.intersection(*(
        set(f[f["method"] == DEMO_METHOD][schema.SYSTEM_ID]) for f in frames.values()))
    if len(shared) < len(BANDS):
        print(f"({label}: only {len(shared)} systems at both rungs)")
        return None, pd.DataFrame(), pd.DataFrame()

    strength = (measured[measured[schema.SYSTEM_ID].isin(shared)]
                .assign(dev=lambda d: d["ln_gamma1"].abs())
                .groupby(schema.SYSTEM_ID)["dev"].max())
    picks = _rank_pick(strength)
    ks = sorted(frames)
    fit_rank = _fit_ranks(frames[ks[-1]], measured, DEMO_METHOD)

    plotted, labels = [], []
    fig, axes = plt.subplots(len(BANDS), len(ks),
                             figsize=(5.8 * len(ks), 3.7 * len(BANDS)),
                             squeeze=False, sharey="row", sharex="row")
    for row, (rank, band) in enumerate(BANDS):
        sid = picks[rank]
        # Split order for the shot reconstruction, sorted only for drawing.
        pts_raw = measured[measured[schema.SYSTEM_ID] == sid].reset_index(drop=True)
        pts = pts_raw.sort_values(schema.T_K)
        name = f"{pts[schema.COMP1].iloc[0]} + {pts[schema.COMP2].iloc[0]}"
        x1 = float(pts["x1"].median())
        for col, k in enumerate(ks):
            ax = axes[row][col]
            sub = frames[k]
            sub = sub[(sub[schema.SYSTEM_ID] == sid)]
            # One seed's curve per method: the seeds differ only in which
            # systems were held out, not in the curve for a given system.
            seed = int(sub["seed"].min())
            sub = sub[sub["seed"] == seed]

            for method, dash in ((DEMO_REFERENCE, (3, 2)), (DEMO_METHOD, None)):
                g = sub[sub["method"] == method].sort_values(schema.T_K)
                if g.empty:
                    continue
                ax.plot(g[schema.T_K], g["ln_gamma1"], color=_color(method),
                        lw=1.9, dashes=dash if dash else (None, None),
                        solid_capstyle="round")
                plotted.append(pd.DataFrame({
                    "figure": label, "k": k, "band": band, "system_id": sid,
                    "method": method, "series": "ln_gamma1", "x1": x1,
                    "T_K": g[schema.T_K].to_numpy(),
                    "value": g["ln_gamma1"].to_numpy()}))

            ax.plot(pts[schema.T_K], pts["ln_gamma1"], "o", ms=4.5, mfc="white",
                    mec="#444444", mew=1.0, ls="none", zorder=4)
            given = pts_raw.iloc[_shot_positions(pts_raw, k)]
            shot_T = given[schema.T_K].to_numpy(dtype=float)
            if len(given):
                ax.plot(given[schema.T_K], given["ln_gamma1"], "o", ms=11,
                        mfc="none", mec="#111111", mew=1.6, ls="none", zorder=5)
            plotted.append(pd.DataFrame({
                "figure": label, "k": k, "band": band, "system_id": sid,
                "method": "measured", "series": "ln_gamma1", "x1": x1,
                "T_K": pts[schema.T_K].to_numpy(),
                "value": pts["ln_gamma1"].to_numpy()}))

            if not (sub["method"] == DEMO_REFERENCE).any():
                ax.text(0.5, 0.06, "UNIFAC declines this system",
                        transform=ax.transAxes, ha="center", fontsize=8.5,
                        color=_color(DEMO_REFERENCE), style="italic")
            fr = fit_rank.get(sid)
            labels.append({
                "figure": label, "band": band, "rank": rank, "system_id": sid,
                "system": name, "k": k, "seed": seed, "x1": x1,
                "fit_rank_in_pool": fr[0] if fr else None,
                "fit_pool_size": fr[1] if fr else None,
                "fit_mae": round(fr[2], 5) if fr else None,
                "n_measured": int(len(pts)),
                "n_shots_marked": int(len(given)),
                "shot_T_span_K": (float(shot_T.max() - shot_T.min())
                                  if len(shot_T) > 1 else 0.0),
                "curve_T_span_K": float(pts[schema.T_K].max()
                                        - pts[schema.T_K].min()),
                "unifac_available": bool((sub["method"] == DEMO_REFERENCE).any()),
                "max_abs_ln_gamma": float(pts["ln_gamma1"].abs().max()),
                # The column `tests/test_paper_figures.py` reads back to check
                # that the filename's rule is the rule that was actually run.
                "shot_rule": "spread",
                "axis": "T",
            })

            # Only where it is a reference the eye can use. D1's strongly
            # non-ideal systems sit near ln gamma = 5, and forcing zero into
            # the range flattened a curve that spans 0.9 into a tenth of the
            # panel.
            lo = float(min(pts["ln_gamma1"].min(), sub["ln_gamma1"].min()))
            hi = float(max(pts["ln_gamma1"].max(), sub["ln_gamma1"].max()))
            if lo - 0.15 * (hi - lo) <= 0.0 <= hi + 0.15 * (hi - lo):
                ax.axhline(0.0, color="#cccccc", lw=0.8, zorder=0)
            head = "no measurements" if k == 0 else f"{k} measurements (rings)"
            short = name if len(name) <= 46 else name[:45] + "…"
            ax.set_title(f"{band} — {head}\n{short}   $x_1$ = {x1:.3f}",
                         fontsize=9)
            if col == 0:
                ax.set_ylabel(r"$\ln\gamma_1$")
            ax.set_xlabel("T (K)")
            ax.grid(alpha=0.25, lw=0.5)

    lab = pd.DataFrame(labels)
    ranks = lab[lab["k"] == ks[-1]].drop_duplicates("system_id")
    rank_note = ", ".join(
        f"{r.band} {int(r.fit_rank_in_pool)}/{int(r.fit_pool_size)}"
        for r in ranks.itertuples() if r.fit_rank_in_pool is not None)
    spans = lab[lab["k"] == ks[-1]]
    no_unifac = not bool(lab["unifac_available"].any())

    fig.suptitle(
        f"{label}: $\\ln\\gamma$ against temperature, before and after "
        f"{ks[-1]} measurements — {DEMO_METHOD}"
        + ("" if no_unifac else f" against {DEMO_REFERENCE} (dashed)"),
        fontsize=12.5)
    caption = (
        f"One curve, not two: no row of {label} carries a finite ln gamma2, "
        f"so there is no Gibbs-Duhem pair to draw and composition is held at "
        f"the system's own value.\nLeft: the model has seen 1,000 rows of "
        f"*other* mixtures and none of this one. Right: the same model and "
        f"system with {ks[-1]} of its own points in the context, ringed. "
        + ("UNIFAC declines every system here, so the dashed reference every\n"
           "other figure in this project carries is absent -- that is the "
           "result, not an omission. "
           if no_unifac else
           "UNIFAC is identical between columns because it cannot\nread a "
           "context, so any difference between them is those points. ")
        + f"The shots span {spans['shot_T_span_K'].min():.0f}-"
        f"{spans['shot_T_span_K'].max():.0f} K of curves spanning "
        f"{spans['curve_T_span_K'].min():.0f}-"
        f"{spans['curve_T_span_K'].max():.0f} K, so the curve between them "
        f"is interpolation.\nPanels are ranked on the largest measured "
        f"|ln gamma| -- a property of the data and of no model. Where they "
        f"land in the fit distribution of the "
        f"{int(ranks['fit_pool_size'].iloc[0])} systems they were drawn "
        f"from: {rank_note}.  "
        f"Values: {demo_name(split, 'spread', 'temperature')}_curves.csv."
    )
    fig.tight_layout(rect=(0, 0.020 + 0.019 * (caption.count("\n") + 1), 1, 0.955))
    fig.text(0.5, 0.012, caption, ha="center", fontsize=7.8, color="#333333",
             linespacing=1.55)

    stem = demo_name(split, "spread", "temperature")
    DEMO_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = DEMO_FIGURE_DIR / f"{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path, pd.concat(plotted, ignore_index=True), lab


def main() -> None:
    DEMO_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for label, split, runs in DEMOS:
        path, plotted, labels = demo_figure(label, split, runs)
        if path is None:
            continue
        stem = demo_name(split, "spread", "temperature")
        plotted.to_csv(DEMO_TABLE_DIR / f"{stem}_curves.csv", index=False)
        labels.to_csv(DEMO_TABLE_DIR / f"{stem}_systems.csv", index=False)
        print(f"wrote {path}")
        print(labels[["band", "system", "k", "n_measured", "shot_T_span_K",
                      "curve_T_span_K", "fit_rank_in_pool", "fit_pool_size",
                      "unifac_available"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
