"""What the measurements actually look like, before any model touches them.

    python experiments/data_overview.py

Every other figure in this project draws a model. This one draws none. It is
the measured data on the axis each dataset actually has, which is the thing a
reader has to see before any curve drawn through it means anything.

**The three datasets do not share an axis, and that is the result.** D2 is
finite-composition VLE: its curve is ln gamma against x1, both coefficients
are present, and a Gibbs-Duhem pair exists. D1 is infinite dilution -- x1 is
0 in every one of its 20,870 rows -- so temperature is its only axis. D3 is
nearly the same: its systems barely move in composition. This is why the
composition demonstrations and every consistency figure in the project live
on D2 alone, and why D1 and D3 get a single temperature curve instead.

Three panels per dataset: every measurement at once, a few systems drawn on
their own, and how much a single system actually gives you. The third is the
one that explains the first two.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split
from thermotfm.reports.figures import FIGURE_DIR

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "data"
DATA_FIGURE_DIR = FIGURE_DIR / "data"

#: ``(label, split, axis)``. The axis is the one the dataset has, not the one
#: we would prefer: see the module docstring.
DATASETS = (
    ("D1", "d1_brouwer", schema.T_K),
    ("D2", "d2_thermoml", "x1"),
    ("D3", "d3_ilthermo", schema.T_K),
)

#: Systems drawn individually in the middle panel.
N_TRACES = 6
TRACE_COLOURS = ("#c0392b", "#2c6fbb", "#1e8449", "#8e44ad", "#d68910", "#17a2b8")


def _short(name: str, width: int = 26) -> str:
    """SMILES are the only component names D1 and D3 carry."""
    return name if len(name) <= width else name[: width - 1] + "…"


def _replicates(df: pd.DataFrame, axis: str) -> dict:
    """Points measured twice at the same condition, and how far apart they are.

    D1 and D3 pool several literature sources per system, so one system can
    carry two or three values of ln gamma at the same temperature. Joining
    those in order draws an oscillation that is not in the data, which is why
    the traces below connect condition-wise medians and scatter the raw rows.
    """
    key = [schema.SYSTEM_ID, axis] + ([schema.T_K] if axis != schema.T_K else [])
    g = df.groupby(key)["ln_gamma1"]
    n = g.size()
    rng = g.agg(lambda s: float(s.max() - s.min()))[n > 1]
    return {
        "n_conditions": int(len(n)),
        "n_replicated": int((n > 1).sum()),
        "replicate_frac": float((n > 1).mean()),
        "replicate_range_median": float(rng.median()) if len(rng) else 0.0,
        "replicate_range_p90": float(rng.quantile(0.9)) if len(rng) else 0.0,
        "replicate_range_max": float(rng.max()) if len(rng) else 0.0,
    }


def _system_stats(df: pd.DataFrame, axis: str) -> pd.DataFrame:
    g = df.groupby(schema.SYSTEM_ID)
    return pd.DataFrame({
        "n": g.size(),
        "span": g[axis].agg(lambda s: float(s.max() - s.min())),
        "y_span": g["ln_gamma1"].agg(lambda s: float(s.max() - s.min())),
    })


def overview(label: str, split: str, axis: str):
    df = load_split(split)
    is_T = axis == schema.T_K
    stat = _system_stats(df, axis)
    # A trace is only a trace if the system moves along its own axis.
    floor = 20.0 if is_T else 0.5
    movers = stat[stat["span"] >= floor]
    # On the temperature axis a trace is ln gamma against T at one
    # composition, so a system that moves in x1 has to be excluded -- its
    # points would scatter vertically at each T and read as noise. This is
    # not hypothetical: ranking on point count selects exactly those
    # systems, because they are the best-covered ones.
    x_span = df.groupby(schema.SYSTEM_ID)["x1"].agg(
        lambda s: float(s.max() - s.min()))
    n_x_movers = int((x_span > 0.05).sum())
    if is_T:
        movers = movers[x_span.reindex(movers.index) <= 1e-6]
    # Most points first, ties on the widest ln gamma range, so the panel shows
    # shapes rather than six near-flat lines -- disclosed in the caption.
    traces = list(movers.sort_values(["n", "y_span"], ascending=False).index[:N_TRACES])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    xlabel = "T (K)" if is_T else r"$x_1$"
    span_word = f"{floor:.0f} K" if is_T else f"{floor:g} in $x_1$"
    has_g2 = int(np.isfinite(df["ln_gamma2"]).sum())
    rep = _replicates(df, axis)

    # (a) every measurement.
    ax = axes[0]
    ax.plot(df[axis], df["ln_gamma1"], ".", ms=1.6, alpha=0.18,
            color="#c0392b", mec="none", label=r"$\ln\gamma_1$")
    if has_g2:
        g2 = df[np.isfinite(df["ln_gamma2"])]
        ax.plot(g2[axis], g2["ln_gamma2"], ".", ms=1.6, alpha=0.18,
                color="#2c6fbb", mec="none", label=r"$\ln\gamma_2$")
        leg = ax.legend(frameon=False, fontsize=8.5, markerscale=6,
                        loc="upper right")
        for h in leg.legend_handles:
            h.set_alpha(1.0)
    ax.axhline(0.0, color="#999999", lw=0.8, zorder=0)
    ax.set_title(f"(a) all {len(df):,} measurements", fontsize=10)
    ax.set_ylabel(r"$\ln\gamma$", fontsize=10)

    # (b) a few systems on their own.
    ax = axes[1]
    trace_T = {}
    for i, (sid, colour) in enumerate(zip(traces, TRACE_COLOURS, strict=False), 1):
        m = df[df[schema.SYSTEM_ID] == sid]
        if not is_T:
            # One isotherm per system. A D2 system carries the same
            # composition range at several temperatures, so drawing all its
            # rows against x1 overlays a different curve per temperature and
            # the band that produces reads as scatter -- the same mistake,
            # on the other axis, as drawing a temperature trace through a
            # system that moves in composition.
            level = float(m[schema.T_K].value_counts().idxmax())
            m = m[m[schema.T_K] == level]
            trace_T[i] = float(level)
        m = m.sort_values(axis)
        ax.plot(m[axis], m["ln_gamma1"], "o", ms=4, color=colour,
                mfc="white", mew=1.2, ls="none")
        # Numbered at the right-hand end rather than keyed to a legend: the
        # components here are SMILES, so a legend is both unreadable and
        # large enough to sit on top of the curves it names. The numbering
        # is resolved in data_overview.csv.
        tail = m[m[axis] == m[axis].max()]
        ax.annotate(str(i), xy=(float(tail[axis].iloc[0]),
                                float(tail["ln_gamma1"].median())),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=8.5, color=colour, va="center",
                    fontweight="bold")
        med1 = m.groupby(axis)["ln_gamma1"].median()
        ax.plot(med1.index, med1.to_numpy(), "-", lw=1.0, color=colour,
                alpha=0.55)
        if has_g2 and np.isfinite(m["ln_gamma2"]).any():
            ax.plot(m[axis], m["ln_gamma2"], "s", ms=4, color=colour,
                    mfc="white", mew=1.2, ls="none")
            med2 = m.groupby(axis)["ln_gamma2"].median()
            ax.plot(med2.index, med2.to_numpy(), "--", lw=1.0, color=colour,
                    alpha=0.55)
    ax.axhline(0.0, color="#999999", lw=0.8, zorder=0)
    ax.set_title(f"(b) {len(traces)} systems, drawn on their own", fontsize=10)
    ax.margins(x=0.09)

    for a in axes[:2]:
        a.set_xlabel(xlabel, fontsize=9.5)
        a.grid(alpha=0.25, lw=0.5)

    # (c) how much one system gives you.
    ax = axes[2]
    counts = stat["n"].to_numpy()
    edges = np.logspace(0, np.log10(max(counts.max(), 10)) + 0.05, 28)
    ax.hist(counts, bins=edges, color="#7f8c8d", edgecolor="white", lw=0.4)
    med = float(np.median(counts))
    ax.axvline(med, color="#c0392b", lw=1.4)
    ax.annotate(f"median {med:.0f} points\nper system",
                xy=(med, ax.get_ylim()[1] * 0.55),
                xytext=(0.58, 0.86), textcoords="axes fraction",
                fontsize=8.5, color="#c0392b",
                arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.9))
    ax.set_xscale("log")
    ax.set_xlabel("points in one system", fontsize=9.5)
    ax.set_ylabel("systems", fontsize=9.5)
    ax.set_title(f"(c) {len(stat):,} systems; "
                 f"{len(movers):,} span {span_word}", fontsize=10)
    ax.grid(alpha=0.25, lw=0.5, axis="y")

    fig.suptitle(
        f"{label} ({split}): measured data, no model — "
        f"{len(df):,} rows in {len(stat):,} binary systems",
        fontsize=12,
    )
    axis_word = "temperature" if is_T else "composition"
    g2_line = (
        f"Both coefficients are measured ({has_g2:,} rows carry a finite "
        "ln gamma2, dashed in (b)), so a Gibbs-Duhem pair exists here."
        if has_g2 else
        f"No row in {label} carries a finite ln gamma2, and "
        + (f"x1 is 0 in every row (all {len(stat):,} systems)" if label == "D1"
           else f"only {n_x_movers} of {len(stat):,} systems move in x1 at "
                f"all -- and (b) excludes those {n_x_movers}, since a trace "
                "at one\ncomposition cannot carry them")
        + f" -- so {axis_word} is the only\naxis, there is no Gibbs-Duhem pair, "
        "and the curve demonstrations for this dataset draw one curve "
        "rather than two."
    )
    floor_plain = f"{floor:.0f} K" if is_T else f"{floor:g} in x1"
    caption = (
        f"(b) draws the systems with the most points, ties broken on the "
        f"widest ln gamma range, among those spanning at least {floor_plain} "
        f"-- the best-covered systems, not\ntypical ones; (c) is the typical "
        f"case. Systems 1-{len(traces)} are named in data_overview.csv"
        + (f", each drawn on its single best-covered isotherm"
           if not is_T else "")
        + ".\n"
        + (f"Lines join condition-wise medians, because "
           f"{rep['replicate_frac']:.1%} of conditions here are measured more "
           f"than once and the spread between repeats reaches "
           f"{rep['replicate_range_p90']:.2f} in ln gamma at the\n90th "
           f"percentile -- joining raw rows in order would draw an "
           f"oscillation that is scatter. "
           if rep["replicate_range_p90"] >= 0.01 else "")
        + f"{g2_line}  Values: data_overview.csv."
    )
    fig.tight_layout(rect=(0, 0.05 + 0.046 * (caption.count("\n") + 1),
                           1, 0.95))
    fig.text(0.5, 0.018, caption, ha="center", fontsize=7.8,
             color="#333333", linespacing=1.55)
    DATA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_FIGURE_DIR / f"data_{split.split('_')[0]}_measured.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    row = {
        "dataset": label, "split": split, "axis": axis,
        "n_rows": int(len(df)), "n_systems": int(len(stat)),
        "median_points_per_system": med,
        "n_systems_spanning": int(len(movers)), "span_floor": float(floor),
        "ln_gamma1_min": float(df["ln_gamma1"].min()),
        "ln_gamma1_max": float(df["ln_gamma1"].max()),
        "axis_min": float(df[axis].min()), "axis_max": float(df[axis].max()),
        "n_rows_with_ln_gamma2": has_g2,
        "n_systems_moving_in_x1": n_x_movers,
        "n_unique_x1": int(df["x1"].nunique()),
        **rep,
        "trace_isotherms_K": "; ".join(
            f"{i}:{t:.1f}" for i, t in sorted(trace_T.items())),
        "traced_systems": "; ".join(str(s) for s in traces),
    }
    return path, row


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, split, axis in DATASETS:
        path, row = overview(label, split, axis)
        rows.append(row)
        print(f"wrote figure {path}")
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "data_overview.csv", index=False)
    print(f"\n{out.drop(columns=['traced_systems']).to_string(index=False)}")
    print(f"\nwrote {TABLE_DIR / 'data_overview.csv'}")


if __name__ == "__main__":
    main()
