"""What the measurements look like, before any model touches them.

    python experiments/data_overview.py

Coverage and non-ideality per dataset, as one row of distributions in the
form S1.1 uses for the prior. Writes the `data` figure family.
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
from thermotfm.reports.figures import DATASET_COLORS, FIGURE_DIR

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


def overview(label: str, split: str, axis: str) -> tuple[pd.DataFrame, dict]:
    """One dataset's per-system statistics and its row of `data_overview.csv`.

    **Drew three figures until 2026-11-21**, one per dataset: every
    measurement, six traced systems, and a points-per-system histogram. The
    user replaced them with a single overlaid figure in the form of S1.1's
    prior statistics -- see :func:`statistics_figure`. Nothing was dropped
    from the table: every column it wrote, the traced system ids included,
    is written here unchanged, so `data_overview.csv` is the same file.
    """
    df = load_split(split)
    is_T = axis == schema.T_K
    stat = _system_stats(df, axis)
    # A trace is only a trace if the system moves along its own axis.
    floor = 20.0 if is_T else 0.5
    movers = stat[stat["span"] >= floor]
    # On the temperature axis a trace is ln gamma against T at one
    # composition, so a system that moves in x1 has to be excluded. This is
    # not hypothetical: ranking on point count selects exactly those
    # systems, because they are the best-covered ones.
    x_span = df.groupby(schema.SYSTEM_ID)["x1"].agg(
        lambda s: float(s.max() - s.min()))
    n_x_movers = int((x_span > 0.05).sum())
    if is_T:
        movers = movers[x_span.reindex(movers.index) <= 1e-6]
    # Most points first, ties on the widest ln gamma range.
    traces = list(movers.sort_values(["n", "y_span"], ascending=False).index[:N_TRACES])
    has_g2 = int(np.isfinite(df["ln_gamma2"]).sum())
    rep = _replicates(df, axis)

    # Which isotherm each D2 trace was read on. Recorded because the ids in
    # `traced_systems` are ambiguous without it: a D2 system carries the same
    # composition range at several temperatures.
    trace_T = {}
    if not is_T:
        for i, sid in enumerate(traces, 1):
            m = df[df[schema.SYSTEM_ID] == sid]
            trace_T[i] = float(m[schema.T_K].value_counts().idxmax())

    row = {
        "dataset": label, "split": split, "axis": axis,
        "n_rows": int(len(df)), "n_systems": int(len(stat)),
        "median_points_per_system": float(np.median(stat["n"].to_numpy())),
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
    return df, row


#: The panels of the statistics figure, as
#: ``(key, axis label, log x, how to compute it from one system's rows)``.
#:
#: Chosen so that **every dataset can fill every panel**, which is what makes
#: an overlay mean anything. That rules out anything needing the second
#: coefficient -- a Gibbs-Duhem residual, an area test -- because D1 and D3
#: carry no finite `ln gamma2` at all (`n_rows_with_ln_gamma2` is 0 in both).
#: The two span panels are kept even though D1 and D3 pile at zero in one and
#: D2 nearly does in the other: that pile *is* the statement, and it is the
#: difference between these datasets that every later figure inherits.
STAT_PANELS = (
    ("n_points", "points in one system", True,
     lambda g: float(len(g))),
    ("mean_ln_gamma1", r"mean $\ln\gamma_1$ (non-ideality, signed)", False,
     lambda g: float(g["ln_gamma1"].mean())),
    ("span_ln_gamma1", r"span of $\ln\gamma_1$", False,
     lambda g: float(g["ln_gamma1"].max() - g["ln_gamma1"].min())),
    ("span_x1", r"span of $x_1$", False,
     lambda g: float(g["x1"].max() - g["x1"].min())),
    ("span_T_K", "span of $T$ [K]", False,
     lambda g: float(g[schema.T_K].max() - g[schema.T_K].min())),
)

#: Bins per panel. One count for every panel and dataset, so a difference
#: between two outlines is a difference in the data and not in the binning.
N_BINS = 40


def system_statistics(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (dataset, system) with every panel's statistic."""
    out = []
    for label, df in frames.items():
        g = df.groupby(schema.SYSTEM_ID)
        cols = {key: g.apply(fn, include_groups=False)
                for key, _lab, _log, fn in STAT_PANELS}
        out.append(pd.DataFrame(cols).assign(dataset=label).reset_index())
    return pd.concat(out, ignore_index=True)


def statistics_figure(stats: pd.DataFrame):
    """What the three datasets are, as distributions, in one row.

    The form S1.1 uses for the prior (user, 2026-11-21): one panel per
    statistic, one outline per series, shared bins. There it is three
    generating models; here it is three datasets, and the question it answers
    is the one that was spread over three separate figures before -- how far
    from ideal each dataset sits, how much of a curve one system gives you,
    and which axis that curve lives on.

    Counts are on a log axis. D2 has 1,912 systems against D3's 8,881, and on
    a linear count the smaller dataset is a line along the bottom.
    """
    labels = [lab for lab in DATASET_COLORS if lab in set(stats["dataset"])]
    if not labels:
        return None
    fig, axes = plt.subplots(1, len(STAT_PANELS),
                             figsize=(3.5 * len(STAT_PANELS), 3.9))
    drawn = []
    for ax, (key, xlabel, logx, _fn) in zip(axes, STAT_PANELS, strict=True):
        v = stats[key].to_numpy(float)
        v = v[np.isfinite(v)]
        if logx:
            lo = max(v.min(), 1.0)
            edges = np.logspace(np.log10(lo), np.log10(v.max()) + 0.05, N_BINS)
        else:
            edges = np.linspace(v.min(), v.max(), N_BINS)
        for label in labels:
            s = stats.loc[stats["dataset"] == label, key].to_numpy(float)
            s = s[np.isfinite(s)]
            if not s.size:
                continue
            counts, _ = np.histogram(s, bins=edges)
            ax.stairs(counts, edges, color=DATASET_COLORS[label], lw=1.6,
                      label=label)
            drawn.extend(
                {"dataset": label, "statistic": key,
                 "bin_lo": float(a), "bin_hi": float(b), "systems": int(c)}
                for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)
            )
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.25, lw=0.5, which="both")
    axes[0].set_ylabel("systems (log)")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, ncol=len(labs),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1.0))

    DATA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(drawn).assign(figure="data_statistics").to_csv(
        TABLE_DIR / "data_statistics.csv", index=False)
    path = DATA_FIGURE_DIR / "data_statistics.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows, frames = [], {}
    for label, split, axis in DATASETS:
        df, row = overview(label, split, axis)
        frames[label] = df
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "data_overview.csv", index=False)

    stats = system_statistics(frames)
    stats.to_csv(TABLE_DIR / "data_system_statistics.csv", index=False)
    print(f"wrote figure {statistics_figure(stats)}")

    print(f"\n{out.drop(columns=['traced_systems']).to_string(index=False)}")
    print(f"\nwrote {TABLE_DIR / 'data_overview.csv'}")


if __name__ == "__main__":
    main()
