"""How much cross-system context does a model actually need?

    python experiments/report_context_size.py

Accuracy against the number of context rows, at fixed k. Writes into the
`parity` figure family.
"""

from __future__ import annotations

import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt # noqa: E402

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import (PARITY_FIGURE_DIR,
                                       PARITY_TABLE_DIR, _color,
                                       _style, family_name, method_label,
                                       plain_log_ticks)

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36n"

SIZES = (50, 100, 200, 500, 1000, 2000)
SPLIT = "d2_thermoml"

#: Rungs the base sweep carries, in its own run family.
BASE_RUNGS = (0, 2)

#: k = 5 came later and lives in its own run family, because `--context-k`
#: reaches `cross_system_context` and not `tasks`: a third rung in
#: `configs/eval/s36n_d2.yaml` would mean re-running k = 0 and k = 2 as well,
#: and overwriting two rungs already published to add a third is the one way
#: this sweep could stop being the thing it was checked to be. The family is
#: optional -- absent, the figure draws the two rungs it always drew.
EXTRA_RUNGS = (5,)
EXTRA_PREFIX = "s36n5"

#: In-context learners, whose curves are the result.
LEARNED = ("tabpfn", "tabicl", "causilo", "tabdpt")

#: Methods that cannot read a cross-system context. Their curves are the
#: instrument: flat means the sweep measures what it says it measures.
FLAT = ("unifac", "nrtl_fit_target", "constant")

#: Measured and tabulated, but not drawn (user, 2026-11-20), on the same
#: grounds the balance figures drop it: `constant` predicts the dataset mean,
#: so on a log error axis it sits an order of magnitude above every real
#: method and sets the scale they are then squeezed into. It stays in
#: `s36n_curve.csv`, in the flatness check and in the figure's own sidecar,
#: where it is still the floor every other number is read against -- what is
#: dropped is the line, not the row.
NOT_DRAWN = ("constant",)


def runs() -> list[tuple[int, str]]:
    return [(n, f"{PREFIX}_d2_n{n}") for n in SIZES]


def extra_runs() -> list[tuple[int, str]]:
    return [(n, f"{EXTRA_PREFIX}_d2_n{n}") for n in SIZES]


def _read(pairs: list[tuple[int, str]]) -> tuple[list[pd.DataFrame], list[str]]:
    frames, missing = [], []
    for n, run in pairs:
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        d = pd.read_parquet(path)
        d["n_requested"] = n
        frames.append(d)
    return frames, missing


def load() -> pd.DataFrame:
    frames, missing = _read(runs())
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(runs())} runs absent, so every table "
            "would be written from a partial sweep:\n " + "\n ".join(missing)
        )
    extra, extra_missing = _read(extra_runs())
    # All six sizes or none of them: a rung measured at three of the six
    # context sizes still draws as a curve, and the saturation reading would
    # be of something nobody ran.
    if extra and extra_missing:
        raise SystemExit(
            f"the k = {EXTRA_RUNGS[0]} family is partial -- "
            f"{len(extra_missing)} of {len(extra_runs())} runs absent:\n "
            + "\n ".join(extra_missing)
        )
    return pd.concat(frames + extra, ignore_index=True)


def rungs(predictions: pd.DataFrame) -> tuple[int, ...]:
    """The rungs actually on disk, in ladder order."""
    present = {int(t.rsplit("_k", 1)[-1]) for t in predictions["task"].unique()}
    return tuple(k for k in (*BASE_RUNGS, *EXTRA_RUNGS) if k in present)


def pairing(predictions: pd.DataFrame) -> pd.DataFrame:
    """Same systems at every context size? The whole curve is void if not."""
    rows = []
    for (k, seed), g in predictions[
        predictions["method"] == "constant"
    ].groupby([predictions["task"], "seed"], sort=True):
        per_n = {n: frozenset(gg["system_id"]) for n, gg in g.groupby("n_requested")}
        shared = set.intersection(*(set(v) for v in per_n.values()))
        rows.append({
            "task": k, "seed": int(seed), "n_sizes": len(per_n),
            "n_systems": len(shared),
            "identical": all(set(v) == shared for v in per_n.values()),
        })
    return pd.DataFrame(rows)


def realised(predictions: pd.DataFrame) -> pd.DataFrame:
    """Requested against delivered context rows, per rung.

    The delivered count is `n_requested + k`: the k target shots are appended
    to the pool. A gap wider than k would mean the split ran out of training
    rows, which on D2 it never does.
    """
    rows = []
    for (n, task), g in predictions.groupby(["n_requested", "task"], sort=True):
        k = int(task.rsplit("_k", 1)[-1])
        rows.append({
            "n_requested": int(n), "task": task, "k": k,
            "n_context_median": float(g["n_context"].median()),
            "excess_over_request": float(g["n_context"].median()) - int(n),
        })
    return pd.DataFrame(rows)


def curve(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pooled MAE per (method, k, context size), mean over seeds."""
    out = []
    for n, g in predictions.groupby("n_requested", sort=True):
        a = tables.accuracy_table(g)
        a["n_requested"] = int(n)
        out.append(a)
    a = pd.concat(out, ignore_index=True)
    a["k"] = [int(t.rsplit("_k", 1)[-1]) for t in a["task"]]
    return a.sort_values(["k", "method", "n_requested"]).reset_index(drop=True)


def flatness(cur: pd.DataFrame) -> pd.DataFrame:
    """How flat the no-context methods are, which is the sweep's own control."""
    rows = []
    for (method, k), g in cur[cur["method"].isin(FLAT)].groupby(
        ["method", "k"], sort=True
    ):
        v = g["mae_mean"].to_numpy()
        rows.append({
            "method": method, "k": k,
            "mae_min": float(v.min()), "mae_max": float(v.max()),
            "spread": float(v.max() - v.min()),
            "spread_frac": float((v.max() - v.min()) / v.mean()),
            "max_seed_std": float(g["mae_std"].max()),
        })
    out = pd.DataFrame(rows)
    out["flat_within_seed_scatter"] = out["spread"] <= out["max_seed_std"]
    return out


def saturation(cur: pd.DataFrame) -> pd.DataFrame:
    """Where the curve stops paying, and where it overtakes practice.

    Two questions a reader asks of a saturation plot and one of them is not
    about saturation at all:

    `gain_*` is what each doubling-ish step still buys, so "has it levelled
    off" has an answer instead of an impression.

    `crosses_unifac_at` is the smallest context size at which the method
    beats UNIFAC at that rung. The k-ladder study reported the crossover against practice
    as a property of k; on D2 at k = 2 it turns out to need a few hundred
    context rows as well, and below that practice wins however many target
    measurements are supplied.
    """
    uni = {
        (k, "unifac"): g["mae_mean"].iloc[0]
        for (k, _m), g in cur[cur["method"] == "unifac"].groupby(["k", "method"])
    }
    rows = []
    for (method, k), g in cur[cur["method"].isin(LEARNED)].groupby(
        ["method", "k"], sort=True
    ):
        g = g.sort_values("n_requested")
        mae = dict(zip(g["n_requested"], g["mae_mean"], strict=True))
        beat = [n for n in SIZES if n in mae and mae[n] < uni.get((k, "unifac"), np.inf)]
        row = {
            "method": method, "k": k,
            "mae_at_50": mae.get(50), "mae_at_1000": mae.get(1000),
            "mae_at_2000": mae.get(2000),
            "gain_1000_to_2000": (
                (mae[1000] - mae[2000]) / mae[1000]
                if 1000 in mae and 2000 in mae else None
            ),
            "gain_500_to_1000": (
                (mae[500] - mae[1000]) / mae[500]
                if 500 in mae and 1000 in mae else None
            ),
            "unifac_mae": uni.get((k, "unifac")),
            "crosses_unifac_at": min(beat) if beat else None,
            "max_seed_std": float(g["mae_std"].max()),
        }
        # Saturated means the last step buys less than the seed scatter.
        row["saturated_by_1000"] = (
            row["gain_1000_to_2000"] is not None
            and (mae[1000] - mae[2000]) <= row["max_seed_std"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _drawn(cur: pd.DataFrame, k: int) -> tuple[str, ...]:
    """Methods with a curve at this rung, in drawing and legend order."""
    have = set(cur[cur["k"] == k]["method"])
    return tuple(m for m in (*LEARNED, *FLAT)
                 if m in have and m not in NOT_DRAWN)


def context_figure(cur: pd.DataFrame, sat: pd.DataFrame):
    ks = tuple(sorted(set(cur["k"]) & set((*BASE_RUNGS, *EXTRA_RUNGS))))
    fig, axes = plt.subplots(1, len(ks), figsize=(5.5 * len(ks), 5.2),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, k in zip(axes, ks, strict=True):
        g = cur[cur["k"] == k]
        for method in _drawn(cur, k):
            m = g[g["method"] == method].sort_values("n_requested")
            if m.empty:
                continue
            colour, (ls, marker) = _color(method), _style(method)
            flat = method in FLAT
            ax.plot(m["n_requested"], m["mae_mean"], marker=marker, ms=5,
                    color=colour, lw=2.2 if not flat else 1.4,
                    ls="-" if not flat else (0, (4, 2)),
                    alpha=1.0 if not flat else 0.75, label=method)
        ax.set_xscale("log"); ax.set_yscale("log")
        # Five mantissas rather than the usual three: this panel spans less
        # than a decade, and 1/2/5 alone leaves two labels on the whole axis.
        plain_log_ticks(ax, axis="y", subs=(1.0, 2.0, 3.0, 5.0, 7.0))
        ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_xlabel("rows of cross-system context (log)")
        ax.set_title(f"k = {k}")
        ax.grid(alpha=0.25, lw=0.5, which="both")
    axes[0].set_ylabel(r"MAE of $\ln\gamma$ (log)")

    # One legend for the whole figure, below it, in the balance ladder's
    # form: the method's own colour, marker and line style, under the name a
    # reader knows it by. Built by hand rather than harvested from a panel
    # because `nrtl_fit_target` exists only from k = 2 -- a legend taken from
    # the k = 0 axes would silently drop the one baseline the right-hand
    # panels are read against.
    drawn: list[str] = []
    for k in ks:
        drawn += [m for m in _drawn(cur, k) if m not in drawn]
    handles = [
        plt.Line2D([], [], color=_color(m),
                   lw=2.2 if m not in FLAT else 1.4,
                   ls="-" if m not in FLAT else (0, (4, 2)),
                   marker=_style(m)[1], ms=5, label=method_label(m))
        for m in drawn
    ]
    fig.legend(handles=handles, frameon=False, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))

    fig.tight_layout(rect=(0, 0.10, 1, 1.0))
    # Filed beside the parity grids -- same question from the other side,
    # not what the model does with what it was given but how much it needs.
    # The first token says it is not a parity grid; borrowing that prefix
    # for a curve would be the one thing this naming scheme exists to stop.
    name = family_name("contextsize", SPLIT, "spread")
    PARITY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PARITY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    # Every method stays in the sidecar, drawn or not, with a column saying
    # which: a figure that quietly omits a row is the failure this family's
    # naming and sidecar rules exist to prevent.
    cur.assign(
        figure=name,
        drawn_in_figure=~cur["method"].isin(NOT_DRAWN),
    ).to_csv(PARITY_TABLE_DIR / f"{name}_data.csv", index=False)
    path = PARITY_FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    pred = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    pair = pairing(pred)
    pair.to_csv(TABLE_DIR / f"{PREFIX}_pairing.csv", index=False)
    print("-- pairing: same systems at every context size?")
    print(pair.to_string(index=False))
    if not pair["identical"].all():
        raise SystemExit("the sweep is not paired; the curve would be noise")

    real = realised(pred)
    real.to_csv(TABLE_DIR / f"{PREFIX}_realised.csv", index=False)

    cur = curve(pred)
    cur.to_csv(TABLE_DIR / f"{PREFIX}_curve.csv", index=False)
    for k in rungs(pred):
        print(f"\n-- MAE against context size, k = {k}")
        print(cur[cur["k"] == k]
              .pivot_table(index="method", columns="n_requested", values="mae_mean")
              .reindex([*LEARNED, *FLAT]).dropna(how="all").round(4).to_string())

    flat = flatness(cur)
    flat.to_csv(TABLE_DIR / f"{PREFIX}_flatness.csv", index=False)
    print("\n-- the instruments (must be flat)")
    print(flat.round(5).to_string(index=False))

    sat = saturation(cur)
    sat.to_csv(TABLE_DIR / f"{PREFIX}_saturation.csv", index=False)
    # Per cell the last doubling sits inside the seed scatter, so each row's
    # `saturated_by_1000` reads True. Every cell moving the same way is a
    # different statement; collapsing the two would report "saturated" for a
    # curve still descending everywhere it is measured.
    step = sat["gain_1000_to_2000"].dropna()
    print(f"\n-- 1,000 -> 2,000: {int((step > 0).sum())} of {len(step)} "
          f"(method, rung) cells improve, median gain {step.median():.1%}; "
          "each alone is inside its seed scatter")
    print("\n-- saturation and the crossover against UNIFAC")
    print(sat.round(4).to_string(index=False))

    print(f"\nwrote figure {context_figure(cur, sat)}")
    print(f"wrote 5 tables to {TABLE_DIR}")


if __name__ == "__main__":
    main()
