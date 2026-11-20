"""How much cross-system context does a model actually need?

    python experiments/report_context_size.py

Accuracy against the number of context rows, at fixed k. **Tables only.**

This step used to draw its own curve into the `parity` family. It no longer
does (user, 2026-11-20): the balance ladder's left column is that same curve
from those same runs -- `report_balance.py` says as much in its own caption --
and two figures of one measurement are one too many. What stays here is the
sweep's arithmetic and its checks, which `report_balance.py` imports
(`pairing`, `realised`) and reads (`s36n_curve.csv`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.tasks.cross_system import rung_from_task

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
#: optional -- absent, the tables carry the two rungs they always carried.
EXTRA_RUNGS = (5,)
EXTRA_PREFIX = "s36n5"

#: In-context learners, whose curves are the result.
LEARNED = ("tabpfn", "tabicl", "causilo", "tabdpt")

#: Methods that cannot read a cross-system context. Their curves are the
#: instrument: flat means the sweep measures what it says it measures.
FLAT = ("unifac", "nrtl_fit_target", "constant")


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
    present = {rung_from_task(t) for t in predictions["task"].unique()}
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
        k = rung_from_task(task)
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
    a["k"] = [rung_from_task(t) for t in a["task"]]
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

    print(f"\nwrote 5 tables to {TABLE_DIR}")


if __name__ == "__main__":
    main()
