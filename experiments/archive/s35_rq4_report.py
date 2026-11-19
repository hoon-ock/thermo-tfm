"""S3.5 RQ4: does error grow with distance from the physics the model learned?

    python experiments/archive/s35_rq4_report.py

Seven toy TFMs, each pretrained on a different subset of the three
activity-coefficient equations, scored on twelve aligned synthetic splits. RQ4
is about the **pretraining** prior: "never saw UNIQUAC" means UNIQUAC was
absent from the tables the weights were fitted to. Nothing here varies the
inference context.

**`fb_three` is the reference every excess is measured against.** It saw all
three equations, so for every split it is in-distribution by construction, and
"excess" is then what a *missing* equation costs on the same systems. Taking
each split's own single-equation variant instead would be cleaner in principle
and wrong in practice: the Stage A screen measured those variants as the
unstable ones, worst on every evaluation prior including their own.

**Two guards run before any number is read**, both fixed in advance:

* a **collapse screen** -- S3.3 showed a model that has stopped predicting
  holds the best Gibbs-Duhem residual, so consistency columns are meaningless
  until every variant is known to still vary;
* a **pairing check** -- every variant must have been scored on the same query
  systems within a split and seed, or a difference between them is a sample.

**And one pre-registered retraction condition.** The magnitude-control splits
hold the model form fixed and change only how strong the interactions are.
Stage A measured `nrtl_scale050` at 0.253 from `nrtl`, comparable to
`nrtl`-to-`uniquac` at 0.301, so they sit at a real model-form distance on the
x-axis while being no model-form change at all. If they fall on the same trend
as the genuine model-form cells, what has been measured is difficulty, and this
report says so rather than reporting a physics result.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.reports import tables
from thermotfm.reports.figures import FIGURE_DIR

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s35_rq4"

#: Which equations each variant's pretraining prior contained.
VARIANT_MODELS = {
    "fb_nrtl": ("nrtl",),
    "fb_wilson": ("wilson",),
    "fb_uniquac": ("uniquac",),
    "fb_ratio100": ("nrtl", "wilson"),
    "fb_nrtl_uniquac": ("nrtl", "uniquac"),
    "fb_wilson_uniquac": ("wilson", "uniquac"),
    "fb_three": ("nrtl", "wilson", "uniquac"),
}

#: The reference: it saw everything, so it is in-distribution everywhere.
REFERENCE = "fb_three"

#: Identical breadth, identical compute, differing only in the missing
#: equation. The headline, because the single-equation variants confound
#: content with breadth.
MATCHED_BREADTH = {
    "fb_ratio100": "uniquac",
    "fb_nrtl_uniquac": "wilson",
    "fb_wilson_uniquac": "nrtl",
}

#: split suffix -> (label in the distance table, role)
SPLITS = {
    "nrtl": ("nrtl", "model_form"),
    "wilson": ("wilson", "model_form"),
    "uniquac": ("uniquac", "model_form"),
    "uniquac_rq00": ("uniquac_rq00", "ladder"),
    "uniquac_rq25": ("uniquac_rq25", "ladder"),
    "uniquac_rq50": ("uniquac_rq50", "ladder"),
    "uniquac_rq75": ("uniquac_rq75", "ladder"),
    "nrtl_scale050": ("nrtl_scale050", "magnitude_control"),
    "nrtl_scale150": ("nrtl_scale150", "magnitude_control"),
    "wilson_scale050": ("wilson_scale050", "magnitude_control"),
    "wilson_scale150": ("wilson_scale150", "magnitude_control"),
    "three": ("three", "mixed"),
}

TASK = "xsys_pair_k0"


def _script_module(stem: str):
    # Pipeline scripts sit in `experiments/`, retired ones beside this file.
    path = REPO_ROOT / "experiments" / f"{stem}.py"
    if not path.exists():
        path = REPO_ROOT / "experiments" / "archive" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module
    spec.loader.exec_module(module)
    return module


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    preds, cons, missing = [], [], []
    for suffix in SPLITS:
        run = f"{PREFIX}_{suffix}"
        path = EVAL_DIR / run / "predictions.parquet"
        if not path.exists():
            missing.append(run)
            continue
        config = json.loads((EVAL_DIR / run / "config.json").read_text())
        if config.get("max_systems") is not None:
            raise SystemExit(f"{run} is a smoke run (max_systems set); delete it.")
        p = pd.read_parquet(path)
        p["split_key"] = suffix
        preds.append(p)
        cpath = EVAL_DIR / run / "consistency.parquet"
        if cpath.exists():
            c = pd.read_parquet(cpath)
            if len(c):
                c["split_key"] = suffix
                cons.append(c)
    if not preds:
        raise SystemExit("no RQ4 results; run scripts/s35_eval.sbatch and rsync back.")
    if missing:
        print(f"WARNING: {len(missing)} of {len(SPLITS)} splits absent: "
              f"{', '.join(missing)}")
    return (
        pd.concat(preds, ignore_index=True),
        pd.concat(cons, ignore_index=True) if cons else pd.DataFrame(),
    )


# -- guards ------------------------------------------------------------------ #


def collapse_screen(predictions: pd.DataFrame) -> pd.DataFrame:
    """Is each variant still predicting, split by split?"""
    spread = _script_module("s33_report").prediction_spread
    rows = []
    for suffix, g in predictions.groupby("split_key", sort=True):
        part = spread(g)
        part["split_key"] = suffix
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    # `constant` is 0 by construction and is the floor this is read against.
    out["collapsed"] = out["pred_spread_over_truth"] < 0.05
    return out


def pairing(predictions: pd.DataFrame) -> pd.DataFrame:
    """Did every variant see the same query systems, within a split and seed?"""
    rows = []
    for (suffix, seed), g in predictions.groupby(["split_key", "seed"], sort=True):
        sets = {m: set(sub["system_id"]) for m, sub in g.groupby("method")}
        ref = sets.get(REFERENCE) or next(iter(sets.values()))
        rows.append({
            "split_key": suffix,
            "seed": int(seed),
            "n_methods": len(sets),
            "n_systems": len(ref),
            "all_identical": all(s == ref for s in sets.values()),
        })
    return pd.DataFrame(rows)


# -- the result --------------------------------------------------------------- #


def accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    out = tables.accuracy_table(predictions)
    key = {s: k for k, (s_label, _role) in SPLITS.items() for s in [f"synth_fb_{k}"]}
    out["split_key"] = out["split"].map(key)
    return out


def excess(acc: pd.DataFrame) -> pd.DataFrame:
    """Each variant's MAE above `fb_three`'s, on the same split and task."""
    ref = (
        acc[(acc["method"] == REFERENCE) & (acc["task"] == TASK)]
        .set_index("split_key")["mae_mean"]
        .to_dict()
    )
    rows = []
    for r in acc[acc["task"] == TASK].itertuples():
        if r.method not in VARIANT_MODELS or r.split_key not in ref:
            continue
        label, role = SPLITS[r.split_key]
        base = label.split("_")[0]          # uniquac_rq00 -> uniquac
        rows.append({
            "split_key": r.split_key,
            "distance_label": label,
            "role": role,
            "variant": r.method,
            "variant_models": ";".join(VARIANT_MODELS[r.method]),
            "saw_base_equation": base in VARIANT_MODELS[r.method],
            "mae": float(r.mae_mean),
            "mae_std": float(r.mae_std),
            "mae_reference": float(ref[r.split_key]),
            "excess_mae": float(r.mae_mean) - float(ref[r.split_key]),
        })
    return pd.DataFrame(rows).sort_values(["split_key", "excess_mae"]).reset_index(drop=True)


def _distance_lookup() -> dict[tuple[str, str], float]:
    path = TABLE_DIR / "s35_model_distance.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    return {(r.model_a, r.model_b): float(r.d_abs) for r in d.itertuples()}


def with_distance(ex: pd.DataFrame) -> pd.DataFrame:
    """Attach the nearest-equation distance from each variant's prior.

    `min` over the prior's equations: a prior containing NRTL is not made
    further from UNIQUAC by also containing Wilson. The `mean` alternative is
    carried alongside so the conclusion can be checked against it.
    """
    lookup = _distance_lookup()
    if not lookup:
        return pd.DataFrame()
    rows = []
    for r in ex.itertuples():
        ds = [lookup.get((m, r.distance_label)) for m in VARIANT_MODELS[r.variant]]
        ds = [d for d in ds if d is not None]
        if not ds:
            continue
        rows.append({
            **r._asdict(),
            "d_abs_min": min(ds),
            "d_abs_mean": float(np.mean(ds)),
        })
    out = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    return out.sort_values(["role", "d_abs_min"]).reset_index(drop=True)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Rank correlation, computed as Pearson on ranks so scipy is not needed."""
    if len(x) < 3:
        return float("nan")
    return float(x.rank().corr(y.rank()))


def noise_floor(dist: pd.DataFrame) -> pd.DataFrame:
    """How big is the excess when the prior *did* contain the split's equation?

    Those cells sit at distance zero: there is no model form to be missing, so
    whatever spread they show is the measurement's own noise. If it is as wide
    as the spread across the whole distance range, the x-axis has nothing to
    explain, and the trend statistic is describing scatter.
    """
    rows = []
    at_zero = dist[dist["d_abs_min"] <= 1e-12]
    for label, g in (("distance_zero", at_zero), ("all_cells", dist)):
        if g.empty:
            continue
        rows.append({
            "subset": label,
            "n_cells": len(g),
            "excess_min": float(g["excess_mae"].min()),
            "excess_max": float(g["excess_mae"].max()),
            "excess_span": float(g["excess_mae"].max() - g["excess_mae"].min()),
            "excess_median": float(g["excess_mae"].median()),
        })
    out = pd.DataFrame(rows)
    if len(out) == 2:
        z, a = out.iloc[0], out.iloc[1]
        out["span_ratio_zero_over_all"] = z["excess_span"] / a["excess_span"]
    return out


def trend(dist: pd.DataFrame) -> pd.DataFrame:
    """Does excess error rise with distance -- and does the null do the same?

    Reported per role. The magnitude control is the row that decides whether
    the model-form row means anything.
    """
    rows = []
    for role, g in dist.groupby("role", sort=True):
        for column in ("d_abs_min", "d_abs_mean"):
            rows.append({
                "role": role,
                "distance_column": column,
                "n_cells": len(g),
                "spearman_rho": _spearman(g[column], g["excess_mae"]),
                "excess_at_min_distance": float(g.loc[g[column].idxmin(), "excess_mae"]),
                "excess_at_max_distance": float(g.loc[g[column].idxmax(), "excess_mae"]),
                "distance_span": float(g[column].max() - g[column].min()),
            })
    return pd.DataFrame(rows)


def matched_breadth(ex: pd.DataFrame) -> pd.DataFrame:
    """The headline: two equations each, differing only in the missing one."""
    rows = []
    for variant, missing in MATCHED_BREADTH.items():
        g = ex[ex["variant"] == variant]
        for r in g.itertuples():
            rows.append({
                "variant": variant,
                "equation_missing_from_prior": missing,
                "split_key": r.split_key,
                "role": r.role,
                "split_tests_the_missing_equation": r.distance_label.split("_")[0] == missing,
                "excess_mae": r.excess_mae,
                "mae": r.mae,
                "mae_std": r.mae_std,
            })
    out = pd.DataFrame(rows)
    return out.sort_values(["variant", "split_key"]).reset_index(drop=True)


def ladder(ex: pd.DataFrame) -> pd.DataFrame:
    """The within-variant dose-response along the UNIQUAC-to-Wilson walk."""
    g = ex[ex["role"].isin({"ladder", "model_form"})]
    g = g[g["distance_label"].str.startswith("uniquac")]
    shrink = {"uniquac_rq00": 0.0, "uniquac_rq25": 0.25, "uniquac_rq50": 0.5,
              "uniquac_rq75": 0.75, "uniquac": 1.0}
    out = g.copy()
    out["size_shrink"] = out["distance_label"].map(shrink)
    return out.dropna(subset=["size_shrink"]).sort_values(
        ["variant", "size_shrink"]
    ).reset_index(drop=True)


def consistency_rollup(cons: pd.DataFrame) -> pd.DataFrame:
    """Consistency, with the exact generator curve present as `ground_truth`."""
    if cons.empty:
        return pd.DataFrame()
    rows = []
    for suffix, g in cons.groupby("split_key", sort=True):
        part = tables.consistency_table(g)
        part["split_key"] = suffix
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def degradation_figure(dist: pd.DataFrame, lad: pd.DataFrame, tr: pd.DataFrame):
    """The claim and the null on one pair of axes, which is the only honest way.

    Left: excess error against measured model-form distance, with the
    magnitude-control cells -- same equation, different difficulty -- as hollow
    markers. They carry no model-form change, so if they lie on the same cloud
    the x-axis is reading difficulty. Right: the lambda ladder, the
    within-variant walk from UNIQUAC onto Wilson, where a dose-response would
    show if there were one.
    """
    if dist.empty:
        return None
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4))

    style = {
        "model_form": ("#08414f", "o", "model-form change"),
        "ladder": ("#1baf7a", "^", "lambda ladder"),
        "magnitude_control": ("#eb6834", "s", "same equation, harder data (null)"),
        "mixed": ("#9a9a9a", "D", "mixed reference"),
    }
    for role, (colour, marker, label) in style.items():
        g = dist[dist["role"] == role]
        if g.empty:
            continue
        hollow = role == "magnitude_control"
        ax.scatter(
            g["d_abs_min"], g["excess_mae"],
            c="none" if hollow else colour, edgecolors=colour,
            marker=marker, s=46, linewidths=1.4, label=label, zorder=3,
        )
    ax.axhline(0.0, color="#777777", linewidth=0.9, zorder=1)
    rho = {r.role: r.spearman_rho
           for r in tr[tr["distance_column"] == "d_abs_min"].itertuples()}
    ax.set_xlabel("model-form distance from the nearest equation in the prior\n"
                  "(d_abs, ln γ units)")
    ax.set_ylabel("excess MAE over the variant that saw every equation")
    ax.set_title(
        "ρ = {:.2f} for model form — and {:.2f} for the null".format(
            rho.get("model_form", float("nan")),
            rho.get("magnitude_control", float("nan"))),
        fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for variant, g in lad.groupby("variant"):
        if variant == REFERENCE:
            continue
        g = g.sort_values("size_shrink")
        bx.plot(g["size_shrink"], g["excess_mae"], marker="o", markersize=4,
                linewidth=1.3, label=variant)
    bx.axhline(0.0, color="#777777", linewidth=0.9)
    bx.set_xlabel("UNIQUAC size term, shrunk toward Wilson's functional form\n"
                  "(0 = exactly Wilson, 1 = full UNIQUAC)")
    bx.set_ylabel("excess MAE")
    bx.set_title("the ladder: no dose-response in any variant", fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=7.5, ncol=2)
    for spine in ("top", "right"):
        bx.spines[spine].set_visible(False)

    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "s35_rq4_distance_vs_degradation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    predictions, cons = load()
    print(f"loaded {len(predictions):,} rows across "
          f"{predictions['split_key'].nunique()} splits")

    acc = accuracy(predictions)
    ex = excess(acc)
    dist = with_distance(ex)

    frames = {
        "collapse_screen": collapse_screen(predictions),
        "pairing": pairing(predictions),
        "accuracy": acc,
        "excess": ex,
        "distance": dist,
        "trend": trend(dist) if not dist.empty else pd.DataFrame(),
        "noise_floor": noise_floor(dist) if not dist.empty else pd.DataFrame(),
        "matched_breadth": matched_breadth(ex),
        "ladder": ladder(ex),
        "consistency": consistency_rollup(cons),
    }

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if frame.empty:
            print(f"  [empty] {PREFIX}_{name}.csv not written")
            continue
        path = TABLE_DIR / f"{PREFIX}_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(frame)} rows)")

    pair = frames["pairing"]
    if len(pair) and not pair["all_identical"].all():
        print("\nGUARD FAILED: variants saw different query systems.")
        print(pair[~pair["all_identical"]].to_string(index=False))
    screen = frames["collapse_screen"]
    bad = screen[screen["collapsed"] & (screen["method"] != "constant")]
    if len(bad):
        print("\nCOLLAPSED VARIANTS (their consistency columns are not readable):")
        print(bad[["split_key", "method", "pred_spread_over_truth"]].to_string(index=False))

    path = degradation_figure(frames["distance"], frames["ladder"], frames["trend"])
    if path is not None:
        print(f"wrote {path.relative_to(REPO_ROOT)}")

    t = frames["trend"]
    if len(t):
        print("\ntrend by role (d_abs_min):")
        print(t[t["distance_column"] == "d_abs_min"].to_string(index=False))


if __name__ == "__main__":
    main()
