"""S3.6b: does putting measurements in the context repair the coupling?

    python experiments/s36b_report.py

Every consistency number this project has is from k = 0. S2.4b, S2.5, S2.6 and
S3.4 all condition on other mixtures alone, while S3.6's win happens at k >= 2
and S2.5 showed five target measurements erasing the negative-deviation
accuracy bias outright -- and said, in the same log, that **no consistency
metric was re-measured at k = 5**. So the cure is established on accuracy and
unknown on physics.

Two readings are live and the ladder separates them. Target points could
**anchor** the curve: the model is handed the system's own level and shape, and
the two activity coefficients should then agree with each other better. Or
they could **bend** it locally: a few points pulled toward is a few points the
derivative has to swerve for, and Gibbs-Duhem is a statement about derivatives.

What the tables must establish before any of that is read:

**The ladder is paired.** `stream_key` drops k, and `min_rows: 10` fixes
eligibility independently of k, so every rung scores the same systems. Checked
per (seed, k) rather than assumed, the way S3.6 checks its own.

**Nothing collapsed.** Three of the five consistency metrics -- Gibbs-Duhem,
roughness and the integral mismatch -- are satisfied *exactly* by a flat
prediction. S3.3 hit precisely that trap: its two collapsed arms held the best
Gibbs-Duhem residual in the table. `constant` rides along as the instrument,
and a method whose curve range collapses toward it is reported as collapsed
rather than as consistent.

The reference line is UNIFAC, which cannot read a context at all -- S3.5
measured its k = 0 to k = 5 delta at exactly +0.000 -- so any movement in its
row is noise in the measurement rather than a response to k.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm.config import REPO_ROOT
from thermotfm.reports.figures import FIGURE_DIR, _color, _style

EVAL_DIR = REPO_ROOT / "results" / "eval"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
PREFIX = "s36b"

#: The rungs, and the floor that makes them a ladder. Pinned against the sbatch
#: and the configs by `tests/test_s36b_report.py`.
KS = (0, 2, 5)
SEEDS = (0, 1, 2)
PASSES = ("base", "s34_thermo", "s34_general")

#: Written by both S3.4 variants; the run name says which one.
VARIANT_METHOD = "tabicl_s34"

#: `smoothness()`'s hard ceiling: over ~8,900 random analytic NRTL/Wilson/
#: UNIQUAC systems the maximum slope oscillation was 2.66. The only metric
#: here with a universal pass band.
OSCILLATION_CEILING = 2.66

#: Metrics a flat prediction satisfies exactly, so they mean nothing without
#: the collapse check beside them.
TRIVIAL_IF_COLLAPSED = (
    "gd_residual_norm",
    "gd_integral_mismatch_norm",
    "roughness_norm",
)

#: The split the ladder runs on; also the source of the collapse denominator.
SPLIT = "d2_thermoml"

#: A predicted curve spanning less than this fraction of the data's own range
#: is reported as collapsed rather than as consistent.
COLLAPSE_FRACTION = 0.1

METRICS = (
    "gd_residual_norm",
    "gd_integral_mismatch",
    "pure_limit_max",
    "roughness_norm",
    "slope_oscillation",
)


def runs() -> list[tuple[str, str, int, int, str | None]]:
    """``(run_name, pass, k, seed, variant)`` for every expected cell."""
    out = []
    for p in PASSES:
        variant = None if p == "base" else p.removeprefix("s34_")
        for k in KS:
            for s in SEEDS:
                out.append((f"{PREFIX}_{p}_d2_k{k}_s{s}", p, k, s, variant))
    return out


def load() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """``(consistency, curves, configs)`` across every cell that exists."""
    cons, curves, configs, missing = [], [], [], []
    for run, _pass, k, seed, variant in runs():
        path = EVAL_DIR / run / "consistency.parquet"
        if not path.exists():
            missing.append(run)
            continue
        cfg = json.loads((EVAL_DIR / run / "config.json").read_text())
        ctx = cfg.get("cross_system_context") or {}
        if int(ctx.get("k", -1)) != k:
            raise SystemExit(
                f"{run} says k={ctx.get('k')} but its name says k={k}. The run "
                "did not evaluate the rung it is filed under; re-run it."
            )
        c = pd.read_parquet(path)
        c["k"], c["run"], c["pass"] = k, run, _pass
        if variant is not None:
            c.loc[c["method"] == VARIANT_METHOD, "method"] = f"tabicl_{variant}"
        cons.append(c)

        cv = EVAL_DIR / run / "curves.parquet"
        if cv.exists():
            d = pd.read_parquet(cv)
            d["k"], d["run"], d["pass"] = k, run, _pass
            if variant is not None:
                d.loc[d["method"] == VARIANT_METHOD, "method"] = f"tabicl_{variant}"
            curves.append(d)
        cfg["run"] = run
        configs.append(cfg)

    if not cons:
        raise SystemExit("no S3.6b results found; rsync results/eval/ back first.")
    if missing:
        print(f"WARNING: {len(missing)} of {len(runs())} cells absent: {', '.join(missing)}")
    return (
        pd.concat(cons, ignore_index=True),
        pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
        configs,
    )


def pairing(cons: pd.DataFrame) -> pd.DataFrame:
    """Do the rungs of each ladder rest on the same systems?

    `constant` is the instrument: it is deterministic given a query set, so if
    the rungs disagree about which systems exist, they disagree here first.
    A ladder whose rungs score different mixtures measures the partition.
    """
    rows = []
    for seed, g in cons.groupby("seed", sort=True):
        per_k = {
            int(k): set(gg["system_id"].astype(str))
            for k, gg in g.groupby("k", sort=True)
        }
        if not per_k:
            continue
        base = per_k[min(per_k)]
        shared = set.intersection(*per_k.values()) if len(per_k) > 1 else base
        rows.append(
            {
                "seed": int(seed),
                "ks_present": ",".join(str(k) for k in sorted(per_k)),
                "n_systems_at_lowest_k": len(base),
                "n_shared_across_ks": len(shared),
                "ladder_identical": all(v == base for v in per_k.values()),
            }
        )
    return pd.DataFrame(rows)


def data_span(split: str = SPLIT) -> float:
    """Median over systems of the measured ``ln gamma1`` range on this split.

    The denominator the collapse check needs. `constant`'s own span is exactly
    zero, so a criterion written against *it* -- "span < 10x the floor" -- can
    never be true and reports "nothing collapsed" whatever happens. The first
    version of this guard did exactly that.
    """
    from thermotfm import schema
    from thermotfm.datasets.synthetic_splits import load_split

    d = load_split(split)
    d = d[~d[schema.SYSTEM_ID].astype(str).str.endswith("_swapped")]
    per = d.groupby(schema.SYSTEM_ID)["ln_gamma1"].agg(lambda s: s.max() - s.min())
    return float(per.median())


def collapse(curves: pd.DataFrame, reference_span: float | None = None) -> pd.DataFrame:
    """Curve range per (method, k), against the data's own range.

    A method whose predicted curve has no range is not consistent; it has
    stopped predicting, and three of the five metrics reward exactly that --
    the trap S3.3 fell into when its two collapsed arms took the best
    Gibbs-Duhem residual in the table. `constant` rides along as the visible
    floor, but the *criterion* is the measured spread, because the floor is
    zero and nothing is below ten times zero.
    """
    if curves.empty:
        return pd.DataFrame()
    ref = data_span() if reference_span is None else float(reference_span)
    rng = (
        curves.assign(
            span=lambda f: f.groupby(["method", "k", "seed", "system_id"])[
                "ln_gamma1"
            ].transform(lambda s: s.max() - s.min())
        )
        .groupby(["method", "k"])["span"]
        .median()
        .reset_index(name="median_curve_span")
    )
    rng["data_span"] = ref
    rng["over_data"] = rng["median_curve_span"] / ref if ref else np.nan
    # A tenth of the data's own range is already a curve that says almost
    # nothing; below that the consistency metrics are measuring flatness.
    rng["collapsed"] = rng["over_data"] < COLLAPSE_FRACTION
    return rng.sort_values(["method", "k"])


def ladder(cons: pd.DataFrame) -> pd.DataFrame:
    """Every consistency metric against k: median over systems, mean over seeds."""
    per_seed = (
        cons.groupby(["method", "k", "seed"])
        .agg(
            **{m: (m, "median") for m in METRICS},
            inside_ceiling=(
                "slope_oscillation",
                lambda s: float((s <= OSCILLATION_CEILING).mean()),
            ),
            n_systems=("system_id", "nunique"),
        )
        .reset_index()
    )
    agg = {f"{m}_mean": (m, "mean") for m in METRICS}
    agg |= {f"{m}_std": (m, "std") for m in METRICS}
    agg |= {
        "inside_ceiling_mean": ("inside_ceiling", "mean"),
        "inside_ceiling_std": ("inside_ceiling", "std"),
        "n_systems": ("n_systems", "max"),
        "n_seeds": ("seed", "nunique"),
    }
    return (
        per_seed.groupby(["method", "k"]).agg(**agg).reset_index().sort_values(["method", "k"])
    )


def response(curve: pd.DataFrame) -> pd.DataFrame:
    """k = 0 to k = max, per method: does the coupling move, and past the noise?

    The honesty column is `clears_seed_scatter`, the rule S3.6 used: a change
    smaller than the larger of the two seed stds is not a change. UNIFAC is the
    control -- it cannot read a context, so whatever its row shows is the
    measurement's own noise.
    """
    rows = []
    for method, g in curve.groupby("method", sort=True):
        g = g.sort_values("k")
        if len(g) < 2:
            continue
        lo, hi = g.iloc[0], g.iloc[-1]
        row = {"method": method, "k_lo": int(lo["k"]), "k_hi": int(hi["k"])}
        for m in METRICS + ("inside_ceiling",):
            a, b = float(lo[f"{m}_mean"]), float(hi[f"{m}_mean"])
            sa = float(lo.get(f"{m}_std") or 0.0)
            sb = float(hi.get(f"{m}_std") or 0.0)
            scatter = max(sa, sb)
            row[f"{m}_lo"] = a
            row[f"{m}_hi"] = b
            row[f"{m}_delta"] = b - a
            row[f"{m}_clears_seed_scatter"] = bool(abs(b - a) > scatter)
        rows.append(row)
    return pd.DataFrame(rows)


# -- figure ----------------------------------------------------------------- #


#: Panels, in reading order: the two Gibbs-Duhem views, then the two axes that
#: a flat prediction cannot fake.
PANELS = (
    ("gd_residual_norm", "Gibbs-Duhem residual (normalised)", "log"),
    ("gd_integral_mismatch", r"Gibbs-Duhem integral mismatch  [$\ln\gamma$]", "log"),
    ("inside_ceiling", "fraction inside the 2.66 oscillation ceiling", "linear"),
    ("pure_limit_max", r"pure-component limit violation  [$\ln\gamma$]", "log"),
)

#: Drawn in every panel; `constant` is omitted because three of these metrics
#: are exactly zero for it and a log axis cannot show that.
DRAWN = (
    "tabicl", "tabpfn", "causilo", "tabdpt",
    "tabicl_general", "tabicl_thermo", "xgboost", "unifac",
)


def _save_fig(fig_, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_)
    return path


def ladder_figure(curve: pd.DataFrame):
    """Every consistency axis against k, one panel each.

    The figure exists for a crossing the tables cannot show in one glance:
    **TabDPT's curve shape collapses while its integral mismatch improves.**
    Two columns of a CSV say "compare these"; one line going the wrong way
    while the others go the right way says it.

    UNIFAC is the control line -- it cannot read a context, so a flat row is
    what a non-response looks like, and it also sets the scale: on the
    Gibbs-Duhem panels it sits four decades below everything else, which is the
    gap S3.6c then prices in pressure.
    """
    if curve.empty:
        return None
    ks = sorted(curve["k"].unique())
    pos = {int(k): i for i, k in enumerate(ks)}
    fig_, axes = plt.subplots(1, len(PANELS), figsize=(4.6 * len(PANELS), 5.2))

    for ax, (col, label, scale) in zip(axes, PANELS, strict=True):
        mean, std = f"{col}_mean", f"{col}_std"
        for method in DRAWN:
            g = curve[curve["method"] == method].sort_values("k")
            if g.empty or mean not in g:
                continue
            x = [pos[int(k)] for k in g["k"]]
            y = g[mean].to_numpy()
            e = g[std].fillna(0.0).to_numpy() if std in g else np.zeros_like(y)
            ls, marker = _style(method)
            ax.plot(x, y, color=_color(method), label=method, ls=ls, marker=marker,
                    lw=2.4 if method == "unifac" else 1.7, ms=5.5,
                    zorder=4 if method == "unifac" else 3)
            if scale != "log" or np.all(y - e > 0):
                ax.fill_between(x, y - e, y + e, color=_color(method),
                                alpha=0.13, lw=0, zorder=1)
        if scale == "log":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.03, 1.03)
            ax.axhline(1.0, color="0.6", lw=0.8, ls=":", zorder=0)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(int(k)) for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        ax.set_xlabel("k measurements on the target system")
        ax.set_title(label, fontsize=9.5)
        ax.grid(alpha=0.22, which="both")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig_.tight_layout(rect=(0, 0.30, 1, 0.92))
    fig_.legend(handles, labels, frameon=False, fontsize=9, ncol=8,
                loc="upper center", bbox_to_anchor=(0.5, 0.275))
    fig_.suptitle(
        "S3.6b - measurements in the context move the coupling a little; "
        "TabDPT's curves come apart instead",
        fontsize=11.5, y=0.975,
    )
    fig_.text(
        0.5, 0.015,
        "D2, 40 held-out systems (38 at seed 2), mean +/- 1 std over three seeds. "
        "Rungs evenly spaced: k = 0 has no place on a log axis.\n"
        "UNIFAC is the control -- it cannot read a context and its row is flat to "
        "the digit, so movement elsewhere is a response to k. It also sets the "
        "scale: four decades below\nevery learned method on both Gibbs-Duhem "
        "panels. `constant` is omitted: a flat prediction scores 0.00 roughness, "
        "0.000 oscillation and 3e-14 on Gibbs-Duhem -- zero to the grid's "
        "resolution -- which is\nthe trap the collapse table guards and the "
        "reason it is checked against the data's own range rather than against "
        "this floor.",
        ha="center", va="bottom", fontsize=7.8, color="#666666", linespacing=1.6,
    )
    return _save_fig(fig_, "s36b_consistency_ladder.png")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    cons, curves, configs = load()

    pair = pairing(cons)
    pair.to_csv(TABLE_DIR / f"{PREFIX}_pairing.csv", index=False)
    print("-- pairing")
    print(pair.to_string(index=False))
    bad = pair[~pair["ladder_identical"].astype(bool)]
    if len(bad):
        raise SystemExit(
            "the consistency ladder is not paired: the rungs rest on different "
            "systems, so a change along k would be the partition and not k. "
            "Check `min_rows` in configs/eval/s36b_*.yaml."
        )

    col = collapse(curves)
    if len(col):
        col.to_csv(TABLE_DIR / f"{PREFIX}_collapse.csv", index=False)
        flat = col[col["collapsed"].astype(bool) & (col["method"] != "constant")]
        ref = float(col["data_span"].iloc[0])
        print(
            f"\n-- collapse guard (curve span against the data's own {ref:.3f}; "
            f"collapsed below {COLLAPSE_FRACTION:.0%})"
        )
        print(
            f"  {len(flat)} of {len(col) - (col['method'] == 'constant').sum()} "
            "(method, k) cells collapsed"
        )
        if len(flat):
            print(flat.to_string(index=False))

    curve = ladder(cons)
    curve.to_csv(TABLE_DIR / f"{PREFIX}_ladder.csv", index=False)
    resp = response(curve)
    resp.to_csv(TABLE_DIR / f"{PREFIX}_response.csv", index=False)

    print("\n-- Gibbs-Duhem residual against k")
    print(
        curve.pivot_table(index="method", columns="k", values="gd_residual_norm_mean")
        .round(4)
        .to_string()
    )
    print("\n-- inside the 2.66 oscillation ceiling, against k")
    print(
        curve.pivot_table(index="method", columns="k", values="inside_ceiling_mean")
        .round(3)
        .to_string()
    )
    print("\n-- k = 0 -> k = max, and whether it clears the seed scatter")
    cols = ["method", "gd_residual_norm_lo", "gd_residual_norm_hi",
            "gd_residual_norm_delta", "gd_residual_norm_clears_seed_scatter",
            "inside_ceiling_lo", "inside_ceiling_hi", "inside_ceiling_clears_seed_scatter"]
    print(resp[[c for c in cols if c in resp]].to_string(index=False))

    path = ladder_figure(curve)
    if path is not None:
        print(f"\nwrote figure {path}")

    n = 3 + int(bool(len(col)))
    print(f"wrote {n} tables to {TABLE_DIR}")
    print(f"configs read: {len(configs)} of {len(runs())}")


if __name__ == "__main__":
    main()
