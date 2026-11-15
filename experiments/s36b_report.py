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

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from thermotfm import schema
from thermotfm.config import REPO_ROOT
from thermotfm.reports.figures import (DEMO_FIGURE_DIR, DEMO_TABLE_DIR,
                                       FIGURE_DIR, PAPER_FIGURE_DIR,
                                       PAPER_TABLE_DIR, _color, _style,
                                       demo_name)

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
        # Refuse, do not warn. The aggregate tables are committed artifacts
        # built from all 27 cells; writing them from a subset silently
        # replaces a three-seed mean with a one-seed value that looks the
        # same. That happened once, locally, with 1 of 27 cells present.
        raise SystemExit(
            f"{len(missing)} of {len(runs())} cells are absent, so the tables "
            "would describe a subset while claiming the full ladder. rsync "
            "results/eval/ back first, or use --mechanism-only, which needs "
            f"one run ({MECHANISM_RUN}) and writes only its own files.\n"
            f"  missing: {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}"
        )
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


def _save_paper_fig(fig_, name: str):
    """Same as `_save_fig`, into the manuscript's own numbered-figure tree."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = PAPER_FIGURE_DIR / name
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


#: The model drawn in the mechanism figure. One model keeps three panels
#: readable; the other three appear in the sidecar so "is TabICL typical?" is
#: answerable without re-running anything.
MECHANISM_METHOD = "tabicl"

#: The run the mechanism figure reads. k = 0 deliberately: this is the
#: diagnosis of an off-the-shelf model, before any measurement is handed over.
MECHANISM_RUN = "s36b_base_d2_k0_s0"


def _rank_pick(values: pd.Series) -> dict[str, str]:
    """``{label: system_id}`` for the worst, median and best of a metric.

    Ranked, never chosen. A figure that shows one hand-picked curve invites
    exactly the objection it cannot answer, so the three panels are the two
    ends of the distribution and its middle, and the ranking is asserted in
    `tests/test_paper_figures.py` against the committed metric column.

    With an even count the median is the upper of the two central ranks, which
    is a convention and is written down so it cannot drift.
    """
    ordered = values.sort_values()
    return {
        "best": str(ordered.index[0]),
        "median": str(ordered.index[len(ordered) // 2]),
        "worst": str(ordered.index[-1]),
    }


def mechanism_figure(run: str = MECHANISM_RUN, method: str = MECHANISM_METHOD):
    """How the Gibbs-Duhem violation actually looks: two curves, one law.

    The narrative says the two activity coefficients are "pinned at both ends
    and inconsistent in the middle". This draws that. Each panel shows the
    model's own ln gamma1 and ln gamma2 plus **the ln gamma2 that Gibbs-Duhem
    implies from the ln gamma1 curve alone**; the shaded gap between the last
    two is the violation, and its RMS is the number the paper quotes.

    The implied curve comes from
    :func:`thermotfm.eval.consistency.gibbs_duhem_implied_ln_gamma2`, which is
    the function the metric itself calls — so the curve here cannot drift from
    the published residual. `tests/test_paper_figures.py` recomputes the RMS
    from the plotted points and asserts it equals the stored
    `gd_integral_mismatch`.

    Why two model calls make this the expected failure: ln gamma1 comes from
    conditioning on the mixture as (A, B) and ln gamma2 from a *separate*
    conditioning on (B, A). Nothing ties the two, and there is no excess
    Gibbs energy in the model for a constraint to live in.
    """
    from thermotfm.eval.consistency import gibbs_duhem_implied_ln_gamma2

    cdir = EVAL_DIR / run
    if not (cdir / "curves.parquet").exists():
        return None
    curves = pd.read_parquet(cdir / "curves.parquet")
    cons = pd.read_parquet(cdir / "consistency.parquet")

    metric = (
        cons[cons["method"] == method]
        .set_index("system_id")["gd_integral_mismatch"]
        .dropna()
    )
    if metric.empty:
        return None
    picks = _rank_pick(metric)

    plotted, summary = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0), sharey=True)
    for ax, label in zip(axes, ("best", "median", "worst"), strict=True):
        sid = picks[label]
        g = curves[(curves["method"] == method) & (curves[schema.SYSTEM_ID] == sid)]
        g = g.sort_values("x1")
        x = g["x1"].to_numpy()
        g1 = g["ln_gamma1"].to_numpy()
        g2 = g["ln_gamma2"].to_numpy()

        xi, implied = gibbs_duhem_implied_ln_gamma2(x, g1)
        # The helper anchors at zero on the first grid point; shift it onto the
        # physical axis so it can be read against the model's own curve.
        inside = x <= xi.max()
        implied_abs = implied + g2[inside][0]
        g2_inside = g2[inside]

        ax.axhline(0.0, color="0.75", lw=0.8, zorder=0)
        ax.fill_between(xi, g2_inside, implied_abs, color="#c0392b", alpha=0.18,
                        lw=0, zorder=1, label="the violation")
        ax.plot(x, g1, color=_color(method), lw=1.9, zorder=3,
                label=r"model's $\ln\gamma_1$")
        ax.plot(x, g2, color="#1a1a1a", lw=1.9, zorder=3,
                label=r"model's $\ln\gamma_2$")
        ax.plot(xi, implied_abs, color="#c0392b", lw=1.9, ls=(0, (4, 2)), zorder=4,
                label=r"$\ln\gamma_2$ implied by $\ln\gamma_1$")

        stored = float(metric.loc[sid])
        recomputed = float(np.sqrt(np.mean((implied - (g2_inside - g2_inside[0])) ** 2)))
        ax.set_title(f"{label}  ·  mismatch {stored:.3f}", fontsize=10)
        ax.set_xlabel(r"$x_1$")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        summary.append({
            "figure": "F1_gibbs_duhem_mechanism", "run": run, "method": method,
            "rank_label": label, "system_id": sid,
            "gd_integral_mismatch_stored": stored,
            "gd_integral_mismatch_recomputed_from_plot": recomputed,
            "n_points_plotted": int(x.size), "n_points_inside_x_max": int(xi.size),
        })
        for xv, a, b, c in zip(xi, g1[inside], g2_inside, implied_abs, strict=True):
            plotted.append({"rank_label": label, "system_id": sid, "x1": xv,
                            "ln_gamma1": a, "ln_gamma2": b, "ln_gamma2_implied": c})

    axes[0].set_ylabel(r"$\ln\gamma$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.36, 1, 0.90))
    fig.legend(handles, labels, frameon=False, fontsize=9.5, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.335))
    fig.suptitle(
        "One activity coefficient should determine the other; integrating "
        r"$\ln\gamma_1$ does not reproduce the model's own $\ln\gamma_2$",
        fontsize=11.5, y=0.965,
    )
    fig.text(
        0.5, 0.02,
        f"{method} on D2 at k = 0, one panel each for the best, median and worst "
        "of 40 held-out mixtures ranked by the mismatch — ranked, not chosen.\n"
        "Dashed red integrates the model's own ln gamma1 through Gibbs-Duhem; "
        "where the law holds it would lie on the black curve, and the shaded "
        "area is the disagreement whose RMS is the quoted mismatch.\n"
        "The agreement at the left edge is the integration's anchor, not a "
        "result: the integral starts from the model's own ln gamma2 there. "
        "What the figure shows is how fast the two part company.\n"
        "Each curve does respect its own pure-component limit (red to 0 at "
        "x1 = 1, black to 0 at x1 = 0); that constraint passes, and this one "
        "does not. Curves stop at x1 = 0.9, where the\nintegrand diverges. "
        "Every plotted point is in paper/F1_gibbs_duhem_curves.csv; the RMS "
        "recomputed from them equals the stored metric exactly.",
        ha="center", va="bottom", fontsize=7.8, color="#666666", linespacing=1.6,
    )

    pd.DataFrame(summary).to_csv(
        PAPER_TABLE_DIR / "F1_gibbs_duhem_panels.csv", index=False
    )
    pd.DataFrame(plotted).to_csv(
        PAPER_TABLE_DIR / "F1_gibbs_duhem_curves.csv", index=False
    )
    # Every method's value on the three drawn systems, so "is this model
    # representative?" is answerable from the committed files alone.
    cons[cons[schema.SYSTEM_ID].isin(picks.values())][
        ["method", "system_id", "gd_integral_mismatch", "gd_residual_norm",
         "pure_limit_max", "slope_oscillation"]
    ].to_csv(PAPER_TABLE_DIR / "F1_gibbs_duhem_all_methods.csv", index=False)

    return _save_paper_fig(fig, "F1_gibbs_duhem_mechanism.png")


#: The two rungs F7 contrasts, and the model drawn against the parametric
#: reference. Seed 0 of the base pass: the dense-grid ladder is paired by
#: construction (`s36b_pairing.csv`, `ladder_identical` on every seed), so the
#: same systems appear at both rungs and the contrast is within-system.
DEMO_RUNS = {0: "s36b_base_d2_k0_s0", 2: "s36b_base_d2_k2_s0"}

#: The one-sided twin: the k shots come only from x1 <= 0.5, so the right
#: half of every drawn curve is extrapolation. k = 0 is shared with the
#: spread demo because with no shots the window changes nothing.
#:
#: **This is one-sided in a narrower sense than the parity grids.** There
#: `cond_extrap_*` also restricts the 1,000-row cross-system pool to one
#: side; here only the target's own shots are restricted, and the pool still
#: spans the whole range. The caption says so, because "one-sided" naming
#: the two would otherwise invite reading one as the other.
DEMO_RUNS_ONESIDED = {0: "s36b_base_d2_k0_s0", 2: "s36bx_d2_k2"}

#: The window `s36bx_d2` drew its shots from, mirrored into the ring
#: reconstruction so the marks say what the run actually did.
DEMO_SHOT_WINDOW = (0.0, 0.5)

#: ``(stem suffix, runs, shot window)`` for every demonstration drawn here.
DEMO_VARIANTS = (("spread", DEMO_RUNS, None),
                 ("onesided", DEMO_RUNS_ONESIDED, DEMO_SHOT_WINDOW))
DEMO_METHOD = "tabicl"
DEMO_REFERENCE = "unifac"


def _fit_ranks(curves: pd.DataFrame, measured: pd.DataFrame,
               method: str) -> dict[str, tuple[int, int, float]]:
    """``{system_id: (rank, pool size, error)}`` by curve error, 1 = best fit.

    The panels are ranked on measured non-ideality, which involves no model
    -- but "the rule is innocent" and "the three happen to be the ones it
    fits best" are different claims, and only the second is what a reader
    suspects. This measures it: where each drawn system falls in the fit
    distribution of the pool it was drawn from.
    """
    rows = []
    for sid, g in curves[curves["method"] == method].groupby(schema.SYSTEM_ID):
        g = g.sort_values("x1")
        T = float(g["T_K"].iloc[0])
        m = measured[(measured[schema.SYSTEM_ID] == sid)
                     & ((measured["T_K"] - T).abs() <= 8.0)]
        if m.empty:
            continue
        err = float(np.abs(
            np.interp(m["x1"].to_numpy(), g["x1"].to_numpy(),
                      g["ln_gamma1"].to_numpy()) - m["ln_gamma1"].to_numpy()
        ).mean())
        rows.append((str(sid), err))
    rows.sort(key=lambda r: r[1])
    n = len(rows)
    return {sid: (i + 1, n, err) for i, (sid, err) in enumerate(rows)}


def _demo_systems(measured: pd.DataFrame, candidates) -> dict[str, str]:
    """Three systems spanning non-ideality, ranked from the measurements.

    The ranking statistic is the largest measured |ln gamma| in the system --
    how far it departs from Raoult's law -- which is a property of the data
    and of no model, so no method can be favoured by the choice. Ranked, not
    picked: `_rank_pick` takes the two ends and the middle.
    """
    strength = (
        measured[measured[schema.SYSTEM_ID].isin(set(candidates))]
        .assign(dev=lambda d: d[["ln_gamma1", "ln_gamma2"]].abs().max(axis=1))
        .groupby(schema.SYSTEM_ID)["dev"]
        .max()
    )
    return _rank_pick(strength)


#: The one-sided twin of the dense grid: same 40 systems, same grid, but the
#: k shots come only from x1 <= `ONE_SIDED_CUTOFF`, so everything the curve
#: draws above it is extrapolation.
ONE_SIDED_RUNS = {2: "s36bx_d2_k2", 5: "s36bx_d2_k5"}
ONE_SIDED_CUTOFF = 0.5


def curve_by_half(cutoff: float = ONE_SIDED_CUTOFF) -> pd.DataFrame:
    """T3: does the drawn curve still reach the half it was not measured in?

    F7 hands the model k measurements spread over the whole composition
    range, so the curve between them is interpolation -- the best case, and
    the caption did not say so. These runs confine the shots to
    ``x1 <= cutoff`` while the grid still spans [0, 1], which makes the upper
    half extrapolation.

    The error is against the **measurements**, not against another model: the
    predicted curve is interpolated onto each measured composition within the
    grid's own temperature window, averaged per system, then the median over
    systems. Reported per half so the shown and unseen sides are separable,
    with the k = 0 rung as the reference both are measured against.
    """
    from thermotfm.datasets.synthetic_splits import load_split

    measured = load_split(SPLIT)
    rows = []
    sources = {("spread", k): f"{PREFIX}_base_d2_k{k}_s0" for k in (0, 2, 5)}
    sources.update({("one-sided", k): run for k, run in ONE_SIDED_RUNS.items()})
    for (rule, k), run in sorted(sources.items()):
        path = EVAL_DIR / run / "curves.parquet"
        if not path.exists():
            continue
        cur = pd.read_parquet(path)
        if "seed" in cur:
            cur = cur[cur["seed"] == 0]
        for method, gm in cur.groupby("method"):
            lo, hi, n = [], [], 0
            for sid, g in gm.groupby(schema.SYSTEM_ID):
                g = g.sort_values("x1")
                T = float(g["T_K"].iloc[0])
                m = measured[(measured[schema.SYSTEM_ID] == sid)
                             & ((measured["T_K"] - T).abs() <= 8.0)]
                if m.empty:
                    continue
                err = np.abs(
                    np.interp(m["x1"].to_numpy(), g["x1"].to_numpy(),
                              g["ln_gamma1"].to_numpy())
                    - m["ln_gamma1"].to_numpy()
                )
                shown = m["x1"].to_numpy() <= cutoff
                if shown.any():
                    lo.append(float(err[shown].mean()))
                if (~shown).any():
                    hi.append(float(err[~shown].mean()))
                n += 1
            rows.append({
                "shots": rule, "k": k, "method": method, "cutoff": cutoff,
                "mae_shown_half": float(np.median(lo)) if lo else None,
                "mae_unseen_half": float(np.median(hi)) if hi else None,
                "n_systems": n,
            })
    return pd.DataFrame(rows)


def curve_demo_figure(runs: dict[int, str] | None = None, *,
                      rule: str = "spread", stem: str | None = None,
                      shot_window: tuple[float, float] | None = None):
    """The activity-coefficient diagram itself, before and after k points.

    Everything else in this report is an aggregate. A chemical engineer reads
    a `ln gamma` against `x1` diagram, and the question "is this curve usable"
    is answered by looking at one -- so three are drawn, at the two ends of
    the non-ideality range and its middle, with the measurements on top.

    Left column: no measurement of the mixture, the model conditioned on 1,000
    rows of *other* mixtures. Right column: the same model and the same system
    with k of its own points in the context, drawn as rings. UNIFAC is the
    dashed reference and is identical between columns, because it cannot read
    a context -- so any difference between the two columns is those points.

    **The right rung is k = 2** (user, 2026-11-13), matching F2's headline:
    two measurements close 64-74% of the distance to parity on D2, so the
    diagram a reader is shown is the one at the rung where most of the
    correction has already happened. The k = 5 run is still on disk; passing
    `runs={0: ..., 5: ...}` draws it.

    The rings are reconstructed with `s36c_bubble_point.shot_rows`, the
    same function that excludes them from that step's score, so the points
    marked here as given to the model are exactly the ones counted there.
    """
    import importlib.util

    runs = dict(DEMO_RUNS if runs is None else runs)
    # `name` is taken inside the panel loop for the system label, so the
    # figure's own stem is `stem`. Shadowing it wrote both variants to a
    # file called "1-pentanol + (+)-Limonene.png".
    stem = stem or demo_name(SPLIT, rule)
    frames = {}
    for k, run in runs.items():
        path = EVAL_DIR / run / "curves.parquet"
        if not path.exists():
            return None
        frames[k] = pd.read_parquet(path)

    spec = importlib.util.spec_from_file_location(
        "s36c_bubble_point", Path(__file__).parent / "s36c_bubble_point.py"
    )
    s36c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s36c)

    from thermotfm.datasets.synthetic_splits import load_split

    measured = load_split(SPLIT)
    shared = set.intersection(
        *(set(f[f["method"] == DEMO_METHOD][schema.SYSTEM_ID]) for f in frames.values())
    )
    if len(shared) < 3:
        return None
    picks = _demo_systems(measured, shared)
    order = [("best", "near-ideal"), ("median", "moderate"), ("worst", "strongly non-ideal")]

    ks = sorted(frames)
    # Ranked on the rung the right-hand column draws, which is the one a
    # reader is looking at when they wonder whether these were cherry-picked.
    fit_rank = _fit_ranks(frames[ks[-1]], measured, DEMO_METHOD)
    plotted, labels = [], []
    # `sharey="row"` is not cosmetic: the figure is a left-right contrast,
    # and without it the near-ideal row drew a 0.30 axis on the left against
    # a 0.10 axis on the right -- which makes the curve look like it moved
    # when only the axis did.
    fig, axes = plt.subplots(
        len(order), len(ks), figsize=(5.6 * len(ks), 3.5 * len(order)),
        squeeze=False, sharey="row", sharex=True,
    )
    for row, (rank, band) in enumerate(order):
        sid = picks[rank]
        pts = measured[measured[schema.SYSTEM_ID] == sid]
        name = f"{pts['comp1_name'].iloc[0]} + {pts['comp2_name'].iloc[0]}"
        for col, k in enumerate(ks):
            ax = axes[row][col]
            cur = frames[k]
            sub = cur[cur[schema.SYSTEM_ID] == sid]
            T = float(sub["T_K"].iloc[0])
            # The measurements the grid was built on, taken through the task's
            # own row selector rather than an exact-temperature filter: it
            # widens the window when too few rows sit at T, and a filter that
            # did not would show one point where the model saw eleven.
            picked, window = s36c.DenseGridTask(
                n_grid=s36c.DEFAULT_N_GRID, max_window_K=s36c.WINDOW_K
            ).select_rows(pts.reset_index(drop=True), T)
            at_T = pts.reset_index(drop=True).iloc[picked].sort_values("x1")

            for method, dash in ((DEMO_REFERENCE, (3, 2)), (DEMO_METHOD, None)):
                g = sub[sub["method"] == method].sort_values("x1")
                if g.empty:
                    continue
                for comp, alpha in (("ln_gamma1", 1.0), ("ln_gamma2", 0.55)):
                    ax.plot(
                        g["x1"], g[comp],
                        color=_color(method), alpha=alpha, lw=1.9,
                        dashes=dash if dash else (None, None),
                        solid_capstyle="round",
                    )
                    plotted.append(
                        pd.DataFrame({
                            "figure": stem, "k": k, "band": band,
                            "system_id": sid, "method": method, "series": comp,
                            "T_K": T, "x1": g["x1"].to_numpy(),
                            "value": g[comp].to_numpy(),
                        })
                    )

            shots = s36c.shot_rows(pts.reset_index(drop=True), T, k,
                                   x_range=shot_window)
            given = (pts.reset_index(drop=True).iloc[shots] if len(shots)
                     else pts.iloc[:0])
            for comp, marker in (("ln_gamma1", "o"), ("ln_gamma2", "s")):
                ax.plot(at_T["x1"], at_T[comp], marker, ms=4.5, mfc="white",
                        mec="#444444", mew=1.0, ls="none", zorder=4)
                if len(given):
                    ax.plot(given["x1"], given[comp], marker, ms=11, mfc="none",
                            mec="#111111", mew=1.6, ls="none", zorder=5)
            plotted.append(
                pd.DataFrame({
                    "figure": stem, "k": k, "band": band,
                    "system_id": sid, "method": "measured", "series": "ln_gamma1",
                    "T_K": T, "x1": at_T["x1"].to_numpy(),
                    "value": at_T["ln_gamma1"].to_numpy(),
                })
            )
            plotted.append(
                pd.DataFrame({
                    "figure": stem, "k": k, "band": band,
                    "system_id": sid, "method": "measured", "series": "ln_gamma2",
                    "T_K": T, "x1": at_T["x1"].to_numpy(),
                    "value": at_T["ln_gamma2"].to_numpy(),
                })
            )
            fr = fit_rank.get(sid)
            labels.append({
                "band": band, "rank": rank, "system_id": sid, "system": name,
                "fit_rank_in_pool": fr[0] if fr else None,
                "fit_pool_size": fr[1] if fr else None,
                "fit_mae": round(fr[2], 5) if fr else None,
                "T_K": T, "k": k, "window_K": float(window),
                "n_measured": int(len(at_T)),
                "n_shots_marked": int(len(given)),
                "unifac_available": bool((sub["method"] == DEMO_REFERENCE).any()),
                "max_abs_ln_gamma": float(
                    pts[["ln_gamma1", "ln_gamma2"]].abs().to_numpy().max()
                ),
            })

            if not (sub["method"] == DEMO_REFERENCE).any():
                ax.text(0.5, 0.06, "UNIFAC declines this system",
                        transform=ax.transAxes, ha="center", fontsize=8.5,
                        color=_color(DEMO_REFERENCE), style="italic")
            ax.axhline(0.0, color="#cccccc", lw=0.8, zorder=0)
            head = "no measurements" if k == 0 else f"{k} measurements (rings)"
            ax.set_title(f"{band} - {head}", fontsize=10)
            if col == 0:
                ax.set_ylabel(r"$\ln\gamma$")
            if row == len(order) - 1:
                ax.set_xlabel(r"$x_1$")
            ax.text(0.5, 0.97, f"{name}  |  {T:.1f} K", transform=ax.transAxes,
                    ha="center", va="top", fontsize=8, color="#666666")
            ax.grid(alpha=0.25, lw=0.5)

    # The shots are spread over the whole isotherm, so the curve between them
    # is interpolation. A companion run confines them to one half; the figure
    # says what that costs rather than leaving the reader to assume it costs
    # nothing.
    onesided_note = ""
    half = PAPER_TABLE_DIR / "T3_curve_by_half.csv"
    # Skipped on the one-sided figure: this one *is* that case, and
    # describing it as a hypothetical would read as a third experiment.
    if rule != "onesided" and half.exists() and len(ks) > 1:
        t3 = pd.read_csv(half)
        sel = t3[(t3["k"] == ks[-1]) & (t3["method"] == DEMO_METHOD)]
        one = sel[sel["shots"] == "one-sided"]
        spr = sel[sel["shots"] == "spread"]
        zero = t3[(t3["k"] == 0) & (t3["method"] == DEMO_METHOD)]
        if len(one) and len(spr) and len(zero):
            onesided_note = (
                f"The shots are spread across composition, so the curve "
                f"between them is interpolation. Given the same {ks[-1]} "
                "measurements from x1 <= 0.5 only, TabICL's error in the "
                "half it never saw\nis "
                f"{float(one['mae_unseen_half'].iloc[0]):.4f} against "
                f"{float(spr['mae_unseen_half'].iloc[0]):.4f} here and "
                f"{float(zero['mae_unseen_half'].iloc[0]):.4f} with no "
                "measurement at all -- so the curve still reaches, at "
                f"{float(one['mae_unseen_half'].iloc[0]) / float(spr['mae_unseen_half'].iloc[0]):.2f}x "
                "the error of the spread version (paper/T3_curve_by_half.csv).\n"
            )

    # Where the drawn systems land in the fit distribution of the pool they
    # came from. The ranking rule is model-free, but a reader cannot see
    # that from the panels -- and on one of these two figures the rule
    # happened to land on three of the best-fitting systems, which would
    # read as a flattering choice if the figure did not say so.
    ranked = [l for l in labels if l["k"] == ks[-1] and l.get("fit_rank_in_pool")]
    rank_note = ""
    if ranked:
        pool = ranked[0]["fit_pool_size"]
        parts = ", ".join(f"{l['band']} {l['fit_rank_in_pool']}"
                          for l in ranked)
        worst = max(l["fit_rank_in_pool"] for l in ranked)
        rank_note = (
            f"By fit, these three rank {parts} of {pool} systems in the pool "
            "(1 = best). "
            + ("One of them is among the worst-fitting in the pool.\n"
               if worst > 0.75 * pool else
               "All three sit in the better-fitting half, which the "
               "non-ideality ranking happened to select -- read the curves "
               "as favourable cases.\n")
        )

    handles = [
        plt.Line2D([], [], color=_color(DEMO_METHOD), lw=1.9, label="TabICL"),
        plt.Line2D([], [], color=_color(DEMO_REFERENCE), lw=1.9,
                   dashes=(3, 2), label="UNIFAC"),
        plt.Line2D([], [], color="#444444", marker="o", mfc="white", ls="none",
                   label=r"measured $\ln\gamma_1$"),
        plt.Line2D([], [], color="#444444", marker="s", mfc="white", ls="none",
                   label=r"measured $\ln\gamma_2$"),
        plt.Line2D([], [], color="#111111", marker="o", mfc="none", ms=10,
                   ls="none", label="given to the model"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.035), fontsize=9)
    word = {1: "one measurement", 2: "two measurements",
            5: "five measurements"}.get(ks[-1], f"{ks[-1]} measurements")
    title = (
        f"Activity-coefficient diagrams, before and after {word}"
        if len(ks) > 1 else
        "Activity-coefficient diagrams with no measurement of the mixture"
    )
    fig.suptitle(title, fontsize=13, y=0.995)
    rule_note = (
        "The k shots come only from x1 <= 0.5, so the right half of every "
        "curve is extrapolation. ONLY THE SHOTS are restricted: the "
        "1,000-row cross-system pool still spans\nthe whole range, unlike "
        "the one-sided parity grids where `cond_extrap_*` cuts the pool too. "
        "The two are not the same experiment.\n"
        if rule == "onesided" else ""
    )
    columns_note = (
        "UNIFAC reads no context, so its two columns are identical by "
        f"construction and are the control; rings mark the {ks[-1]} rows handed "
        "over,\nreconstructed by the same function that excludes them from "
        "the S3.6c score.\n"
        if len(ks) > 1 else
        "Only the no-measurement rung is drawn here. "
    )
    fig.text(
        0.5, -0.085,
        "D2 held-out pairs, seed 0, one temperature per system, the model's own "
        "201-point grid. The solid-coloured curve in each panel is ln gamma1 "
        "and the fainter one ln gamma2.\nThe three systems are the two ends and the "
        "middle of the measured non-ideality range (largest |ln gamma| in the "
        "system), ranked rather than chosen -- no model enters the "
        "choice.\n" + rank_note + rule_note + columns_note +
        "A system UNIFAC declines is labelled as such rather than left blank.\n"
        f"{onesided_note}"
        f"Every plotted point: demo/{stem}_curves.csv; the panels, their "
        f"ranking and their temperature window: demo/{stem}_systems.csv.",
        ha="center", va="top", fontsize=8.5, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.98))

    DEMO_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(plotted, ignore_index=True).assign(shot_rule=rule).to_csv(
        DEMO_TABLE_DIR / f"{stem}_curves.csv", index=False
    )
    pd.DataFrame(labels).assign(shot_rule=rule).to_csv(
        DEMO_TABLE_DIR / f"{stem}_systems.csv", index=False
    )
    DEMO_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = DEMO_FIGURE_DIR / f"{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    # `argv` is a parameter and not just `sys.argv` so that tests can call
    # `main([])`; under pytest, argparse would otherwise try to parse pytest's
    # own flags and exit before the code under test ever runs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mechanism-only",
        action="store_true",
        help="render only the per-run paper figures and their sidecars -- the "
             "Gibbs-Duhem mechanism figure and the curve demonstration. Both "
             "read named run directories rather than the full 27-cell set, so "
             "they are the outputs a partial local copy of results/ can "
             "honestly make.",
    )
    args = parser.parse_args(argv)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if args.mechanism_only:
        for rule, runs_, win in DEMO_VARIANTS:
            d = curve_demo_figure(runs_, rule=rule, shot_window=win)
            if d is not None:
                print(f"wrote figure {d}")
        path = mechanism_figure()
        print(f"wrote figure {path}" if path else
              f"no curves for {MECHANISM_RUN}; rsync it back first")
        return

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
    mech = mechanism_figure()
    if mech is not None:
        print(f"wrote figure {mech}")
    else:
        print(f"(no mechanism figure: {MECHANISM_RUN} curves absent)")
    half = curve_by_half()
    if not half.empty:
        PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
        half.to_csv(PAPER_TABLE_DIR / "T3_curve_by_half.csv", index=False)
        print("\n-- T3: curve error against the measurements, by half")
        print(
            half[half["method"].isin(
                ("tabicl", "causilo", "tabpfn", "tabdpt", "unifac"))]
            .pivot_table(index=["method", "k"], columns="shots",
                         values=["mae_shown_half", "mae_unseen_half"])
            .round(4).to_string()
        )

    for rule, runs_, win in DEMO_VARIANTS:
        demo = curve_demo_figure(runs_, rule=rule, shot_window=win)
        if demo is not None:
            print(f"wrote figure {demo}")
        else:
            print(f"(no {rule} demonstration: "
                  f"{' and '.join(runs_.values())} curves absent)")

    n = 3 + int(bool(len(col)))
    print(f"wrote {n} tables to {TABLE_DIR}")
    print(f"configs read: {len(configs)} of {len(runs())}")


if __name__ == "__main__":
    main()
