"""Where the k measurements are taken, and what that is worth.

    python experiments/report_shot_placement.py

Curve demonstrations on the axis each dataset has. Writes the `demo` figure
family.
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
from thermotfm.config import REPO_ROOT
from thermotfm.datasets.synthetic_splits import load_split  # noqa: E402
from thermotfm.reports import grid as grid_io  # noqa: E402
from thermotfm.reports.figures import (  # noqa: E402
    DEMO_FIGURE_DIR,
    DEMO_TABLE_DIR,
    DEMO_TYPE,
    _color,
    demo_name,
    row_headers,
)

EVAL_DIR = REPO_ROOT / "results" / "eval"

#: ``(label, split, dataset, axis, rule)``. The runs are grid cells now, so a
#: demonstration names the axes it sits on and the curves are looked up.
#:
#: D3 appears twice because it is the only split outside D2 that has both axes
#: available at all -- 70 of its 8,881 systems move in composition. D1 appears
#: once because it cannot have a second entry: x1 takes a single value in all
#: 20,870 of its rows.
DEMOS = (
    ("D1", "d1_brouwer", "d1", "T", "spread"),
    ("D3", "d3_ilthermo", "d3", "T", "spread"),
    ("D3", "d3_ilthermo", "d3", "x", "spread"),
    ("D1", "d1_brouwer", "d1", "T", "onesided"),
    ("D3", "d3_ilthermo", "d3", "T", "onesided"),
    ("D3", "d3_ilthermo", "d3", "x", "onesided"),
)

#: The two rungs each demonstration contrasts, so every figure is a
#: within-system comparison rather than two unrelated panels. The one-sided
#: rule has no k = 0 of its own and borrows the shared one: with no shots the
#: window changes nothing.
DEMO_RUNGS = (0, 2)

#: The context size the demonstrations are drawn at.
DEMO_N_CONTEXT = 1000


def demo_config(dataset: str, rule: str) -> str:
    return f"configs/eval/{dataset}_{rule}.yaml"


def demo_curves(dataset: str, axis: str, rule: str,
                rungs=DEMO_RUNGS) -> dict[int, pd.DataFrame]:
    """``{k: curves}`` for one demonstration, or ``{}`` if a rung is absent.

    Both rungs or neither: a figure that contrasts k = 0 with k = 2 cannot be
    drawn from one of them.
    """
    curves = grid_io.load_curves(datasets=(dataset,), rules=(rule,),
                                 sizes=(DEMO_N_CONTEXT,), require=False)
    if not len(curves):
        return {}
    curves = curves[curves["axis"] == axis]
    out = {k: g.reset_index(drop=True)
           for k, g in curves.groupby("k") if k in rungs}
    return out if set(out) == set(rungs) else {}


#: The fraction of each system's own swept range the one-sided runs drew
#: Their shots from; mirrored here so the rings mark what the run did.
ONE_SIDED_FRACTION = 0.5

#: The column each axis sweeps, and the one held fixed while it does.
AXIS_COL = {"T": schema.T_K, "x": "x1"}
HELD_COL = {"T": "x1", "x": schema.T_K}
AXIS_WORD = {"T": "temperature", "x": "composition"}
AXIS_LABEL = {"T": "T (K)", "x": r"$x_1$"}

DEMO_METHOD = "tabicl"
DEMO_REFERENCE = "unifac"
BANDS = (("best", "near-ideal"), ("median", "moderate"),
         ("worst", "strongly non-ideal"))


def _rank_pick(values: pd.Series) -> dict[str, str]:
    """Worst, median and best of a metric -- ranked, never chosen.

    The same convention as `report_consistency._rank_pick`, including the median
    being the upper of the two central ranks on an even count.
    """
    ordered = values.sort_values()
    return {"best": str(ordered.index[0]),
            "median": str(ordered.index[len(ordered) // 2]),
            "worst": str(ordered.index[-1])}


def stem_for(split: str, axis: str, rule: str = "spread") -> str:
    """`demo_<dataset>_<rule>_<axis word>` -- the axis is in the name because
    D3 has a figure on each, and `demo_d3_spread` would name both."""
    return demo_name(split, rule, AXIS_WORD[axis])


def _task_from_config(config: str):
    """The grid task the run was driven by, rebuilt from its own config.

    Rebuilt rather than hardcoded because the composition demonstration sets
    `temperature_rule: best_covered`, and a figure that reconstructed the
    isotherm with the default rule would ring rows from a different one.
    """
    import importlib.util

    from thermotfm.tasks.dense_grid import DenseGridTask

    spec = importlib.util.spec_from_file_location(
        "run_inference", REPO_ROOT / "experiments" / "run_inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.load_config(REPO_ROOT / config)
    spec_kwargs = dict(cfg.dense_grid.to_dict()) if cfg.dense_grid else {}
    for drop in ("framing_b", "n_curve_systems", "curve_seed", "shot_x_range",
                 "axis"):
        spec_kwargs.pop(drop, None)
    return DenseGridTask(**spec_kwargs)


def _drawn_and_ringed(task, table: pd.DataFrame, axis: str, k: int,
                      shot_fraction: float | None = None):
    """``(rows to draw, rows the model was given)``, by the task's own rules.

    The two axes select opposite things and both have already been got wrong
    once. On the temperature axis the curve spans the system's whole range at
    one composition, so every row is drawn and the shots come from all of
    them -- drawing shots from one isotherm is the defect that made k = 2
    behave as k = 1. On the composition axis the curve lives on one isotherm,
    so only that isotherm is drawn and only it can supply a shot.

    Returns positions into ``table``, which must be in the split's own row
    order: matching on condition *value* ringed replicate rows, and D3
    replicates 3.7% of its conditions across literature sources.
    """
    from thermotfm.tasks.cross_system import CrossSystemTask

    if axis == "T":
        x1 = table["x1"].to_numpy(dtype=float)
        pool = np.flatnonzero(np.abs(x1 - float(np.median(x1))) <= 1e-6)
        window = 0.0
    else:
        pool, window = task.select_rows(table, task.pick_temperature(table))
    usable = pool
    if shot_fraction is not None and k > 0:
        v = table.iloc[pool][AXIS_COL[axis]].to_numpy(dtype=float)
        usable = pool[v <= v.min() + float(shot_fraction) * np.ptp(v)]
    shots = (usable[CrossSystemTask._spread_positions(table.iloc[usable], k)]
             if k > 0 and usable.size else np.empty(0, dtype=int))
    return pool, shots, float(window)


def _fit_ranks(curves: pd.DataFrame, drawn: dict[str, pd.DataFrame],
               axis: str, method: str) -> dict[str, tuple[int, int, float]]:
    """Where each drawn system falls in the fit distribution of its pool.

    The panels are ranked on measured non-ideality, which involves no model.
    But "the rule is innocent" and "the three happen to be the ones it fits
    best" are different claims, and a reader can only check the second if it
    is measured.
    """
    col = AXIS_COL[axis]
    rows = []
    for sid, g in curves[curves["method"] == method].groupby(schema.SYSTEM_ID):
        g = g.sort_values(col)
        m = drawn.get(str(sid))
        if m is None or m.empty:
            continue
        err = float(np.abs(
            np.interp(m[col].to_numpy(), g[col].to_numpy(),
                      g["ln_gamma1"].to_numpy()) - m["ln_gamma1"].to_numpy()
        ).mean())
        rows.append((str(sid), err))
    rows.sort(key=lambda r: r[1])
    return {sid: (i + 1, len(rows), err) for i, (sid, err) in enumerate(rows)}


def shot_response(frames: dict, drawn: dict, ringed: dict, axis: str,
                  label: str) -> pd.DataFrame:
    """Does the curve move toward the points the model was handed, and does
    the rest of the curve move with it?

    Two different questions, and on D3's composition axis they have different
    answers -- which is the reason this table exists rather than a reader
    being left to judge three panels by eye. Reported per method and per
    rung, as the median over the systems drawn from, so one hard system
    cannot carry it.
    """
    col = AXIS_COL[axis]
    rows = []
    for k, fr in sorted(frames.items()):
        for method, gm in fr.groupby("method"):
            at_shots, on_curve = [], []
            for sid, d in drawn.items():
                g = gm[gm[schema.SYSTEM_ID] == sid]
                if g.empty:
                    continue
                g = g[g["seed"] == g["seed"].min()].sort_values(col)
                on_curve.append(float(np.abs(
                    np.interp(d[col], g[col], g["ln_gamma1"])
                    - d["ln_gamma1"]).mean()))
                shot = ringed.get((sid, max(frames)))
                if shot is not None and len(shot):
                    at_shots.append(float(np.abs(
                        np.interp(shot[col], g[col], g["ln_gamma1"])
                        - shot["ln_gamma1"]).mean()))
            if not on_curve:
                continue
            rows.append({
                "figure": label, "axis": axis, "method": method, "k": k,
                "n_systems": len(on_curve),
                # Scored at the k = 2 shot locations in both rungs, so the
                # Two are comparable: at k = 0 those rows were not given.
                "mae_at_shot_conditions": float(np.median(at_shots)) if at_shots else None,
                "mae_on_drawn_rows": float(np.median(on_curve)),
            })
    return pd.DataFrame(rows)


def demo_figure(label: str, split: str, dataset: str, axis: str, rule: str):
    col, held = AXIS_COL[axis], HELD_COL[axis]
    frac = ONE_SIDED_FRACTION if rule == "onesided" else None
    task = _task_from_config(demo_config(dataset, rule))
    frames = demo_curves(dataset, axis, rule)
    if not frames:
        print(f"({label} {axis}-axis {rule}: curves for rungs "
              f"{DEMO_RUNGS} not on disk)")
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    measured = load_split(split)
    # Paired: only systems drawn at both rungs, so the left-right contrast is
    # within-system. The eligibility filter is k-dependent (`size > k + 2`),
    # so the two rungs do not draw identical sets.
    shared = set.intersection(*(
        set(f[f["method"] == DEMO_METHOD][schema.SYSTEM_ID]) for f in frames.values()))
    if len(shared) < len(BANDS):
        print(f"({label}: only {len(shared)} systems at both rungs)")
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Resolved once per system, through the task's own selectors: which rows
    # A panel draws, and which of them the model was handed.
    ks = sorted(frames)
    raw, drawn, ringed, windows = {}, {}, {}, {}
    for sid in shared:
        t = measured[measured[schema.SYSTEM_ID] == sid].reset_index(drop=True)
        raw[str(sid)] = t
        pool, _shots, win = _drawn_and_ringed(task, t, axis, 0)
        drawn[str(sid)] = t.iloc[pool]
        windows[str(sid)] = win
        for k in ks:
            ringed[(str(sid), k)] = t.iloc[
                _drawn_and_ringed(task, t, axis, k, frac)[1]]

    # Ranked on the non-ideality of the rows the panel actually shows, which
    # on the composition axis is one isotherm and not the whole system.
    strength = pd.Series({sid: float(d["ln_gamma1"].abs().max())
                          for sid, d in drawn.items()})
    picks = _rank_pick(strength)
    fit_rank = _fit_ranks(frames[ks[-1]], drawn, axis, DEMO_METHOD)

    plotted, labels, headers = [], [], []
    fig, axes = plt.subplots(len(BANDS), len(ks),
                             figsize=(5.8 * len(ks), 3.7 * len(BANDS)),
                             squeeze=False, sharey="row", sharex="row")
    for row, (rank, band) in enumerate(BANDS):
        sid = picks[rank]
        pts = drawn[sid].sort_values(col)
        name = f"{pts[schema.COMP1].iloc[0]} + {pts[schema.COMP2].iloc[0]}"
        fixed = float(pts[held].median())
        for ci, k in enumerate(ks):
            ax = axes[row][ci]
            sub = frames[k]
            sub = sub[sub[schema.SYSTEM_ID] == sid]
            # One seed's curve per method: the seeds differ in which systems
            # were held out, not in the curve drawn for a given system.
            seed = int(sub["seed"].min())
            sub = sub[sub["seed"] == seed]

            for method, dash in ((DEMO_REFERENCE, (3, 2)), (DEMO_METHOD, None)):
                g = sub[sub["method"] == method].sort_values(col)
                if g.empty:
                    continue
                ax.plot(g[col], g["ln_gamma1"], color=_color(method), lw=1.9,
                        dashes=dash if dash else (None, None),
                        solid_capstyle="round")
                plotted.append(pd.DataFrame({
                    "figure": f"{label} {rule}", "axis": axis, "k": k,
                    "band": band, "system_id": sid, "method": method,
                    "series": "ln_gamma1",
                    "T_K": g[schema.T_K].to_numpy(), "x1": g["x1"].to_numpy(),
                    "value": g["ln_gamma1"].to_numpy()}))

            ax.plot(pts[col], pts["ln_gamma1"], "o", ms=4.5, mfc="white",
                    mec="#444444", mew=1.0, ls="none", zorder=4)
            given = ringed[(sid, k)]
            if len(given):
                ax.plot(given[col], given["ln_gamma1"], "o", ms=11, mfc="none",
                        mec="#111111", mew=1.6, ls="none", zorder=5)
            # Which measured rows were handed to the model, in the file
            # rather than only in the drawing: a claim about what the curve
            # Does at a point it was given has to be checkable.
            shot_mask = np.isin(np.arange(len(pts)), [
                pts.index.get_loc(i) for i in given.index if i in pts.index])
            plotted.append(pd.DataFrame({
                "figure": f"{label} {rule}", "axis": axis, "k": k,
                "band": band, "system_id": sid, "method": "measured",
                "series": "ln_gamma1",
                "T_K": pts[schema.T_K].to_numpy(), "x1": pts["x1"].to_numpy(),
                "value": pts["ln_gamma1"].to_numpy(), "is_shot": shot_mask}))

            fr = fit_rank.get(sid)
            shot_axis = given[col].to_numpy(dtype=float)
            gm = sub[sub["method"] == DEMO_METHOD].sort_values(col)
            panel_mae = (float(np.abs(
                np.interp(pts[col], gm[col], gm["ln_gamma1"])
                - pts["ln_gamma1"]).mean()) if not gm.empty else None)
            labels.append({
                "figure": f"{label} {rule}", "axis": axis, "band": band,
                "rank": rank,
                "system_id": sid, "system": name, "k": k, "seed": seed,
                "held_value": fixed, "window_K": windows[sid],
                "fit_rank_in_pool": fr[0] if fr else None,
                "fit_pool_size": fr[1] if fr else None,
                "fit_mae": round(fr[2], 5) if fr else None,
                "n_measured": int(len(pts)),
                "n_shots_marked": int(len(given)),
                "shot_span": (float(shot_axis.max() - shot_axis.min())
                              if len(shot_axis) > 1 else 0.0),
                "drawn_span": float(pts[col].max() - pts[col].min()),
                "unifac_available": bool((sub["method"] == DEMO_REFERENCE).any()),
                "max_abs_ln_gamma": float(pts["ln_gamma1"].abs().max()),
                # This panel's own error, so the caption quotes the panels
                # rather than describing them.
                "panel_mae": panel_mae,
                "ln_gamma_range": float(pts["ln_gamma1"].max()
                                        - pts["ln_gamma1"].min()),
                # Read back by `tests/test_paper_figures.py` to check that the
                # rule the filename claims is the rule that was run.
                "shot_rule": rule,
                "shot_fraction": frac,
            })

            # Drawn only where it is a reference the eye can use. D1's
            # strongly non-ideal systems sit near ln gamma = 5, and forcing
            # zero into the range flattened a curve spanning 0.9 into a tenth
            # of the panel.
            lo = float(min(pts["ln_gamma1"].min(), sub["ln_gamma1"].min()))
            hi = float(max(pts["ln_gamma1"].max(), sub["ln_gamma1"].max()))
            if lo - 0.15 * (hi - lo) <= 0.0 <= hi + 0.15 * (hi - lo):
                ax.axhline(0.0, color="#cccccc", lw=0.8, zorder=0)
            held_txt = ("$x_1$ = " + f"{fixed:.3f}" if axis == "T"
                        else f"T = {fixed:.1f} K")
            # Columns are the measurement count, rows the band.
            if row == 0:
                ax.set_title(f"k = {k}", fontsize=DEMO_TYPE["title"])
            if ci == 0:
                ax.set_ylabel(r"$\ln\gamma_1$", fontsize=DEMO_TYPE["axis"])
                # Band, mixture and held condition together, outside the
                # axes. They were a grey line inside the panel, repeated in
                # both columns, and on D3 the mixture is a pair of SMILES --
                # truncated to fit and still sitting on the curve. Wrapped
                # here instead, so the string is whole. Collected, not drawn:
                # the rows have to line up with each other.
                headers.append((ax, band.capitalize(), f"{name}\n{held_txt}"))
            # Bottom row only (user, 2026-11-21). The axis is the same
            # quantity in every row, so naming it three times says nothing
            # the once does not. The tick *labels* stay on all of them --
            # `sharex="row"` means each row has its own range, and a row
            # whose numbers were hidden would be read against another row's.
            if row == len(BANDS) - 1:
                ax.set_xlabel(AXIS_LABEL[axis], fontsize=DEMO_TYPE["axis"])
            ax.grid(alpha=0.25, lw=0.5)

    lab = pd.DataFrame(labels)
    resp = shot_response(frames, drawn, ringed, axis,
                         f"{label} {rule}")
    ranks = lab[lab["k"] == ks[-1]].drop_duplicates("system_id")
    rank_note = ", ".join(
        f"{r.band} {int(r.fit_rank_in_pool)}/{int(r.fit_pool_size)}"
        for r in ranks.itertuples() if r.fit_rank_in_pool is not None)
    spans = lab[lab["k"] == ks[-1]]
    no_unifac = not bool(lab["unifac_available"].any())
    # The extent the drawn rows actually occupy on the swept axis, which is
    # not their span: the caption said "the measurements reach 0.84" while
    # printing a width.
    drawn_lo = min(float(d[col].min()) for d in drawn.values())
    drawn_hi = max(float(d[col].max()) for d in drawn.values())

    # What the three panels did, quoted rather than described. The two
    # questions come apart on D3's composition axis: the curve reaches the
    # points it was handed while the rest of it does not follow.
    panel_note = ""
    per_panel = lab.pivot_table(index="band", columns="k", values="panel_mae")
    if {0, ks[-1]} <= set(per_panel.columns):
        moves = ", ".join(
            f"{b} {per_panel.loc[b, 0]:.3f} to {per_panel.loc[b, ks[-1]]:.3f}"
            for _rank, b in BANDS if b in per_panel.index)
        tf = resp[(resp["method"] == DEMO_METHOD)].set_index("k")
        shot_txt = ""
        if {0, ks[-1]} <= set(tf.index) and tf["mae_at_shot_conditions"].notna().all():
            shot_txt = (
                f" Across all {int(tf['n_systems'].iloc[0])} systems the error "
                f"*at the ringed conditions* falls "
                f"{tf.loc[0, 'mae_at_shot_conditions']:.3f} to "
                f"{tf.loc[ks[-1], 'mae_at_shot_conditions']:.3f} while the "
                f"error over every drawn row falls only "
                f"{tf.loc[0, 'mae_on_drawn_rows']:.3f} to "
                f"{tf.loc[ks[-1], 'mae_on_drawn_rows']:.3f} -- the curve "
                f"reaches the points it is given\nwithout the rest of it "
                f"following.")
        panel_note = (f"{DEMO_METHOD}'s error on the rows drawn, by panel: "
                      f"{moves}.{shot_txt}\n")

    unit = " K" if axis == "T" else ""
    caption = (
        f"One curve, not two: no row of {label} carries a finite ln gamma2, "
        f"so there is no Gibbs-Duhem pair to draw"
        + (" and composition is held at the system's own value.\n"
           if axis == "T" else
           ", and the curve lives on one isotherm.\n")
        + f"Left: the model has seen 1,000 rows of *other* mixtures and none "
        f"of this one. Right: the same model and system with {ks[-1]} of its "
        f"own points in the context, ringed. "
        + ("UNIFAC declines every system here, so the dashed\nreference "
           "every other figure in this project carries is absent -- that is "
           "the result, not an omission. "
           if no_unifac else
           "UNIFAC is identical between\ncolumns because it cannot read a "
           "context, so any difference between them is those points. ")
        + f"The shots span {spans['shot_span'].min():.{0 if axis == 'T' else 2}f}"
        f"-{spans['shot_span'].max():.{0 if axis == 'T' else 2}f}{unit} of "
        f"curves spanning\n"
        f"{spans['drawn_span'].min():.{0 if axis == 'T' else 2}f}-"
        f"{spans['drawn_span'].max():.{0 if axis == 'T' else 2}f}{unit}, so "
        + ("everything the curve draws above the upper ring is "
           "extrapolation rather than fill-in between two shots. "
           if frac else
           "the curve between them is interpolation. ")
        + (f"The grid sweeps x1 over [0, 1] while the measurements occupy "
           f"[{drawn_lo:.2f}, {drawn_hi:.2f}], so the curve is drawn beyond "
           f"them at both ends.\n" if axis == "x" else "\n")
        + panel_note
        + f"Panels are ranked on the largest measured |ln gamma| in the rows "
        f"drawn -- a property of the data and of no model. Where they land "
        f"in the fit distribution of the "
        f"{int(ranks['fit_pool_size'].iloc[0])} systems they were drawn "
        f"from: {rank_note}. "
        f"Values: {stem_for(split, axis, rule)}_curves.csv, "
        f"_systems.csv, _response.csv."
    )
    fig.tight_layout(rect=(0, 0.020 + 0.019 * (caption.count("\n") + 1),
                           1, 0.955))
    row_headers(fig, headers, subtitle_size=DEMO_TYPE["subtitle"])

    DEMO_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = DEMO_FIGURE_DIR / f"{stem_for(split, axis, rule)}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path, pd.concat(plotted, ignore_index=True), lab, resp


def shot_pool_defect(demos=DEMOS, k: int = 2) -> pd.DataFrame:
    """What confining the temperature-axis shots to one isotherm cost.

    The first D1/D3 runs drew their k shots from `select_rows(table, T)` --
    correct on the composition axis, where every shot must lie on the
    isotherm being drawn, and backwards on the temperature axis, where that
    sweep is the curve. This recomputes both pools on the systems each
    demonstration draws, so the defect stays checkable after the runs that
    exhibited it were discarded.
    """
    from thermotfm.tasks.cross_system import CrossSystemTask

    rows = []
    for label, split, dataset, axis, rule in demos:
        if axis != "T" or rule != "spread":
            continue
        frames = demo_curves(dataset, axis, rule)
        if not frames:
            continue
        task = _task_from_config(demo_config(dataset, rule))
        measured = load_split(split)
        for sid in sorted(frames[max(frames)][schema.SYSTEM_ID].unique()):
            t = measured[measured[schema.SYSTEM_ID] == sid].reset_index(drop=True)
            old_pool, _ = task.select_rows(t, task.pick_temperature(t))
            new_pool, new_shots, _ = _drawn_and_ringed(task, t, axis, k)
            old_shots = old_pool[CrossSystemTask._spread_positions(
                t.iloc[old_pool], k)]
            span = lambda idx: float(np.ptp(t.iloc[idx][schema.T_K])) if len(idx) else 0.0
            rows.append({
                "figure": label, "split": split, "system_id": sid, "k": k,
                "curve_T_span_K": float(np.ptp(t[schema.T_K])),
                "shot_T_span_K_isotherm_pool": span(old_shots),
                "shot_T_span_K_fixed": span(new_shots),
                "n_shots_isotherm_pool": int(old_shots.size),
                "n_shots_fixed": int(new_shots.size),
            })
    return pd.DataFrame(rows)


def half_contrast(demos=DEMOS, method: str = DEMO_METHOD) -> pd.DataFrame:
    """Does the curve still reach the half it was not measured in?

    The question a one-sided demonstration exists to answer, and the one the
    aggregate in `demo_response_summary.csv` cannot: that table scores every
    drawn row together, so a system whose measurements cluster in the shown
    half rewards a model for sitting there. Each system's drawn rows are
    split at the window cut and scored on each side.

    **Paired across the two rules.** The windowed eligibility filter can pick
    a different set -- on D3's temperature axis it draws 14 systems where the
    spread run draws 17 -- so spread and one-sided are both restricted to the
    systems they share before either is reported. Without that the two
    columns are medians over different mixtures and not comparable.
    """
    by_key: dict[tuple[str, str], dict] = {}
    for label, split, dataset, axis, rule in demos:
        frames = demo_curves(dataset, axis, rule)
        if not frames:
            continue
        task = _task_from_config(demo_config(dataset, rule))
        measured = load_split(split)
        shared = set.intersection(*(
            set(f[f["method"] == method][schema.SYSTEM_ID]) for f in frames.values()))
        rows = {}
        for sid in shared:
            t = measured[measured[schema.SYSTEM_ID] == sid].reset_index(drop=True)
            pool, _s, _w = _drawn_and_ringed(task, t, axis, 0)
            rows[str(sid)] = t.iloc[pool]
        by_key.setdefault((label, axis), {})[rule] = (frames, rows)

    col_for = {"T": schema.T_K, "x": "x1"}
    out = []
    for (label, axis), rules in by_key.items():
        if set(rules) != {"spread", "onesided"}:
            continue
        col = col_for[axis]
        common = set(rules["spread"][1]) & set(rules["onesided"][1])
        for rule, (frames, rows) in rules.items():
            for k, fr in sorted(frames.items()):
                gm = fr[fr["method"] == method]
                shown, unseen = [], []
                for sid in sorted(common):
                    d = rows[sid]
                    g = gm[gm[schema.SYSTEM_ID] == sid]
                    if g.empty:
                        continue
                    g = g[g["seed"] == g["seed"].min()].sort_values(col)
                    v = d[col].to_numpy(dtype=float)
                    cut = v.min() + ONE_SIDED_FRACTION * np.ptp(v)
                    err = np.abs(np.interp(v, g[col], g["ln_gamma1"])
                                 - d["ln_gamma1"].to_numpy())
                    if (v <= cut).any():
                        shown.append(float(err[v <= cut].mean()))
                    if (v > cut).any():
                        unseen.append(float(err[v > cut].mean()))
                out.append({
                    "figure": label, "axis": axis, "shots": rule, "k": k,
                    "method": method, "n_systems": len(common),
                    "mae_shown_half": float(np.median(shown)) if shown else None,
                    "mae_unseen_half": float(np.median(unseen)) if unseen else None,
                })
    return pd.DataFrame(out)


def response_summary(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """One row per (demonstration, method): both rungs and both ratios.

    The log quotes ratios, and the project's rule is that a quoted number
    exists in a committed file first -- so the division happens here and not
    in prose.
    """
    out = []
    for r in frames:
        if r.empty:
            continue
        for (fig, axis, method), g in r.groupby(["figure", "axis", "method"]):
            g = g.set_index("k")
            ks = sorted(g.index)
            lo, hi = ks[0], ks[-1]
            row = {"figure": fig, "axis": axis, "method": method,
                   "k_lo": lo, "k_hi": hi,
                   "n_systems": int(g.loc[lo, "n_systems"])}
            for what in ("at_shot_conditions", "on_drawn_rows"):
                a = g.loc[lo, f"mae_{what}"]
                b = g.loc[hi, f"mae_{what}"]
                row[f"mae_{what}_k{lo}"] = a
                row[f"mae_{what}_k{hi}"] = b
                row[f"ratio_{what}"] = (float(a / b) if pd.notna(a)
                                        and pd.notna(b) and b else None)
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    DEMO_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    responses = []
    for label, split, dataset, axis, rule in DEMOS:
        path, plotted, labels, resp = demo_figure(label, split, dataset,
                                                  axis, rule)
        if path is None:
            continue
        stem = stem_for(split, axis, rule)
        plotted.to_csv(DEMO_TABLE_DIR / f"{stem}_curves.csv", index=False)
        labels.to_csv(DEMO_TABLE_DIR / f"{stem}_systems.csv", index=False)
        resp.to_csv(DEMO_TABLE_DIR / f"{stem}_response.csv", index=False)
        responses.append(resp)
        print(f"wrote {path}")
        print(labels[["axis", "band", "system", "k", "n_measured",
                      "shot_span", "drawn_span", "fit_rank_in_pool",
                      "fit_pool_size", "unifac_available"]].to_string(
                          index=False))
        print()
    defect = shot_pool_defect()
    if not defect.empty:
        defect.to_csv(DEMO_TABLE_DIR / "demo_shot_pool_defect.csv", index=False)
        bad = defect["shot_T_span_K_isotherm_pool"]
        print(f"\nshot-pool defect over {len(defect)} systems: isotherm pool "
              f"spanned {bad.min():.1f}-{bad.max():.1f} K of curves spanning "
              f"{defect['curve_T_span_K'].min():.0f}-"
              f"{defect['curve_T_span_K'].max():.0f} K; identical-temperature "
              f"pairs {int((bad == 0).sum())}/{len(defect)}")
    halves = half_contrast()
    if not halves.empty:
        halves.to_csv(DEMO_TABLE_DIR / "demo_half_contrast.csv", index=False)
        print("\n" + halves.round(4).to_string(index=False))
    if responses:
        summary = response_summary(responses)
        path = DEMO_TABLE_DIR / "demo_response_summary.csv"
        summary.to_csv(path, index=False)
        print(summary.round(4).to_string(index=False))
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
