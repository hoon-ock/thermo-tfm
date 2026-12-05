"""Two worked examples: from measured points to a column design.

    python experiments/report_process_demo.py --run process_s4

The aggregate tables say *how far off* each method's design is. They cannot
show **what the method got wrong about the mixture**, because every curve has
been reduced to one number by the time they are written. This step draws the
chain for two systems, start to finish, from the same saved grids the scorer
read and through the same functions -- so a panel disagreeing with
``s4_designs_<run>.csv`` is a bug, not a drawing.

The two systems are chosen to be the two regimes the headline table mixes
together, and both are separations with names:

``ethylbenzene + styrene``
    The canonical energy-intensive distillation -- 75-80% of the energy in
    styrene production, at a relative volatility of 1.3-1.4. Zeotropic, so
    nothing about the curve's *shape* is in doubt; the whole difficulty is that
    ``R_min`` is large and a small error in ``ln alpha`` moves it a lot.

``methyl acetate + methanol``
    The azeotrope that made reactive distillation an industrial technology.
    Minimum-boiling, so the curve crosses the diagonal and the distillate spec
    is set *by the azeotrope's own location*: a method that puts the crossing
    in the wrong place is not slightly wrong about ``R_min``, it is designing a
    different column.

Four panels per system, left to right along the chain:

(a) ``ln gamma`` against composition -- what the TFM actually predicts, against
    the measurements and their smooth fit.
(b) ``ln alpha`` in light-key terms -- the same information after the
    saturation pressures are folded in. This is the space the design is
    sensitive in, and the azeotrope is where the curve crosses zero.
(c) the x-y diagram with the ``R_min`` construction drawn on it: the feed line,
    the pinch point each curve puts on it, and the rectifying line through
    ``(x_D, x_D)`` whose slope *is* the minimum reflux.
(d) this system's own error ladder, so the worked example can be placed against
    the aggregate it came from.

Writes the two figures and `s4_demo_<run>.csv`, which carries every number the
panels are annotated with.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d1_thermoml as d1
from thermotfm.process import bubble, isobar, mccabe, paths, reference, spec
from thermotfm.reports import figures

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"
RESULT_ROOT = REPO_ROOT / "results" / "process"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"

#: The two worked examples, by component names as D1 spells them. Named rather
#: than ranked: picking the system where a method happens to do best would make
#: the demonstration an advertisement.
DEMO_SYSTEMS = (
    ("styrene", "ethylbenzene"),
    ("methyl acetate", "methanol"),
)

#: The curves drawn. ``unifac`` is practice at k = 0 and the TFM is shown at
#: two rungs, which is the whole result of the step in one picture.
CURVES = (
    ("reference", 0, "#111111", "-", 2.4),
    ("unifac", 0, "#B5651D", "--", 1.7),
    ("tabpfn", 0, "#2E6FA7", "-.", 1.7),
    ("tabpfn", 1, "#1D7A5F", "-", 2.0),
)

#: Panel (d) draws methods, so it takes the project's colours and names from
#: `thermotfm.reports.figures` rather than a second table here -- a local copy
#: is one more thing that can disagree with every other figure, and it did:
#: TabPFN was blue here and green in the balance ladder.
LADDER_COLOUR = figures._color
LADDER_ORDER = figures.order_methods

#: Not drawn in panel (d), for the reasons `report_process_designs.py` gives
#: at `FIGURE_SKIP` (user, 2026-11-26). Their rows are still written to
#: `s4_demo_<run>.csv` with `drawn_in_figure` False, so the ladder behind the
#: panel stays complete.
LADDER_SKIP = ("constant", "fb_three")

#: The rung whose context is marked on panels (a) and (b). It is the rung the
#: second TFM curve was predicted at, so the marks and the curve are the same
#: experiment; `shots` is read for this k in `main`.
SHOT_K = 1

#: One colour for everything that marks the context, so the dotted line and
#: the rings read as one thing.
SHOT_COLOUR = "#1D7A5F"


def label_for(method: str, k: int) -> str:
    if method == "reference":
        return "reference (measured)"
    if method == "unifac":
        return "UNIFAC (practice, k=0)"
    return f"{figures.method_label(method)} k={k}"


def shot_rows_for(obs: dict, shots: list[float]) -> np.ndarray:
    """Which measured rows the k shots are, by the scorer's own rule.

    ``score_process_designs`` resolves a shot composition to a measured row
    with ``argmin|x1 - v|``; the same rule here is what makes the marked
    points the ones the model was actually given rather than the ones nearest
    on the page.
    """
    if not shots:
        return np.empty(0, dtype=int)
    return np.array([int(np.argmin(np.abs(obs["x1"] - v))) for v in shots], dtype=int)


def series_of(table: pd.DataFrame, system_id: str) -> dict:
    """The chosen isobar, as the scorer and the reference builder both read it."""
    rows = table[table["system_id"] == system_id]
    found = isobar.select_isobar(rows)
    assert found is not None, system_id
    idx = found.rows
    return {
        "x1": rows["x1"].to_numpy()[idx],
        "y1": rows["y1"].to_numpy()[idx],
        "T_K": rows["T_K"].to_numpy()[idx],
        "ln_gamma1": rows["ln_gamma1"].to_numpy()[idx],
        "ln_gamma2": rows["ln_gamma2"].to_numpy()[idx],
    }


def predicted_curve(grids: pd.DataFrame, record: dict, problem: spec.SeparationSpec,
                    *, method: str, k: int, seed: int, draw: int):
    """One method's solved isobaric curve, by the scorer's own route.

    Returns ``(curve, design, gamma)`` or ``None`` when the method has no grid
    for this configuration. The pivot, the orderings and the design call are
    the ones in ``score_process_designs._score_system``; keeping them identical
    is what makes the panels checkable against the table.
    """
    here = grids[
        (grids["method"] == method) & (grids["k"] == k)
        & (grids["seed"] == seed) & (grids["draw"] == draw)
    ]
    if here.empty:
        return None
    wide = here.pivot_table(index=["x1", "T_K"], columns="ordering", values="ln_gamma")
    if "base" not in wide or "swapped" not in wide:
        return None
    x1 = wide.index.get_level_values("x1").to_numpy()
    T_K = wide.index.get_level_values("T_K").to_numpy()
    gamma = paths.gamma_from_grid(x1, T_K, wide["base"].to_numpy(),
                                 wide["swapped"].to_numpy())
    curve = bubble.isobaric_curve(
        gamma, record["cas1"], record["cas2"], record["P_Pa"],
        x1=np.linspace(0.0, 1.0, 201),
    )
    design = mccabe.design_column(
        spec.light_key_curve(curve.y1_of, problem.light_key),
        z_feed=problem.z_feed, x_distillate=problem.x_distillate,
        x_bottoms=problem.x_bottoms, reflux_factor=problem.reflux_factor,
    )
    return curve, design, gamma


def r_min_construction(y_lk_of, problem: spec.SeparationSpec) -> dict:
    """The three points the ``R_min`` line is drawn through."""
    y_star = float(np.asarray(y_lk_of(np.array([problem.z_feed])))[0])
    r_min, tangent, reason = mccabe.minimum_reflux(
        y_lk_of, z_feed=problem.z_feed, x_distillate=problem.x_distillate
    )
    return {"y_star": y_star, "r_min": r_min, "tangent": tangent, "reason": reason}


def shot_compositions(shot_log: pd.DataFrame, *, k: int, placement: str,
                      seed: int, draw: int) -> list[float]:
    match = shot_log[
        (shot_log["k"] == k) & (shot_log["placement"] == placement)
        & (shot_log["seed"] == seed) & (shot_log["draw"] == draw)
    ]
    if not len(match) or not isinstance(match["shot_x1"].iloc[0], str):
        return []
    return [float(v) for v in str(match["shot_x1"].iloc[0]).split(",") if v]


def demo_figure(record: dict, obs: dict, ref: reference.XYReference,
                problem: spec.SeparationSpec, solved: dict, shots: list[float],
                ladder: pd.DataFrame, out_path, *, seed: int) -> list[dict]:
    """Draw one system's four panels and return the rows behind them."""
    lk = problem.light_key
    name_lk = record[f"comp{lk}_name"]
    grid = np.linspace(0.0, 1.0, 401)
    inner = grid[1:-1]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.4))
    fig.suptitle(
        f"{record['comp1_name']} + {record['comp2_name']}   "
        f"{record['P_Pa'] / 1000:.1f} kPa   "
        f"light key: {name_lk}   seed {seed}, spread placement",
        fontsize=11.5, y=0.985,
    )
    rows: list[dict] = []

    # (a) what the model predicts -----------------------------------------
    ax = axes[0, 0]
    ax.plot(obs["x1"], obs["ln_gamma1"], "o", ms=5, mfc="none", mec="#111111",
            label=f"measured ln $\\gamma$ ({record['comp1_name']})")
    ax.plot(obs["x1"], obs["ln_gamma2"], "s", ms=5, mfc="none", mec="#777777",
            label=f"measured ln $\\gamma$ ({record['comp2_name']})")
    for method, k, colour, style, width in CURVES:
        if method == "reference":
            continue
        got = solved.get((method, k))
        if got is None:
            continue
        _, _, gamma = got
        T_at = ref.bubble_T(inner)
        g = np.array([gamma(float(x), float(t)) for x, t in zip(inner, T_at, strict=True)])
        ax.plot(inner, g[:, 0], style, color=colour, lw=width,
                label=label_for(method, k))
        ax.plot(inner, g[:, 1], style, color=colour, lw=width, alpha=0.45)
    # **The measurements the model was given, marked on the data itself.**
    # One shot is one experiment and it enters the context as *both*
    # coefficients -- the swapped table stores the mirrored row, see
    # `process.task.build_query` -- so both the circle and the square at that
    # composition are filled, not just the one the curve is named after.
    shot_rows = shot_rows_for(obs, shots)
    for x in shots:
        ax.axvline(x, color=SHOT_COLOUR, lw=1.0, ls=":", alpha=0.9)
    if shot_rows.size:
        ax.plot(obs["x1"][shot_rows], obs["ln_gamma1"][shot_rows], "o", ms=8,
                mfc="none", mec=SHOT_COLOUR, mew=2.0, zorder=6)
        ax.plot(obs["x1"][shot_rows], obs["ln_gamma2"][shot_rows], "s", ms=8,
                mfc="none", mec=SHOT_COLOUR, mew=2.0, zorder=6)
        ax.plot([], [], "o", ms=8, mfc="none", mec=SHOT_COLOUR, mew=2.0,
                label=f"given to the TFM (k={SHOT_K}; both $\\gamma$)")
        for row in shot_rows:
            rows.append({
                "system_id": record["system_id"],
                "comp1_name": record["comp1_name"],
                "comp2_name": record["comp2_name"],
                "panel": "a_context", "method": "context", "k": SHOT_K,
                "seed": seed, "drawn_in_figure": True,
                "shot_x1": float(obs["x1"][row]),
                "shot_ln_gamma1": float(obs["ln_gamma1"][row]),
                "shot_ln_gamma2": float(obs["ln_gamma2"][row]),
            })
    ax.set_xlabel(f"$x_1$ ({record['comp1_name']})")
    ax.set_ylabel("$\\ln\\gamma$")
    ax.set_title("(a) what the TFM predicts: two activity coefficients",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.4, loc="best")
    ax.grid(alpha=0.25)

    # (b) the space the design is sensitive in -----------------------------
    ax = axes[0, 1]
    x_lk_obs = spec.to_light_key(obs["x1"], lk)
    y_lk_obs = spec.to_light_key(obs["y1"], lk)
    ax.plot(x_lk_obs, reference.ln_alpha_measured(x_lk_obs, y_lk_obs), "o",
            ms=5, mfc="none", mec="#111111", label="measured")
    for method, k, colour, style, width in CURVES:
        if method == "reference":
            y_lk = spec.light_key_curve(ref.y1, lk)(inner)
        else:
            got = solved.get((method, k))
            if got is None:
                continue
            y_lk = spec.light_key_curve(got[0].y1_of, lk)(inner)
        ax.plot(inner, reference.ln_alpha_measured(inner, y_lk), style,
                color=colour, lw=width, label=label_for(method, k))
    if shot_rows.size:
        # The same experiment, in the space the design is sensitive in. One
        # point here rather than two: `ln alpha` is the *difference* of the
        # two coefficients, so the pair collapses to one number.
        ax.plot(x_lk_obs[shot_rows],
                reference.ln_alpha_measured(x_lk_obs, y_lk_obs)[shot_rows],
                "o", ms=8, mfc="none", mec=SHOT_COLOUR, mew=2.0, zorder=6,
                label=f"given to the TFM (k={SHOT_K})")
    ax.axhline(0.0, color="#999999", lw=1.0)
    if problem.x_azeotrope is not None:
        ax.axvline(problem.x_azeotrope, color="#A03050", lw=1.2, ls="--")
        ax.annotate("azeotrope\n($\\alpha=1$)",
                    xy=(problem.x_azeotrope, 0.0), xytext=(6, 10),
                    textcoords="offset points", fontsize=8, color="#A03050")
    ax.set_xlabel(f"$x$ (light key: {name_lk})")
    ax.set_ylabel("$\\ln\\alpha_{12}$")
    ax.set_title("(b) the same thing as relative volatility", fontsize=10, loc="left")
    ax.legend(fontsize=7.4, loc="best")
    ax.grid(alpha=0.25)

    # (c) the construction the number comes from ---------------------------
    ax = axes[1, 0]
    # The pinch zoom is sized from the spread of the pinch points themselves,
    # so a system where every method agrees to a line width still shows what it
    # disagrees about. On a near-ideal mixture that spread is ~0.001 in y and
    # still 1% in R_min, which is the whole reason the panel needs a zoom.
    inset = ax.inset_axes((0.62, 0.07, 0.36, 0.30))
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    ax.axvline(problem.z_feed, color="#555555", lw=1.1, ls=(0, (4, 3)))
    ax.text(problem.z_feed - 0.025, 0.02, f"feed $z_F={problem.z_feed:.2f}$",
            rotation=90, va="bottom", ha="right", fontsize=8, color="#555555")
    ax.plot([problem.x_distillate], [problem.x_distillate], "D", ms=5,
            color="#A03050", zorder=5)
    # Below-right while there is room, below-left near the corner -- on an
    # azeotropic system x_D sits mid-plot and a left-hand label lands on the
    # feed line's own text.
    side = (8, "left") if problem.x_distillate < 0.78 else (-8, "right")
    ax.annotate(f"$(x_D, x_D)$, $x_D={problem.x_distillate:.3f}$",
                xy=(problem.x_distillate, problem.x_distillate),
                xytext=(side[0], -14), ha=side[1], textcoords="offset points",
                fontsize=8, color="#A03050")
    pinch_y: list[float] = []
    for method, k, colour, style, width in CURVES:
        if method == "reference":
            y_lk_of = spec.light_key_curve(ref.y1, lk)
            design_r = ladder_reference_r(record)
        else:
            got = solved.get((method, k))
            if got is None:
                continue
            y_lk_of = spec.light_key_curve(got[0].y1_of, lk)
            design_r = got[1].r_min
        built = r_min_construction(y_lk_of, problem)
        shown = (f"{built['r_min']:.3f}" if np.isfinite(built["r_min"]) else "inf")
        ax.plot(inner, y_lk_of(inner), style, color=colour, lw=width,
                label=f"{label_for(method, k)}   $R_{{min}}$={shown}")
        inset.plot(inner, y_lk_of(inner), style, color=colour, lw=width * 0.85)
        if np.isfinite(built["r_min"]) and built["r_min"] > 0:
            pinch_y.append(built["y_star"])
            for target in (ax, inset):
                target.plot([problem.z_feed, problem.x_distillate],
                            [built["y_star"], problem.x_distillate],
                            color=colour, lw=1.0, alpha=0.65)
                target.plot([problem.z_feed], [built["y_star"]], "o", ms=5,
                            color=colour)
        rows.append({
            "system_id": record["system_id"],
            "comp1_name": record["comp1_name"], "comp2_name": record["comp2_name"],
            "panel": "c", "method": method, "k": k, "seed": seed,
            "light_key": lk, "z_feed": problem.z_feed,
            "x_distillate": problem.x_distillate,
            "y_at_feed": built["y_star"], "r_min": built["r_min"],
            "r_min_tangent": built["tangent"], "reason": built["reason"],
            "r_min_from_design": design_r,
        })
    half_h = max((max(pinch_y) - min(pinch_y)) * 1.8, 0.004) if pinch_y else 0.02
    centre = float(np.mean(pinch_y)) if pinch_y else 0.5
    inset.set_xlim(problem.z_feed - 1.5 * half_h, problem.z_feed + 1.5 * half_h)
    inset.set_ylim(centre - half_h, centre + half_h)
    inset.axvline(problem.z_feed, color="#555555", lw=1.0, ls=(0, (4, 3)))
    inset.set_title(f"pinch point, $\\pm${half_h:.3f}", fontsize=7.5, pad=2)
    inset.tick_params(labelsize=6.5)
    inset.grid(alpha=0.2)
    ax.indicate_inset_zoom(inset, edgecolor="#555555", alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"$x$ (light key: {name_lk})")
    ax.set_ylabel("$y$")
    ax.set_title("(c) where $R_{min}$ comes from: slope of the line to $(x_D,x_D)$",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.4, loc="upper left")
    ax.grid(alpha=0.25)

    # (d) this system against the aggregate --------------------------------
    ax = axes[1, 1]
    for method in LADDER_ORDER(ladder["method"].unique()):
        sub = ladder[ladder["method"].eq(method)]
        agg = sub.groupby("k")["abs_rel"].median()
        if agg.empty:
            continue
        drawn = method not in LADDER_SKIP
        practice = method == "practice"
        if not drawn:
            # The rows are still recorded below; only the line is dropped.
            for k_val, value in agg.items():
                rows.append({
                    "system_id": record["system_id"],
                    "comp1_name": record["comp1_name"],
                    "comp2_name": record["comp2_name"],
                    "panel": "d", "method": method, "k": int(k_val),
                    "seed": -1, "abs_rel_r_min": float(value),
                    "drawn_in_figure": False,
                })
            continue
        ax.plot(agg.index, agg.to_numpy(),
                marker=figures._style(method)[1],
                color="#111111" if practice else LADDER_COLOUR(method),
                lw=2.2 if practice else 1.5,
                ls="--" if practice else figures._style(method)[0],
                ms=5,
                # **Not "current practice".** In `s4_designs_<run>.csv` the
                # method named `practice` is one half of it -- NRTL fitted to
                # the k measurements, path `nrtl_k`. The headline's practice
                # is the better of that and UNIFAC, chosen per rung, and on
                # this panel UNIFAC is the other line. Calling this one
                # "practice" would show a baseline beaten that was never
                # deployed: on methyl acetate + methanol the k-point fit is
                # 0.215 at k = 1 where UNIFAC is 0.042.
                label="NRTL fit (k points)" if practice
                else figures.method_label(method),
                zorder=3 if practice else 2)
        for k_val, value in agg.items():
            rows.append({
                "system_id": record["system_id"],
                "comp1_name": record["comp1_name"],
                "comp2_name": record["comp2_name"],
                "panel": "d", "method": method, "k": int(k_val),
                "seed": -1, "abs_rel_r_min": float(value),
                "drawn_in_figure": True,
            })
    ax.set_yscale("log")
    ax.set_xticks(sorted(ladder["k"].unique()))
    ax.set_xlabel("measurements on this mixture, $k$")
    ax.set_ylabel("$|\\Delta R_{min}| / R_{min}$")
    ax.set_title("(d) this system's own ladder (curves used directly)",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.4, ncol=2)
    # Headroom for the legend. It sits in the corner the worst method's line
    # climbs into, and a legend drawn over a line is a line a reader cannot
    # check against the table.
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 3.0)
    ax.grid(alpha=0.25, which="both")

    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return rows


def ladder_reference_r(record: dict) -> float:
    return float(record.get("ref_r_min", np.nan))


def check_against_table(drawn: pd.DataFrame, designs: pd.DataFrame, *,
                        placement: str, seed: int, draw: int,
                        tol: float = 1e-9) -> None:
    """Refuse to publish a panel that disagrees with the scored table.

    Every curve here is re-solved rather than read back, so the figure could
    drift from ``s4_designs_<run>.csv`` without anything failing -- and a
    demonstration that disagrees with the result it demonstrates is worse than
    no demonstration. The two agree bit-for-bit, so the tolerance is for
    floating-point only.
    """
    panel_c = drawn[drawn["panel"].eq("c") & ~drawn["method"].eq("reference")]
    worst = 0.0
    for _, row in panel_c.iterrows():
        match = designs[
            designs["system_id"].eq(row["system_id"])
            & designs["method"].eq(row["method"]) & designs["k"].eq(row["k"])
            & designs["placement"].eq(placement) & designs["seed"].eq(seed)
            & designs["draw"].eq(draw) & designs["path"].eq("tfm_direct")
        ]
        if match.empty:
            raise SystemExit(
                f"drew {row['method']} k={row['k']} on {row['system_id'][-26:]} "
                "but the scored table has no such row"
            )
        worst = max(worst, abs(float(row["r_min"]) - float(match["r_min"].iloc[0])))
    if worst > tol:
        raise SystemExit(
            f"the drawn R_min disagrees with s4_designs by {worst:.3e}; "
            "the figure and the table are not the same computation"
        )
    print(f"  checked {len(panel_c)} drawn designs against the scored table: "
          f"worst |difference| {worst:.1e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--placement", default="spread")
    args = parser.parse_args()

    run_dir = RESULT_ROOT / args.run
    selection = {r["system_id"]: r
                 for r in json.loads(SELECTION_PATH.read_text())["systems"]}
    reference_rows = {d["system_id"]: d
                      for d in json.loads(REFERENCE_PATH.read_text())["designs"]}
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{args.run}.csv")
    shot_log = pd.read_csv(run_dir / "shots.csv")

    wanted = {m for m, _, _, _, _ in CURVES} - {"reference"}
    grid_paths = [run_dir / f"grids_{m}.parquet" for m in sorted(wanted)]
    for path in grid_paths:
        if not path.exists():
            raise SystemExit(f"missing {path.relative_to(REPO_ROOT)}; run step 4a")
    grids = pd.concat([pd.read_parquet(p) for p in grid_paths], ignore_index=True)

    table = d1.load()
    base = table[~table["system_id"].str.endswith("_swapped")]

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for name_a, name_b in DEMO_SYSTEMS:
        hits = [
            sid for sid, rec in selection.items()
            if {rec["comp1_name"], rec["comp2_name"]} == {name_a, name_b}
            and sid in reference_rows
        ]
        if not hits:
            print(f"  skipped: no selected system for {name_a} + {name_b}")
            continue
        # Component names are not unique keys -- D1 has three styrene pairs --
        # so a silent `hits[0]` could draw one system and annotate it with
        # another's numbers. Sorted for determinism and reported when it bites.
        hits.sort()
        if len(hits) > 1:
            print(f"  note: {len(hits)} systems match {name_a} + {name_b}; "
                  f"drawing {hits[0][-26:]}")
        sid = hits[0]
        record = {**selection[sid], **reference_rows[sid]}
        obs = series_of(base, sid)
        ref = reference.fit_reference(obs["x1"], obs["y1"], obs["T_K"])
        problem = spec.separation_spec(
            light_key=int(record["light_key"]),
            x_azeotrope_comp1=record["x_azeotrope_comp1"],
        )
        here = grids[(grids["system_id"] == sid)
                     & (grids["placement"] == args.placement)]
        solved = {}
        for method, k, *_ in CURVES:
            if method == "reference":
                continue
            got = predicted_curve(here, record, problem, method=method, k=k,
                                  seed=args.seed, draw=args.draw)
            if got is not None:
                solved[(method, k)] = got
        shots = shot_compositions(
            shot_log[shot_log["system_id"] == sid], k=SHOT_K,
            placement=args.placement, seed=args.seed, draw=args.draw,
        )
        ladder = designs[
            (designs["system_id"] == sid)
            & (designs["placement"] == args.placement)
            & (designs["path"].isin(["tfm_direct", "nrtl_k"]))
            # Scored, not feasible -- the same rule the aggregate tables use
            # since 2026-11-27. A curve steep enough that the vapour at the
            # feed already meets the distillate spec has `R_min = 0` and no
            # stage count, and that is an error to draw rather than a row to
            # drop.
            & designs["rel_r_min"].notna()
        ].copy()
        ladder["abs_rel"] = ladder["rel_r_min"].abs()

        slug = f"{name_a}_{name_b}".replace(" ", "-")
        out_path = FIGURE_DIR / f"s4_demo_{slug}_{args.run}.png"
        rows = demo_figure(record, obs, ref, problem, solved, shots, ladder,
                           out_path, seed=args.seed)
        all_rows.extend(rows)
        print(f"  {name_a} + {name_b}: {len(solved)} curve(s) solved -> "
              f"{out_path.relative_to(REPO_ROOT)}")

    out = pd.DataFrame(all_rows)
    check_against_table(out, designs, placement=args.placement, seed=args.seed,
                        draw=args.draw)
    out_path = TABLE_DIR / f"s4_demo_{args.run}.csv"
    out.to_csv(out_path, index=False)
    print(f"\n{len(out)} row(s) -> {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
