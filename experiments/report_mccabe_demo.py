"""How a column design is read off one predicted curve, on real data.

    PYTHONPATH=src python experiments/report_mccabe_demo.py

Three panels for one mixture at one configuration, left to right:

1. **The query rectangle and the line through it.** A method answers on a
   grid of 51 compositions by 11 temperatures, because at fixed pressure the
   temperature at each composition is unknown before the curve is solved. The
   column lives on one line through that rectangle -- the bubble temperature,
   found by solving modified Raoult for ``T`` at each composition.
2. **That line read in vapour composition**, which is the isobaric x-y curve
   and the only thing McCabe-Thiele consumes.
3. **The construction**, with the three numbers a simulator takes off it:
   stages, feed stage and reflux.

Nothing here calls a model or a simulator. The curve is re-solved from the
saved ``ln gamma`` grids by the scorer's own route
(:mod:`thermotfm.process.curves`), and the design by the scorer's own call, so
the picture is the computation the tables already report rather than a
redrawing of it.

**Two guards, because a demonstration figure is exactly where an invented
number would not be noticed.** The design drawn is checked against its row in
``s4_designs_<run>.csv`` before anything is written, and the staircase -- which
has to be stepped again here, since :func:`thermotfm.process.mccabe.design_column`
returns counts and not a path -- is checked to end on the same stage count and
the same feed stage as the design it is drawn under. Either mismatch refuses
the figure.

Writes `reports/figures/process/mccabe_construction_<stem>.png` and, beside it,
`reports/tables/process/mccabe_construction_<stem>.csv` with every number the
figure prints and `..._stages.csv` with the staircase itself.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thermotfm.config import REPO_ROOT  # noqa: E402
from thermotfm.datasets import d1_thermoml as d1  # noqa: E402
from thermotfm.process import (bubble, curves as curve_tools,  # noqa: E402
                               mccabe, spec, task)
from thermotfm.reports import figures  # noqa: E402
from thermotfm.reports.figures import (compound_label,  # noqa: E402
                                       mixture_label, panel_tag)

SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"
RESULT_ROOT = REPO_ROOT / "results" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"
TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: The mixture drawn, and why it and not one of the other 32. **Benzene +
#: toluene**: the textbook binary, zeotropic, at atmospheric pressure, with a
#: reference design of 16 stages -- enough steps that the staircase is the
#: construction and few enough that each one is legible. It is also the pair
#: :mod:`thermotfm.process.bubble` was verified against thermosteam on, so the
#: curve in panel (b) is one an independent implementation reproduces.
DEMO_PATTERN = "benzene toluene"

#: The released model demonstrated on, matching `report_process_chain.py` and
#: `report_gibbs_duhem.py`: one model's story across the paper's
#: demonstrations rather than three.
DEMO_METHOD = "tabicl"

#: `tfm_direct` -- the predicted grid used as the activity-coefficient model.
#: The refit path reaches the same construction through NRTL, and which path
#: is drawn is beside the point this figure makes.
DEMO_PATH = "tfm_direct"

DEMO_K = 1
DEMO_PLACEMENT = "spread"

#: Compositions the drawn curve is solved at, the number the scorer uses.
N_CURVE = 201

TYPE = dict(figures.TYPE, panel=figures.TYPE["title"])
SHOT_COLOUR = "#1D7A5F"
LINE_COLOUR = "#A03050"
STEP_COLOUR = "#333333"


def _records() -> tuple[dict, dict]:
    selection = {r["system_id"]: r
                 for r in json.loads(SELECTION_PATH.read_text())["systems"]}
    designs = {d["system_id"]: d
               for d in json.loads(REFERENCE_PATH.read_text())["designs"]}
    return selection, designs


def _match(selection: dict, pattern: str) -> str:
    want = pattern.strip().lower()
    hits = [sid for sid, r in selection.items()
            if want in f"{r['comp1_name']} {r['comp2_name']}".lower()]
    if len(hits) != 1:
        raise SystemExit(f"--only {pattern!r} matched {len(hits)} systems")
    return hits[0]


def typical_draw(designs: pd.DataFrame, sid: str, *, method: str, path: str,
                 k: int, placement: str) -> tuple[int, int]:
    """The repeat whose reflux error is closest to its own median.

    The same rule `report_process_chain.py` picks its drawn repeat by: a
    demonstration should show what a reader would usually get, and the best
    of fourteen draws is not that.
    """
    cell = designs[
        designs["system_id"].eq(sid) & designs["method"].eq(method)
        & designs["path"].eq(path) & designs["k"].eq(k)
        & designs["placement"].eq(placement)
    ].dropna(subset=["rel_r_min"])
    if cell.empty:
        raise SystemExit(f"no scored design for {method}/{path} at k = {k}")
    target = cell["rel_r_min"].median()
    pick = cell.iloc[(cell["rel_r_min"] - target).abs().argsort().iloc[0]]
    return int(pick["seed"]), int(pick["draw"])


def check_against_table(design, designs: pd.DataFrame, sid: str, *,
                        method: str, path: str, k: int, placement: str,
                        seed: int, draw: int) -> pd.Series:
    """Refuse to draw a design the committed table does not carry.

    The figure re-solves the curve rather than reading it, so this is the
    only thing standing between a picture and a quietly different
    computation.
    """
    row = designs[
        designs["system_id"].eq(sid) & designs["method"].eq(method)
        & designs["path"].eq(path) & designs["k"].eq(k)
        & designs["placement"].eq(placement) & designs["seed"].eq(seed)
        & designs["draw"].eq(draw)
    ]
    if len(row) != 1:
        raise SystemExit(f"{len(row)} scored rows for the drawn configuration")
    row = row.iloc[0]
    for name, drawn, scored in (("r_min", design.r_min, row["r_min"]),
                                ("n_stages", design.n_stages, row["n_stages"]),
                                ("feed_stage", design.feed_stage,
                                 row["feed_stage"])):
        if not np.isclose(float(drawn), float(scored), rtol=1e-9, atol=1e-9):
            raise SystemExit(
                f"the figure's {name} is {drawn} where the committed table "
                f"has {scored}; the picture would not be the design"
            )
    return row


def staircase(y1_of, design, problem: spec.SeparationSpec) -> list[dict]:
    """The construction's polyline, from the library the design came from.

    :func:`thermotfm.process.mccabe.staircase` owns the stepping, so this
    figure and `report_process_chain.py` draw the same staircase rather than
    two implementations of it.
    """
    return mccabe.staircase(
        y1_of, design, z_feed=problem.z_feed, x_bottoms=problem.x_bottoms,
        x_distillate=problem.x_distillate)


def check_staircase(steps: list[dict], design) -> int:
    """The feed stage the replay found, after agreeing with the design."""
    try:
        return mccabe.check_staircase(steps, design)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _operating_lines(design, problem: spec.SeparationSpec):
    return mccabe.operating_lines(
        design, z_feed=problem.z_feed, x_bottoms=problem.x_bottoms,
        x_distillate=problem.x_distillate)


def _panel_grid(ax, record, problem, grid, curve, obs, shot_rows) -> None:
    """Panel (a): what the method was asked, and the line the column uses."""
    lk = problem.light_key
    x_grid = spec.to_light_key(grid["x1"].to_numpy(), lk)
    ax.plot(x_grid, grid["T_K"].to_numpy(), ".", ms=2.5, color="#c4c4c4",
            alpha=0.9, zorder=2, label="Query grid, 51 $x$ $\\times$ 11 $T$")
    finite = np.isfinite(curve.T_K)
    ax.plot(spec.to_light_key(curve.x1[finite], lk), curve.T_K[finite], "-",
            lw=2.4, color=figures._color(DEMO_METHOD), zorder=5,
            label=f"Bubble temperature, from "
                  f"{figures.method_label(DEMO_METHOD)}")
    ax.plot(spec.to_light_key(obs["x1"], lk), obs["T_K"], "o", ms=5.0,
            mfc="none", mew=1.3, color="#444444", zorder=4, label="Measured")
    if shot_rows.size:
        ax.plot(spec.to_light_key(obs["x1"][shot_rows], lk),
                obs["T_K"][shot_rows], "o", ms=12.0, mfc="none", mew=2.4,
                color=SHOT_COLOUR, zorder=6, label="$k$ points given")
    tb1 = bubble.pure_boiling_point(record["cas1"], record["P_Pa"])
    tb2 = bubble.pure_boiling_point(record["cas2"], record["P_Pa"])
    for value, side in ((tb1, 1), (tb2, 2)):
        ax.axhline(value, ls=":", lw=1.1, color="#888888", zorder=1)
        ax.text(0.015 if side == lk else 0.985, value + 0.6,
                f"$T_{{b}}$ {compound_label(record[f'comp{side}_name'])}",
                ha="left" if side == lk else "right", va="bottom",
                fontsize=TYPE["note"], color="#777777")
    ax.set_ylabel("$T$ / K", fontsize=TYPE["axis"])


def _panel_xy(ax, problem, curve, obs, shot_rows) -> None:
    """Panel (b): the same line read in vapour composition."""
    lk = problem.light_key
    grid = np.linspace(0.0, 1.0, 400)
    y1_lk = spec.light_key_curve(curve.y1_of, lk)
    ax.plot([0, 1], [0, 1], "-", lw=1.1, color="#bbbbbb", zorder=2)
    ax.plot(grid, y1_lk(grid), "-", lw=2.4, color=figures._color(DEMO_METHOD),
            zorder=5)
    ax.plot(spec.to_light_key(obs["x1"], lk), spec.to_light_key(obs["y1"], lk),
            "o", ms=5.0, mfc="none", mew=1.3, color="#444444", zorder=4)
    if shot_rows.size:
        ax.plot(spec.to_light_key(obs["x1"][shot_rows], lk),
                spec.to_light_key(obs["y1"][shot_rows], lk), "o", ms=12.0,
                mfc="none", mew=2.4, color=SHOT_COLOUR, zorder=6)
    ax.set_ylabel("$y$", fontsize=TYPE["axis"])
    ax.set_ylim(0, 1)


def _panel_construction(ax, problem, curve, design, steps,
                        feed_stage) -> None:
    """Panel (c): the construction, and the numbers taken off it."""
    lk = problem.light_key
    y1_lk = spec.light_key_curve(curve.y1_of, lk)
    grid = np.linspace(0.0, 1.0, 400)
    ax.plot([0, 1], [0, 1], "-", lw=1.1, color="#bbbbbb", zorder=2)
    ax.plot(grid, y1_lk(grid), "-", lw=2.4, color=figures._color(DEMO_METHOD),
            zorder=4)

    # The q-line is vertical for a saturated-liquid feed, so the pinch it
    # fixes is the curve read at the feed composition.
    y_star = float(np.asarray(y1_lk(np.array([problem.z_feed])))[0])
    ax.plot([problem.z_feed, problem.z_feed], [problem.z_feed, y_star], "--",
            lw=1.4, color="#555555", zorder=5,
            label="$q$-line at $z_F$ (saturated liquid)")
    ax.plot([problem.z_feed], [y_star], "o", ms=7.0, color="#555555", zorder=7)
    # Labelled from the empty wedge below the diagonal: everything above it
    # is curve, staircase or operating line.
    ax.annotate("$y^{*}$, the curve read\nat the feed",
                xy=(problem.z_feed, y_star), xytext=(0.70, 0.40),
                arrowprops={"arrowstyle": "->", "color": "#555555",
                            "lw": 1.2, "shrinkB": 5},
                fontsize=TYPE["note"], color="#555555", linespacing=1.3)
    # The minimum-reflux line: through the distillate point and that pinch.
    ax.plot([problem.z_feed, problem.x_distillate],
            [y_star, problem.x_distillate], ":", lw=1.8, color=LINE_COLOUR,
            zorder=5, label="Minimum reflux, $R_{min}$")

    rectifying, stripping = _operating_lines(design, problem)
    upper = np.linspace(problem.z_feed, problem.x_distillate, 50)
    lower = np.linspace(problem.x_bottoms, problem.z_feed, 50)
    ax.plot(upper, rectifying(upper), "-", lw=1.8, color=LINE_COLOUR, zorder=6,
            label="Operating lines at $R$ = 1.5 $R_{min}$")
    ax.plot(lower, stripping(lower), "-", lw=1.8, color=LINE_COLOUR, zorder=6)

    for index, step in enumerate(steps):
        ax.plot([step["x_from"], step["x_stage"]], [step["y_in"]] * 2, "-",
                lw=1.2, color=STEP_COLOUR, zorder=7,
                label="Staircase, one step = one stage" if index == 0 else None)
        if not step["reached_bottoms"]:
            ax.plot([step["x_stage"]] * 2, [step["y_in"], step["y_out"]], "-",
                    lw=1.2, color=STEP_COLOUR, zorder=7)
    crossing = steps[feed_stage - 1]
    ax.plot([crossing["x_stage"]], [crossing["y_in"]], "o", ms=9.0,
            mfc="#ffffff", mew=2.0, color=STEP_COLOUR, zorder=8)
    ax.annotate(f"feed stage {feed_stage}",
                xy=(crossing["x_stage"], crossing["y_in"]),
                xytext=(crossing["x_stage"] + 0.10, crossing["y_in"] - 0.16),
                arrowprops={"arrowstyle": "->", "color": STEP_COLOUR,
                            "lw": 1.2, "shrinkB": 4},
                fontsize=TYPE["note"], color=STEP_COLOUR)

    for value, label, align in ((problem.x_bottoms, "$x_B$", "left"),
                                (problem.z_feed, "$z_F$", "center"),
                                (problem.x_distillate, "$x_D$", "right")):
        ax.plot([value], [value], "o", ms=6.0, color=LINE_COLOUR, zorder=8)
        ax.text(value, -0.045, label, ha=align, va="top",
                fontsize=TYPE["note"], color=LINE_COLOUR)

    # What the construction produced, above the curve where nothing is
    # drawn. The reference design's own numbers are deliberately not here:
    # this panel shows how a design is obtained and F5 shows how it compares,
    # and the comparison is in the sidecar either way.
    lines = [
        f"$R_{{min}}$ = {design.r_min:.3f}",
        f"$R$ = 1.5 $R_{{min}}$ = {design.reflux:.3f}",
        f"Stages = {design.n_stages}",
        f"Feed stage = {design.feed_stage}",
    ]
    ax.text(0.035, 0.975, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=TYPE["note"], color="#222222",
            linespacing=1.5,
            bbox={"boxstyle": "round,pad=0.40", "fc": "#ffffff",
                  "ec": "#cccccc", "lw": 1.0, "alpha": 0.94})
    ax.set_ylabel("$y$", fontsize=TYPE["axis"])
    ax.set_ylim(0, 1)


def figure(record: dict, problem: spec.SeparationSpec, grid: pd.DataFrame,
           curve, design, steps: list[dict], feed_stage: int, obs: dict,
           shot_rows: np.ndarray, *, stem: str):
    """Three panels, one box size, and no title: which mixture, at what
    pressure and with how many measurements belongs in the caption of
    whatever document the figure lands in (user, 2026-12-13), the same rule
    the process demonstrations already follow."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
    _panel_grid(axes[0], record, problem, grid, curve, obs, shot_rows)
    _panel_xy(axes[1], problem, curve, obs, shot_rows)
    _panel_construction(axes[2], problem, curve, design, steps, feed_stage)

    titles = ("Grid, and the bubble line",
              "Isobaric $x$-$y$ curve",
              "McCabe-Thiele construction")
    name_lk = compound_label(record[f"comp{problem.light_key}_name"])
    for index, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.set_title(f"{panel_tag(index)}  {title}", fontsize=TYPE["panel"],
                     pad=12)
        ax.set_xlabel(f"$x$   (Light key: {name_lk})", fontsize=TYPE["axis"])
        ax.set_xlim(0, 1)
        ax.set_box_aspect(1.0)
        ax.grid(alpha=0.2, lw=0.5)
    handles, labels = [], []
    for ax in (axes[0], axes[2]):
        got, names = ax.get_legend_handles_labels()
        handles.extend(got)
        labels.extend(names)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=TYPE["legend"], bbox_to_anchor=(0.5, -0.14))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"mccabe_construction_{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4",
                        help="step 4's run, whose saved grids are re-solved")
    parser.add_argument("--only", default=DEMO_PATTERN)
    parser.add_argument("--method", default=DEMO_METHOD)
    parser.add_argument("--path", default=DEMO_PATH)
    parser.add_argument("--k", type=int, default=DEMO_K)
    parser.add_argument("--placement", default=DEMO_PLACEMENT)
    args = parser.parse_args()

    selection, reference = _records()
    sid = _match(selection, args.only)
    record = {**selection[sid], **reference[sid]}
    problem = spec.separation_spec(
        light_key=int(record["light_key"]),
        x_azeotrope_comp1=record["x_azeotrope_comp1"],
    )
    if not problem.feasible:
        raise SystemExit(f"the spec for this mixture is {problem.reason}")

    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{args.run}.csv")
    seed, draw = typical_draw(designs, sid, method=args.method,
                              path=args.path, k=args.k,
                              placement=args.placement)

    grids = pd.read_parquet(
        RESULT_ROOT / args.run / f"grids_{args.method}.parquet")
    grid = grids[grids["system_id"].eq(sid)
                 & grids["placement"].eq(args.placement)
                 & grids["k"].eq(args.k) & grids["seed"].eq(seed)
                 & grids["draw"].eq(draw)]
    if grid.empty:
        raise SystemExit(f"no saved grid for {args.method} at this cell")
    expected = task.DEFAULT_N_X * task.DEFAULT_N_T
    drawn_grid = grid[grid["ordering"].eq("base")]
    if len(drawn_grid) != expected:
        raise SystemExit(f"the grid has {len(drawn_grid)} points, not "
                         f"{task.DEFAULT_N_X} x {task.DEFAULT_N_T}")

    solved = curve_tools.predicted_curve(
        grids[grids["system_id"].eq(sid)
              & grids["placement"].eq(args.placement)],
        record, problem, method=args.method, k=args.k, seed=seed, draw=draw,
    )
    if solved is None:
        raise SystemExit("the scorer's route returned no curve for this cell")
    curve, design, _gamma = solved
    if not design.feasible:
        raise SystemExit(f"the drawn design is infeasible: {design.reason}")
    scored = check_against_table(design, designs, sid, method=args.method,
                                 path=args.path, k=args.k,
                                 placement=args.placement, seed=seed,
                                 draw=draw)

    y1_lk = spec.light_key_curve(curve.y1_of, problem.light_key)
    steps = staircase(y1_lk, design, problem)
    feed_stage = check_staircase(steps, design)

    base = d1.load()
    base = base[~base["system_id"].str.endswith("_swapped")]
    obs = curve_tools.series_of(base, sid)
    shot_log = pd.read_csv(RESULT_ROOT / args.run / "shots.csv")
    shots = curve_tools.shot_compositions(
        shot_log[shot_log["system_id"] == sid], k=args.k,
        placement=args.placement, seed=seed, draw=draw)
    shot_rows = curve_tools.shot_rows_for(obs, shots)

    stem = (f"{record['comp1_name']}_{record['comp2_name']}"
            f"_k{args.k}_{args.placement}").replace(" ", "-")
    path = figure(record, problem, drawn_grid, curve, design, steps,
                  feed_stage, obs, shot_rows, stem=stem)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    side = pd.DataFrame([{
        "system_id": sid,
        "comp1_name": record["comp1_name"],
        "comp2_name": record["comp2_name"],
        "P_Pa": record["P_Pa"],
        "light_key": problem.light_key,
        "method": args.method,
        "path": args.path,
        "k": args.k,
        "placement": args.placement,
        "seed": seed,
        "draw": draw,
        "n_measured": int(obs["x1"].size),
        "n_shots": int(shot_rows.size),
        "z_feed": problem.z_feed,
        "x_bottoms": problem.x_bottoms,
        "x_distillate": problem.x_distillate,
        "reflux_factor": problem.reflux_factor,
        "y_star": float(np.asarray(y1_lk(np.array([problem.z_feed])))[0]),
        "r_min": design.r_min,
        "r_min_tangent": design.r_min_tangent,
        "tangent_pinched": design.tangent_pinched,
        "reflux": design.reflux,
        "n_stages": design.n_stages,
        "n_equilibrium_steps": design.n_equilibrium_steps,
        "n_stages_fractional": design.n_stages_fractional,
        "feed_stage": design.feed_stage,
        "n_curve_failed": curve.n_failed,
        "ref_r_min": record["ref_r_min"],
        "boot_r_min_sd": record["boot_r_min_sd"],
        "ref_n_stages": record["ref_n_stages"],
        "ref_feed_stage": record["ref_feed_stage"],
        "rel_r_min": scored["rel_r_min"],
        "figure": path.name,
    }])
    side_path = TABLE_DIR / f"mccabe_construction_{stem}.csv"
    side.to_csv(side_path, index=False)
    stage_path = TABLE_DIR / f"mccabe_construction_{stem}_stages.csv"
    pd.DataFrame(steps).to_csv(stage_path, index=False)

    print(f"{mixture_label(record['comp1_name'], record['comp2_name'])}"
          f"  {args.method}  k = {args.k}  seed {seed} draw {draw}")
    print(f"  R_min {design.r_min:.4f} (reference {record['ref_r_min']:.4f}), "
          f"{design.n_stages} stages, feed stage {design.feed_stage}")
    print(f"  {path}\n  {side_path}\n  {stage_path}")


if __name__ == "__main__":
    main()
