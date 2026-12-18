"""One mixture, one condition, end to end: what actually happens, in six panels.

    PYTHONPATH=src python experiments/report_process_chain.py --tag process_quick5

    measure k points -> predict the curve -> design the column -> run it

The aggregate tables in `report_process_viability.py` reduce every curve to
one number before they are written, so they cannot say *what* a method got
wrong about a mixture. This draws the chain point by point, one figure per
system, so a reader can see where a reflux error comes from and what it does
to the column that gets built.

Reads the saved grids, `s4_designs_<run>.csv` and `mesh_methods_<tag>.csv`,
and calls no model and no simulator: the curves are re-solved from the saved
`ln gamma` grids by the scorer's own route
(:mod:`thermotfm.process.curves`), and panel 2's ``R_min`` is checked against
the scored table before the figure is written.

**The repeat drawn is a typical one, not the best one** -- the draw whose
TabICL error is closest to its own median over the cell. The other repeats
are all in panels 3 to 5 as points, so the reader can see the one that was
singled out inside the distribution it came from.

**Both standards are drawn.** Panel 4 shades the band the reference design is
resolvable to and panel 5 the same band carried into duty, so "this design
works" and "this design is indistinguishable from one built on the right
answer" can be told apart on the page.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import yaml

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d1_thermoml as d1
from thermotfm.process import bubble, curves as curve_tools, reference, spec
from thermotfm.reports import figures
from thermotfm.reports.figures import compound_label, mixture_label

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
#: Output lives in its own `demo/` subdirectory (user, 2026-12-02): eight
#: mixtures at two rungs is sixteen figures, and mixed in with the
#: aggregate plots they bury them.
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process" / "demo"
#: Read from the flat directory, write to `demo/`.
OUT_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process" / "demo"
RESULT_ROOT = REPO_ROOT / "results" / "process"
CONFIG_DIR = REPO_ROOT / "configs" / "eval"

#: Type sizes, set for a printed page (user, 2026-12-02), a step above the
#: repository default as `figures.DEMO_TYPE` already prescribes for the
#: curve demonstrations: a reader of this figure is looking at one mixture
#: and wants to know which mixture, at what condition, with how many
#: measurements, and those carry more of the reading than they do on an
#: aggregate plot.
#:
#: **The explanatory notes under each panel are gone.** They belong in the
#: caption of whatever document the figure lands in, not inside the axes,
#: where they cost the space the data needs and cannot be edited by the
#: person writing the caption.
#: Derived from the one scale in `figures.TYPE` (user, 2026-12-05); the
#: two names this module uses and that one does not keep their meaning.
TYPE = dict(figures.TYPE, panel=figures.TYPE["title"], mono=13.5)

#: Same spellings the viability figure uses for its rows, so the two
#: figure families name a placement identically.
PLACEMENT_LABELS = {
    "spread": "Spread",
    "onesided_low": "One-sided low",
    "onesided_high": "One-sided high",
}
SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d1.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d1_reference.json"

#: Where the purity resolution comes from: the reference designs' own median
#: absolute shortfall when simulated. Read from the committed whole-set
#: profile rather than written here, for the same reason the viability report
#: reads it -- a five-system run would estimate it from five.
PROFILE_PATH = TABLE_DIR / "mesh_profile.csv"


def purity_resolution() -> float:
    profile = pd.read_csv(PROFILE_PATH).set_index("quantity")["value"]
    return float(profile.loc["abs_shortfall_median"])

#: The released model these figures demonstrate on. **TabICL, and chosen
#: rather than inherited** (user, 2026-12-03). It was TabPFN since the
#: figure was first drawn, with no reason recorded anywhere -- and TabPFN
#: is the best of the four frozen models on every design metric at the rung
#: drawn here (reflux pass 0.317 against 0.281-0.295,
#: `process_viability_process_tiera.csv`), so an illustrative figure was
#: quietly showing the best case. Two reasons for TabICL: it sits in the
#: middle of the four, and it is what `report_consistency.py` and
#: `report_gibbs_duhem.py` already set as their own `DEMO_METHOD`, so the
#: paper's demonstrations are now one model's story rather than two.
DEMO_METHOD = "tabicl"

#: `(method, path, label)` for the three lines. `practice`/`nrtl_k` is NRTL
#: fitted to the k measurements; `unifac` reads none of them.
LINES = (
    (DEMO_METHOD, "tfm_direct", "TabICL"),
    ("practice", "nrtl_k", "NRTL fit (k points)"),
    ("unifac", "tfm_direct", "UNIFAC"),
)
COLOURS = {DEMO_METHOD: figures._color(DEMO_METHOD), "practice": "#111111",
           "unifac": figures._color("unifac")}
STYLES = {DEMO_METHOD: "-", "practice": "--", "unifac": "-."}
SHOT_COLOUR = "#1D7A5F"

#: The construction's own marks, kept off the method hues (user,
#: 2026-12-14). The spec diamond was the reference wine `#A03050`, a
#: neighbour of TabICL's red and UNIFAC's brown in the same panel; blue is
#: used by no method in this figure. `y*` is drawn neutral and
#: white-filled rather than in each method's colour: at the feed the
#: curves all but coincide, so a dot in a curve's own colour disappears
#: into it -- and a later curve drew straight over it.
SPEC_COLOUR = "#1F5FA9"
STAR_COLOUR = "#333333"

#: Short names for the category axes of panels (c)-(e). The panels are a
#: third of the figure's width and "NRTL fit (k points)" runs into its
#: neighbours there; the legend carries the full name.
SHORT_LABELS = {DEMO_METHOD: "TabICL", "practice": "NRTL fit",
                "unifac": "UNIFAC"}


def collect(run: str | None, tag: str, placement: str, k: int,
            patterns: str | None) -> tuple[list[dict], dict, float]:
    """Everything a chain figure needs, one entry per mixture.

    Split out of `main` so that the paper's own two-mixture figure reads the
    same inputs by the same route (user, 2026-12-03). A second loader would
    be a second chance to draw a curve the scorer did not score, which is
    the failure this script's `R_min` cross-check exists to catch.

    Returns ``(cases, config, purity resolution)``.
    """
    config = yaml.safe_load((CONFIG_DIR / f"{tag}.yaml").read_text())
    run = run or config.get("base_run", "process_s4")

    mesh = pd.read_csv(TABLE_DIR / f"mesh_methods_{tag}.csv")
    ref_mesh = pd.read_csv(TABLE_DIR / f"mesh_reference_{tag}.csv")
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{run}.csv")
    resolution = purity_resolution()

    # Read once; each figure filters it. The grids are the expensive input
    # and the first version re-read every parquet per system.
    grids_all = pd.concat(
        [pd.read_parquet(q) for q in
         sorted((RESULT_ROOT / run).glob("grids_*.parquet"))],
        ignore_index=True,
    )
    shot_log_all = pd.read_csv(RESULT_ROOT / run / "shots.csv")
    table = d1.load()
    base = table[~table["system_id"].str.endswith("_swapped")]
    selection = {r["system_id"]: r
                 for r in json.loads(SELECTION_PATH.read_text())["systems"]}
    ref_json = {d["system_id"]: d
                for d in json.loads(REFERENCE_PATH.read_text())["designs"]}

    wanted = ref_mesh
    if patterns is None and config.get("demo_systems"):
        # The frozen eight, so a bare invocation draws the set the log
        # names rather than all 33.
        patterns = ",".join(d["pattern"] for d in config["demo_systems"])
        print(f"  (no --only: drawing the {len(config['demo_systems'])} "
              "mixtures `demo_systems` names in the config)")
    if patterns:
        pats = [w.strip().lower() for w in patterns.split(",") if w.strip()]
        wanted = ref_mesh[ref_mesh.apply(
            lambda r: any(w in f"{r.comp1_name} {r.comp2_name}".lower()
                          for w in pats), axis=1)]
        unmatched = [w for w in pats if not wanted.apply(
            lambda r: w in f"{r.comp1_name} {r.comp2_name}".lower(),
            axis=1).any()] if len(wanted) else pats
        if unmatched:
            raise SystemExit(f"--only matched no system for: {unmatched}")
    print(f"  {len(wanted)} system(s) at {placement}, k = {k}")

    cases = []
    for _, ref in wanted.iterrows():
        sid = ref["system_id"]
        record = {**selection[sid], **ref_json[sid]}
        # **`x_azeotrope_comp1`, not `ref_x_azeotrope`.** The two are the
        # same azeotrope in different bases: the selection records it in
        # component-1 terms and the reference design in light-key terms,
        # and `separation_spec` converts, so feeding it the light-key value
        # converts twice. On `dimethyl carbonate + isopropanol` that put
        # the distillate spec at 0.3192 instead of 0.5808 -- and the
        # azeotrope line in panel 1 at 0.355 while the measured curve in
        # the same panel crosses zero at 0.645. Seven of the 33 Tier A
        # mixtures are azeotropic with component 2 as the light key and
        # were drawn wrong; the rest were unaffected because the two bases
        # agree when the light key is component 1.
        problem = spec.separation_spec(
            light_key=int(record["light_key"]),
            x_azeotrope_comp1=record["x_azeotrope_comp1"],
        )
        obs = curve_tools.series_of(base, sid)
        # Built in component-1 terms and flipped where it is used: the
        # reference fit is defined on the measured ordering and the light-key
        # flip belongs downstream of it.
        xy_ref = reference.fit_reference(obs["x1"], obs["y1"], obs["T_K"])

        cell = mesh[
            mesh["system_id"].eq(sid) & mesh["placement"].eq(placement)
            & mesh["k"].eq(k)
        ].merge(
            designs[["system_id", "method", "path", "k", "placement", "seed",
                     "draw", "rel_r_min"]],
            on=["system_id", "method", "path", "k", "placement", "seed",
                "draw"],
            how="left",
        )
        pairs = {(m, p) for m, p, _ in LINES}
        cell = cell[[(m, p) in pairs
                     for m, p in zip(cell["method"], cell["path"],
                                     strict=True)]]
        # The spec the figure constructs must be the one step 5 simulated.
        # The bug above was invisible for weeks because every panel that
        # reads the spec from a table was right while the one that rebuilt
        # it was wrong.
        if len(cell) and "x_distillate_spec" in cell:
            recorded = float(cell["x_distillate_spec"].iloc[0])
            if abs(recorded - problem.x_distillate) > 1e-9:
                raise SystemExit(
                    f"{record['comp1_name']} + {record['comp2_name']}: this "
                    f"script builds a distillate spec of "
                    f"{problem.x_distillate:.4f} where step 5 simulated "
                    f"{recorded:.4f}. The figure would not be describing the "
                    "designs it draws."
                )
        if cell.empty or not (cell["method"] == DEMO_METHOD).any():
            print(f"  (nothing to draw for {record['comp1_name']} + "
                  f"{record['comp2_name']})")
            continue

        # **A typical repeat, not the best one.** The draw whose TabICL error
        # is closest to its own median over the cell, so the curves drawn are
        # the ones a reader would most often get rather than ones that
        # flatter. The other repeats stay visible as points in panels 3-5.
        tp = cell[cell["method"].eq(DEMO_METHOD)]
        target = tp["rel_r_min"].median()
        pick = tp.iloc[(tp["rel_r_min"] - target).abs().argsort().iloc[0]]
        seed, draw = int(pick["seed"]), int(pick["draw"])

        shots = curve_tools.shot_compositions(
            shot_log_all[shot_log_all["system_id"] == sid], k=k,
            placement=placement, seed=seed, draw=draw,
        )
        shot_rows = curve_tools.shot_rows_for(obs, shots)

        grids = grids_all[grids_all["system_id"].eq(sid)
                          & grids_all["placement"].eq(placement)]
        curves: dict[str, object] = {}
        for method, _path, _label in LINES:
            if method == "practice":
                if shot_rows.size:
                    curves[method] = curve_tools.nrtl_k_curve(
                        obs, shot_rows, record)
                continue
            got = curve_tools.predicted_curve(
                grids, record, problem, method=method, k=k, seed=seed,
                draw=draw)
            if got is not None:
                curves[method] = got[0]

        cases.append({
            "sid": sid, "record": record, "problem": problem, "obs": obs,
            "xy_ref": xy_ref, "shot_rows": shot_rows, "curves": curves,
            "cell": cell, "ref": ref, "seed": seed, "draw": draw,
            "designs": designs, "group": _group_of(config, record),
        })
    return cases, config, resolution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None,
                        help="step 4's run name; the config's `base_run` "
                             "unless given")
    parser.add_argument("--tag", default="process_quick5",
                        help="the step 5 run, and the config of the same name "
                             "that names its systems")
    parser.add_argument("--placement", default="spread")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--only", default=None,
                        help="draw only systems whose names contain one of "
                             "these comma-separated patterns; every system "
                             "in the config otherwise")
    args = parser.parse_args()

    cases, config, resolution = collect(
        args.run, args.tag, args.placement, args.k, args.only)
    args.run = args.run or config.get("base_run", "process_s4")
    drawn = 0
    for case in cases:
        _figure(args, case["record"], case["problem"], case["obs"],
                case["xy_ref"], case["shot_rows"], case["curves"],
                case["cell"], case["ref"], case["seed"], case["draw"],
                case["designs"], case["sid"], resolution,
                group=case["group"])
        drawn += 1
    print(f"\n  {drawn} figure(s) written")


def _group_of(config: dict, record: dict) -> str:
    """`works` or `fails` for a mixture the config names, else empty.

    The name a figure is saved under should answer the first question a
    reader has of it, and here that is which half of the demonstration
    set it belongs to. A mixture drawn with an explicit `--only` that the
    config does not list gets no prefix rather than a guessed one.
    """
    haystack = f"{record['comp1_name']} {record['comp2_name']}".lower()
    for entry in config.get("demo_systems", []):
        if str(entry["pattern"]).lower() in haystack:
            return str(entry.get("group", ""))
    return ""


def _summarise(cell, order, ref, ref_duty: float,
               resolution: float) -> pd.DataFrame:
    """The per-method medians the figure used to print on itself.

    Written beside the figure as a `.csv` so the caption has a committed
    source. Every column is a median over the cell's repeats, and
    `n_designs` says how many that is.
    """
    rows = []
    for method in order:
        g = cell[cell["method"].eq(method)]
        if g.empty:
            rows.append({"method": method, "n_designs": 0})
            continue
        rows.append({
            "method": method,
            "n_designs": int(len(g)),
            "r_min": float(g["r_min"].median()),
            "rel_r_min": float(g["rel_r_min"].median()),
            "x_distillate_reached": float(g["x_distillate_reached"].median()),
            "x_distillate_span": float(g["x_distillate_reached"].max()
                                       - g["x_distillate_reached"].min()),
            "reboiler_duty": float(g["reboiler_duty"].median()),
            "duty_ratio": float(g["reboiler_duty"].median() / ref_duty),
            "duty_span": float(g["reboiler_duty"].max()
                               - g["reboiler_duty"].min()),
        })
    out = pd.DataFrame(rows)
    out["reference_r_min"] = float(ref["ref_r_min"])
    out["reference_x_distillate_reached"] = float(ref["x_distillate_reached"])
    out["reference_reboiler_duty"] = ref_duty
    out["purity_resolution"] = resolution
    return out


def _emptiest_corner(points, *, width: float = 0.58, height: float = 0.42):
    """Which corner of a unit-square panel the curves leave free.

    No corner is safe on every mixture. The equilibrium curve lies above
    the diagonal on a zeotropic pair, so the lower right is clear there --
    but an azeotropic pair crosses the diagonal and the curve runs through
    exactly that corner past the azeotrope. The diagonal itself occupies
    the other two. So the corner is measured rather than chosen: count the
    drawn points that would fall under a box at each corner and take the
    emptiest, breaking ties toward the lower right.

    `points` is an (N, 2) array in data coordinates on [0, 1]^2.
    """
    anchors = [(0.98, 0.02, "right", "bottom"), (0.02, 0.98, "left", "top"),
               (0.98, 0.98, "right", "top"), (0.02, 0.02, "left", "bottom")]
    xy = np.asarray(points, dtype=float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    best, fewest = anchors[0], None
    for ax_x, ax_y, ha, va in anchors:
        lo_x = ax_x - width if ha == "right" else ax_x
        lo_y = ax_y - height if va == "top" else ax_y
        inside = ((xy[:, 0] >= lo_x) & (xy[:, 0] <= lo_x + width)
                  & (xy[:, 1] >= lo_y) & (xy[:, 1] <= lo_y + height)).sum()
        if fewest is None or inside < fewest:
            best, fewest = (ax_x, ax_y, ha, va), int(inside)
    return best


def _no_design(ax, position: int, *, horizontal: bool = False) -> None:
    """Mark a method's empty slot rather than leaving the reader to infer it."""
    xy = (0.02, position) if horizontal else (position, 0.02)
    ax.annotate("N/A", xy=xy,
                xycoords=("axes fraction", "data") if horizontal
                else ("data", "axes fraction"),
                ha="left" if horizontal else "center", va="center",
                fontsize=TYPE["note"], style="italic", color="#999999")


def _r_min_from_table(designs, sid, method, path, k, placement, seed, draw):
    row = designs[
        designs["system_id"].eq(sid) & designs["method"].eq(method)
        & designs["path"].eq(path) & designs["k"].eq(k)
        & designs["placement"].eq(placement) & designs["seed"].eq(seed)
        & designs["draw"].eq(draw)
    ]
    return float(row["r_min"].iloc[0]) if len(row) else float("nan")


def _figure(args, record, problem, obs, xy_ref, shot_rows, curves, cell, ref,
            seed, draw, designs, sid, resolution: float,
            group: str = "") -> None:
    lk = problem.light_key
    name_lk = record[f"comp{lk}_name"]
    inner = np.linspace(0.0, 1.0, 401)[1:-1]

    # Two wide panels over three: what was predicted and how it was
    # designed on top, what came out of the column below. A uniform 2x3
    # grid gave the two curve panels the same width as a three-category
    # strip plot, and they carry far more.
    fig = plt.figure(figsize=(15.0, 9.0))
    grid = fig.add_gridspec(2, 6, height_ratios=(1.15, 1.0))
    axes = {
        "a": fig.add_subplot(grid[0, 0:3]), "b": fig.add_subplot(grid[0, 3:6]),
        "c": fig.add_subplot(grid[1, 0:2]), "d": fig.add_subplot(grid[1, 2:4]),
        "e": fig.add_subplot(grid[1, 4:6]),
    }
    fig.suptitle(
        f"{mixture_label(record['comp1_name'], record['comp2_name'])}   "
        f"{record['P_Pa'] / 1000:.1f} kPa   "
        f"{PLACEMENT_LABELS.get(args.placement, args.placement)} placement, "
        f"k = {args.k}",
        fontsize=TYPE["title"], y=0.98,
    )

    # (1) the curve each method predicted ---------------------------------
    ax = axes["a"]
    x_obs = spec.to_light_key(obs["x1"], lk)
    y_obs = spec.to_light_key(obs["y1"], lk)
    ax.plot(x_obs, reference.ln_alpha_measured(x_obs, y_obs), "o", ms=5,
            mfc="none", mec="#111111", label="Measured")
    y_ref_lk = spec.light_key_curve(xy_ref.y1, lk)(inner)
    ax.plot(inner, reference.ln_alpha_measured(inner, y_ref_lk), "-",
            color="#111111", lw=2.4, label="Reference (measured)")
    for method, _path, label in LINES:
        curve = curves.get(method)
        if curve is None:
            continue
        y_lk = spec.light_key_curve(curve.y1_of, lk)(inner)
        ax.plot(inner, reference.ln_alpha_measured(inner, y_lk),
                STYLES[method], color=COLOURS[method], lw=1.9, label=label)
    if shot_rows.size:
        ax.plot(x_obs[shot_rows],
                reference.ln_alpha_measured(x_obs, y_obs)[shot_rows],
                "o", ms=9, mfc="none", mec=SHOT_COLOUR, mew=2.2, zorder=6,
                label=f"The {shot_rows.size} measurements given")
    ax.axhline(0.0, color="#999999", lw=1.0)
    if problem.x_azeotrope is not None:
        ax.axvline(problem.x_azeotrope, color="#A03050", lw=1.2, ls="--")
        ax.annotate("Azeotrope", xy=(problem.x_azeotrope, 0.0), xytext=(6, 8),
                    textcoords="offset points", fontsize=TYPE["note"], color="#A03050")
    ax.set_xlabel(f"$x$   (Light key: {name_lk})", fontsize=TYPE["axis"])
    ax.set_ylabel(r"$\ln\alpha_{12}$   (Ease of the split)", fontsize=TYPE["axis"])
    ax.set_title("(a)", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25)

    # (2) the design that came out ----------------------------------------
    ax = axes["b"]
    x_d = problem.x_distillate
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    ax.plot(inner, spec.light_key_curve(xy_ref.y1, lk)(inner), "-",
            color="#111111", lw=2.4)
    # The feed is a saturated liquid, so the q-line is vertical at z_F.
    ax.axvline(problem.z_feed, color="#555555", lw=1.0, ls=(0, (4, 3)))
    ax.annotate("q-line", xy=(problem.z_feed, 0.02),
                xytext=(5, 0), textcoords="offset points",
                fontsize=TYPE["note"], color="#555555", va="bottom")

    # **The McCabe-Thiele construction, drawn rather than asserted.**
    # The rectifying operating line runs from (x_D, x_D) through the pinch
    # point where the q-line meets the equilibrium curve. At minimum reflux
    # that line is y = [R/(R+1)] x + x_D/(R+1), so the reflux is read off
    # the **intercept**: R_min = x_D / b - 1.
    #
    # The box used to say "R_min = slope of the dotted line", which is
    # false -- the slope is R/(R+1). On styrene + ethylbenzene it reads
    # 0.79 against an R_min of 3.715.
    def _draw_construction(y_lk_of, colour, *, style=":", lw=1.3,
                           marker=True):
        y_star = float(np.asarray(y_lk_of(np.array([problem.z_feed])))[0])
        # Two points fix the line; extend it back to the y axis so the
        # intercept it is read from is on the page.
        if abs(x_d - problem.z_feed) > 1e-12:
            slope = (x_d - y_star) / (x_d - problem.z_feed)
            b = x_d - slope * x_d
            # `linestyle=`, not a positional format string: the
            # reference's dash pattern is a `(offset, (on, off))` tuple,
            # which `plot` cannot parse as a format.
            ax.plot([0.0, x_d], [b, x_d], linestyle=style, color=colour,
                    lw=lw)
            if marker:
                ax.plot([0.0], [b], "o", ms=6, color=colour,
                        clip_on=False, zorder=7)
        else:
            b = np.nan
        if marker:
            ax.plot([problem.z_feed], [y_star], "o", ms=6, color=colour)
        return b

    checked: list[tuple[str, float, float]] = []
    designed = set(cell["method"])
    for method, path, label in LINES:
        curve = curves.get(method)
        if curve is None:
            continue
        y_lk_of = spec.light_key_curve(curve.y1_of, lk)
        ax.plot(inner, y_lk_of(inner), STYLES[method], color=COLOURS[method],
                lw=1.9)
        # **The curve is drawn, the construction only if there is a
        # design.** A method whose azeotrope falls inside the required
        # span has no feasible minimum reflux, and drawing an operating
        # line for it contradicts the "no design" its slot carries in
        # (c)-(e). What its failure looks like is already on this panel:
        # the curve crosses the diagonal between x_B and x_D.
        if method not in designed:
            continue
        b = _draw_construction(y_lk_of, COLOURS[method])
        # The line drawn must be the line that produced the scored number.
        scored = _r_min_from_table(designs, sid, method, path, args.k,
                                   args.placement, seed, draw)
        if np.isfinite(b) and b > 0 and np.isfinite(scored):
            checked.append((label, x_d / b - 1.0, scored))

    # The reference's own construction, annotated: it is the one the text
    # box's formula is demonstrated on.
    b_ref = _draw_construction(spec.light_key_curve(xy_ref.y1, lk), "#A03050",
                               style=(0, (5, 2)), lw=1.6)
    ax.plot([x_d], [x_d], "D", ms=7, color="#A03050", zorder=6)
    ax.annotate(r"$(x_D, x_D)$", xy=(x_d, x_d), xytext=(-62, -16),
                textcoords="offset points", fontsize=TYPE["note"],
                color="#A03050")
    ref_r = float(ref["ref_r_min"])
    if np.isfinite(b_ref):
        ax.annotate(f"$b$ = {b_ref:.3f}", xy=(0.0, b_ref), xytext=(8, -14),
                    textcoords="offset points", fontsize=TYPE["note"],
                    color="#A03050")
    y_star_ref = float(np.asarray(
        spec.light_key_curve(xy_ref.y1, lk)(np.array([problem.z_feed])))[0])
    # Above-left. The `(x_D, x_D)` label sits below-left of its marker,
    # and on a mixture whose distillate spec is close to the feed -- an
    # azeotropic one, where x_D is 0.9 of the azeotrope -- the two markers
    # are neighbours and the labels collide below them.
    ax.annotate("pinch", xy=(problem.z_feed, y_star_ref), xytext=(-18, 12),
                textcoords="offset points", fontsize=TYPE["note"],
                ha="right", color="#A03050")
    # **Every line drawn must be the line that produced the scored
    # number.** Otherwise the panel illustrates a different calculation
    # from the one the rest of the figure reports. The construction and the
    # table part company legitimately on a tangent pinch, where the binding
    # contact is not at the feed composition, so this warns and names the
    # case rather than refusing.
    if np.isfinite(b_ref) and b_ref > 0:
        checked.append(("Reference", x_d / b_ref - 1.0, ref_r))
    tangent = bool(ref.get("tangent_pinched", False))
    for label, from_plot, scored in checked:
        if abs(from_plot - scored) > 0.02 * max(abs(scored), 1e-6):
            print(f"  ({record['comp1_name']} + {record['comp2_name']}, "
                  f"{label}: the drawn construction gives R_min "
                  f"{from_plot:.3f} against the scored {scored:.3f}"
                  + ("; tangent pinch, so the binding contact is not at the "
                     "feed" if tangent else "") + ")")

    # **Only the construction, not the numbers.** This box used to repeat
    # every method's `R_min`, which panel 6 already lists -- and at four
    # lines of monospace it covered a third of the panel, on a quantity
    # whose whole point is the shape of a curve. Two short lines fit in a
    # corner on any mixture; the per-method values are read off panel 6.
    text = r"$R_{min} = x_D\,/\,b - 1$"
    drawn = [np.column_stack([inner, np.asarray(
        spec.light_key_curve(xy_ref.y1, lk)(inner), dtype=float)]),
        np.column_stack([inner, inner])]
    for method in curves:
        drawn.append(np.column_stack([inner, np.asarray(
            spec.light_key_curve(curves[method].y1_of, lk)(inner),
            dtype=float)]))
    box_x, box_y, box_ha, box_va = _emptiest_corner(
        np.vstack(drawn), width=0.34, height=0.12)
    ax.text(box_x, box_y, text, transform=ax.transAxes,
            fontsize=TYPE["note"], ha=box_ha, va=box_va,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "pad": 4.0})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"$x$   (Light key: {name_lk})", fontsize=TYPE["axis"])
    ax.set_ylabel("$y$", fontsize=TYPE["axis"])
    ax.set_title("(b)", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25)

    # (3) the column each design specifies, over every repeat --------------
    ax = axes["c"]
    # **Methods on x, the quantity on y, exactly as panels 4 and 5 do**
    # (user, 2026-12-02). This panel was drawn the other way round -- a
    # horizontal strip per method -- and a reader stepping 3 -> 4 -> 5 had
    # to re-orient between the first and the second.
    # **Every method keeps its slot, even one that produced nothing**
    # (user, 2026-12-02). Dropping an absent method from the axis deletes
    # the information with it: on `dimethyl carbonate + isopropanol`
    # UNIFAC simply vanished from panels 3-5, where what actually happened
    # is that it put an azeotrope inside the required span and designed no
    # column at all. An empty slot, labelled, says that.
    order = [m for m, _p, _l in LINES]
    reference_reflux = 1.5 * ref_r
    boot_sd = float(record.get("boot_r_min_sd", float("nan")))
    if np.isfinite(boot_sd):
        # The reference's own spread, carried into the reflux the design
        # specifies -- the same band panels 4 and 5 shade, in this unit.
        ax.axhspan(reference_reflux - 1.5 * boot_sd,
                   reference_reflux + 1.5 * boot_sd,
                   color="#999999", alpha=0.13, zorder=0)
    for col_, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        if g.empty:
            _no_design(ax, col_)
            continue
        ax.scatter(col_ + np.linspace(-0.18, 0.18, len(g)), g["reflux"], s=40,
                   color=COLOURS[method], alpha=0.75, edgecolor="white",
                   linewidth=0.5)
        ax.scatter([col_], [g["reflux"].median()], marker="_", s=520,
                   linewidth=2.4, color=COLOURS[method])
    ax.axhline(reference_reflux, color="#A03050", lw=1.4, ls="--")
    ax.annotate("reference",
                xy=(0.02, reference_reflux),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=TYPE["note"], color="#A03050")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Reflux,  $R = 1.5\\,R_{min}$", fontsize=TYPE["axis"])
    n_repeats = int(cell.groupby("method").size().max())
    ax.set_title("(c)", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (4) what the built column reached ------------------------------------
    ax = axes["d"]
    spec_x = float(cell["x_distillate_spec"].iloc[0])
    ax.axhspan(spec_x - float(ref["distillate_shortfall"]) - resolution,
               spec_x - float(ref["distillate_shortfall"]) + resolution,
               color="#999999", alpha=0.13, zorder=0)
    for row, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        if g.empty:
            _no_design(ax, row)
            continue
        ax.scatter(row + np.linspace(-0.18, 0.18, len(g)),
                   g["x_distillate_reached"], s=40, color=COLOURS[method],
                   alpha=0.75, edgecolor="white", linewidth=0.5)
    ax.axhline(spec_x, color="#A03050", lw=1.4, ls="--")
    ax.annotate("spec", xy=(0.02, spec_x),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=TYPE["note"], color="#A03050")
    ax.axhline(spec_x - float(ref["distillate_shortfall"]), color="#111111",
               lw=1.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Purity reached,  $x_D$", fontsize=TYPE["axis"])
    ax.set_title("(d)", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (5) what it cost to run ----------------------------------------------
    ax = axes["e"]
    ref_duty = float(ref["reboiler_duty"]) if "reboiler_duty" in ref else float("nan")
    for row, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        if g.empty:
            _no_design(ax, row)
            continue
        ax.scatter(row + np.linspace(-0.18, 0.18, len(g)), g["reboiler_duty"],
                   s=40, color=COLOURS[method], alpha=0.75, edgecolor="white",
                   linewidth=0.5)
        ax.scatter([row], [g["reboiler_duty"].median()], marker="_", s=520,
                   linewidth=2.4, color=COLOURS[method])
    if np.isfinite(ref_duty):
        # The same standard panel 4 draws, in the other unit: the reference's
        # own bootstrap spread in `R_min`, carried through `V' = (R + 1) D`.
        # Without it panel 5 shows a scatter with no scale to read it on.
        boot_sd = float(record.get("boot_r_min_sd", float("nan")))
        ref_r_min = float(ref["ref_r_min"])
        if np.isfinite(boot_sd) and ref_r_min > 0:
            band = ref_duty * problem.reflux_factor * boot_sd / (
                problem.reflux_factor * ref_r_min + 1.0)
            ax.axhspan(ref_duty - band, ref_duty + band, color="#999999",
                       alpha=0.13, zorder=0)
            # Top-left, not bottom-left: the reference duty line is drawn
            # wherever the reference happens to sit, and on a mixture whose
            # designs all cost more than the reference it lands at the
            # bottom of the panel, on top of this note.
        ax.axhline(ref_duty, color="#A03050", lw=1.4, ls="--")
        ax.annotate("reference",
                    xy=(0.02, ref_duty), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", fontsize=TYPE["note"],
                    color="#A03050")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Reboiler duty,  kJ/mol feed", fontsize=TYPE["axis"])
    ax.set_title("(e)", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25, axis="y")

    # **The reading is not in the figure** (user, 2026-12-02). A
    # twenty-line monospace block occupied a sixth of the area and was
    # caption prose with numbers in it. The numbers go to
    # `*_summary.csv` beside the figure, so whoever writes the caption has
    # a source and nothing was lost.
    summary = _summarise(cell, order, ref, ref_duty, resolution)

    # One shared legend, from the only panel whose entries name everything.
    handles, labels = axes["a"].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.015),
               fontsize=TYPE["legend"], handlelength=2.2, columnspacing=1.6)

    fig.tight_layout(rect=(0, 0.035, 1, 0.95), w_pad=2.4, h_pad=3.0)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    # `<group>_<comp1>_<comp2>_<placement>_k<k>`. The run tag and the word
    # "chain" are already carried by the `demo/` directory the file lands
    # in, so repeating them in every name says nothing; `works` / `fails`
    # does, and it is the first thing a reader wants from the name.
    stem = "_".join(
        ([group] if group else [])
        + [record["comp1_name"], record["comp2_name"],
           args.placement, f"k{args.k}"]
    ).replace(" ", "-")
    out = FIGURE_DIR / f"{stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  figure -> {out.relative_to(REPO_ROOT)}")

    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sidecar = OUT_TABLE_DIR / f"{stem}.csv"
    cell.assign(drawn_seed=seed, drawn_draw=draw).to_csv(sidecar, index=False)
    summary.to_csv(OUT_TABLE_DIR / f"{stem}_summary.csv", index=False)
    print(f"  table  -> {sidecar.relative_to(REPO_ROOT)}"
          f"  (+ {stem}_summary.csv)")
    # One summary, written and printed. A second one computed here from
    # the same frame was a chance for the two to disagree.
    print(f"\n{record['comp1_name']} + {record['comp2_name']} -- "
          f"curves drawn at seed {seed}, draw {draw} "
          "(the repeat closest to TabICL's own median)")
    print(f"reference: R_min {ref_r:.4f}  stages {int(ref['ref_n_stages'])}  "
          f"x_D reached {spec_x - float(ref['distillate_shortfall']):.4f}  "
          f"duty {ref_duty:.2f} kJ/mol")
    show = ["method", "n_designs", "r_min", "rel_r_min",
            "x_distillate_reached", "reboiler_duty", "duty_ratio"]
    print(summary[[c for c in show if c in summary]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


#: The three outcome quantities, as `(key, label)`. Drawn on one axis in
#: units of the reference design's own resolution -- see
#: :func:`paper_chain_figure`.
PAPER_OUTCOMES = (
    ("reflux", "Reflux\n$R$"),
    ("purity", "Purity\n$x_D$"),
    ("duty", "Duty\n$Q$"),
)


def _paper_deviations(case: dict, resolution: float) -> pd.DataFrame:
    """Each design's three outcomes, in multiples of the reference's own band.

    **The compression that lets one panel replace three** (user,
    2026-12-03). Reflux error, distillate shortfall and reboiler duty are
    three quantities in three units, and the earlier figure gave each its
    own strip plot -- six small panels over two mixtures, each carrying one
    number per method. Divided by the half-width of the band the reference
    design is itself resolvable to, all three become the same dimensionless
    thing: **how many of the reference's own resolutions away this design
    landed**. One inside, and the design is indistinguishable from one built
    on the measured curve; past one, it is not.

    The three bands are exactly the ones `_figure` shades, not new ones:

    * reflux -- the reference's bootstrap spread over the measurement
      scatter, carried into the reflux the design specifies;
    * purity -- the mole fraction by which a constant-molar-overflow design
      misses its own spec when simulated (`purity_resolution`);
    * duty -- the same bootstrap spread carried through `V' = (R + 1) D`.
    """
    cell, ref, record = case["cell"], case["ref"], case["record"]
    problem = case["problem"]
    boot_sd = float(record.get("boot_r_min_sd", float("nan")))
    ref_r_min = float(ref["ref_r_min"])
    ref_duty = float(ref["reboiler_duty"]) if "reboiler_duty" in ref else float("nan")
    factor = problem.reflux_factor

    reflux_band = factor * boot_sd
    duty_band = (
        ref_duty * factor * boot_sd / (factor * ref_r_min + 1.0)
        if np.isfinite(ref_duty) and ref_r_min > 0 else float("nan")
    )
    spec_x = float(cell["x_distillate_spec"].iloc[0])
    purity_target = spec_x - float(ref["distillate_shortfall"])

    rows = []
    for _, r in cell.iterrows():
        rows.append({
            "system": mixture_label(record["comp1_name"],
                                    record["comp2_name"]),
            "method": r["method"], "seed": int(r["seed"]),
            "draw": int(r["draw"]),
            "reflux": (r["reflux"] - factor * ref_r_min) / reflux_band,
            "purity": (r["x_distillate_reached"] - purity_target) / resolution,
            "duty": (r["reboiler_duty"] - ref_duty) / duty_band,
            "reflux_band": reflux_band, "purity_band": resolution,
            "duty_band": duty_band,
        })
    return pd.DataFrame(rows)


def paper_selection_table(cases: list[dict], resolution: float, *,
                          placement: str = "spread", k: int = 1,
                          chosen: dict[str, str] | None = None
                          ) -> pd.DataFrame:
    """Every demonstration candidate, scored on the criteria F5 picks by.

    **Written because the picking was not recorded** (user's question,
    2026-12-03). The eight candidates are themselves the extremes of the 33
    -- the config says so in its own comment -- and F5 takes two of them.
    Which two, and why, lived in a comment in the collector and in nothing
    a reader could check. This is that, per candidate:

    * the drawn model's median deviation in each of the three design
      outcomes, in units of the reference design's own resolution;
    * `inside_all_three`, which is the `works` criterion;
    * `n_designs_unifac`, which is the `fails` criterion -- the mixture
      chosen is the only candidate where current practice produces no
      column at all, so the figure's third column carries three empty
      slots and the design half inherits F2's availability point.

    `chosen` marks the rows F5 actually drew, so the table answers "why
    these" and "what else was available" in one place.
    """
    by_system = pd.read_csv(TABLE_DIR / "process_by_system_process_tiera.csv")
    by_system["mix"] = (by_system["comp1_name"] + " + "
                        + by_system["comp2_name"]).str.lower()
    rows = []
    for case in cases:
        dev = _paper_deviations(case, resolution)
        own = dev[dev["method"].eq(DEMO_METHOD)]
        if own.empty:
            continue
        record = case["record"]
        mix = f"{record['comp1_name']} + {record['comp2_name']}".lower()
        # **The same cell the figure draws**, and an absent row means
        # zero designs rather than unknown -- a method that produced
        # nothing has nothing to be summarised, which is the whole point
        # of the `fails` criterion.
        u = by_system[(by_system["mix"] == mix)
                      & by_system["method"].eq("unifac")
                      & by_system["metric"].eq("rel_r_min")
                      & by_system["placement"].eq(placement)
                      & by_system["k"].eq(k)]
        medians = {k: float(own[k].median())
                   for k in ("reflux", "purity", "duty")}
        rows.append({
            "system": own["system"].iloc[0],
            "system_id": case["sid"],
            "group": case["group"],
            "method": DEMO_METHOD,
            **{f"{k}_median": v for k, v in medians.items()},
            "inside_all_three": all(abs(v) <= 1.0 for v in medians.values()),
            "n_designs_unifac": int(u["n_designs"].iloc[0]) if len(u) else 0,
            "drawn_in_F5": (chosen or {}).get(case["group"]) == case["sid"],
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["group", "reflux_median"]).reset_index(drop=True)


#: The two rungs F5 draws, and how each is drawn.
PAPER_RUNGS = (
    (1, {"alpha": 0.40, "lw": 1.6, "ms": 7.0, "fill": False}),
    (2, {"alpha": 1.00, "lw": 2.2, "ms": 9.0, "fill": True}),
    # k = 5 is listed so the supplement picks it up the moment the process
    # sweep is run at that rung; `configs/eval/process_s4.yaml` currently
    # stops at k = 2, and a rung with no saved grid is dropped silently.
    (5, {"alpha": 1.00, "lw": 2.2, "ms": 9.0, "fill": True}),
)

#: How a panel draws when it carries **one** rung, which is how F5 draws
#: since the twelve-panel split (user, 2026-12-03). The faint/thin style
#: above exists to tell two overlaid rungs apart; a row that holds one
#: rung and says so in its title needs neither, and drawing k = 1 at 40%
#: opacity only made half the figure look washed out.
SOLO_STYLE = {"alpha": 1.00, "lw": 2.2, "ms": 9.0, "fill": True}


def _rung_style(rungs, k):
    """The style for rung `k`, given everything drawn in this panel."""
    return SOLO_STYLE if len(rungs) == 1 else dict(PAPER_RUNGS)[k]


def _rung_suffix(rungs, k):
    """`", k = 2"` when two rungs share a panel, nothing when one does."""
    return "" if len(rungs) == 1 else f", $k$ = {k}"

#: Methods that read no measurement, so a rung is not an axis for them.
#: Drawn **once**, at full strength, with no `k` in the label. UNIFAC's
#: curve is bit-identical at k = 1 and k = 2 -- S3.5 measured its k delta
#: at exactly +0.000 -- and drawing it twice would say the opposite of one
#: of this project's own results.
RUNG_BLIND = frozenset({"unifac"})

#: Where the standalone single-panel versions go. Separate from the paper
#: tree on purpose: they are for choosing between, and `paper_figures.py`
#: deletes anything in `reports/figures/paper/` that is not in the planned
#: set.
PANEL_DIR = REPO_ROOT / "reports" / "figures" / "process" / "chain_panels"

#: `(key, column title)` for the three steps of the chain.
PANEL_TITLES = (
    ("curve", "Predicted relative volatility"),
    ("construction", "The design read off the $x$–$y$ curve"),
    ("outcome", "What the column reached"),
)


def _rung_cases(cases_by_k, sid):
    """``{k: case}`` for one mixture, in rung order."""
    return {k: c for k, v in cases_by_k.items() for c in v if c["sid"] == sid}


def _panel_curve(ax, sid, cases_by_k, rungs, *, legend: bool) -> None:
    """Column 1: what each method predicted, at both rungs.

    **The reference curve is not drawn here** (user, 2026-12-03). The
    measured points are in this panel already, so a smooth line through
    them was the one piece of ink saying nothing a reader cannot see. It
    is in column 2, where nothing else represents the measurement and
    where `R_min` is read off it, and it is the zero of column 3.
    """
    per_k = _rung_cases(cases_by_k, sid)
    base = per_k[rungs[0]]
    record, problem = base["record"], base["problem"]
    obs, lk = base["obs"], base["problem"].light_key
    inner = np.linspace(0.0, 1.0, 401)[1:-1]
    x_obs = spec.to_light_key(obs["x1"], lk)
    y_obs = spec.to_light_key(obs["y1"], lk)

    ax.plot(x_obs, reference.ln_alpha_measured(x_obs, y_obs), "o", ms=5,
            mfc="none", mec="#111111", label="Measured" if legend else None)
    for k in rungs:
        case = per_k.get(k)
        if case is None:
            continue
        st = _rung_style(rungs, k)
        for method, _path, label in LINES:
            blind = method in RUNG_BLIND
            if blind and k != rungs[-1]:
                continue
            curve = case["curves"].get(method)
            if curve is None:
                continue
            y_lk = spec.light_key_curve(curve.y1_of, lk)(inner)
            ax.plot(inner, reference.ln_alpha_measured(inner, y_lk),
                    STYLES[method], color=COLOURS[method],
                    lw=2.2 if blind else st["lw"],
                    alpha=1.0 if blind else st["alpha"],
                    label=(label if blind
                           else f"{label}{_rung_suffix(rungs, k)}")
                    if legend else None)
        shots = case["shot_rows"]
        if shots.size:
            ax.plot(x_obs[shots],
                    reference.ln_alpha_measured(x_obs, y_obs)[shots],
                    "o", ms=st["ms"] + 1.0, mfc="none", mec=SHOT_COLOUR,
                    mew=2.0, alpha=st["alpha"], zorder=6,
                    label=("$k$ points given" if len(rungs) == 1
                           else f"$k$ = {k} points given")
                    if legend else None)
    ax.axhline(0.0, color="#999999", lw=1.0)
    if problem.x_azeotrope is not None:
        ax.axvline(problem.x_azeotrope, color="#A03050", lw=1.2, ls="--")
        ax.annotate("Azeotrope", xy=(problem.x_azeotrope, 0.0), xytext=(6, 8),
                    textcoords="offset points", fontsize=TYPE["note"],
                    color="#A03050")
    ax.set_xlabel(f"$x$   (Light key: "
                  f"{compound_label(record[f'comp{lk}_name'])})",
                  fontsize=TYPE["axis"])
    ax.set_ylabel(r"$\ln\alpha_{12}$", fontsize=TYPE["axis"])
    ax.grid(alpha=0.25)


def _panel_construction(ax, sid, cases_by_k, rungs, *, legend: bool) -> None:
    """Column 2: the x-y curve and the McCabe-Thiele read-off."""
    per_k = _rung_cases(cases_by_k, sid)
    base = per_k[rungs[0]]
    record, problem = base["record"], base["problem"]
    lk = problem.light_key
    inner = np.linspace(0.0, 1.0, 401)[1:-1]
    x_d = problem.x_distillate

    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    ax.axvline(problem.z_feed, color="#555555", lw=1.0, ls=(0, (4, 3)),
               label="$q$-line at $z_F$" if legend else None)

    def _line(y_lk_of, colour, *, style=":", lw=1.3, alpha=1.0):
        y_star = float(np.asarray(y_lk_of(np.array([problem.z_feed])))[0])
        if abs(x_d - problem.z_feed) <= 1e-12:
            return float("nan")
        slope = (x_d - y_star) / (x_d - problem.z_feed)
        b = x_d - slope * x_d
        ax.plot([0.0, x_d], [b, x_d], linestyle=style, color=colour, lw=lw,
                alpha=alpha)
        ax.plot([problem.z_feed], [y_star], "o", ms=6.5, mfc="#FFFFFF",
                mec=STAR_COLOUR, mew=1.5, alpha=alpha, zorder=7)
        return b

    for k in rungs:
        case = per_k.get(k)
        if case is None:
            continue
        st = _rung_style(rungs, k)
        designed = set(case["cell"]["method"])
        for method, _path, _label in LINES:
            blind = method in RUNG_BLIND
            if blind and k != rungs[-1]:
                continue
            curve = case["curves"].get(method)
            if curve is None:
                continue
            y_lk_of = spec.light_key_curve(curve.y1_of, lk)
            ax.plot(inner, y_lk_of(inner), STYLES[method],
                    color=COLOURS[method], lw=2.2 if blind else st["lw"],
                    alpha=1.0 if blind else st["alpha"])
            # The curve is drawn, the construction only where a design came
            # out: a method whose azeotrope falls inside the required span
            # has no feasible minimum reflux.
            if method in designed:
                _line(y_lk_of, COLOURS[method],
                      alpha=1.0 if blind else st["alpha"])
    # **The reference is not drawn in either curve panel** (user,
    # 2026-12-03). Its curve went from column 1 first, as ink duplicating
    # the measured points beside it; it now goes from column 2 too, and
    # its McCabe-Thiele construction goes with it -- an operating line
    # whose equilibrium curve is not on the page is a line from nowhere.
    # What stays is the spec marker at `(x_D, x_D)`, which belongs to the
    # separation and not to any method, and the formula box, which
    # explains the constructions that remain. The reference has not
    # disappeared from the figure: it is the zero line of column 3, and
    # every number there is measured against it.
    ax.plot([x_d], [x_d], "D", ms=7.5, color=SPEC_COLOUR, mec="#FFFFFF",
            mew=1.0, zorder=8,
            label="Spec $(x_D^{\mathrm{spec}},\,x_D^{\mathrm{spec}})$"
            if legend else None)
    if legend:
        # **Proxies, because each piece is drawn once per method in that
        # method's colour** (user, 2026-12-14). The legend names what a
        # marker is, not whose copy of it: the dot is the curve read at
        # the feed and the dotted line is the minimum-reflux line whose
        # intercept the box's formula uses. Both in neutral grey, so
        # neither is mistaken for a method's own entry above it.
        ax.plot([], [], "o", ms=6.5, mfc="#FFFFFF", mec=STAR_COLOUR,
                mew=1.5, label="$y^{*}$ at the feed")
        ax.plot([], [], ":", lw=1.3, color="#555555",
                label="$R_{min}$ line")
    # **The form Methods computes, not the intercept form** (user,
    # 2026-12-15). The two are the same line read two ways -- the slope
    # between `(z_F, y*)` and `(x_D, x_D)`, or the intercept `b` it leaves
    # on the y axis -- and `mccabe.minimum_reflux` uses the first, so the
    # box now quotes the equation the scored number came from.
    ax.text(0.03, 0.96,
            r"$R_{min} = \dfrac{x_D^{\mathrm{spec}} - y^{*}}{y^{*} - z_F}$",
            transform=ax.transAxes,
            fontsize=TYPE["note"], ha="left", va="top",
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "pad": 3.5})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"$x$   (Light key: "
                  f"{compound_label(record[f'comp{lk}_name'])})",
                  fontsize=TYPE["axis"])
    ax.set_ylabel("$y$", fontsize=TYPE["axis"])
    ax.grid(alpha=0.25)


def _outcome_limits(cases_by_k, rungs, resolution, *, pad: float = 0.12):
    """One y range for every outcome panel in the figure.

    **The rows are meant to be compared** (user, 2026-12-03), and a panel
    that scales to its own data defeats that: the `works` row and the
    `fails` row were drawn on different axes, so a deviation that looked
    the same height was three times the size. The range spans every bar
    every panel draws, padded in the symlog's own units so nothing sits on
    the frame.
    """
    lo, hi = -1.0, 1.0            # the band is always in view
    for k in rungs:
        for case in cases_by_k.get(k, []):
            dev = _paper_deviations(case, resolution)
            for key, _label in PAPER_OUTCOMES:
                for _method, g in dev.groupby("method"):
                    vals = g[key].to_numpy(dtype=float)
                    if not len(vals):
                        continue
                    q = np.percentile(vals, [25, 75])
                    lo, hi = min(lo, float(q[0])), max(hi, float(q[1]))
    span = max(abs(lo), abs(hi))
    return -span * (1.0 + pad), span * (1.0 + pad)


def _panel_outcome(ax, sid, cases_by_k, rungs, resolution,
                   *, ylim=None) -> pd.DataFrame:
    """Column 3: the three outcomes, in units of the reference's resolution.

    A median with an interquartile bar, not a cloud: with each method at
    two rungs there are six positions per metric, and a cloud on each was
    unreadable. Every repeat is in the sidecar.
    """
    per_k = _rung_cases(cases_by_k, sid)
    order = [m for m, _p, _l in LINES]
    positions = [(m, k) for m in order for k in rungs
                 if not (m in RUNG_BLIND and k != rungs[-1])]
    span, slots = 0.74, len(positions)
    drawn = []
    ax.axhspan(-1.0, 1.0, color="#999999", alpha=0.16, zorder=0)
    ax.axhline(0.0, color="#A03050", lw=1.3, ls="--", zorder=1)
    devs = {}
    for k in rungs:
        case = per_k.get(k)
        if case is None:
            continue
        dev = _paper_deviations(case, resolution)
        dev["system_id"], dev["k"] = sid, k
        devs[k] = dev
        drawn.append(dev)
    for gi, (key, _label) in enumerate(PAPER_OUTCOMES):
        for slot, (method, k) in enumerate(positions):
            centre = gi + (slot - (slots - 1) / 2) * span / slots
            dev = devs.get(k)
            if dev is None:
                continue
            g = dev[dev["method"].eq(method)]
            st = (dict(_rung_style(rungs, k), alpha=1.0, fill=True)
                  if method in RUNG_BLIND else _rung_style(rungs, k))
            if g.empty:
                if k == rungs[-1]:
                    ax.text(centre, 0.0, "N/A", ha="center", va="center",
                            fontsize=TYPE["note"], color=COLOURS[method],
                            style="italic")
                continue
            vals = g[key].to_numpy(dtype=float)
            lo_q, med, hi_q = np.percentile(vals, [25, 50, 75])
            ax.plot([centre, centre], [lo_q, hi_q], "-",
                    color=COLOURS[method], lw=2.0, alpha=st["alpha"], zorder=3)
            ax.plot([centre], [med], "o", ms=st["ms"], color=COLOURS[method],
                    mfc=COLOURS[method] if st["fill"] else "white",
                    mew=1.8, zorder=4)
    ax.set_yscale("symlog", linthresh=2.0, linscale=0.8)
    lo, hi = ylim if ylim is not None else ax.get_ylim()
    ticks = [t for t in (-300, -100, -30, -10, -3, -1, 0, 1, 3, 10, 30,
                         100, 300) if lo <= t <= hi]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(len(PAPER_OUTCOMES)))
    ax.set_xticklabels([lbl for _k, lbl in PAPER_OUTCOMES],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.55, len(PAPER_OUTCOMES) - 0.45)
    ax.set_ylabel("Deviation / resolution", fontsize=TYPE["axis"])
    ax.grid(alpha=0.25, axis="y")
    return pd.concat(drawn, ignore_index=True) if drawn else pd.DataFrame()


PANEL_DRAW = {"curve": _panel_curve, "construction": _panel_construction}


def _row_order(cases_by_k, rungs):
    """The mixtures, in the order the collector returned them."""
    return [c["sid"] for c in cases_by_k[rungs[0]]]


def paper_chain_figure(cases_by_k: dict[int, list[dict]], resolution: float,
                       *, placement: str, rungs: tuple[int, ...] | None = None,
                       stem: str = "F5_process_chain", axes=None,
                       legend: bool = True, show_rung: bool | None = None):
    """The chain for two mixtures, one row per (mixture, rung).

    **One row per (mixture, rung)** (user, 2026-12-03). The rungs were
    briefly overlaid inside six panels, to keep the height the move from
    ten panels to six had bought; overlaid, each panel carried two of
    everything and the figure became hard to read in a different way than
    it had been tall. A row that draws one rung draws one set of curves,
    and the comparison a reader makes — this mixture at k = 1 against the
    same mixture at k = 2, directly below — is again one eye movement.

    The rows are mixture-major, so the two rungs of a mixture are
    adjacent and the two mixtures do not interleave.

    Composed from the same three panel functions the standalone versions
    use, so the grid and the singles cannot drift.
    """
    # **The main figure carries k = 1 alone and the rest go to the
    # supplement** (user, 2026-12-05). One rung is the claim -- a single
    # measurement makes the column buildable -- and the rungs above it are
    # the dose response, which is a supplementary question. `rungs` selects;
    # a rung the caller asks for and the results do not have is dropped here
    # rather than raising, so the figure still draws from a partial sweep.
    wanted = [k for k, _s in PAPER_RUNGS if k in cases_by_k]
    if rungs is not None:
        wanted = [k for k in wanted if k in rungs]
    rungs = wanted
    if not rungs:
        return None, pd.DataFrame()
    sids = _row_order(cases_by_k, rungs)
    if len(sids) != 2:
        return None, pd.DataFrame()
    # A rung can be listed and still have nothing for a mixture -- `collect`
    # returns a case per rung it is asked for, and the grids behind it may
    # stop lower. Rows are built from what each mixture actually carries.
    rows = [(sid, k) for sid in sids for k in rungs
            if k in _rung_cases(cases_by_k, sid)]
    if not rows:
        return None, pd.DataFrame()
    rungs = sorted({k for _sid, k in rows})

    # `axes` lets a composing figure own the canvas -- the design half is one
    # figure now (user, 2026-12-05), with these rows above the ladder -- while
    # the row content stays in one place.
    embedded = axes is not None
    if embedded:
        if len(axes) != len(rows):
            return None, pd.DataFrame()
        fig = axes[0][0].get_figure()
    else:
        fig, axes = plt.subplots(len(rows), 3, figsize=(16.6, 4.7 * len(rows)),
                                 gridspec_kw={"width_ratios": (1.0, 1.0, 0.92)},
                                 squeeze=False)
    drawn_rows = []
    shared = _outcome_limits(cases_by_k, rungs, resolution)
    for row, (sid, k) in enumerate(rows):
        first = row == 0
        one = [k]
        # **The x-y curve first, the relative volatility second** (user,
        # 2026-12-14). The chain reads left to right and the construction
        # in column 2 is run on the x-y curve, so that curve is what the
        # row should open with; `ln alpha` is the same curve in the units
        # the separation is specified in, and it belongs beside it rather
        # than before it.
        _panel_construction(axes[row][0], sid, cases_by_k, one, legend=first)
        _panel_curve(axes[row][1], sid, cases_by_k, one, legend=first)
        drawn_rows.append(
            _panel_outcome(axes[row][2], sid, cases_by_k, one, resolution,
                           ylim=shared))
        record = _rung_cases(cases_by_k, sid)[k]["record"]
        # A letter per row, so a caption can point at one chain without
        # spelling out the mixture and the rung again.
        # **The rung leaves the row title unless the figure needs it**
        # (user, 2026-12-14). On F5 every row is k = 1 and the caption
        # says so, so repeating it per row is noise. The supplement asks
        # for it explicitly (`show_rung`), because the rung is what it is
        # about, and a figure carrying two rungs at once needs it in the
        # row title to tell them apart.
        axes[row][0].set_title(
            f"{figures.panel_tag(row)}   "
            f"{mixture_label(record['comp1_name'], record['comp2_name'])}"
            f"   {record['P_Pa'] / 1000:.1f} kPa"
            + (f"   ·   $k$ = {k}"
               if (len(rungs) > 1 if show_rung is None else show_rung)
               else ""),
            # The row title names the mixture for all three panels, so it
            # needs air under it: at the default pad it sits on the first
            # panel's top spine and reads as that panel's own label.
            fontsize=TYPE["title"], loc="left", pad=18.0)

    if legend:
        handles, labels = [], []
        for source in (axes[0][0], axes[0][1]):
            h, l = source.get_legend_handles_labels()
            handles += h
            labels += l
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 5), frameon=False,
                   bbox_to_anchor=(0.5, -0.050), fontsize=TYPE["legend"],
                   handlelength=2.2, columnspacing=1.6)
    out = pd.concat([d for d in drawn_rows if len(d)], ignore_index=True)
    out["placement"] = placement
    out["figure"] = stem
    if embedded:
        return None, out
    # Two legend rows since the construction's markers are named there
    # (2026-12-14), so the band under the axes is deeper than it was.
    fig.tight_layout(rect=(0, 0.075, 1, 1.0), w_pad=3.4, h_pad=3.4)
    figures.PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = figures.PAPER_FIGURE_DIR / f"{stem}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, out


def paper_chain_panels(cases_by_k: dict[int, list[dict]], resolution: float
                       ) -> list:
    """The grid's panels, each as its own file, for judging one at a time.

    Exactly the panels F5 draws -- one per (mixture, rung, step) -- through
    the same functions, so choosing from these chooses something that
    already exists. They live outside `reports/figures/paper/`, which
    `paper_figures.py` prunes to the planned set.
    """
    rungs = [k for k, _s in PAPER_RUNGS if k in cases_by_k]
    if not rungs:
        return []
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    shared = _outcome_limits(cases_by_k, rungs, resolution)
    written = []
    for sid in _row_order(cases_by_k, rungs):
        per_k = _rung_cases(cases_by_k, sid)
        for k in rungs:
            if k not in per_k:          # a rung the sweep never reached
                continue
            case = per_k[k]
            record, group = case["record"], case["group"] or "mixture"
            name = mixture_label(record["comp1_name"], record["comp2_name"])
            for key, column_title in PANEL_TITLES:
                fig, ax = plt.subplots(figsize=(7.6, 6.2))
                if key == "outcome":
                    _panel_outcome(ax, sid, cases_by_k, [k], resolution,
                                   ylim=shared)
                else:
                    PANEL_DRAW[key](ax, sid, cases_by_k, [k], legend=True)
                    ax.legend(frameon=False, fontsize=TYPE["note"],
                              loc="best", handlelength=2.0)
                ax.set_title(f"{name}   {record['P_Pa'] / 1000:.1f} kPa"
                             f"   ·   $k$ = {k}\n{column_title}",
                             fontsize=TYPE["title"], loc="left")
                fig.tight_layout()
                stem = "_".join([group, record["comp1_name"],
                                 record["comp2_name"], f"k{k}", key]
                                ).replace(" ", "-")
                out = PANEL_DIR / f"{stem}.png"
                fig.savefig(out, dpi=180, bbox_inches="tight")
                plt.close(fig)
                written.append(out)
    return written


if __name__ == "__main__":
    main()
