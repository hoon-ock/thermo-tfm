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
TabPFN error is closest to its own median over the cell. The other repeats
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
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.process import bubble, curves as curve_tools, reference, spec
from thermotfm.reports import figures

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"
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
TYPE = {"title": 17.0, "axis": 15.0, "tick": 13.0, "panel": 15.0,
        "legend": 11.0, "note": 12.0, "mono": 11.0}

#: Same spellings the viability figure uses for its rows, so the two
#: figure families name a placement identically.
PLACEMENT_LABELS = {
    "spread": "Spread",
    "onesided_low": "One-sided low",
    "onesided_high": "One-sided high",
}
SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"

#: Where the purity resolution comes from: the reference designs' own median
#: absolute shortfall when simulated. Read from the committed whole-set
#: profile rather than written here, for the same reason the viability report
#: reads it -- a five-system run would estimate it from five.
PROFILE_PATH = TABLE_DIR / "mesh_profile.csv"


def purity_resolution() -> float:
    profile = pd.read_csv(PROFILE_PATH).set_index("quantity")["value"]
    return float(profile.loc["abs_shortfall_median"])

#: `(method, path, label)` for the three lines. `practice`/`nrtl_k` is NRTL
#: fitted to the k measurements; `unifac` reads none of them.
LINES = (
    ("tabpfn", "tfm_direct", "TabPFN"),
    ("practice", "nrtl_k", "NRTL fit (k points)"),
    ("unifac", "tfm_direct", "UNIFAC"),
)
COLOURS = {"tabpfn": figures._color("tabpfn"), "practice": "#111111",
           "unifac": figures._color("unifac")}
STYLES = {"tabpfn": "-", "practice": "--", "unifac": "-."}
SHOT_COLOUR = "#1D7A5F"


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

    config = yaml.safe_load(
        (CONFIG_DIR / f"{args.tag}.yaml").read_text())
    args.run = args.run or config.get("base_run", "process_s4")

    mesh = pd.read_csv(TABLE_DIR / f"mesh_methods_{args.tag}.csv")
    ref_mesh = pd.read_csv(TABLE_DIR / f"mesh_reference_{args.tag}.csv")
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{args.run}.csv")
    resolution = purity_resolution()

    # Read once; each figure filters it. The grids are the expensive input
    # and the first version re-read every parquet per system.
    grids_all = pd.concat(
        [pd.read_parquet(q) for q in
         sorted((RESULT_ROOT / args.run).glob("grids_*.parquet"))],
        ignore_index=True,
    )
    shot_log_all = pd.read_csv(RESULT_ROOT / args.run / "shots.csv")
    table = d2.load()
    base = table[~table["system_id"].str.endswith("_swapped")]
    selection = {r["system_id"]: r
                 for r in json.loads(SELECTION_PATH.read_text())["systems"]}
    ref_json = {d["system_id"]: d
                for d in json.loads(REFERENCE_PATH.read_text())["designs"]}

    wanted = ref_mesh
    if args.only:
        patterns = [w.strip().lower() for w in args.only.split(",") if w.strip()]
        wanted = ref_mesh[ref_mesh.apply(
            lambda r: any(w in f"{r.comp1_name} {r.comp2_name}".lower()
                          for w in patterns), axis=1)]
        unmatched = [w for w in patterns if not wanted.apply(
            lambda r: w in f"{r.comp1_name} {r.comp2_name}".lower(),
            axis=1).any()] if len(wanted) else patterns
        if unmatched:
            raise SystemExit(f"--only matched no system for: {unmatched}")
    print(f"  {len(wanted)} system(s) at {args.placement}, k = {args.k}")

    drawn = 0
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
            mesh["system_id"].eq(sid) & mesh["placement"].eq(args.placement)
            & mesh["k"].eq(args.k)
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
        if cell.empty or not (cell["method"] == "tabpfn").any():
            print(f"  (nothing to draw for {record['comp1_name']} + "
                  f"{record['comp2_name']})")
            continue

        # **A typical repeat, not the best one.** The draw whose TabPFN error
        # is closest to its own median over the cell, so the curves drawn are
        # the ones a reader would most often get rather than ones that
        # flatter. The other repeats stay visible as points in panels 3-5.
        tp = cell[cell["method"].eq("tabpfn")]
        target = tp["rel_r_min"].median()
        pick = tp.iloc[(tp["rel_r_min"] - target).abs().argsort().iloc[0]]
        seed, draw = int(pick["seed"]), int(pick["draw"])

        shots = curve_tools.shot_compositions(
            shot_log_all[shot_log_all["system_id"] == sid], k=args.k,
            placement=args.placement, seed=seed, draw=draw,
        )
        shot_rows = curve_tools.shot_rows_for(obs, shots)

        grids = grids_all[grids_all["system_id"].eq(sid)
                          & grids_all["placement"].eq(args.placement)]
        curves: dict[str, object] = {}
        for method, _path, _label in LINES:
            if method == "practice":
                if shot_rows.size:
                    curves[method] = curve_tools.nrtl_k_curve(
                        obs, shot_rows, record)
                continue
            got = curve_tools.predicted_curve(
                grids, record, problem, method=method, k=args.k, seed=seed,
                draw=draw)
            if got is not None:
                curves[method] = got[0]

        _figure(args, record, problem, obs, xy_ref, shot_rows, curves, cell,
                ref, seed, draw, designs, sid, resolution)
        drawn += 1
    print(f"\n  {drawn} figure(s) written")


def _no_design(ax, position: int, *, horizontal: bool = False) -> None:
    """Mark a method's empty slot rather than leaving the reader to infer it."""
    xy = (0.02, position) if horizontal else (position, 0.02)
    ax.annotate("no design", xy=xy,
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
            seed, draw, designs, sid, resolution: float) -> None:
    lk = problem.light_key
    name_lk = record[f"comp{lk}_name"]
    inner = np.linspace(0.0, 1.0, 401)[1:-1]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.8))
    fig.suptitle(
        f"{record['comp1_name']} + {record['comp2_name']}   "
        f"{record['P_Pa'] / 1000:.1f} kPa   "
        f"{PLACEMENT_LABELS.get(args.placement, args.placement)} placement, "
        f"k = {args.k}",
        fontsize=TYPE["title"], y=0.98,
    )

    # (1) the curve each method predicted ---------------------------------
    ax = axes[0, 0]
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
    ax.set_title("1. The curve each method predicted", fontsize=TYPE["panel"], loc="left")
    # Compact: at publication type a six-entry legend fills a
    # quarter of the panel, and every corner of this one carries
    # curve.
    ax.legend(fontsize=TYPE["legend"], loc="best", framealpha=0.92,
              labelspacing=0.25, handlelength=1.6, borderpad=0.35,
              handletextpad=0.5)
    ax.grid(alpha=0.25)

    # (2) the design that came out ----------------------------------------
    ax = axes[0, 1]
    x_d = problem.x_distillate
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    ax.plot(inner, spec.light_key_curve(xy_ref.y1, lk)(inner), "-",
            color="#111111", lw=2.4)
    ax.axvline(problem.z_feed, color="#555555", lw=1.0, ls=(0, (4, 3)))
    ax.annotate("Feed", xy=(problem.z_feed, 0.03), xytext=(4, 0),
                textcoords="offset points", fontsize=TYPE["note"], color="#555555")
    rows = []
    for method, path, label in LINES:
        curve = curves.get(method)
        if curve is None:
            continue
        y_lk_of = spec.light_key_curve(curve.y1_of, lk)
        ax.plot(inner, y_lk_of(inner), STYLES[method], color=COLOURS[method],
                lw=1.9)
        y_star = float(np.asarray(y_lk_of(np.array([problem.z_feed])))[0])
        ax.plot([problem.z_feed, x_d], [y_star, x_d], ":",
                color=COLOURS[method], lw=1.3)
        ax.plot([problem.z_feed], [y_star], "o", ms=6, color=COLOURS[method])
        r_min = _r_min_from_table(designs, sid, method, path, args.k,
                                  args.placement, seed, draw)
        rows.append((label, r_min))
    ax.plot([x_d], [x_d], "D", ms=7, color="#A03050", zorder=6)
    # Below-left of the marker. The distillate spec is near 0.95 on a
    # zeotropic mixture, so a label placed above it falls outside the axes.
    ax.annotate(r"$(x_D, x_D)$", xy=(x_d, x_d), xytext=(-62, -16),
                textcoords="offset points", fontsize=TYPE["note"],
                color="#A03050")
    ref_r = float(ref["ref_r_min"])
    text = "\n".join(
        [r"$R_{min}$ = slope of the dotted line",
         f"Reference      {ref_r:.3f}"]
        + [f"{label:<14s} " + ("no design" if not np.isfinite(value)
                                else f"{value:.3f}")
           for label, value in rows]
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, fontsize=TYPE["mono"],
            va="top", family="monospace",
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "pad": 4.0})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"$x$   (Light key: {name_lk})", fontsize=TYPE["axis"])
    ax.set_ylabel("$y$", fontsize=TYPE["axis"])
    ax.set_title("2. The design: minimum reflux off the same curve",
                 fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25)

    # (3) the column each design specifies, over every repeat --------------
    ax = axes[0, 2]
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
    ax.annotate(f"Reference design: R = {reference_reflux:.3f}",
                xy=(0.02, reference_reflux),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=TYPE["note"], color="#A03050")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Reflux,  $R = 1.5\\,R_{min}$", fontsize=TYPE["axis"])
    n_repeats = int(cell.groupby("method").size().max())
    ax.set_title("3. The column that gets built", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (4) what the built column reached ------------------------------------
    ax = axes[1, 0]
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
    ax.annotate(f"Spec: {spec_x:.4f}", xy=(0.02, spec_x),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=TYPE["note"], color="#A03050")
    ax.axhline(spec_x - float(ref["distillate_shortfall"]), color="#111111",
               lw=1.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Purity reached,  $x_D$", fontsize=TYPE["axis"])
    ax.set_title("4. What the column actually achieves", fontsize=TYPE["panel"],
                 loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (5) what it cost to run ----------------------------------------------
    ax = axes[1, 1]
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
        ax.annotate(f"Reference design: {ref_duty:.1f} kJ/mol",
                    xy=(0.02, ref_duty), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", fontsize=TYPE["note"],
                    color="#A03050")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=TYPE["tick"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Reboiler duty,  kJ/mol feed", fontsize=TYPE["axis"])
    ax.set_title("5. What it costs to run", fontsize=TYPE["panel"], loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (6) the reading, on the page ------------------------------------------
    ax = axes[1, 2]
    ax.axis("off")
    lines = ["What the five panels add up to", ""]
    for method in order:
        g = cell[cell["method"].eq(method)]
        name = dict((m, l) for m, _p, l in LINES)[method]
        if g.empty:
            lines.append(f"{name}\n    no design: see panel 1")
            continue
        lines.append(
            f"{name}\n"
            f"    R_min        {g['r_min'].median():.3f}"
            f"   ({g['rel_r_min'].median():+.0%} vs reference)\n"
            f"    Purity       {g['x_distillate_reached'].median():.4f}"
            f"   (reference {float(ref['x_distillate_reached']):.4f})\n"
            f"    Duty         {g['reboiler_duty'].median():.1f} kJ/mol"
            f"   ({g['reboiler_duty'].median() / ref_duty:.2f}x)"
        )
    body = "\n\n".join(lines)
    # Computed, not asserted: at some rungs the duty medians are close and
    # the spread is the whole story, at others the reverse. A fixed sentence
    # would be right on one cell and wrong on the next.
    purity_span = float(cell["x_distillate_reached"].max()
                        - cell["x_distillate_reached"].min())
    # Only methods that produced a design have a spread; a NaN from an
    # empty group would sort unpredictably through `max`.
    duty_spans = {
        m: float(cell[cell["method"].eq(m)]["reboiler_duty"].max()
                 - cell[cell["method"].eq(m)]["reboiler_duty"].min())
        for m in order if len(cell[cell["method"].eq(m)])
    }
    widest = max(duty_spans, key=duty_spans.get)
    # One text block, not two: two anchored separately collided as soon as
    # the method list grew.
    # **Computed, not asserted.** This sentence used to end "inside the
    # +/-0.0105 the reference resolves to" whatever the span was, which was
    # true on the mixture it was written for and false on a one-sided
    # placement, where the purity spread is three times the band. The duty
    # half below was already computed; this half was not.
    verdict = ("inside" if purity_span <= 2.0 * resolution
               else f"{purity_span / (2.0 * resolution):.1f}x wider than")
    body += (
        "\n\n" + "-" * 46 + "\n\n"
        f"Purity spans {purity_span:.4f} over all {len(cell)} designs,\n"
        f"{verdict} the +/-{resolution:.4f} the reference resolves to.\n\n"
        "The duty does not. Over the same repeats\n"
        f"{dict((m, l) for m, _p, l in LINES)[widest]} spans "
        f"{duty_spans[widest]:.1f} kJ/mol, "
        f"{duty_spans[widest] / ref_duty:.0%} of the reference."
    )
    # **The UNIFAC clause is computed too.** It read "while UNIFAC --
    # which reads no measurement -- does not move at all", which is a true
    # sentence about UNIFAC and a misleading one on a mixture where UNIFAC
    # designed no column: the reason it does not move there is that it is
    # not present.
    if "unifac" not in duty_spans:
        body += ("\n\nUNIFAC designed no column here at all, so it\n"
                 "is absent from panels 3-5; see panel 1.")
    else:
        body += (f"\n\nUNIFAC spans {duty_spans['unifac']:.1f} kJ/mol over "
                 "the same\nrepeats -- it reads no measurement, so which\n"
                 "points were taken cannot move it.")
    ax.text(0.0, 0.99, body, transform=ax.transAxes, va="top", fontsize=TYPE["mono"],
            family="monospace")

    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=3.0, h_pad=2.6)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    stem = (f"process_chain_{args.tag}_"
        f"{record['comp1_name']}_{record['comp2_name']}_"
        f"{args.placement}_k{args.k}").replace(" ", "-")
    out = FIGURE_DIR / f"{stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  figure -> {out.relative_to(REPO_ROOT)}")

    sidecar = TABLE_DIR / f"{stem}.csv"
    cell.assign(drawn_seed=seed, drawn_draw=draw).to_csv(sidecar, index=False)
    print(f"  table  -> {sidecar.relative_to(REPO_ROOT)}")
    summary = cell.groupby("method").agg(
        n=("reflux", "size"),
        r_min=("r_min", "median"),
        reflux=("reflux", "median"),
        stages=("n_stages_simulated", "median"),
        x_distillate=("x_distillate_reached", "median"),
        reboiler_duty=("reboiler_duty", "median"),
    )
    print(f"\n{record['comp1_name']} + {record['comp2_name']} -- """
          f"curves drawn at seed {seed}, draw {draw} "
          "(the repeat closest to TabPFN's own median)")
    print(f"reference: R_min {ref_r:.4f}  stages {int(ref['ref_n_stages'])}  "
          f"x_D reached {spec_x - float(ref['distillate_shortfall']):.4f}  "
          f"duty {float(ref.get('reboiler_duty', float('nan'))):.2f} kJ/mol")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
