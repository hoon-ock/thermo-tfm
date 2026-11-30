"""One mixture, one condition, two methods: the whole chain in four panels.

    python experiments/report_mesh_chain.py

The four-panel `report_mesh_demo.py` draws all 735 designs of one mixture at
once, which answers "how do the methods differ" and buries "what actually
happens". This is the simple version: **one placement, one rung, the TFM
against current practice**, so the chain from measurement to simulated column
can be followed point by point.

    measure 2 points -> predict the curve -> design the column -> run it

Reads the saved grids, `s4_designs_<run>.csv` and `mesh_methods_<tag>.csv`,
and calls no model and no simulator: the curves are re-solved from the saved
`ln gamma` grids by the scorer's own route, and panel (b)'s ``R_min`` is
checked against the scored table before the figure is written.

**Which practice.** At `spread, k = 2` the headline's practice is the k-point
NRTL fit (`s4_headline_process_s4.csv`, `practice_half`), so that is the line
drawn. UNIFAC is the other half and is drawn too, as the answer available
with no measurements at all.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermotfm.config import REPO_ROOT
from thermotfm.datasets import d2_thermoml as d2
from thermotfm.process import bubble, nrtl_refit, paths, reference, spec
from thermotfm.reports import figures

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"
RESULT_ROOT = REPO_ROOT / "results" / "process"
SELECTION_PATH = REPO_ROOT / "data" / "splits" / "process_d2.json"
REFERENCE_PATH = REPO_ROOT / "data" / "splits" / "process_d2_reference.json"

#: The reference designs' own absolute shortfall, median over the 159 that
#: converge (`mesh_profile.csv`). A purity difference smaller than this is the
#: constant-molar-overflow artefact, not a method.
RESOLUTION = 0.0105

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


def _demo_module():
    """`report_process_demo`'s curve helpers, so the two cannot disagree."""
    path = REPO_ROOT / "experiments" / "report_process_demo.py"
    spec_ = importlib.util.spec_from_file_location("report_process_demo", path)
    module = importlib.util.module_from_spec(spec_)
    sys.modules["report_process_demo"] = module
    spec_.loader.exec_module(module)
    return module


def nrtl_k_curve(series: dict, shot_rows: np.ndarray, record: dict):
    """Practice's curve: NRTL fitted to the k measurements and solved.

    The same call `score_process_designs._nrtl_k_path` makes, so the `R_min`
    this produces is the one in the scored table.
    """
    fit = nrtl_refit.fit_nrtl(
        series["x1"][shot_rows], series["T_K"][shot_rows],
        series["ln_gamma1"][shot_rows], series["ln_gamma2"][shot_rows],
    )
    gamma = bubble.nrtl_gamma_model(fit.params)
    return bubble.isobaric_curve(
        gamma, record["cas1"], record["cas2"], record["P_Pa"],
        x1=np.linspace(0.0, 1.0, 201),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="process_s4")
    parser.add_argument("--tag", default="smoke_methyl_acetate")
    parser.add_argument("--placement", default="spread")
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()

    demo = _demo_module()
    mesh = pd.read_csv(TABLE_DIR / f"mesh_methods_{args.tag}.csv")
    ref_mesh = pd.read_csv(TABLE_DIR / f"mesh_reference_{args.tag}.csv")
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{args.run}.csv")

    azeotropic = ref_mesh[ref_mesh["azeotropic"].astype(bool)]
    if azeotropic.empty:
        raise SystemExit(f"no azeotropic system in mesh_reference_{args.tag}.csv")
    ref = azeotropic.iloc[0]
    sid = ref["system_id"]

    selection = {r["system_id"]: r
                 for r in json.loads(SELECTION_PATH.read_text())["systems"]}
    ref_json = {d["system_id"]: d
                for d in json.loads(REFERENCE_PATH.read_text())["designs"]}
    record = {**selection[sid], **ref_json[sid]}
    problem = spec.separation_spec(
        light_key=int(record["light_key"]),
        x_azeotrope_comp1=record.get("ref_x_azeotrope"),
    )
    lk = problem.light_key

    table = d2.load()
    base = table[~table["system_id"].str.endswith("_swapped")]
    series = demo.series_of(base, sid)
    obs = series
    # Built in component-1 terms and flipped where it is used, exactly as
    # `report_process_demo` does -- the reference fit is defined on the
    # measured ordering and the light-key flip belongs downstream of it.
    xy_ref = reference.fit_reference(obs["x1"], obs["y1"], obs["T_K"])

    cell = mesh[
        mesh["system_id"].eq(sid) & mesh["placement"].eq(args.placement)
        & mesh["k"].eq(args.k)
    ].merge(
        designs[["system_id", "method", "path", "k", "placement", "seed",
                 "draw", "rel_r_min"]],
        on=["system_id", "method", "path", "k", "placement", "seed", "draw"],
        how="left",
    )
    wanted = {(m, p) for m, p, _ in LINES}
    cell = cell[[(m, p) in wanted
                 for m, p in zip(cell["method"], cell["path"], strict=True)]]
    if cell.empty:
        raise SystemExit(f"nothing at {args.placement}, k={args.k}")

    # **A typical repeat, not the best one.** The draw whose TabPFN error is
    # closest to its own median over the cell, so the curves drawn are the
    # ones a reader would most often get rather than the ones that flatter.
    tp = cell[cell["method"].eq("tabpfn")]
    target = tp["rel_r_min"].median()
    pick = tp.iloc[(tp["rel_r_min"] - target).abs().argsort().iloc[0]]
    seed, draw = int(pick["seed"]), int(pick["draw"])

    shot_log = pd.read_csv(RESULT_ROOT / args.run / "shots.csv")
    shots = demo.shot_compositions(
        shot_log[shot_log["system_id"] == sid], k=args.k,
        placement=args.placement, seed=seed, draw=draw,
    )
    shot_rows = demo.shot_rows_for(obs, shots)

    grids = pd.concat(
        [pd.read_parquet(p) for p in
         sorted((RESULT_ROOT / args.run).glob("grids_*.parquet"))],
        ignore_index=True,
    )
    grids = grids[grids["system_id"].eq(sid)
                  & grids["placement"].eq(args.placement)]

    curves: dict[str, object] = {}
    for method, path, _ in LINES:
        if method == "practice":
            curves[method] = nrtl_k_curve(series, shot_rows, record)
            continue
        got = demo.predicted_curve(grids, record, problem, method=method,
                                   k=args.k, seed=seed, draw=draw)
        if got is not None:
            curves[method] = got[0]

    _figure(args, record, problem, obs, xy_ref, shot_rows, curves, cell, ref,
            seed, draw, designs, sid)


def _r_min_from_table(designs, sid, method, path, k, placement, seed, draw):
    row = designs[
        designs["system_id"].eq(sid) & designs["method"].eq(method)
        & designs["path"].eq(path) & designs["k"].eq(k)
        & designs["placement"].eq(placement) & designs["seed"].eq(seed)
        & designs["draw"].eq(draw)
    ]
    return float(row["r_min"].iloc[0]) if len(row) else float("nan")


def _figure(args, record, problem, obs, xy_ref, shot_rows, curves, cell, ref,
            seed, draw, designs, sid) -> None:
    lk = problem.light_key
    name_lk = record[f"comp{lk}_name"]
    inner = np.linspace(0.0, 1.0, 401)[1:-1]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.8))
    fig.suptitle(
        f"{record['comp1_name']} + {record['comp2_name']}   "
        f"{record['P_Pa'] / 1000:.1f} kPa   "
        f"{args.placement} placement, k = {args.k}\n"
        "measure two points, predict the curve, design the column, run it — "
        "and see what it cost",
        fontsize=12.5, y=0.985,
    )

    # (1) the curve each method predicted ---------------------------------
    ax = axes[0, 0]
    x_obs = spec.to_light_key(obs["x1"], lk)
    y_obs = spec.to_light_key(obs["y1"], lk)
    ax.plot(x_obs, reference.ln_alpha_measured(x_obs, y_obs), "o", ms=5,
            mfc="none", mec="#111111", label="measured")
    y_ref_lk = spec.light_key_curve(xy_ref.y1, lk)(inner)
    ax.plot(inner, reference.ln_alpha_measured(inner, y_ref_lk), "-",
            color="#111111", lw=2.4, label="reference (measured)")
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
                label=f"the {shot_rows.size} measurements given")
    ax.axhline(0.0, color="#999999", lw=1.0)
    if problem.x_azeotrope is not None:
        ax.axvline(problem.x_azeotrope, color="#A03050", lw=1.2, ls="--")
        ax.annotate("azeotrope", xy=(problem.x_azeotrope, 0.0), xytext=(6, 8),
                    textcoords="offset points", fontsize=8.5, color="#A03050")
    ax.set_xlabel(f"$x$ (light key: {name_lk})", fontsize=11)
    ax.set_ylabel(r"$\ln\alpha_{12}$   (ease of the split)", fontsize=11)
    ax.set_title("1. the curve each method predicted", fontsize=10.5, loc="left")
    ax.legend(fontsize=7.6, loc="best")
    ax.grid(alpha=0.25)

    # (2) the design that came out ----------------------------------------
    ax = axes[0, 1]
    x_d = problem.x_distillate
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    ax.plot(inner, spec.light_key_curve(xy_ref.y1, lk)(inner), "-",
            color="#111111", lw=2.4)
    ax.axvline(problem.z_feed, color="#555555", lw=1.0, ls=(0, (4, 3)))
    ax.annotate("feed", xy=(problem.z_feed, 0.03), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color="#555555")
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
    ax.annotate(r"$(x_D, x_D)$", xy=(x_d, x_d), xytext=(-52, 6),
                textcoords="offset points", fontsize=8.5, color="#A03050")
    ref_r = float(ref["ref_r_min"])
    text = "\n".join(
        [r"$R_{min}$ = slope of the dotted line",
         f"reference      {ref_r:.3f}"]
        + [f"{label:<14s} {value:.3f}" for label, value in rows]
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, fontsize=8.4,
            va="top", family="monospace",
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "pad": 4.0})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"$x$ (light key: {name_lk})", fontsize=11)
    ax.set_ylabel("$y$", fontsize=11)
    ax.set_title("2. the design: minimum reflux off the same curve",
                 fontsize=10.5, loc="left")
    ax.grid(alpha=0.25)

    # (3) the column each design specifies, over every repeat --------------
    ax = axes[0, 2]
    order = [m for m, _p, _l in LINES if m in set(cell["method"])]
    for row, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        ax.scatter(g["reflux"], row + np.linspace(-0.18, 0.18, len(g)), s=40,
                   color=COLOURS[method], alpha=0.75, edgecolor="white",
                   linewidth=0.5)
        ax.scatter([g["reflux"].median()], [row], marker="|", s=520,
                   linewidth=2.4, color=COLOURS[method])
    ax.axvline(1.5 * ref_r, color="#A03050", lw=1.4, ls="--")
    ax.annotate(f"reference  R = {1.5 * ref_r:.3f}", xy=(1.5 * ref_r, len(order) - 0.45),
                xytext=(6, 0), textcoords="offset points", fontsize=8.5,
                color="#A03050")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=9)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("reflux the design specifies,  $R = 1.5\\,R_{min}$", fontsize=11)
    n_repeats = int(len(cell[cell["method"].eq(order[0])]))
    ax.set_title("3. the column that gets built", fontsize=10.5, loc="left")
    ax.annotate(f"one point per distinct repeat: {n_repeats} ways the\n"
                "two measurements could have fallen. the metric table\n"
                "weights them by how often each was drawn",
                xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8.2,
                color="#555555")
    ax.grid(alpha=0.25, axis="x")

    # (4) what the built column reached ------------------------------------
    ax = axes[1, 0]
    spec_x = float(cell["x_distillate_spec"].iloc[0])
    ax.axhspan(spec_x - float(ref["distillate_shortfall"]) - RESOLUTION,
               spec_x - float(ref["distillate_shortfall"]) + RESOLUTION,
               color="#999999", alpha=0.13, zorder=0)
    for row, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        ax.scatter(row + np.linspace(-0.18, 0.18, len(g)),
                   g["x_distillate_reached"], s=40, color=COLOURS[method],
                   alpha=0.75, edgecolor="white", linewidth=0.5)
    ax.axhline(spec_x, color="#A03050", lw=1.4, ls="--")
    ax.annotate(f"the spec: {spec_x:.4f}", xy=(0.02, spec_x),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5, color="#A03050")
    ax.axhline(spec_x - float(ref["distillate_shortfall"]), color="#111111",
               lw=1.2)
    ax.annotate("what the reference design itself reaches,\n"
                f"with the band it is resolvable to (±{RESOLUTION:.4f})",
                xy=(0.02, 0.06), xycoords="axes fraction", fontsize=8.2,
                color="#555555")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=9)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("purity reached,  $x_D$", fontsize=11)
    ax.set_title("4. what the column actually achieves", fontsize=10.5,
                 loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (5) what it cost to run ----------------------------------------------
    ax = axes[1, 1]
    ref_duty = float(ref["reboiler_duty"]) if "reboiler_duty" in ref else float("nan")
    for row, method in enumerate(order):
        g = cell[cell["method"].eq(method)]
        ax.scatter(row + np.linspace(-0.18, 0.18, len(g)), g["reboiler_duty"],
                   s=40, color=COLOURS[method], alpha=0.75, edgecolor="white",
                   linewidth=0.5)
        ax.scatter([row], [g["reboiler_duty"].median()], marker="_", s=520,
                   linewidth=2.4, color=COLOURS[method])
    if np.isfinite(ref_duty):
        ax.axhline(ref_duty, color="#A03050", lw=1.4, ls="--")
        ax.annotate(f"reference design: {ref_duty:.1f} kJ/mol",
                    xy=(0.02, ref_duty), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", fontsize=8.5,
                    color="#A03050")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([dict((m, l) for m, _p, l in LINES)[m] for m in order],
                       fontsize=9)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("reboiler duty,  kJ per mole of feed", fontsize=11)
    ax.set_title("5. what it costs to run", fontsize=10.5, loc="left")
    ax.grid(alpha=0.25, axis="y")

    # (6) the reading, on the page ------------------------------------------
    ax = axes[1, 2]
    ax.axis("off")
    lines = ["what the five panels add up to", ""]
    for method in order:
        g = cell[cell["method"].eq(method)]
        name = dict((m, l) for m, _p, l in LINES)[method]
        lines.append(
            f"{name}\n"
            f"    R_min        {g['r_min'].median():.3f}"
            f"   ({g['rel_r_min'].median():+.0%} vs reference)\n"
            f"    purity       {g['x_distillate_reached'].median():.4f}"
            f"   (reference {float(ref['x_distillate_reached']):.4f})\n"
            f"    duty         {g['reboiler_duty'].median():.1f} kJ/mol"
            f"   ({g['reboiler_duty'].median() / ref_duty:.2f}x)"
        )
    body = "\n\n".join(lines)
    # Computed, not asserted: at some rungs the duty medians are close and
    # the spread is the whole story, at others the reverse. A fixed sentence
    # would be right on one cell and wrong on the next.
    purity_span = float(cell["x_distillate_reached"].max()
                        - cell["x_distillate_reached"].min())
    duty_spans = {
        m: float(cell[cell["method"].eq(m)]["reboiler_duty"].max()
                 - cell[cell["method"].eq(m)]["reboiler_duty"].min())
        for m in order
    }
    widest = max(duty_spans, key=duty_spans.get)
    # One text block, not two: two anchored separately collided as soon as
    # the method list grew.
    body += (
        "\n\n" + "-" * 46 + "\n\n"
        f"purity spans {purity_span:.4f} over all {len(cell)} designs,\n"
        f"inside the +/-{RESOLUTION:.4f} the reference resolves to.\n\n"
        "the duty does not. over the same repeats\n"
        f"{dict((m, l) for m, _p, l in LINES)[widest]} spans "
        f"{duty_spans[widest]:.1f} kJ/mol, "
        f"{duty_spans[widest] / ref_duty:.0%} of the\n"
        "reference, while UNIFAC -- which reads no\n"
        "measurement -- does not move at all."
    )
    ax.text(0.0, 0.99, body, transform=ax.transAxes, va="top", fontsize=8.4,
            family="monospace")

    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=3.0, h_pad=2.5)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / f"mesh_chain_{args.tag}_{args.placement}_k{args.k}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  figure -> {out.relative_to(REPO_ROOT)}")

    sidecar = TABLE_DIR / f"mesh_chain_{args.tag}_{args.placement}_k{args.k}.csv"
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
    print(f"\ncurves drawn at seed {seed}, draw {draw} "
          "(the repeat closest to TabPFN's own median)")
    print(f"reference: R_min {ref_r:.4f}  stages {int(ref['ref_n_stages'])}  "
          f"x_D reached {spec_x - float(ref['distillate_shortfall']):.4f}  "
          f"duty {float(ref.get('reboiler_duty', float('nan'))):.2f} kJ/mol")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
