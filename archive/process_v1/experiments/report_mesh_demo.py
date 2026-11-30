"""Why the design error does not show up in purity: one mixture, four panels.

    python experiments/report_mesh_demo.py --tag smoke_methyl_acetate

Step 5 was run on one system as a pipeline check and returned something the
headline metric cannot express: ``|dR_min|/R_min`` spreads over two orders of
magnitude across the methods while the purity every design reaches moves by
less than the reference's own constant-molar-overflow scatter. This draws the
mechanism.

Reads `reports/tables/process/mesh_methods_<tag>.csv`,
`mesh_reference_<tag>.csv` and `s4_designs_<run>.csv`, calls no simulator and
solves no column: every number on the page is already on disk, which is what
CLAUDE.md requires. Writes the figure and `mesh_demo_<tag>.csv`, which carries
one row per drawn design.

The four panels, left to right along the argument:

(a) the diagnostic against the outcome -- one point per design, with the band
    the reference's own designs scatter over. Nothing leaves it.
(b) where the error went instead: the design each method actually specified,
    in the stages-against-reflux plane the trade-off lives in.
(c) why (a) looks like that: the distillate purity against reflux, with the
    spec and the azeotrope that caps it. The curve is flat long before the
    methods' reflux ratios begin.
(d) the cost that is real, per method: reflux as a multiple of the reference's,
    which is a proxy for reboiler duty.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"
FIGURE_DIR = REPO_ROOT / "reports" / "figures" / "process"

#: Drawn in method order, and the two instruments kept because the argument is
#: about the *spread* between methods rather than about any one of them.
DRAWN = ("tabpfn", "tabicl", "causilo", "tabdpt", "fb_three", "unifac",
         "practice", "constant")

#: The reference designs' own absolute shortfall, median over the 159 that
#: converge (`mesh_profile.csv`). Constant molar overflow and a real energy
#: balance give different internal flows, so a design does not reach its own
#: spec exactly; a difference smaller than this is not resolvable.
RESOLUTION = 0.0105


def load(tag: str, run: str) -> tuple[pd.DataFrame, pd.Series]:
    """The simulated method designs of one system, with its reference row."""
    methods = pd.read_csv(TABLE_DIR / f"mesh_methods_{tag}.csv")
    reference = pd.read_csv(TABLE_DIR / f"mesh_reference_{tag}.csv")
    designs = pd.read_csv(TABLE_DIR / f"s4_designs_{run}.csv")

    azeotropic = reference[reference["azeotropic"].astype(bool)]
    if azeotropic.empty:
        raise SystemExit(f"no azeotropic system in mesh_reference_{tag}.csv")
    ref = azeotropic.iloc[0]
    here = methods[methods["system_id"].eq(ref["system_id"])].copy()

    # `rel_r_min` is step 4b's, joined rather than recomputed: a figure that
    # re-derives its x axis can disagree with the table it is explaining.
    key = ["system_id", "method", "path", "k", "placement", "seed", "draw"]
    here = here.merge(designs[key + ["rel_r_min"]], on=key, how="left")
    here["abs_rel_r_min"] = here["rel_r_min"].abs()
    here["reflux_vs_reference"] = here["reflux"] / (1.5 * float(ref["ref_r_min"]))
    return here, ref


def figure(here: pd.DataFrame, ref: pd.Series, tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from thermotfm.reports import figures

    present = [m for m in DRAWN if m in set(here["method"])]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.6))
    name = f"{ref['comp1_name']} + {ref['comp2_name']}"
    fig.suptitle(
        f"{name}   {ref['P_Pa'] / 1000:.1f} kPa   "
        f"{len(here)} designs, every one simulated in a MESH column\n"
        "the design error spans two orders of magnitude; the purity reached "
        "moves only where the reflux was under-specified, and the rest of the "
        "error is paid in reflux",
        fontsize=12, y=0.985,
    )

    def colour(method: str) -> str:
        return "#111111" if method == "practice" else figures._color(method)

    def label(method: str) -> str:
        return ("NRTL fit (k points)" if method == "practice"
                else figures.method_label(method))

    # (a) the diagnostic against the outcome ------------------------------
    ax = axes[0, 0]
    ax.axhspan(-RESOLUTION, RESOLUTION, color="#999999", alpha=0.13, zorder=0)
    outside = int((here["excess_shortfall"].abs() > RESOLUTION).sum())
    ax.annotate(
        "band: the reference designs' own scatter, absolute median "
        f"{RESOLUTION:.4f}\n{outside} of {len(here)} designs leave it",
        xy=(0.03, 0.05), xycoords="axes fraction", fontsize=8.5, color="#555555",
    )
    # **Signed, not absolute.** The headline metric takes the absolute value
    # and that is what hides the result: purity is a one-sided detector. A
    # design that under-predicts `R_min` specifies too little reflux and the
    # column genuinely falls short; one that over-predicts specifies too much
    # and meets the spec anyway, at a cost purity cannot express.
    for method in present:
        g = here[here["method"].eq(method)]
        ax.scatter(g["rel_r_min"], g["excess_shortfall"], s=22,
                   marker=figures._style(method)[1], color=colour(method),
                   alpha=0.8, edgecolor="white", linewidth=0.4,
                   label=label(method))
    ax.axhline(0.0, color="#555555", lw=1.0)
    ax.axvline(0.0, color="#555555", lw=1.0)
    ax.set_xscale("symlog", linthresh=0.05)
    # Symlog puts a decade of ticks on each side of the linear window and they
    # collide across zero; six named ticks are what the panel has room for.
    ax.set_xticks([-1.0, -0.1, 0.0, 0.1, 1.0, 10.0])
    ax.set_xticklabels(["-1", "-0.1", "0", "+0.1", "+1", "+10"])
    ax.minorticks_off()
    # Room above and below the band, so it reads as a band rather than as the
    # panel's background.
    ax.set_ylim(-2.0 * RESOLUTION, 2.0 * RESOLUTION)
    ax.set_xlabel(r"design error,  $(R_{min} - R_{min}^{ref})\,/\,R_{min}^{ref}$")
    ax.set_ylabel("purity miss beyond the reference design\n"
                  "(excess shortfall in $x_D$)")
    ax.set_title("(a) the metric against the outcome, with its sign kept",
                 fontsize=10, loc="left")
    ax.annotate("too little reflux:\nthe column falls short", xy=(0.04, 0.86),
                xycoords="axes fraction", fontsize=8.5, color="#a8322f",
                va="top")
    ax.annotate("too much reflux:\nthe spec is met, and paid for",
                xy=(0.55, 0.86), xycoords="axes fraction", fontsize=8.5,
                color="#0d7a52", va="top")
    ax.grid(alpha=0.25, which="both")

    # (b) the design space -------------------------------------------------
    ax = axes[0, 1]
    for method in present:
        g = here[here["method"].eq(method)]
        ax.scatter(g["reflux"], g["n_stages_simulated"], s=22,
                   marker=figures._style(method)[1], color=colour(method),
                   alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.scatter([1.5 * float(ref["ref_r_min"])], [ref["ref_n_stages"]],
               marker="*", s=320, color="#A03050", edgecolor="white",
               linewidth=0.8, zorder=6)
    ax.annotate("reference design", xy=(1.5 * float(ref["ref_r_min"]),
                                        ref["ref_n_stages"]),
                xytext=(10, 8), textcoords="offset points", fontsize=9,
                color="#A03050")
    ax.set_xscale("log")
    ax.set_xlabel(r"reflux the design specifies,  $R = 1.5\,R_{min}$")
    ax.set_ylabel("theoretical stages")
    ax.set_title("(b) the designs are not the same column", fontsize=10,
                 loc="left")
    ax.grid(alpha=0.25, which="both")

    # (c) why purity cannot discriminate -----------------------------------
    ax = axes[1, 0]
    for method in present:
        g = here[here["method"].eq(method)]
        ax.scatter(g["reflux_vs_reference"], g["x_distillate_reached"], s=22,
                   marker=figures._style(method)[1], color=colour(method),
                   alpha=0.8, edgecolor="white", linewidth=0.4)
    spec = float(here["x_distillate_spec"].iloc[0])
    ax.axhline(spec, color="#A03050", lw=1.3, ls="--")
    ax.annotate(f"distillate spec {spec:.4f}", xy=(0.02, spec),
                xycoords=("axes fraction", "data"), xytext=(0, -14),
                textcoords="offset points", fontsize=9, color="#A03050")
    ax.axvline(1.0, color="#555555", lw=1.0, ls=":")
    ax.annotate("the reference's reflux", xy=(1.0, 0.02),
                xycoords=("data", "axes fraction"), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color="#555555")
    ax.set_xscale("log")
    ax.set_xlabel("reflux, as a multiple of the reference design's")
    ax.set_ylabel("distillate purity the column reached,  $x_D$")
    ax.set_title("(c) purity saturates, so it cannot tell them apart",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.25, which="both")

    # (d) the cost that is real --------------------------------------------
    ax = axes[1, 1]
    order = (
        here.groupby("method")["reflux_vs_reference"].median()
        .reindex(present).sort_values()
    )
    for row, method in enumerate(order.index):
        g = here[here["method"].eq(method)]
        jitter = np.linspace(-0.16, 0.16, len(g))
        ax.scatter(g["reflux_vs_reference"], row + jitter, s=18,
                   marker=figures._style(method)[1], color=colour(method),
                   alpha=0.65, edgecolor="none")
        ax.scatter([order[method]], [row], marker="|", s=420, linewidth=2.2,
                   color=colour(method))
    ax.axvline(1.0, color="#555555", lw=1.2, ls=":")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label(m) for m in order.index], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("reflux, as a multiple of the reference design's\n"
                  "a proxy for reboiler duty — this is where the error landed")
    ax.set_title("(d) the cost the purity metric does not see", fontsize=10,
                 loc="left")
    ax.grid(alpha=0.25, axis="x", which="both")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(labels),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.045, 1, 0.945))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / f"mesh_demo_{tag}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"  figure -> {out.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="smoke_methyl_acetate")
    parser.add_argument("--run", default="process_s4")
    args = parser.parse_args()

    here, ref = load(args.tag, args.run)
    print(f"{ref['comp1_name']} + {ref['comp2_name']}: {len(here)} designs, "
          f"{int(here['mesh_converged'].sum())} converged")

    columns = ["method", "path", "k", "placement", "seed", "draw",
               "rel_r_min", "abs_rel_r_min", "r_min", "reflux",
               "reflux_vs_reference", "n_stages_simulated",
               "feed_stage_simulated", "x_distillate_spec",
               "x_distillate_reached", "x_bottoms_reached",
               "distillate_shortfall", "reference_shortfall",
               "excess_shortfall", "recovery"]
    sidecar = TABLE_DIR / f"mesh_demo_{args.tag}.csv"
    here[columns].to_csv(sidecar, index=False)
    print(f"  table  -> {sidecar.relative_to(REPO_ROOT)}")

    summary = (
        here.groupby("method")
        .agg(n=("reflux", "size"),
             rel_r_min=("abs_rel_r_min", "median"),
             reflux_vs_reference=("reflux_vs_reference", "median"),
             stages=("n_stages_simulated", "median"),
             x_distillate=("x_distillate_reached", "median"),
             excess_shortfall=("excess_shortfall", "median"))
        .reindex([m for m in DRAWN if m in set(here["method"])])
    )
    print()
    print(summary.round(4).to_string())
    print()
    print(f"spread in the metric:  {summary['rel_r_min'].max() / summary['rel_r_min'].min():.0f}x")
    print(f"spread in reflux:      {summary['reflux_vs_reference'].max() / summary['reflux_vs_reference'].min():.1f}x")
    print(f"spread in purity:      {summary['x_distillate'].max() - summary['x_distillate'].min():.5f}"
          f"   (resolution {RESOLUTION})")
    outside = here[here["excess_shortfall"].abs() > RESOLUTION]
    under = here[here["rel_r_min"] < 0]
    over = here[here["rel_r_min"] > 0]
    print(f"outside the resolution band: {len(outside)} of {len(here)}"
          f"; all with rel_r_min < 0: {bool((outside['rel_r_min'] < 0).all())}")
    print(f"excess shortfall, median:  under-predicted {under['excess_shortfall'].median():+.5f}"
          f"   over-predicted {over['excess_shortfall'].median():+.5f}")
    figure(here, ref, args.tag)


if __name__ == "__main__":
    main()
