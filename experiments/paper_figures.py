"""Assemble the manuscript's numbered figures, F1-F7 and S1-S2, into one tree.

    python experiments/paper_figures.py

The set is the one `docs/PAPER_SKELETON.md` plans. The main text is in two
halves -- **F1-F4 the property**, **F5-F7 the design** -- and `S1`, `S2` are
the supplement's: the matched pretraining control behind main message (b), and
the area test displaced from the main text by F4. Six of the nine are step
figures promoted unchanged, because the picture a step already drew is the
picture the paper wants. F1 is a schematic with no data behind it, F5 is two
step figures set one above the other, and F6 is the spread row of the design
ladder, drawn here from the committed table because the step's own figure
carries all three shot placements and the paper's claim is about one of them.

A reader assembling the manuscript should not have to know which is which, so
this script puts all nine under one directory with one naming scheme, and
writes `reports/tables/paper/figure_manifest.csv` recording for each: whether
it is main text or supplement, the claim it supports, the script that drew it,
the step figures it was built from, and their SHA-256.

**The hashes are the point of the manifest.** A promoted figure is a copy, and
a copy can drift from its source without anyone noticing; `tests/
test_paper_figures.py` reads the manifest and asserts that each copy is still
byte-identical to the step figure it names, and that each source of the
composed figure still hashes to what was composed. A stale copy fails the suite
instead of reaching a reviewer.

Figures that read a full sweep are not re-rendered here -- `report_*.py` refuse
to run from a partial set of cells, which is the guard that exists because this
project once overwrote committed three-seed tables with one seed's values. This
script only copies what those scripts already produced, or reads their
committed tables.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import (FancyArrowPatch,  # noqa: E402
                                FancyBboxPatch, Rectangle)

from thermotfm.config import REPO_ROOT  # noqa: E402
from thermotfm.reports.figures import (FIGURE_DIR,  # noqa: E402
                                       TYPE, panel_tag,
                                       METHOD_COLORS, PAPER_FIGURE_DIR,
                                       PAPER_TABLE_DIR, compound_label)

EXPERIMENTS = Path(__file__).resolve().parent
PROCESS_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "process"

#: The step 5 run the design half reports. The 33 industrially named Tier A
#: mixtures; `process_quick5` is the five-mixture smoke run and is never the
#: paper's source.
PROCESS_TAG = "process_tiera"

#: The two mixtures F5 draws, as `(name pattern, role)`, in row order. One
#: design that lands inside the reference's own resolution and one that does
#: not, both at the rung R7's claim is made on.
#:
#: **Chosen against the drawn model, not inherited** (2026-12-03). The
#: `works` row was `styrene ethylbenzene` while the figure drew TabPFN; on
#: TabICL that mixture lands at 1.013 and 1.014 band widths — just *outside*
#: — and the contrast the figure exists for would have quietly collapsed
#: into "far outside against barely outside". Two of the config's four
#: `works` candidates are inside on all three metrics under TabICL, and this
#: is the **less** flattering of them (0.946 / 0.173 / 0.945 against
#: `styrene p-xylene`'s 0.919 / 0.228 / 0.916), for the same reason F1
#: demonstrates on the median-ranked mixture and not the best.
#:
#: The `fails` row is `dimethyl carbonate + isopropanol`, and the criterion
#: is **the only candidate where current practice produces no column at
#: all** (`n_designs_unifac` 0 against 15 for the other three), so the
#: figure's third column carries three empty slots and the design half
#: inherits F2's availability point. It is also the skeleton's named case,
#: and it is deliberately *not* the most dramatic failure — second of the
#: four by reflux error, behind `methyl acetate + methanol` — so the row
#: illustrates rather than advertises. Under TabICL it still fails the way
#: the point requires: reflux and duty outside at 2.7, distillate inside at
#: 0.26.
#:
#: Both criteria are scored for every candidate in
#: `reports/tables/paper/F5_chain_selection.csv`, which is what makes this
#: paragraph checkable rather than a claim.
#: The patterns are the config's own (`demo_systems` in
#: `configs/eval/process_tiera.yaml`), which match on "<comp1> <comp2>" with
#: no separator.
CHAIN_MIXTURES = (
    ("m-xylene styrene", "works"),
    ("dimethyl carbonate isopropanol", "fails"),
)
CHAIN_PLACEMENT = "spread"
CHAIN_K = 1

#: F5 carries the claim -- one measurement, two mixtures -- and the rungs
#: above it are the dose response, which is a supplementary question
#: (user, 2026-12-05).
CHAIN_MAIN_RUNGS = (1,)
CHAIN_SUPPLEMENT_RUNGS = (2, 5)
CHAIN_SUPPLEMENT_STEM = "S5_process_chain_rungs"

#: ``(id, filename, half, claim, source script, sources)``. ``sources`` are
#: step figures relative to `reports/figures/`; one of them, copied byte for
#: byte, means the figure is promoted. Empty means it is rendered here.
#:
#: **The `S` members are the supplement and the main numbering is contiguous
#: without them** (user, 2026-12-03). A main text numbered F1, F2, F4 is not a
#: thing a journal accepts, so whatever leaves the middle, the rest close up
#: behind it. What is in the supplement and why:
#:
#: * `S1`, `S2` -- the coupling, shown and then counted. R4 keeps the
#:   consistency result in the main text and quotes it from `gibbs_duhem_*`;
#:   only the pictures are here.
#: * `S4` -- the per-mixture distribution behind F5's design ladder. (The
#:   `F6_design_ladder_*` files under `reports/` are that ladder's own
#:   working name from before F5 and F6 were merged; they are not this
#:   manuscript's F6.)
#:
#: **The matched pretraining control moved out of the supplement** (user,
#: 2026-12-15). It was `S3`; it is now `F6`, in the discussion, where it
#: answers the reader who asks whether anyone tried building thermodynamics
#: in. The supplement therefore runs S1, S2, S4, S5, S6 with a hole at S3.
#: **The hole stays, deliberately** (user, 2026-12-15): renumbering S4-S6
#: down would move figure numbers co-authors are already commenting against,
#: which costs more right now than the gap does. It has to close before
#: submission, so `SUPPLEMENT_IDS` in tests/test_paper_figures.py pins the
#: present numbering and will fail the day it drifts by accident.
#:
#: **The supplement is ordered by the body, not by the main message** (user,
#: 2026-12-03). The control was `S1` while the Main message block was counted
#: as its first mention; the order now follows the results sections, where R4
#: reaches the coupling before anything reaches the control.
#:
#: **The order is first mention in the text, not topic** (user, 2026-12-03).
#: The supplement is not reordered with the main text: S1 is first named
#: where main message (b) hands its argument to the supplement, which is
#: ahead of R4's reference to S2.
#:
#: **The availability figure and the parity grid traded numbers** (user,
#: 2026-12-17). R2 reaches `practice_and_context` and R3 `shrinkage_parity`,
#: so the first is F2 and the grid F3 even though the grid is the earlier
#: result. This is the rule the paragraph above already stated; the table
#: had them the other way round and the text did not.
FIGURES = (
    ("F1", "F1_context_schematic.png", "property",
     "what a released model is given and how its answer becomes a column: "
     "the input table with the queried ln gamma empty and the distribution "
     "that comes back, then one mixture at k = 5 carried from the predicted "
     "coefficients through the isobaric x-y curve, the McCabe-Thiele "
     "construction and a rigorous MESH column to what it reached",
     "paper_figures.py", ()),
    ("F2", "F2_practice_and_context.png", "property",
     "what practice cannot answer, what target measurements buy, and what "
     "context measurements buy, on D1-D3: UNIFAC resolves no group "
     "assignment for a single one of D3's 104 ionic-liquid systems and a "
     "k-point fit has nothing to fit at k = 0 anywhere, the models cross "
     "practice on all three datasets, and 50 to 2,000 context rows walks "
     "every method down and to the left so the interval tracks the accuracy",
     "report_learning_curves.py", ()),
    ("F3", "F3_shrinkage_parity.png", "property",
     "measurements identify the mixture: the k = 0 prediction is hedged "
     "towards the mean and five points remove it, MAE 0.108-0.116 -> "
     "0.035-0.051 in ln gamma at R2 0.70-0.72 -> 0.78-0.96, with UNIFAC "
     "and the k-point NRTL fit as controls; the other seven grids of "
     "the family are in reports/figures/parity/",
     "report_learning_curves.py", ("parity/parity_d1_spread.png",)),
    ("F4", "F4_vle_k_ladder.png", "property",
     "what the error costs in the units a separation is specified in -- "
     "bubble-point pressure, vapour composition and relative volatility -- "
     "over the k ladder, against both halves of practice. UNIFAC cannot "
     "read a measurement and is beaten 3.9-6.0x at k = 5; the k-point NRTL "
     "fit can, and it is the harder half: no k = 0, a spike at k = 2 where "
     "two parameters meet two points, ahead of every released model at "
     "k = 1 (0.70-0.90x), and behind by only 1.00-1.44x at k = 5. Ratios "
     "in pxy_vle_d1_k_vs_practice.csv",
     "report_vle.py", ("pxy/pxy_vle_d1_k.png",)),
    ("F5", "F5_process_chain.png", "design",
     "the design half in one figure: the chain from a predicted activity "
     "coefficient to a simulated column, read left to right, for one mixture "
     "whose design lands inside the reference's own resolution and one whose "
     "reflux does not while its duty and distillate still do; then the "
     "ladder, where one measurement spread across the composition range "
     "makes the column buildable more often than UNIFAC does",
     "report_process_chain.py", ()),
    ("F6", "F6_pretraining_control.png", "property",
     "building thermodynamics into the pretraining did not help: against a "
     "matched control that differs only in prior content, the thermodynamic "
     "variant is the worst of frozen / control / thermodynamic on all three "
     "datasets and every rung. Main text (user, 2026-12-15), in the "
     "discussion: the body makes no claim about domain priors and this is "
     "the evidence that one was tried and did not pay",
     "report_learning_curves.py", ("s36_variant_contrast.png",)),
    ("S1", "S1_gibbs_duhem_demo.png", "property",
     "what the coupling violation is, on three mixtures ranked best, median "
     "and worst, at k = 0, 2 and 5: the model's second activity coefficient "
     "against the one integrating its first implies, with the gap shaded. "
     "Measurements shrink the gap and do not close it -- S2 then counts "
     "it over every mixture against the floor",
     "report_gibbs_duhem.py",
     ("gibbs_duhem/gibbs_duhem_demo_d1_spread.png",)),
    ("S2", "S2_area_test_floor.png", "property",
     "accurate but not consistent: the Redlich-Kister area test rejects the "
     "predicted curves at every rung while their accuracy reaches the floor "
     "of a fit that is consistent by construction. Supplementary by the same "
     "R4 keeps the result and quotes it from `gibbs_duhem_*`; S1 shows "
     "the violation and this counts it",
     "report_gibbs_duhem.py",
     ("gibbs_duhem/gibbs_duhem_fit_d1_spread.png",)),
    ("S4", "S4_design_by_system_spread_k1.png", "design",
     "the design ladder one row per mixture, which is where the ranking "
     "reverses: the method that wins the aggregate is not the method that "
     "wins every mixture. Supplementary (user, 2026-12-03) -- F6 carries "
     "the result and this is the distribution behind it",
     "report_process_viability.py",
     ("process/process_systems_spread_k1.png",)),
    ("S5", "S5_process_chain_rungs.png", "design",
     "the same two chains as F5 at the rungs above the one it draws: what a "
     "second measurement, and a fifth, do to the curve, the construction and "
     "the three outcomes. F5 carries the claim at k = 1 and this is the dose "
     "response behind it",
     "report_process_chain.py", ()),
    ("S6", "S6_mccabe_construction.png", "design",
     "how a design is read off one predicted curve, drawn on benzene + "
     "toluene at k = 1: the rectangle of 51 compositions by 11 temperatures "
     "a method is queried on and the bubble line solved through it, that "
     "line read as the isobaric x-y curve, and the McCabe-Thiele "
     "construction the stages, the feed stage and the reflux are taken off. "
     "Method detail behind the design half -- F5 shows what the chain "
     "produces and this shows how",
     "report_mccabe_demo.py",
     ("process/mccabe_construction_benzene_toluene_k1_spread.png",)),
)

#: The main text, in order, and the supplement. Derived from `FIGURES` so the
#: two cannot disagree about which figure is which.
MAIN = tuple(f for f, *_rest in FIGURES if f.startswith("F"))
SUPPLEMENTARY = tuple(f for f, *_rest in FIGURES if f.startswith("S"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(script: str):
    """Import a sibling experiment script by path.

    Kept rather than a `sys.path` insert so that `experiments/` stays a
    directory of scripts and not a package.
    """
    spec = importlib.util.spec_from_file_location(
        script.removesuffix(".py"), EXPERIMENTS / script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- F1: the schematic, over three panels of the real thing ----------------- #

#: Type sizes for the schematic strip. Above the repository default, because
#: that half of the figure is nearly all type and a reader takes it in at a
#: glance.
#: The schematic's own names, pointed at the one scale in `figures.TYPE`
#: (user, 2026-12-05): F1 used to be set two points smaller than every
#: figure beside it.
SCHEMATIC_TYPE = {"lane": TYPE["title"], "box": TYPE["box"],
                  "note": TYPE["note"], "arrow": TYPE["note"]}

TFM_COLOR = METHOD_COLORS["tabpfn"]
UNIFAC_COLOR = METHOD_COLORS["unifac"]
NRTL_COLOR = METHOD_COLORS["nrtl_fit_target"]

#: The mixture F1 demonstrates on, and the rungs it draws. **The median of
#: the three ranked demonstrations, not the best one** -- the whole figure is
#: an illustration, and illustrating with the best case is the one thing an
#: illustration must not do. Its bubble-point error runs 5.56% -> 4.57% ->
#: 0.36% over the rungs (`pxy_demo_d1_spread_systems.csv`), so the rung where
#: the measurements actually land is visible rather than asserted.
F1_RANK = "median"
F1_RUNGS = (0, 2, 5)

#: One mixture through all three panels (user, 2026-12-03). The `ln gamma`
#: demonstration family and the P-x-y family rank different mixtures and
#: share none, so a figure that wanted a measured curve, a prediction and a
#: column surface from one mixture had to pick a family. The P-x-y tables
#: carry all three; the `ln gamma` ones carry no pressure and no vapour
#: composition, so they cannot reach the process panel at all.
PXY_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "pxy"
PXY_DEMO = "pxy_demo_d1_spread"


def _box(ax, x, y, w, h, text, *, color, fill="#ffffff", lw=1.6,
         size=SCHEMATIC_TYPE["box"], weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.03",
        linewidth=lw, edgecolor=color, facecolor=fill, zorder=2,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=size, color="#111111", weight=weight, zorder=3,
            linespacing=1.3)


def _arrow(ax, x0, y0, x1, y1, *, color="#444444", lw=1.5):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
        linewidth=lw, color=color, zorder=2, shrinkA=0, shrinkB=0,
    ))


def _input_output(ax) -> None:
    """What is handed to the model, what comes back, and where the band is from.

    **The three things the schematic has to say** (user, 2026-12-03). First
    that the input is a *table*: measured rows from other mixtures plus
    whatever rows exist for this one, with the target column filled in where
    it is known and empty where it is asked for. Second that the model is
    used as released -- nothing is fitted, the table is the whole of the
    conditioning. Third that what comes back is a **distribution** and not a
    number, which is where the interval in F2's lower row and the word
    "coverage" come from.

    **No invented numbers.** The cells are drawn as marks, not values, and
    the distribution has no tick labels: everything here is a statement
    about shape, and every number in the paper is in a panel with data
    behind it.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # -- the input table.
    # The table sits right of centre-left so the two block names fit beside
    # it, horizontally, where they are read without turning the page.
    cols = [(0.145, 0.092, "comp-1\ndescriptors"),
            (0.247, 0.092, "comp-2\ndescriptors"),
            (0.349, 0.046, "$T$"),
            (0.405, 0.046, "$x_1$"),
            (0.461, 0.064, r"$\ln\gamma$")]
    top, row_h, n_ctx = 0.80, 0.082, 4
    for x, w, head in cols:
        ax.text(x + w / 2, top + 0.035, head, ha="center", va="bottom",
                fontsize=SCHEMATIC_TYPE["note"], color="#333333",
                linespacing=1.2)
    rng = np.random.default_rng(0)
    for r in range(n_ctx + 1):
        y = top - r * row_h
        query = r == n_ctx
        for x, w, _head in cols:
            face = "#eef6fb" if not query else "#fdf3ec"
            ax.add_patch(Rectangle((x, y - row_h * 0.78), w, row_h * 0.78,
                                   facecolor=face, edgecolor="#c9d4dc",
                                   linewidth=0.8, zorder=2))
        for x, w, _head in cols[:-1]:
            # Marks, not numbers: the figure is about the shape of the
            # input, and a plausible-looking value is a number nothing
            # stands behind.
            for j in range(3 if w > 0.08 else 1):
                cx = x + w * (j + 0.5) / (3 if w > 0.08 else 1)
                ax.plot([cx - w * 0.10, cx + w * 0.10],
                        [y - row_h * 0.39] * 2, "-", color="#7f9bb0",
                        lw=1.6, zorder=3)
        xg, wg, _ = cols[-1]
        if query:
            ax.text(xg + wg / 2, y - row_h * 0.39, "?", ha="center",
                    va="center", fontsize=SCHEMATIC_TYPE["box"],
                    color="#c2662a", weight="bold", zorder=3)
        else:
            ax.plot([xg + wg * 0.4 - 0.012, xg + wg * 0.4 + 0.012],
                    [y - row_h * 0.39] * 2, "-", color="#7f9bb0", lw=1.6,
                    zorder=3)
    # **Two marks, not two sentences** (user, 2026-12-05). What the table is
    # saying is which rows are given and which row is asked for, and a label
    # beside each block says it in two words.
    left = cols[0][0]
    ctx_hi, ctx_lo = top + 0.004, top - (n_ctx - 1) * row_h - row_h * 0.78
    q_hi = top - n_ctx * row_h + 0.004
    q_lo = q_hi - row_h * 0.78 - 0.004
    # A rule down each block's left edge with its name beside it: which rows
    # are given, and which row is being asked about.
    for lo, hi, colour, text in (
            (ctx_lo, ctx_hi, "#44687f", "Context"),
            (q_lo, q_hi, "#c2662a", "New\nsystem\npredict"),
    ):
        ax.plot([left - 0.014] * 2, [lo, hi], "-", color=colour, lw=2.4,
                solid_capstyle="butt", zorder=3)
        ax.text(left - 0.026, 0.5 * (lo + hi), text, ha="right", va="center",
                fontsize=SCHEMATIC_TYPE["note"], color=colour,
                linespacing=1.2)

    # -- the model.
    _box(ax, 0.600, 0.48, 0.140, 0.30,
         "Tabular\nfoundation model\n\nas released,\nnothing fitted",
         color=TFM_COLOR, fill="#f3fbf8", lw=2.1,
         size=SCHEMATIC_TYPE["note"])
    _arrow(ax, 0.556, 0.63, 0.600, 0.63, color=TFM_COLOR)
    _arrow(ax, 0.740, 0.63, 0.768, 0.63, color=TFM_COLOR)

    # -- the output: a distribution, which is where the interval comes from.
    gx0, gx1, gy0, gy1 = 0.766, 0.966, 0.40, 0.84
    t = np.linspace(-3.4, 3.4, 241)
    dens = np.exp(-0.5 * t ** 2)
    x = gx0 + (t - t[0]) / (t[-1] - t[0]) * (gx1 - gx0)
    y = gy0 + dens / dens.max() * (gy1 - gy0)
    band = np.abs(t) <= 1.645
    ax.fill_between(x[band], gy0, y[band], color=TFM_COLOR, alpha=0.22,
                    zorder=2)
    ax.plot(x, y, "-", color=TFM_COLOR, lw=2.0, zorder=3)
    ax.plot([gx0, gx1], [gy0, gy0], "-", color="#555555", lw=1.1, zorder=3)
    mid = gx0 + 0.5 * (gx1 - gx0)
    ax.plot([mid, mid], [gy0, gy1], "-", color=TFM_COLOR, lw=1.4, zorder=4)
    for edge in (x[band][0], x[band][-1]):
        ax.plot([edge, edge], [gy0, gy0 + 0.055], "-", color=TFM_COLOR,
                lw=1.4, zorder=4)
    ax.annotate("", xy=(x[band][0], gy0 - 0.055),
                xytext=(x[band][-1], gy0 - 0.055),
                arrowprops={"arrowstyle": "<->", "color": TFM_COLOR,
                            "lw": 1.3})
    ax.text(mid, gy0 - 0.085, "90% interval", ha="center", va="top",
            fontsize=SCHEMATIC_TYPE["note"], color=TFM_COLOR)
    ax.text(mid, gy1 + 0.035, "median", ha="center", va="bottom",
            fontsize=SCHEMATIC_TYPE["note"], color=TFM_COLOR)
    ax.text(gx1 + 0.012, gy0, r"$\ln\gamma$", ha="left", va="center",
            fontsize=SCHEMATIC_TYPE["note"], color="#333333")



#: The illustrative equilibrium curve the pipeline strip is drawn on:
#: constant relative volatility, `y = a x / (1 + (a - 1) x)`. **Not a
#: mixture.** The strip shows *how* a column is stepped off, and a real
#: mixture there would invite the reader to take the stage count for a
#: result; the separation drawn is the textbook one, with no numbers on
#: either axis. Every real curve in this paper is in a panel with data
#: behind it.
MT_ALPHA = 2.5
MT_XD, MT_XB, MT_ZF = 0.95, 0.05, 0.50
MT_REFLUX_FACTOR = 1.5


def _mt_equilibrium(x):
    return MT_ALPHA * x / (1.0 + (MT_ALPHA - 1.0) * x)


def _mt_inverse(y):
    return y / (MT_ALPHA - (MT_ALPHA - 1.0) * y)


def _mccabe_thiele():
    """``(rectifying, stripping, staircase)`` for the illustrative curve.

    A saturated-liquid feed, so the q-line is vertical at `z_F` and the
    pinch is where it meets the equilibrium curve. The minimum reflux
    follows from the rectifying line through `(x_D, x_D)` and that pinch;
    the drawn reflux is `1.5 R_min`, which is the factor the design half
    uses. The staircase is stepped the way it is read: horizontal to the
    equilibrium curve, vertical to whichever operating line applies.
    """
    y_pinch = _mt_equilibrium(MT_ZF)
    r_min = (MT_XD - y_pinch) / (y_pinch - MT_ZF)
    r = MT_REFLUX_FACTOR * r_min
    slope = r / (r + 1.0)
    intercept = MT_XD / (r + 1.0)

    def rectifying(x):
        return slope * x + intercept

    y_feed = rectifying(MT_ZF)
    s_slope = (y_feed - MT_XB) / (MT_ZF - MT_XB)

    def stripping(x):
        return MT_XB + s_slope * (x - MT_XB)

    steps, x_cur, y_cur = [], MT_XD, MT_XD
    for _ in range(40):
        x_eq = _mt_inverse(y_cur)
        if x_eq <= MT_XB or x_eq >= x_cur:
            break
        steps.append(((x_cur, y_cur), (x_eq, y_cur)))     # horizontal
        y_next = rectifying(x_eq) if x_eq > MT_ZF else stripping(x_eq)
        y_next = max(y_next, MT_XB)
        steps.append(((x_eq, y_cur), (x_eq, y_next)))     # vertical
        x_cur, y_cur = x_eq, y_next
    return rectifying, stripping, steps


def _inset(ax, rect):
    """Map unit data coordinates into a sub-rectangle of a 0-1 axes."""
    x0, y0, w, h = rect

    def place(xs, ys):
        return (x0 + np.asarray(xs, dtype=float) * w,
                y0 + np.asarray(ys, dtype=float) * h)

    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="white",
                           edgecolor="#bbbbbb", linewidth=1.0, zorder=2))
    return place


def _unit(values):
    """`values` scaled onto [0, 1] for drawing inside a unit sub-rectangle."""
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    return (v - lo) / (hi - lo) if hi > lo else np.full_like(v, 0.5)


def _draw_ln_gamma(ax, rect, curve) -> None:
    """The model's two activity coefficients against composition.

    **The first stage of the pipeline is the real prediction**, so the strip
    begins with the quantity the paper measures rather than with a box
    naming it. Both coefficients are drawn on one axis -- the pair is what
    modified Raoult's law consumes at the next stage, and it is also what
    the consistency metrics are about.

    No tick numbers: the shape is the statement, and every number in this
    paper sits in a panel with an axis.
    """
    place = _inset(ax, rect)
    x = curve["x1"].to_numpy(float)
    both = np.concatenate([curve["ln_gamma1"].to_numpy(float),
                           curve["ln_gamma2"].to_numpy(float)])
    scaled = _unit(both)
    n = len(x)
    ax.plot(*place(x, scaled[:n]), "-", color=TFM_COLOR, lw=2.0, zorder=4)
    ax.plot(*place(x, scaled[n:]), "-", color=TFM_COLOR, lw=2.0, zorder=4,
            alpha=0.45)
    ax.text(rect[0] + 0.010, rect[1] + rect[3] - 0.03, r"$\ln\gamma$",
            ha="left", va="top", fontsize=SCHEMATIC_TYPE["note"],
            color="#555555")
    ax.text(rect[0] + rect[2] - 0.010, rect[1] + 0.02, "$x$", ha="right",
            va="bottom", fontsize=SCHEMATIC_TYPE["note"], color="#555555")


def _draw_xy(ax, rect, curve=None) -> None:
    """The isobaric x-y curve: equilibrium against the 45 degree line.

    Drawn from `curve` when one is given -- the vapour composition the
    previous stage's coefficients imply, for the mixture the strip follows
    -- and from the illustrative constant-volatility curve otherwise.
    """
    place = _inset(ax, rect)
    ax.plot(*place([0, 1], [0, 1]), "-", color="#bbbbbb", lw=1.0, zorder=3)
    if curve is None:
        grid = np.linspace(0, 1, 200)
        ax.plot(*place(grid, _mt_equilibrium(grid)), "-", color=TFM_COLOR,
                lw=2.0, zorder=4)
    else:
        ax.plot(*place(curve["x1"].to_numpy(float),
                       curve["y1_pred"].to_numpy(float)),
                "-", color=TFM_COLOR, lw=2.0, zorder=4)
    ax.text(rect[0] + 0.012, rect[1] + rect[3] - 0.03, "$y$", ha="left",
            va="top", fontsize=SCHEMATIC_TYPE["note"], color="#555555")
    ax.text(rect[0] + rect[2] - 0.012, rect[1] + 0.02, "$x$", ha="right",
            va="bottom", fontsize=SCHEMATIC_TYPE["note"], color="#555555")


def _draw_mccabe_thiele(ax, rect) -> None:
    """The same curve with the construction a stage count is read from."""
    place = _inset(ax, rect)
    grid = np.linspace(0, 1, 200)
    rectifying, stripping, steps = _mccabe_thiele()
    ax.plot(*place([0, 1], [0, 1]), "-", color="#bbbbbb", lw=1.0, zorder=3)
    ax.plot(*place(grid, _mt_equilibrium(grid)), "-", color=TFM_COLOR,
            lw=2.0, zorder=4)
    # Operating lines and the saturated-liquid q-line.
    upper = np.linspace(MT_ZF, MT_XD, 50)
    lower = np.linspace(MT_XB, MT_ZF, 50)
    ax.plot(*place(upper, rectifying(upper)), "-", color="#A03050", lw=1.5,
            zorder=5)
    ax.plot(*place(lower, stripping(lower)), "-", color="#A03050", lw=1.5,
            zorder=5)
    ax.plot(*place([MT_ZF, MT_ZF], [MT_ZF, rectifying(MT_ZF)]), "--",
            color="#555555", lw=1.1, zorder=5)
    for (xa, ya), (xb, yb) in steps:
        ax.plot(*place([xa, xb], [ya, yb]), "-", color="#333333", lw=1.1,
                zorder=6)
    for x, label, align in ((MT_XB, "$x_B$", "left"),
                            (MT_ZF, "$z_F$", "center"),
                            (MT_XD, "$x_D$", "right")):
        ax.plot(*place([x], [x]), "o", ms=4.0, color="#A03050", zorder=7)
        tx, ty = place([x], [0.0])
        ax.text(float(tx[0]), float(ty[0]) - 0.035, label, ha=align,
                va="top", fontsize=SCHEMATIC_TYPE["note"], color="#A03050")
    # Below the staircase, where the panel is empty: the curve and the
    # steps occupy the upper left and the operating lines the diagonal.
    ax.annotate("one step =\none stage",
                xy=(rect[0] + rect[2] * 0.26, rect[1] + rect[3] * 0.50),
                xytext=(rect[0] + rect[2] * 0.52, rect[1] + rect[3] * 0.17),
                arrowprops={"arrowstyle": "->", "color": "#333333",
                            "lw": 1.1, "shrinkB": 2},
                fontsize=SCHEMATIC_TYPE["note"], color="#333333",
                ha="left", va="bottom", linespacing=1.25)


def _draw_column(ax, rect) -> None:
    """A tray column with the three streams the outcomes are read from."""
    x0, y0, w, h = rect
    body_w = w * 0.34
    bx = x0 + (w - body_w) / 2
    ax.add_patch(FancyBboxPatch(
        (bx, y0 + h * 0.10), body_w, h * 0.78,
        boxstyle="round,pad=0.004,rounding_size=0.012", linewidth=1.6,
        edgecolor="#333333", facecolor="white", zorder=3))
    for i in range(6):
        ty = y0 + h * (0.20 + 0.115 * i)
        ax.plot([bx + body_w * 0.12, bx + body_w * 0.88], [ty, ty], "-",
                color="#999999", lw=1.0, zorder=4)
    # Feed in, distillate over the top, bottoms out of the reboiler.
    _arrow(ax, bx - w * 0.40, y0 + h * 0.50, bx, y0 + h * 0.50,
           color="#555555", lw=1.3)
    ax.text(bx - w * 0.44, y0 + h * 0.50, "feed", ha="right", va="center",
            fontsize=SCHEMATIC_TYPE["note"], color="#555555")
    _arrow(ax, bx + body_w / 2, y0 + h * 0.88, bx + body_w / 2,
           y0 + h * 1.02, color=TFM_COLOR, lw=1.3)
    ax.text(bx + body_w / 2 + 0.008, y0 + h * 1.03, "distillate $x_D$",
            ha="left", va="bottom", fontsize=SCHEMATIC_TYPE["note"],
            color=TFM_COLOR)
    _arrow(ax, bx + body_w / 2, y0 + h * 0.10, bx + body_w / 2, y0 - h * 0.04,
           color="#555555", lw=1.3)
    ax.text(bx + body_w / 2 + 0.008, y0 - h * 0.05, "bottoms",
            ha="left", va="top", fontsize=SCHEMATIC_TYPE["note"],
            color="#555555")


def _pipeline(ax, curve=None, label: str | None = None) -> None:
    """From the predicted activity coefficients to a column, in one strip.

    **One pipeline, not a data row and a schematic row** (user,
    2026-12-05). F1 used to carry three data panels above a five-box
    strip, which read as a result followed by a diagram; the question the
    lead figure has to answer is how the predicted `ln gamma` becomes a
    design, and that is one left-to-right chain.

    The first two stages are the real prediction for the mixture `label`
    names -- the two coefficients, and the vapour composition modified
    Raoult's law turns them into. The three after it are the construction,
    drawn on a constant-relative-volatility curve rather than on that
    mixture (see :data:`MT_ALPHA`): the strip shows *how* a column is
    stepped off, and a staircase on a real curve invites the stage count to
    be read as a result. F5 is where a real mixture is carried through.

    No axis in the strip carries a number.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top, height = 0.30, 0.52
    _draw_ln_gamma(ax, (0.012, top, 0.135, height), curve) if curve is not None \
        else _box(ax, 0.012, top, 0.135, height,
                  r"$\ln\gamma(T, x_1)$" "\non a grid", color=TFM_COLOR,
                  size=SCHEMATIC_TYPE["note"])
    _draw_xy(ax, (0.205, top, 0.135, height), curve)
    _draw_mccabe_thiele(ax, (0.400, top, 0.175, height))
    _draw_column(ax, (0.650, top, 0.120, height))
    _box(ax, 0.840, top, 0.152, height,
         "reflux\ndistillate purity\nreboiler duty", color="#333333",
         fill="#f4f4f4", lw=1.3, size=SCHEMATIC_TYPE["note"])

    captions = [
        (0.0795, "predicted by the model"),
        (0.2725, "isobaric $x$–$y$"),
        (0.4875, "McCabe–Thiele"),
        (0.710, "rigorous MESH"),
        (0.916, "what it reached"),
    ]
    for x, text in captions:
        ax.text(x, top - 0.175, text, ha="center", va="top",
                fontsize=SCHEMATIC_TYPE["note"], color="#333333")
    for a, b in ((0.147, 0.205), (0.340, 0.400), (0.575, 0.650),
                 (0.770, 0.840)):
        _arrow(ax, a + 0.004, top + height / 2, b - 0.004, top + height / 2,
               color="#777777", lw=1.4)

    # Which mixture the first two stages are, and at which rung -- the only
    # place in the strip where anything is named.
    if label:
        ax.text(0.012, top + height + 0.085, label, ha="left", va="bottom",
                fontsize=SCHEMATIC_TYPE["note"], color="#555555")


def _pxy_demo() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """The three committed tables behind F1's panels, or `None`."""
    paths = {k: PXY_TABLE_DIR / f"{PXY_DEMO}_{k}.csv"
             for k in ("points", "curves", "systems")}
    if any(not p.exists() for p in paths.values()):
        return None
    frames = {k: pd.read_csv(p) for k, p in paths.items()}
    out = []
    for key in ("points", "curves", "systems"):
        f = frames[key]
        out.append(f[f["rank_label"] == F1_RANK].copy())
    if any(f.empty for f in out):
        return None
    return tuple(out)


def schematic_figure() -> Path | None:
    """F1: what the model is given, and how what it returns becomes a column.

    Two bands. The first is the input and the output: a table whose rows
    are the context and whose last row is the system being asked about,
    the model as released, and a predictive distribution rather than a
    number. The second is the pipeline that distribution feeds -- the
    predicted pair of activity coefficients, the vapour composition they
    imply, the construction a stage count is read from, the column, and
    the three quantities a design is judged on.

    **It was three data panels above a five-box strip until 2026-12-05**
    (user). The panels read as a result rather than as a step, and the
    strip beneath repeated in boxes what they had just shown. One chain
    says the same thing once.

    The first two stages are the real prediction for the median-ranked
    demonstration mixture at the top rung; everything after them is the
    construction, drawn without numbers. Returns `None` when the P-x-y
    demonstration tables are absent, which is the state of a fresh
    checkout.
    """
    demo = _pxy_demo()
    if demo is None:
        return None
    _points, curves, systems = demo
    name = " + ".join(compound_label(part.strip()) for part in
                      str(systems["system"].iloc[0]).split("+"))
    temperature = float(systems["T_grid_K"].iloc[0])

    rung = F1_RUNGS[-1]
    curve = curves[(curves["k"] == rung) & (curves["method"] == "tabicl")]
    curve = curve.sort_values("x1")
    if curve.empty or "ln_gamma1" not in curve:
        return None

    fig = plt.figure(figsize=(16.0, 8.4))
    # The two bands draw inside the middle of their own axes, so a positive
    # gap between them reads as a hole; they are pulled together instead.
    grid = fig.add_gridspec(2, 1, height_ratios=(1.0, 0.92), hspace=-0.16)
    _input_output(fig.add_subplot(grid[0]))
    _pipeline(fig.add_subplot(grid[1]), curve=curve,
              label=f"{name}   ·   {temperature:.1f} K   ·   $k$ = {rung}")
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = PAPER_FIGURE_DIR / "F1_context_schematic.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # The sidecar: the curve the first two stages drew.
    drawn = curve.assign(figure="F1_context_schematic", panel="pipeline")
    drawn.to_csv(PAPER_TABLE_DIR / "F1_context_schematic_data.csv",
                 index=False)
    return path

def _row_legend(fig, axes, *, sources, ncol, pad) -> None:
    """A legend under a band of rows, placed from that band's own box.

    The combined design figure has two vocabularies -- the chain's curves
    and the ladder's methods -- and one legend at the foot of the page
    would make a reader scan past the rows it belongs to.
    """
    handles, labels = [], []
    for source in sources:
        h, l = source.get_legend_handles_labels()
        for handle, label in zip(h, l, strict=True):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if not handles:
        return
    bottom = min(ax.get_position().y0 for row in axes for ax in row)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, bottom - pad), fontsize=TYPE["legend"],
               handlelength=2.2, columnspacing=1.6)


def _chain_legend(fig, axes) -> None:
    # Clear of the lower chain's axis label (user, 2026-12-14).
    # Methods first, then the construction's own marks: the columns were
    # swapped (2026-12-14) and the legend keeps the reading order it had.
    _row_legend(fig, axes, sources=(axes[0][1], axes[0][0]), ncol=5, pad=0.055)


def _ladder_legend(fig, axes) -> None:
    _row_legend(fig, axes, sources=(axes[0][0],), ncol=6, pad=0.062)


def chain_figure():
    """F5: the chain for two mixtures, one that works and one that does not.

    Drawn by `report_process_chain.py`, which owns the construction and the
    cross-check that the operating line on the page is the one that produced
    the scored `R_min`. This only names the two mixtures and hands back the
    sidecar.

    **It was a montage of two committed PNGs until 2026-12-03** (user). That
    was ten panels, two legends and a page and a half of height, with the
    works/fails comparison running down the long axis. The replacement is six
    panels read left to right, and the three outcome strips are one axis in
    units of the reference design's own resolution.

    Returns `None` when step 4's saved grids are not present, which is the
    normal state of a fresh checkout.
    """
    chain = _load("report_process_chain.py")
    patterns = ",".join(p for p, _role in CHAIN_MIXTURES)
    try:
        # Every candidate at the selection rung, for the selection table.
        every, _config, resolution = chain.collect(
            None, PROCESS_TAG, CHAIN_PLACEMENT, CHAIN_K, None)
    except (FileNotFoundError, ValueError):
        return None
    # Then the drawn mixtures at each rung the paper has a style for. A rung
    # the sweep was never run at is skipped rather than failing the figure:
    # `configs/eval/process_s4.yaml` stops at k = 2, so k = 5 is absent until
    # it is run, and the supplement draws whichever of its rungs exist.
    cases_by_k = {}
    for k, _style in chain.PAPER_RUNGS:
        try:
            cases_by_k[k] = chain.collect(
                None, PROCESS_TAG, CHAIN_PLACEMENT, k, patterns)[0]
        except (FileNotFoundError, ValueError):
            continue
    if CHAIN_K not in cases_by_k:
        return None
    cases = cases_by_k[CHAIN_K]
    by_group = {c["group"]: c for c in cases}
    chain.paper_selection_table(
        every, resolution, placement=CHAIN_PLACEMENT, k=CHAIN_K,
        chosen={g: c["sid"] for g, c in by_group.items()},
    ).to_csv(PAPER_TABLE_DIR / "F5_chain_selection.csv", index=False)
    ordered_sids = [by_group[role]["sid"] for _p, role in CHAIN_MIXTURES
                    if role in by_group]
    if len(ordered_sids) != len(CHAIN_MIXTURES):
        return None
    # Same row order at every rung.
    cases_by_k = {
        k: [c for sid in ordered_sids for c in v if c["sid"] == sid]
        for k, v in cases_by_k.items()
    }
    # **F5 and F6 are one figure** (user, 2026-12-05). The chain says what
    # the method does to one mixture and the ladder says how often it does
    # it; they were two figures making one argument, and a reader had to
    # hold the first while reading the second. Three rows: a chain per
    # mixture, then the ladder.
    head_path = PROCESS_TABLE_DIR / f"process_viability_{PROCESS_TAG}.csv"
    ladder_rows = pd.DataFrame()
    n_chain = len(CHAIN_MIXTURES)
    fig = plt.figure(figsize=(16.6, 4.7 * n_chain + 5.6))
    # **Two gaps, not one** (user, 2026-12-14). One `hspace` over all three
    # rows made the gap between the two chains as wide as the gap that has
    # to hold the chain legend, and the chains read as two figures. The
    # outer gap carries the legend; the inner one is just a row break.
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0 * n_chain, 0.80],
                             hspace=0.56)
    gs = outer[0].subgridspec(n_chain, 12, hspace=0.50, wspace=2.15)
    ladder_gs = outer[1].subgridspec(1, 12, wspace=1.5)
    chain_axes = [[fig.add_subplot(gs[r, 0:4]), fig.add_subplot(gs[r, 4:8]),
                   fig.add_subplot(gs[r, 8:12])] for r in range(n_chain)]
    path, drawn = chain.paper_chain_figure(
        cases_by_k, resolution, placement=CHAIN_PLACEMENT,
        rungs=CHAIN_MAIN_RUNGS, axes=chain_axes, legend=False)
    if drawn.empty:
        plt.close(fig)
        return None
    _chain_legend(fig, chain_axes)
    if head_path.exists():
        viability = _load("report_process_viability.py")
        ladder_axes = [[fig.add_subplot(ladder_gs[0, c * 3:(c + 1) * 3])
                        for c in range(4)]]
        _, ladder_rows = viability.paper_ladder_figure(
            pd.read_csv(head_path), axes=ladder_axes, legend=False,
            xlabel=False, letter_from=n_chain)
        if not ladder_rows.empty:
            # One axis label for the row, centred under it: four copies of
            # "Number of measurements, k" run into each other at this width.
            box = [ax.get_position() for ax in ladder_axes[0]]
            # Clear of the tick labels (user, 2026-12-14): at -0.016 the
            # shared axis label sat on the numbers under (d) and (e).
            fig.text(0.5 * (box[0].x0 + box[-1].x1),
                     min(b_.y0 for b_ in box) - 0.040,
                     "Number of measurements, $k$", ha="center", va="top",
                     fontsize=TYPE["axis"])
            _ladder_legend(fig, ladder_axes)
            ladder_rows.to_csv(
                PAPER_TABLE_DIR / "F5_design_ladder_data.csv", index=False)
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = PAPER_FIGURE_DIR / "F5_process_chain.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # The rungs above the claim, in the supplement: same two mixtures, same
    # three panels, the dose response rather than the result.
    s_path, s_drawn = chain.paper_chain_figure(
        cases_by_k, resolution, placement=CHAIN_PLACEMENT,
        rungs=CHAIN_SUPPLEMENT_RUNGS, stem=CHAIN_SUPPLEMENT_STEM,
        # The rung is this figure's subject, so its rows name it even when
        # only one of the supplement's rungs has been run.
        show_rung=True)
    if s_path is not None:
        s_drawn.to_csv(PAPER_TABLE_DIR / f"{CHAIN_SUPPLEMENT_STEM}_data.csv",
                       index=False)
        missing = [k for k in CHAIN_SUPPLEMENT_RUNGS if k not in cases_by_k]
        if missing:
            print(f"  {CHAIN_SUPPLEMENT_STEM}: no saved grid at "
                  f"k = {', '.join(str(k) for k in missing)} -- drawn without "
                  f"{'that rung' if len(missing) == 1 else 'those rungs'}")
    # The same panels as separate files, for judging one at a time.
    # Outside the paper tree on purpose; see `paper_chain_panels`.
    panels = chain.paper_chain_panels(cases_by_k, resolution)
    if panels:
        print(f"  {len(panels)} standalone chain panel(s) -> "
              f"{panels[0].parent.relative_to(REPO_ROOT)}")
    if path is None:
        return None
    drawn.to_csv(PAPER_TABLE_DIR / "F5_process_chain_data.csv", index=False)
    return path


# -- the collector ---------------------------------------------------------- #


def render() -> list[str]:
    """Draw the four figures the paper owns. Returns the ids that could not run."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    missing = []

    if schematic_figure() is None:
        missing.append("F1")

    # F2 reads two committed tables rather than the prediction sweep, so it
    # builds anywhere the repository is checked out.
    tables = REPO_ROOT / "reports" / "tables"
    unavail_path = tables / "s36_unavailable.csv"
    curve_path = tables / "s36_learning_curve.csv"
    traj = {
        ds: tables / "balance" / f"balance_trajectory_{ds}_spread_data.csv"
        for ds in ("d1", "d2", "d3")
    }
    if unavail_path.exists() and curve_path.exists():
        s36 = _load("report_learning_curves.py")
        path, drawn = s36.paper_context_figure(
            pd.read_csv(unavail_path), pd.read_csv(curve_path),
            {ds: pd.read_csv(f) for ds, f in traj.items() if f.exists()},
        )
        if path is None:
            missing.append("F2")
        else:
            drawn.to_csv(PAPER_TABLE_DIR / "F2_practice_and_context_data.csv",
                         index=False)
    else:
        missing.append("F2")

    # F5 is the whole design half now: the chain rows and the ladder.
    chain = chain_figure()
    if chain is None:
        missing.append("F5")
    return missing


def promote() -> list[str]:
    """Copy the five step figures into the paper tree. Returns the ids missing."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for fid, name, _half, _claim, _script, sources in FIGURES:
        if len(sources) != 1:
            continue
        source = FIGURE_DIR / sources[0]
        if not source.exists():
            missing.append(fid)
            continue
        shutil.copy2(source, PAPER_FIGURE_DIR / name)
    return missing


def manifest() -> pd.DataFrame:
    rows = []
    for fid, name, half, claim, script, sources in FIGURES:
        path = PAPER_FIGURE_DIR / name
        present = [s for s in sources if (FIGURE_DIR / s).exists()]
        rows.append({
            "figure": fid,
            "file": name,
            "section": "main" if fid in MAIN else "supplementary",
            "half": half,
            "claim": claim,
            "drawn_by": script,
            # One source, copied: the figure is a promotion and must stay
            # byte-identical to it. Two: composed. None: rendered here.
            "promoted_from": sources[0] if len(sources) == 1 else "",
            "source_files": ";".join(sources),
            "present": path.exists(),
            "sha256": _sha256(path) if path.exists() else "",
            "source_sha256": ";".join(
                _sha256(FIGURE_DIR / s) for s in sources
            ) if len(present) == len(sources) else "",
        })
    return pd.DataFrame(rows)


def main() -> None:
    stale = []
    if PAPER_FIGURE_DIR.exists():
        keep = {name for _f, name, *_rest in FIGURES}
        stale = [p for p in PAPER_FIGURE_DIR.iterdir()
                 if p.is_file() and p.name not in keep]
    for path in stale:
        path.unlink()

    missing = render() + promote()
    man = manifest()
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    man.to_csv(PAPER_TABLE_DIR / "figure_manifest.csv", index=False)

    if stale:
        print("removed " + ", ".join(sorted(p.name for p in stale))
              + "\n  (not in the planned set; the owning step keeps its own)")
    print(man[["figure", "file", "section", "half", "present",
               "promoted_from"]]
          .to_string(index=False))
    drifted = man[
        (man["promoted_from"] != "")
        & (man["sha256"] != man["source_sha256"])
        & man["present"]
    ]
    if len(drifted):
        raise SystemExit(
            "a promoted figure does not match its source:\n"
            + drifted[["figure", "promoted_from"]].to_string(index=False)
        )
    if missing:
        print(
            "\nnot built: " + ", ".join(sorted(set(missing)))
            + "\n  these need results/ or step figures that are not present "
              "locally; run the owning script on the cluster, or rsync its "
              "run directories back, then re-run this."
        )
    print(f"\nfigures in {PAPER_FIGURE_DIR}")
    print(f"manifest and sidecars in {PAPER_TABLE_DIR}")


if __name__ == "__main__":
    main()
