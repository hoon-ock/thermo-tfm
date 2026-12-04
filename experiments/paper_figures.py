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
#: inherits F3's availability point. It is also the skeleton's named case,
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
#: * `S3` -- the matched pretraining control. It supported a main message
#:   about domain priors until that message was dropped (user, 2026-12-03);
#:   it stays as a supplementary result answering the reader who asks
#:   whether anyone tried building thermodynamics in.
#: * `S4` -- the per-mixture distribution behind F6.
#:
#: **The supplement is ordered by the body, not by the main message** (user,
#: 2026-12-03). The control was `S1` while the Main message block was counted
#: as its first mention; the order now follows the results sections, where R4
#: reaches the coupling before anything reaches the control.
#:
#: **The order is first mention in the text, not topic** (user, 2026-12-03).
#: R2 reaches the VLE ladder and R3 the parity grid, so the ladder is F2 and
#: the grid F3 even though the grid is the earlier result. The supplement is
#: not reordered with them: S1 is first named where main message (b) hands
#: its argument to the supplement, which is ahead of R4's reference to S2.
FIGURES = (
    ("F1", "F1_context_schematic.png", "property",
     "the two ways a mixture property is obtained -- a structure-based "
     "estimate or a correlation fitted to the measurements, against the "
     "same measurements placed in a frozen model's context -- then one "
     "mixture through that route: what is measured, what the model "
     "predicts from a handful of it, and the curve a column is stepped off",
     "paper_figures.py", ()),
    ("F2", "F2_shrinkage_parity.png", "property",
     "measurements identify the mixture: the k = 0 prediction is hedged "
     "towards the mean (slope 0.69) and five points remove it (0.95), with "
     "UNIFAC and the k-point NRTL fit as controls; the other seven grids of "
     "the family are in reports/figures/parity/",
     "report_learning_curves.py", ("parity/parity_d2_spread.png",)),
    ("F3", "F3_practice_and_context.png", "property",
     "what practice cannot answer, what target measurements buy, and what "
     "context measurements buy, on D1-D3: UNIFAC resolves no group "
     "assignment for a single one of D3's 104 ionic-liquid systems and a "
     "k-point fit has nothing to fit at k = 0 anywhere, the models cross "
     "practice on all three datasets, and 50 to 2,000 context rows walks "
     "every method down and to the left so the interval tracks the accuracy",
     "report_learning_curves.py", ()),
    ("F4", "F4_vle_k_ladder.png", "property",
     "a handful of measurements beats practice on all three VLE quantities: "
     "bubble-point pressure, vapour composition and relative volatility, "
     "against UNIFAC which cannot read a measurement",
     "report_vle.py", ("pxy/pxy_vle_d2_k.png",)),
    ("F5", "F5_process_chain.png", "design",
     "the chain from a predicted activity coefficient to a simulated column, "
     "read left to right, for one mixture whose design lands inside the "
     "reference's own resolution and one whose reflux does not while its "
     "duty and distillate still do",
     "report_process_chain.py", ()),
    ("F6", "F6_design_ladder.png", "design",
     "one measurement spread across the composition range makes the column "
     "buildable: a design comes out, and its reflux, purity and duty land "
     "inside the reference's own resolution more often than UNIFAC's do",
     "report_process_viability.py", ()),
    ("S1", "S1_gibbs_duhem_demo.png", "property",
     "what the coupling violation is, on three mixtures ranked best, median "
     "and worst, at k = 0, 2 and 5: the model's second activity coefficient "
     "against the one integrating its first implies, with the gap shaded. "
     "Measurements shrink the gap and do not close it -- S2 then counts "
     "it over every mixture against the floor",
     "report_gibbs_duhem.py",
     ("gibbs_duhem/gibbs_duhem_demo_d2_spread.png",)),
    ("S2", "S2_area_test_floor.png", "property",
     "accurate but not consistent: the Redlich-Kister area test rejects the "
     "predicted curves at every rung while their accuracy reaches the floor "
     "of a fit that is consistent by construction. Supplementary by the same "
     "R4 keeps the result and quotes it from `gibbs_duhem_*`; S1 shows "
     "the violation and this counts it",
     "report_gibbs_duhem.py",
     ("gibbs_duhem/gibbs_duhem_fit_d2_spread.png",)),
    ("S3", "S3_pretraining_control.png", "property",
     "building thermodynamics into the pretraining did not help: against a "
     "matched control that differs only in prior content, the thermodynamic "
     "variant is the worst of frozen / control / thermodynamic on all three "
     "datasets and every rung. Supplementary, and no longer the evidence "
     "for a headline: the main text makes no claim about domain priors "
     "(user, 2026-12-03), it simply never uses one",
     "report_learning_curves.py", ("s36_variant_contrast.png",)),
    ("S4", "S4_design_by_system.png", "design",
     "the design ladder one row per mixture, which is where the ranking "
     "reverses: the method that wins the aggregate is not the method that "
     "wins every mixture. Supplementary (user, 2026-12-03) -- F6 carries "
     "the result and this is the distribution behind it",
     "report_process_viability.py",
     ("process/process_systems_spread_k1.png",)),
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
SCHEMATIC_TYPE = {"lane": 16.5, "box": 15.0, "note": 13.5, "arrow": 13.5}

TFM_COLOR = METHOD_COLORS["tabpfn"]
UNIFAC_COLOR = METHOD_COLORS["unifac"]
NRTL_COLOR = METHOD_COLORS["nrtl_fit_target"]

#: The mixture F1 demonstrates on, and the rungs it draws. **The median of
#: the three ranked demonstrations, not the best one** -- the whole figure is
#: an illustration, and illustrating with the best case is the one thing an
#: illustration must not do. Its bubble-point error runs 5.56% -> 4.57% ->
#: 0.36% over the rungs (`pxy_demo_d2_spread_systems.csv`), so the rung where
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
PXY_DEMO = "pxy_demo_d2_spread"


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
    number, which is where the interval in F3's lower row and the word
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
    cols = [(0.030, 0.105, "comp-1\ndescriptors"),
            (0.140, 0.105, "comp-2\ndescriptors"),
            (0.250, 0.050, "$T$"),
            (0.305, 0.050, "$x_1$"),
            (0.365, 0.070, r"$\ln\gamma$")]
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
    ax.text(0.030, top - (n_ctx + 1) * row_h - 0.015,
            "measured rows — other mixtures, and this one",
            ha="left", va="top", fontsize=SCHEMATIC_TYPE["note"],
            color="#44687f")
    ax.text(0.448, top - n_ctx * row_h - row_h * 0.39,
            "the row\nasked for", ha="left", va="center",
            fontsize=SCHEMATIC_TYPE["note"], color="#c2662a",
            linespacing=1.2)
    ax.text(0.030, 1.055, "What the model is given — one table",
            ha="left", va="bottom", fontsize=SCHEMATIC_TYPE["lane"],
            weight="bold", color="#333333")

    # -- the model.
    _box(ax, 0.548, 0.48, 0.140, 0.30,
         "Tabular\nfoundation model\n\nas released,\nnothing fitted",
         color=TFM_COLOR, fill="#f3fbf8", lw=2.1,
         size=SCHEMATIC_TYPE["note"])
    _arrow(ax, 0.512, 0.63, 0.548, 0.63, color=TFM_COLOR)
    _arrow(ax, 0.688, 0.63, 0.712, 0.63, color=TFM_COLOR)

    # -- the output: a distribution, which is where the interval comes from.
    gx0, gx1, gy0, gy1 = 0.710, 0.930, 0.40, 0.84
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
    ax.text(mid, gy0 - 0.165,
            "how often it contains the measurement\nis the coverage F3 reports",
            ha="center", va="top", fontsize=SCHEMATIC_TYPE["note"],
            color="#555555", style="italic", linespacing=1.25)
    ax.text(mid, gy1 + 0.035, "median", ha="center", va="bottom",
            fontsize=SCHEMATIC_TYPE["note"], color=TFM_COLOR)
    ax.text(gx1 + 0.012, gy0, r"$\ln\gamma$", ha="left", va="center",
            fontsize=SCHEMATIC_TYPE["note"], color="#333333")
    ax.text(0.710, 1.055,
            "What comes back — a distribution, not a number",
            ha="left", va="bottom", fontsize=SCHEMATIC_TYPE["lane"],
            weight="bold", color=TFM_COLOR)

    # -- practice, as the branch that stops early.
    ax.text(0.030, 0.045,
            "Current practice reads one column of this table or the other: "
            "UNIFAC the structure and no measurement, an NRTL fit the $k$ "
            "measurements and nothing else.",
            ha="left", va="center", fontsize=SCHEMATIC_TYPE["note"],
            color="#777777")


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


def _draw_xy(ax, rect) -> None:
    """The isobaric x-y curve: equilibrium against the 45 degree line."""
    place = _inset(ax, rect)
    grid = np.linspace(0, 1, 200)
    ax.plot(*place([0, 1], [0, 1]), "-", color="#bbbbbb", lw=1.0, zorder=3)
    ax.plot(*place(grid, _mt_equilibrium(grid)), "-", color=TFM_COLOR,
            lw=2.0, zorder=4)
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


def _pipeline(ax) -> None:
    """How a predicted curve becomes a column, drawn rather than named.

    **The middle of this strip is the method itself** (user, 2026-12-03).
    It was five labelled boxes, and "McCabe-Thiele: R_min, stages" is a
    name rather than a picture -- a reader who does not already know the
    construction learns nothing from it. The equilibrium curve, the two
    operating lines, the q-line and the staircase are now drawn, so the
    step from a predicted x-y curve to a stage count is visible.

    Drawn on a constant-relative-volatility curve and not on a mixture;
    see :data:`MT_ALPHA`. No axis carries a number.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top, height = 0.30, 0.52
    _box(ax, 0.008, top, 0.118, height,
         r"$\ln\gamma(T, x_1)$" "\non a grid", color=TFM_COLOR,
         size=SCHEMATIC_TYPE["note"])
    _draw_xy(ax, (0.185, top, 0.135, height))
    _draw_mccabe_thiele(ax, (0.395, top, 0.175, height))
    _draw_column(ax, (0.645, top, 0.120, height))
    _box(ax, 0.838, top, 0.154, height,
         "reflux\ndistillate purity\nreboiler duty", color="#333333",
         fill="#f4f4f4", lw=1.3, size=SCHEMATIC_TYPE["note"])

    captions = [
        (0.067, "predicted"),
        (0.2525, "isobaric $x$–$y$"),
        (0.4825, "McCabe–Thiele"),
        (0.705, "rigorous MESH"),
        (0.915, "what it reached"),
    ]
    for x, text in captions:
        ax.text(x, top - 0.175, text, ha="center", va="top",
                fontsize=SCHEMATIC_TYPE["note"], color="#333333")
    for a, b in ((0.126, 0.185), (0.320, 0.395), (0.570, 0.645),
                 (0.765, 0.838)):
        _arrow(ax, a + 0.004, top + height / 2, b - 0.004, top + height / 2,
               color="#777777", lw=1.4)

    ax.text(0.008, 1.03, "How the prediction is used",
            ha="left", va="bottom", fontsize=SCHEMATIC_TYPE["lane"],
            weight="bold", color="#333333")
    ax.text(0.992, top - 0.30,
            "each read against a design built from the measured curve alone",
            ha="right", va="top", fontsize=SCHEMATIC_TYPE["note"],
            color="#555555", style="italic")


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
    """F1: how the two routes differ, then one mixture through ours.

    **The schematic alone was not enough** (user, 2026-12-03). A reader who
    meets the paper at its first figure should see the data, a prediction
    and the step to a column, not three boxes and an arrow -- the boxes say
    what is claimed and the panels say what it looks like.
    """
    demo = _pxy_demo()
    if demo is None:
        return None
    points, curves, systems = demo
    # The ranking table stores the pair as one string; capitalise each
    # component the way a journal sets it.
    name = " + ".join(compound_label(part.strip()) for part in
                      str(systems["system"].iloc[0]).split("+"))
    temperature = float(systems["T_grid_K"].iloc[0])

    fig = plt.figure(figsize=(16.0, 16.4))
    grid = fig.add_gridspec(3, 3, height_ratios=(0.96, 1.0, 0.78),
                            hspace=0.42, wspace=0.30)
    _input_output(fig.add_subplot(grid[0, :]))
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    _pipeline(fig.add_subplot(grid[2, :]))

    # The measurements are the same at every rung; only which of them the
    # model was shown changes, so one rung's rows are the measured set.
    obs = points[points["k"] == F1_RUNGS[0]].sort_values("x1")
    shots = points[(points["k"] == F1_RUNGS[1]) & points["is_shot"]]

    # -- (a) what a measurement set is.
    ax = axes[0]
    ax.plot(obs["x1"], obs["P_kPa"], "o", ms=5, mfc="none", mec="#111111",
            label="measured, against $x_1$ (liquid)")
    ax.plot(obs["y1"], obs["P_kPa"], "s", ms=5, mfc="#111111",
            mec="#111111", alpha=0.55,
            label="measured, against $y_1$ (vapour)")
    ax.set_xlabel("$x_1$, $y_1$   [mol/mol]")
    ax.set_ylabel("Pressure   [kPa]")
    ax.set_title("a   What is measured", loc="left", fontsize=16.5)
    # A frame here, not elsewhere: this panel's points run diagonally and
    # the legend sits on top of two of them whichever corner it picks.
    ax.legend(fontsize=13.0, loc="best", framealpha=0.92,
              facecolor="white", edgecolor="#dddddd")
    ax.grid(alpha=0.25)

    # -- (b) what the model predicts, rung by rung.
    ax = axes[1]
    ax.plot(obs["x1"], obs["P_kPa"], "o", ms=4.5, mfc="none", mec="#111111",
            zorder=2)
    shades = {0: 0.30, 2: 0.60, 5: 1.0}
    for k in F1_RUNGS:
        g = curves[(curves["k"] == k) & (curves["method"] == "tabicl")]
        if g.empty:
            continue
        ax.plot(g["x1"], g["P_kPa"], "-", color=TFM_COLOR,
                alpha=shades.get(k, 1.0), lw=2.0, zorder=3,
                label=f"TabICL, $k$ = {k}")
    u = curves[(curves["k"] == F1_RUNGS[0]) & (curves["method"] == "unifac")]
    if not u.empty:
        ax.plot(u["x1"], u["P_kPa"], "-.", color=UNIFAC_COLOR, lw=1.6,
                zorder=3, label="UNIFAC")
    if not shots.empty:
        ax.plot(shots["x1"], shots["P_kPa"], "o", ms=10, mfc="none",
                mec=TFM_COLOR, mew=2.2, zorder=5,
                label=f"the {len(shots)} given at $k$ = 2")
    ax.set_xlabel("$x_1$   [mol/mol]")
    ax.set_ylabel("Bubble-point pressure   [kPa]")
    # **The rungs differ by less than the line width here, and the figure
    # says so in numbers rather than letting the eye conclude they are the
    # same.** This mixture is the median of the three ranked
    # demonstrations, so most of the correction arrives between k = 2 and
    # k = 5; on the best of the three it has arrived by k = 2 and on the
    # worst the k = 0 curve misses visibly. Quoted from
    # `pxy_demo_d2_spread_systems.csv`, which is what ranked them.
    err = {int(r.k): float(r.P_mape_pct) for r in systems.itertuples()}
    note = "\n".join(
        f"$k$ = {k}:  {err[k]:.2f}% in $P$" for k in F1_RUNGS if k in err)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left",
                va="top", fontsize=13.0, color="#333333", linespacing=1.35)
    ax.set_title("b   What the model predicts", loc="left",
                 fontsize=16.5)
    ax.legend(frameon=False, fontsize=12.5, loc="best")
    ax.grid(alpha=0.25)

    # -- (c) the surface a column is designed on.
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1.0)
    ax.plot(obs["x1"], obs["y1"], "o", ms=5, mfc="none", mec="#111111",
            zorder=4, label="measured")
    for k in (F1_RUNGS[0], F1_RUNGS[-1]):
        g = curves[(curves["k"] == k) & (curves["method"] == "tabicl")]
        if g.empty:
            continue
        ax.plot(g["x1"], g["y1_pred"], "-", color=TFM_COLOR,
                alpha=shades.get(k, 1.0), lw=2.0, zorder=3,
                label=f"TabICL, $k$ = {k}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$x_1$   [mol/mol]")
    ax.set_ylabel("$y_1$   [mol/mol]")
    ax.set_title("c   The design curve", loc="left",
                 fontsize=16.5)
    ax.legend(frameon=False, fontsize=13.0, loc="lower right")
    ax.grid(alpha=0.25)

    for ax in axes:
        ax.tick_params(labelsize=14.0)
    # One header over the three panels, placed from the axes' own box.
    # A second title line on panel (a) ran under panel (b)'s title, and a
    # hand-placed `fig.text` landed inside panel (b).
    top = max(ax.get_position().y1 for ax in axes)
    fig.text(0.5, top + 0.055, f"{name}   ·   {temperature:.1f} K",
             ha="center", va="bottom", fontsize=17.0, color="#333333")
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = PAPER_FIGURE_DIR / "F1_context_schematic.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # The sidecar: every point and curve the three panels drew.
    drawn = pd.concat([
        obs.assign(panel="a_and_c", series="measured"),
        curves[curves["k"].isin(F1_RUNGS)].assign(panel="b_and_c"),
        shots.assign(panel="b", series="shot"),
    ], ignore_index=True)
    drawn["figure"] = "F1_context_schematic"
    drawn["rank_label"] = F1_RANK
    drawn.to_csv(PAPER_TABLE_DIR / "F1_context_schematic_data.csv",
                 index=False)
    return path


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
        # Every candidate at the selection rung, for the selection table;
        # then the two drawn mixtures at both rungs F5 shows.
        every, _config, resolution = chain.collect(
            None, PROCESS_TAG, CHAIN_PLACEMENT, CHAIN_K, None)
        cases_by_k = {
            k: chain.collect(None, PROCESS_TAG, CHAIN_PLACEMENT, k,
                             patterns)[0]
            for k, _style in chain.PAPER_RUNGS
        }
    except (FileNotFoundError, ValueError):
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
    path, drawn = chain.paper_chain_figure(
        cases_by_k, resolution, placement=CHAIN_PLACEMENT)
    # The same six panels as separate files, for judging one at a time.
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

    # F3 reads two committed tables rather than the prediction sweep, so it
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
            missing.append("F3")
        else:
            drawn.to_csv(PAPER_TABLE_DIR / "F3_practice_and_context_data.csv",
                         index=False)
    else:
        missing.append("F3")

    chain = chain_figure()
    if chain is None:
        missing.append("F5")

    head_path = PROCESS_TABLE_DIR / f"process_viability_{PROCESS_TAG}.csv"
    if head_path.exists():
        viability = _load("report_process_viability.py")
        path, drawn = viability.paper_ladder_figure(pd.read_csv(head_path))
        if path is None:
            missing.append("F6")
        else:
            drawn.to_csv(PAPER_TABLE_DIR / "F6_design_ladder_data.csv",
                         index=False)
    else:
        missing.append("F6")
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
