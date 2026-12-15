"""Figures, regenerated from saved results only."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from thermotfm.config import REPO_ROOT

FIGURE_DIR = REPO_ROOT / "reports" / "figures"

#: One place to set type size for every figure in the repository. Figures carry
#: no title and no caption -- the text that describes a figure belongs beside
#: it, not inside it -- so the axis labels and the legend are what a reader
#: reads, and they are sized for a printed page rather than for a screen.
#: Raised by about a quarter on 2026-12-03 (user: "as much as possible").
#: A figure in a two-column journal is printed at roughly half the width it
#: is drawn at, so type that is comfortable on a screen is marginal on the
#: page. The ceiling is set by the busiest panel in the repository rather
#: than by the roomiest: past this, the six-entry legends wrap and the
#: method labels on a category axis collide.
FONT_SIZES = {
    "font.size": 16.0,
    "axes.labelsize": 18.5,
    "axes.titlesize": 17.5,
    "xtick.labelsize": 16.0,
    "ytick.labelsize": 16.0,
    "legend.fontsize": 17.0,
    "legend.title_fontsize": 17.0,
    "figure.titlesize": 18.5,
}

matplotlib.rcParams.update(FONT_SIZES)

#: **One type scale for every figure** (user, 2026-12-05). `FONT_SIZES` sets
#: the rcParams, but a figure that writes a title, a note or a box label by
#: hand steps outside them, and four modules kept their own table of sizes:
#: the process chain set its titles at 21.0, the learning curves at 15.5 and
#: F1's schematic at 16.5, so three figures a page apart were three
#: typographies. Every hand-set size now names an entry here.
#:
#: `title` is a panel title or a panel letter; `note` is text inside a panel;
#: `box` is the label inside a schematic box. The three sizes that have an
#: rcParam equivalent are set from it, so the two cannot drift.
TYPE = {
    "title": FONT_SIZES["axes.titlesize"],
    "axis": FONT_SIZES["axes.labelsize"],
    "tick": FONT_SIZES["xtick.labelsize"],
    "legend": FONT_SIZES["legend.fontsize"],
    "note": 15.0,
    "box": 16.0,
}

#: Stable colour per method, so a method looks the same in every figure.
METHOD_COLORS = {
    # The controlled pair. Blue against orange is the strongest contrast in the
    # palette, and these two are compared in nearly every table.
    "toy_tfm_thermo": "#2a78d6",
    "toy_tfm_general": "#eb6834",
    # Frozen Tier 1 TFMs.
    "tabpfn": "#1baf7a",
    "tabicl": "#e34948",
    "causilo": "#e87ba4",
    "tabdpt": "#eda100",
    # Parametric physics baselines. They were one green hue family split by
    # lightness, which read nicely and failed: in a figure where `nrtl_fit` is
    # absent -- the cross-system benchmark, where it is a category error -- `unifac`
    "nrtl_fit": "#008300",
    "unifac": "#a0522d",
    # the k-ladder study's "NRTL fitted to the k target points" -- `nrtl_fit` restricted to
    # the measurements on the system being predicted, which is the only form of
    # that baseline cross-system admits (see `baselines/target_only.py`).
    "nrtl_fit_target": "#1a1a1a",
    # Generic machine-learning baselines: likewise.
    "gp": "#4a3aa7",
    "xgboost": "#9085e9",
    # the prior ablations prior-ablation arms. The hue encodes the knob: the four domain-ratio
    # arms are an ordered ramp from warm (no thermodynamics) through to dark
    # blue (all of it), echoing the orange/blue of the within-system study general/thermo
    "fb_ratio000": "#c25018",
    "fb_ratio025": "#a8c9ee",
    "fb_ratio050": "#6098dd",
    "fb_ratio100": "#1d5fae",
    "fb_nrtl": "#7b3fa0",
    "fb_three": "#0b7285",
    # the continued-pretraining run's controlled pair at production scale. Separated by
    # **lightness**
    "tabicl_thermo": "#08414f",
    "tabicl_general": "#7fb6d6",
    # References, deliberately neutral so they never read as a competitor.
    "constant": "#9a9a9a",
    "ground_truth": "#000000",
}

#: One colour per dataset, for the figures whose series are datasets rather
#: than methods. Kept apart from `METHOD_COLORS` deliberately: the two never
#: appear in one figure, and a dataset borrowing a method's hue would make
#: `tabpfn` green in one panel and `D3` green in the next.
DATASET_COLORS = {"D1": "#d8702f", "D2": "#3f6fb5", "D3": "#2f8f5b"}

#: What a dataset is **called in a figure** (user, 2026-12-03). `D1`, `D2`
#: and `D3` are this project's internal handles and they stay in the prose,
#: the tables and the file names -- a reader of the paper has met them by
#: then. A figure is read before the text around it and often on its own, so
#: it names the thing rather than the slot: a panel headed "Ionic liquids"
#: needs no key, and one headed "D3" needs the sentence that defines D3.
#:
#: Keyed by both the short handle and the split name, because the scripts
#: use whichever they happen to hold; :func:`dataset_label` takes either.
#: **The source archive is not in the title** (user, 2026-12-15). It was
#: "Binary VLE (ThermoML)" and the pair below it; the archive names the
#: provenance, which the Methods and the availability statement already
#: carry, and in a panel title it competes with the property being measured.
DATASET_LABEL = {
    "d1": "Binary VLE",
    "d2": "Infinite dilution",
    "d3": "Ionic liquids",
}

#: The same names where a tick label has to fit: two short lines, no source
#: archive. Used on category axes, never as a panel title.
DATASET_SHORT_LABEL = {
    "d1": "Binary\nVLE",
    "d2": "Infinite\ndilution",
    "d3": "Ionic\nliquids",
}

#: ``split name -> short handle``, so either spelling resolves.
DATASET_KEYS = {
    "d1_thermoml": "d1", "d2_brouwer": "d2", "d3_ilthermo": "d3",
    "d1": "d1", "d2": "d2", "d3": "d3",
    "D1": "d1", "D2": "d2", "D3": "d3",
}


#: Prefixes a chemical name can begin with that are **not** the start of the
#: parent name: locants, stereo descriptors and the italicised structural
#: prefixes. `2-methylpentane` is written `2-Methylpentane`, not
#: `2-methylpentane` and not `2-Methylpentane`'s wrong cousin `2-methylpentane`
#: with a capital on the locant.
_NAME_PREFIXES = frozenset(
    "n m o p d l r s e z " .split()
    + ["tert", "sec", "cis", "trans", "ortho", "meta", "para", "alpha",
       "beta", "gamma", "delta", "syn", "anti", "endo", "exo", "bis",
       "tris", "iso"]
)


def compound_label(name: str) -> str:
    """A chemical name with the parent capitalised, the way a journal sets it.

    `styrene` -> `Styrene`, `m-xylene` -> `m-Xylene`,
    `2-methylpentane` -> `2-Methylpentane`,
    `tert-butyl methyl ether` -> `tert-Butyl methyl ether`.

    **The locant keeps its case and the parent gets the capital**, which is
    the convention and also the only version that survives being read aloud:
    `M-Xylene` names nothing. Only the first parent word is touched -- the
    rest of a multi-word name stays lower case, as in `Butyl acetate`.

    A name that is already capitalised is returned unchanged, so a source
    that sets its own case is not fought with.
    """
    if not name:
        return name
    parts = name.split("-")
    for i, part in enumerate(parts):
        stripped = part.strip()
        if not stripped:
            continue
        # A locant (`1`, `1,2`), or one of the italic prefixes: skip it and
        # look at the next hyphen-separated piece.
        bare = stripped.rstrip("'").replace(",", "")
        if bare.isdigit() or stripped.lower() in _NAME_PREFIXES:
            continue
        if stripped[0].isalpha():
            parts[i] = part.replace(stripped, stripped[0].upper()
                                    + stripped[1:], 1)
        break
    return "-".join(parts)


def mixture_label(first: str, second: str, joiner: str = " + ") -> str:
    """Both components capitalised: `Styrene + Ethylbenzene`."""
    return joiner.join((compound_label(first), compound_label(second)))


def panel_tag(index: int) -> str:
    """The panel letter a caption points at: ``(a)``, ``(b)``, ``(c)``, ...

    One spelling for the whole figure family (user, 2026-12-05). The letters
    were plain `a` in some figures and `(a)` in others, which reads as two
    conventions rather than one when the figures sit a page apart.
    """
    return f"({chr(ord('a') + index)})"


def dataset_label(key: str, *, short: bool = False) -> str:
    """The figure-facing name of a dataset, from a handle or a split name.

    Falls back to the key itself rather than raising: a figure that gains a
    dataset before this table does should still draw.
    """
    handle = DATASET_KEYS.get(key, key)
    table = DATASET_SHORT_LABEL if short else DATASET_LABEL
    return table.get(handle, key)



#: ``(linestyle, marker)`` per method -- a redundant channel, so identity never
#: rests on hue alone.
METHOD_LABELS = {
    "tabpfn": "TabPFN", "tabicl": "TabICL", "causilo": "Causilo",
    "tabdpt": "TabDPT", "fb_three": "toy TFM (thermo prior)",
    "xgboost": "XGBoost", "unifac": "UNIFAC",
    "tabicl_general": "TabICL (control prior)",
    "tabicl_thermo": "TabICL (thermo prior)",
    "tabicl_s34": "TabICL (continued)",
    "nrtl_fit_target": "NRTL fit (k points)", "constant": "constant",
    "gp": "GP", "toy_tfm_thermo": "toy TFM (thermo prior)",
    "toy_tfm_general": "toy TFM (general prior)",
}


def method_label(method: str) -> str:
    """The name a legend should show for `method`; the key itself if unmapped."""
    return METHOD_LABELS.get(method, method)


#: Drawing and legend order, shared by every figure family so a reader moving
#: between them meets the methods in one order. The four released TFMs come
#: first, in the order the plan names them, then this project's own proposals,
#: then the generic machine-learning baselines, then the instruments and the
#: floor. `sorted()` -- what most of these scripts used -- gives Causilo first
#: and the toy TFM second, which reads as a ranking nobody intended.
METHOD_ORDER = (
    "tabpfn", "tabicl", "causilo", "tabdpt",
    "tabicl_thermo", "tabicl_general", "tabicl_s34",
    "toy_tfm_thermo", "toy_tfm_general",
    "fb_three", "fb_nrtl",
    "fb_ratio000", "fb_ratio025", "fb_ratio050", "fb_ratio100",
    "xgboost", "gp",
    "unifac", "nrtl_fit", "nrtl_fit_target", "practice",
    "constant", "ground_truth",
)


def order_methods(names) -> list[str]:
    """`names` in `METHOD_ORDER`, with anything unlisted after it, sorted.

    Unlisted keys are kept rather than dropped: a figure silently losing a
    series because a method was renamed is worse than one whose legend ends
    in an unfamiliar name.
    """
    seen = list(dict.fromkeys(names))
    known = [m for m in METHOD_ORDER if m in seen]
    return known + sorted(m for m in seen if m not in set(METHOD_ORDER))


METHOD_STYLES = {
    "toy_tfm_thermo": ("-", "o"),
    "toy_tfm_general": ("-", "s"),
    "tabpfn": ("-", "^"),
    "tabicl": ("-", "v"),
    "causilo": ("-", "D"),
    "tabdpt": ("-", "P"),
    "nrtl_fit": ("--", "x"),
    "unifac": ("-.", "+"),
    # Dashed, like `nrtl_fit`: the line style is what marks the parametric
    # physics family, and unlike hue it survives a figure that contains only
    # some of them.
    "nrtl_fit_target": ("--", "X"),
    "gp": ("--", "*"),
    "xgboost": ("-.", "d"),
    # Every the prior ablations arm is a model under evaluation, so all six are solid; the
    # marker carries the ramp position where a reader needs it in print.
    "fb_ratio000": ("-", "s"),
    "fb_ratio025": ("-", "^"),
    "fb_ratio050": ("-", "v"),
    "fb_ratio100": ("-", "o"),
    "fb_nrtl": ("-", "D"),
    "fb_three": ("-", "P"),
    # Both the continued-pretraining run arms are models under evaluation, so both are solid; the
    # markers mirror the within-system study pair they are the production-scale version of.
    "tabicl_thermo": ("-", "o"),
    "tabicl_general": ("-", "s"),
    "constant": (":", "."),
    "ground_truth": ("-", ""),
}

#: Baselines are hatched in bar charts, the same solid/dashed split as the lines.
_HATCHED = {m for m, (ls, _) in METHOD_STYLES.items() if ls != "-"}


def plain_log_ticks(ax, axis: str = "both",
                    subs: tuple[float, ...] = (1.0, 2.0, 5.0)) -> None:
    """Decimal tick labels on a log axis, at 1/2/5 per decade.

    Matplotlib labels every minor tick of a log axis in scientific form, and
    over a range narrower than a decade -- which is where these panels live --
    the labels collide: ``2 x 10^-1 3 x 10^-1 4 x 10^-1`` runs together as one
    string. Three ticks per decade written as plain decimals fit, and `subs`
    takes more of them where a panel spans less than a decade and three would
    leave only one or two labels on the axis.

    Lives here rather than in one report script because more than one figure
    family needs it, and two copies would be two things to keep true.
    """
    def fmt(v, _pos):
        if v <= 0:
            return ""
        if v >= 100:
            return f"{v:.0f}"
        if v >= 1:
            return f"{v:g}"
        digits = max(0, int(np.ceil(-np.log10(v))) + 1)
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")

    for name in (("x", "y") if axis == "both" else (axis,)):
        a = getattr(ax, f"{name}axis")
        a.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=20))
        a.set_major_formatter(FuncFormatter(fmt))
        a.set_minor_formatter(NullFormatter())


#: Type sizes for the curve demonstrations, a step above the repository
#: default (user, 2026-11-21). These figures are read differently from the
#: aggregate plots: a reader is looking at one mixture's curve and wants to
#: know which mixture, at what condition, with how many measurements -- so
#: the rung, the axis and the mixture name carry more of the reading than
#: they do on a plot whose content is a ranking.
DEMO_TYPE = {"title": TYPE["title"], "axis": TYPE["axis"],
             "subtitle": TYPE["note"]}


def row_headers(fig, items, *, subtitle_width: int = 24,
                subtitle_max_lines: int = 4, title_size: float = 16.0,
                subtitle_size: float = 11.0, ink: str = "#333333",
                pad_pt: float = 10.0, gap_pt: float = 14.0) -> None:
    """Row identities for a figure's grid, written outside the axes.

    `items` is one `(axes, title, subtitle)` per row, the axes being that
    row's leftmost. Two pieces of text, because they are two things: the
    title is what the row *is* and runs up the side in the axis type size;
    the subtitle is which mixture, or which condition, in a smaller face
    beside it.

    Outside, not inside. A system name annotated within the axes covers the
    curve it names -- it did exactly that in the demonstration figures, where
    a SMILES string ran through the measured points and a temperature was
    misread off the page because a curve crossed it.

    **All rows, in one call, because the point is that they line up.** An
    earlier version placed each row independently, anchored to its own
    y-axis label, and the rows then started at different depths: the anchor
    moves with the tick labels, and `-0.3` is wider than `0.10`. Here the
    column is measured once -- the leftmost rendered edge over every row --
    and both texts are placed in figure coordinates from that one number.

    Call it after the layout is final (`tight_layout`), since it reads where
    the axes actually ended up.
    """
    items = list(items)
    if not items:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    px = fig.dpi / 72.0

    rows = []
    for ax, title, subtitle in items:
        lines: list[str] = []
        if subtitle:
            # Each newline-separated segment wraps on its own, so a trailing
            # "391.4 K" keeps its own line instead of being pulled up behind
            # the mixture name.
            for segment in str(subtitle).split("\n"):
                lines.extend(textwrap.wrap(segment, subtitle_width) or [""])
            if len(lines) > subtitle_max_lines:
                lines = lines[:subtitle_max_lines]
                lines[-1] = lines[-1][: max(1, subtitle_width - 1)] + "\u2026"
        pos = ax.get_position()
        rows.append((title, lines,
                     ax.get_tightbbox(renderer).x0,
                     (pos.y0 + pos.y1) / 2.0))

    x_sub = min(r[2] for r in rows) - pad_pt * px
    texts = [
        fig.text(inv.transform((x_sub, 0))[0], ycen, "\n".join(lines),
                 ha="right", va="center", fontsize=subtitle_size, color=ink,
                 linespacing=1.35)
        for _title, lines, _x0, ycen in rows if lines
    ]
    if texts:
        fig.canvas.draw()
        x_edge = min(t.get_window_extent(renderer).x0 for t in texts)
    else:
        x_edge = x_sub
    # `rotation=90` with centred alignment centres the box on the point, so
    # half the glyph height sits to the right of it; shifting by that half
    # puts the right edge where the gap says it should be.
    x_title = x_edge - gap_pt * px - title_size * px / 2.0
    for title, _lines, _x0, ycen in rows:
        fig.text(inv.transform((x_title, 0))[0], ycen, title, rotation=90,
                 ha="center", va="center", fontsize=title_size, color=ink)


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#555555")


def _style(method: str) -> tuple[str, str]:
    return METHOD_STYLES.get(method, ("-", "o"))


#: Where the manuscript's own numbered figures live. Separate from the
#: per-step figures because the paper set is a *selection*: some of its
#: members are step figures promoted unchanged, and a reader assembling the
PAPER_FIGURE_DIR = FIGURE_DIR / "paper"

#: Sidecars for those figures -- one CSV of exactly what was plotted, so a
#: printed value can be checked without rerunning anything.
PAPER_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "paper"

#: Figures that study what a model is given and what that buys, and their
#: sidecars. There are eleven now, so they live together under names whose
#: first token says what the plot *is*:
PARITY_FIGURE_DIR = FIGURE_DIR / "parity"
PARITY_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "parity"

#: What the first token may be. `contextsize` was the second kind until
#: 2026-11-20, when its figure was dropped as a duplicate of the balance
#: ladder's left column (user). One kind rather than none: the guard is
#: what stops a curve from being filed under the grids' prefix.
FIGURE_KINDS = ("parity",)

#: Everything drawn in pressure rather than in `ln gamma` -- the quantity a
#: flash calculation consumes, computed from the same predicted curves the
#: demo family plots directly:
PXY_FIGURE_DIR = FIGURE_DIR / "pxy"
PXY_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "pxy"

#: What the second token may be.
PXY_KINDS = ("demo", "error", "vle")


def pxy_name(kind: str, split: str, rule: str) -> str:
    """``pxy_demo_d1_spread``-style stem for one pressure figure."""
    if kind not in PXY_KINDS:
        raise ValueError(f"unknown pxy figure kind {kind!r}")
    return f"pxy_{kind}_{split.split('_', 1)[0].lower()}_{rule}"


#: Figures that read accuracy against the uncertainty bought with it -- the
#: F6 question (is the interval honest, and how sharp is it) asked along an
#: axis rather than at one point. The axis is what the model was *given*:
BALANCE_FIGURE_DIR = FIGURE_DIR / "balance"
BALANCE_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "balance"


#: What the second token may be.
#: `practice` is the one cross-dataset member, and takes the dataset
#: token `d123` because it draws all three in one grid.
BALANCE_KINDS = ("trajectory", "ladder", "practice")


def balance_name(kind: str, split: str, rule: str) -> str:
    """``balance_ladder_d1_spread``-style stem for one balance figure."""
    if kind not in BALANCE_KINDS:
        raise ValueError(f"unknown balance figure kind {kind!r}")
    ds = split.split("_", 1)[0].lower()
    return f"balance_{kind}_{ds}_{rule}"


#: Everything that grades the coupling between the two activity
#: coefficients -- Gibbs-Duhem and the area test it implies -- and nothing
#: else.
#:
#: **Named `coupling` until 2026-11-21** (user): the word named the thing
#: correctly and said nothing about which thing, while every member of the
#: family is a Gibbs-Duhem statement. One caveat the name now carries that
#: the directory listing does not: the area test is Gibbs-Duhem *and* both
#: pure-component limits bundled into one scalar, so `area` grades slightly
#: more than the name claims.
GIBBS_DUHEM_FIGURE_DIR = FIGURE_DIR / "gibbs_duhem"
GIBBS_DUHEM_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "gibbs_duhem"

#: What the second token may be.
#: `area`, `eval` and `link` were kinds until 2026-11-21, when the user
#: dropped all three figures. **No measurement went with them**, and that
#: is the point of saying so here: the area test is the one consistency
#: metric in this project with a literature threshold, `eval` was the
#: per-system distribution of both Gibbs-Duhem views, and `link` was the
#: partial correlation that holds S3.6d's decoupling result.
#: `gibbs_duhem_area_ladder.csv`, `gibbs_duhem_area_floor.csv`,
#: `gibbs_duhem_distribution.csv` and `gibbs_duhem_link.csv` are all still
#: written, still checked and still quoted by `PAPER_NARRATIVE.md`. What
#: went is the drawing of them.
GIBBS_DUHEM_KINDS = ("demo", "fit", "floor")


def gibbs_duhem_name(kind: str, split: str, rule: str) -> str:
    """``gibbs_duhem_area_d1_spread``-style stem for one of these figures."""
    if kind not in GIBBS_DUHEM_KINDS:
        raise ValueError(f"unknown Gibbs-Duhem figure kind {kind!r}")
    return f"gibbs_duhem_{kind}_{split.split('_', 1)[0].lower()}_{rule}"


#: Curve demonstrations: one system's predicted ln gamma drawn against the
#: condition axis with its measurements on top, before and after k of them
#: enter the context. Named the same way, in their own directory because a
DEMO_FIGURE_DIR = FIGURE_DIR / "demo"
DEMO_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "demo"


def demo_name(split: str, rule: str, qualifier: str | None = None) -> str:
    """``demo_d1_onesided``-style stem for one curve demonstration."""
    ds = split.split("_", 1)[0].lower()
    stem = f"demo_{ds}_{rule}"
    return f"{stem}_{qualifier}" if qualifier else stem


def family_name(kind: str, split: str, rule: str,
                qualifier: str | None = None) -> str:
    """``parity_d1_onesided_composition``-style stem for one figure."""
    if kind not in FIGURE_KINDS:
        raise ValueError(f"kind must be one of {FIGURE_KINDS}, got {kind!r}")
    ds = split.split("_", 1)[0].lower()
    stem = f"{kind}_{ds}_{rule}"
    return f"{stem}_{qualifier}" if qualifier else stem


def parity_name(split: str, rule: str, axis: str | None = None) -> str:
    """The parity grids' stem. See :func:`family_name`."""
    return family_name("parity", split, rule, axis)


def _save(fig, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def pretraining_curves(
    pretrain_dir: Path,
    run_names: list[str],
    *,
    filename: str | None = None,
    title: str | None = None,
) -> Path:
    """Held-out loss against step for every seed of both arms."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run_name in run_names:
        # Skip run directories without a history: a run still in progress
        # creates its directory before it writes anything.
        dirs = [
            d for d in sorted(Path(pretrain_dir).glob(f"{run_name}_seed*"))
            if (d / "history.json").exists()
        ]
        color = _color("toy_tfm_thermo" if "thermo" in run_name else "toy_tfm_general")
        finals = []
        for i, d in enumerate(dirs):
            history = json.loads((d / "history.json").read_text())
            axes[0].plot(
                np.array(history["eval_steps"]) + 1,
                history["eval_loss"],
                color=color,
                alpha=0.75,
                lw=1.3,
                label=run_name if i == 0 else None,
            )
            finals.append(history["eval_loss"][-1])
        if finals:
            axes[1].scatter(
                [run_name] * len(finals), finals, color=color, s=40, zorder=3, alpha=0.8
            )
            axes[1].scatter(
                [run_name], [np.mean(finals)], color="k", marker="_", s=600, zorder=4
            )

    axes[0].set_xlabel("pretraining step")
    axes[0].set_ylabel("held-out loss (own prior)")
    axes[0].set_title("Held-out loss, one line per seed")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylabel("final held-out loss")
    axes[1].set_title("Final loss by arm (black bar = mean)")
    axes[1].tick_params(axis="x", labelrotation=10)
    fig.suptitle(
        title or "pretraining Pretraining: identical architecture and step count, different prior",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, filename or "s13_pretraining_curves.png")


def kshot_curves(
    kshot: pd.DataFrame, *, filename: str | None = None, title: str | None = None
) -> Path:
    """MAE against k, one panel per split, with +/- 1 std bands over seeds."""
    splits = sorted(kshot["split"].unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        sub = kshot[kshot["split"] == split]
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("k")
            std = m["mae_std"].fillna(0.0).to_numpy()
            ls, marker = _style(method)
            ax.plot(
                m["k"], m["mae_mean"], color=_color(method), label=method,
                ls=ls, marker=marker, lw=1.7, ms=5.5,
            )
            ax.fill_between(
                m["k"], m["mae_mean"] - std, m["mae_mean"] + std, color=_color(method), alpha=0.15
            )
        ax.set_xscale("log")
        ax.set_xticks(sorted(sub["k"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("k measurements in context")
        ax.set_ylabel(r"MAE of $\ln\gamma$")
        ax.set_title(split)
        # Outside the axes: with eleven methods an inset legend covers the
        # curves it is meant to label.
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(title or "k-shot learning curves (mean +/- 1 std over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, filename or "s14_kshot_curves.png")


def coverage_plot(
    calibration: pd.DataFrame, *, filename: str | None = None, title: str | None = None
) -> Path:
    """Observed coverage of the nominal 90% interval, per method and task (gate G4)."""
    splits = sorted(calibration["split"].unique())
    fig, axes = plt.subplots(len(splits), 1, figsize=(11, 3.4 * len(splits)), squeeze=False)
    for ax, split in zip(axes[:, 0], splits, strict=True):
        sub = calibration[calibration["split"] == split]
        tasks = sorted(sub["task"].unique())
        methods = sorted(sub["method"].unique())
        width = 0.8 / max(len(methods), 1)
        for i, method in enumerate(methods):
            m = sub[sub["method"] == method].set_index("task").reindex(tasks)
            ax.bar(
                np.arange(len(tasks)) + i * width,
                m["coverage_90_mean"].to_numpy(),
                width=width,
                yerr=m["coverage_90_std"].fillna(0).to_numpy(),
                color=_color(method),
                label=method,
                capsize=2,
                hatch="///" if method in _HATCHED else None,
                edgecolor="white",
                linewidth=0.4,
            )
        ax.axhline(0.90, color="k", ls="--", lw=1, label="nominal 90%")
        # Gate G4 asks for roughly 80-95% coverage.
        ax.axhspan(0.80, 0.95, color="0.85", alpha=0.5, zorder=0)
        ax.set_xticks(np.arange(len(tasks)) + 0.4 - width / 2)
        ax.set_xticklabels(tasks, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("observed coverage")
        ax.set_ylim(0, 1.05)
        ax.set_title(split)
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(
        title or "Coverage of the nominal 90% interval (shaded = gate G4 band)", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, filename or "s14_coverage.png")


def example_curves(
    curves: list[dict],
    *,
    n_show: int = 6,
    filename: str = "s14_example_curves.png",
    title: str | None = None,
) -> Path:
    """Predicted vs exact ``ln gamma1`` curves for a few systems.

    Args:
        curves: dicts with ``system_id``, ``grid``, ``context`` (an ``(x, y)``
            pair) and ``predictions`` (method -> array). ``truth`` is optional
            and omitted for real data, which has no exact curve -- only noisy
            observations, already drawn as the context points.
        n_show: how many systems to draw.
    """
    curves = curves[:n_show]
    ncol = min(3, len(curves))
    nrow = int(np.ceil(len(curves) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)

    for ax, entry in zip(axes.ravel(), curves, strict=False):
        grid = entry["grid"]
        if entry.get("truth") is not None:
            ax.plot(grid, entry["truth"], color="k", lw=2.0, label="exact", zorder=5)
        for method, values in entry["predictions"].items():
            ls, _ = _style(method)
            ax.plot(grid, values, color=_color(method), ls=ls, lw=1.5, alpha=0.9, label=method)
        cx, cy = entry["context"]
        # A cross-system context is 1,000 rows from *other* systems, so there is
        # nothing to mark on this system's composition axis. Skipping the call
        # also keeps "context" out of the legend, which would otherwise key a
        if len(cx):
            ax.scatter(cx, cy, color="k", s=22, zorder=6, label="context")
        # Measurements of the system itself, which are *not* context when the
        # context came from other systems -- they are held-out truth, and the
        # only observed quantity a real-data panel can show (there is no exact
        observations = entry.get("observations")
        if observations is not None and len(observations[0]):
            ox, oy = observations
            ax.scatter(
                ox, oy, facecolors="none", edgecolors="k", s=28, lw=1.1,
                zorder=7, label="measured (held out)",
            )
        ax.axhline(0.0, color="0.8", lw=0.6, zorder=0)
        # Real data has no generating model, so an empty `model_name` must not
        # leave a bare "()" hanging after every title.
        model_name = entry.get("model_name", "")
        suffix = f" ({model_name})" if model_name else ""
        ax.set_title(f"{entry['system_id']}{suffix}", fontsize=8)
        ax.set_xlabel(r"$x_1$", fontsize=9)
        ax.set_ylabel(r"$\ln\gamma_1$", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(curves):]:
        ax.axis("off")
    # One legend for the whole figure, to the right of the panels: repeating
    # eleven entries inside the first panel buried the curves.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False,
               loc="center left", bbox_to_anchor=(0.995, 0.5))
    fig.suptitle(title or "Predicted curves on a dense composition grid", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, filename)


def accuracy_heatmap(
    acc: pd.DataFrame, *, filename: str | None = None, title: str | None = None
) -> Path:
    """MAE per method and task, one panel per split."""
    splits = sorted(acc["split"].unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(7.5 * len(splits), 4.5), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        pivot = acc[acc["split"] == split].pivot_table(
            index="method", columns="task", values="mae_mean"
        )
        im = ax.imshow(pivot.to_numpy(), cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=8)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.iloc[i, j]
                if np.isfinite(value):
                    ax.text(
                        j, i, f"{value:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if value > np.nanmedian(pivot.to_numpy()) else "black",
                    )
        ax.set_title(split)
        fig.colorbar(im, ax=ax, label=r"MAE of $\ln\gamma$")
    fig.suptitle(title or "Accuracy (mean over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, filename or "s14_accuracy_heatmap.png")


def toy_real_curves(
    df, *, filename: str = "s15_toy_real_curves.png", title: str | None = None
) -> Path:
    """Measured ``ln gamma`` curves for every system in the toy-real split.

    Args:
        df: the toy-real split (base orderings are selected internally).
        filename: output name under ``reports/figures/``.
    """
    from thermotfm import schema

    base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
    systems = sorted(base[schema.SYSTEM_ID].unique())
    ncol = 4
    nrow = int(np.ceil(len(systems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.1 * nrow), squeeze=False)

    for ax, system in zip(axes.ravel(), systems, strict=False):
        g = base[base[schema.SYSTEM_ID] == system].sort_values(schema.X1)
        x = g[schema.X1].to_numpy()
        sc = ax.scatter(x, g[schema.LN_GAMMA1], c=g[schema.T_K], s=9, cmap="viridis")
        ax.scatter(x, g[schema.LN_GAMMA2], c=g[schema.T_K], s=9, cmap="viridis", marker="^")
        ax.axhline(0.0, color="0.75", lw=0.7, zorder=0)
        mean_ge = float(np.mean(x * g[schema.LN_GAMMA1] + (1 - x) * g[schema.LN_GAMMA2]))
        ax.set_title(f"{system}\nn={len(g)} GE/RT={mean_ge:+.3f}", fontsize=7)
        ax.set_xlabel(r"$x_1$", fontsize=8)
        ax.set_ylabel(r"$\ln\gamma$", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(sc, ax=ax, label="T / K").ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(systems):]:
        ax.axis("off")

    fig.suptitle(
        (title or "Measured activity coefficients from ThermoML")
        + r" ($\bullet$ = $\ln\gamma_1$, $\blacktriangle$ = $\ln\gamma_2$)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, filename)


def toy_real_coverage(
    df, *, filename: str = "s15_toy_real_coverage.png", title: str | None = None
) -> Path:
    """Where the measurements actually sit, in composition and temperature."""
    from thermotfm import schema

    base = df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]
    systems = sorted(base[schema.SYSTEM_ID].unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # Composition coverage per system.
    for i, system in enumerate(systems):
        x = base[base[schema.SYSTEM_ID] == system][schema.X1]
        axes[0].scatter(x, np.full(len(x), i), s=5, alpha=0.5, color="#1b6ca8")
    axes[0].set_yticks(range(len(systems)))
    axes[0].set_yticklabels([s[:28] for s in systems], fontsize=7)
    axes[0].set_xlabel(r"$x_1$")
    axes[0].set_title("Composition coverage")

    # Non-ideality spread -- the archive's bias toward positive deviation.
    ge = []
    for system in systems:
        g = base[base[schema.SYSTEM_ID] == system]
        ge.append(
            float(np.mean(g[schema.X1] * g[schema.LN_GAMMA1]
                          + (1 - g[schema.X1]) * g[schema.LN_GAMMA2]))
        )
    order = np.argsort(ge)
    axes[1].barh(range(len(systems)), np.array(ge)[order],
                 color=["#c0504d" if v < 0 else "#1b6ca8" for v in np.array(ge)[order]])
    axes[1].set_yticks(range(len(systems)))
    axes[1].set_yticklabels([systems[i][:28] for i in order], fontsize=7)
    axes[1].axvline(0.0, color="k", lw=0.8)
    axes[1].set_xlabel(r"mean $G^E/RT$")
    axes[1].set_title("Non-ideality (archive skews positive)")

    # How many points share a temperature -- the Gibbs-Duhem grouping problem.
    sizes = []
    for system in systems:
        g = base[base[schema.SYSTEM_ID] == system]
        counts = g.groupby(g[schema.T_K].round(0)).size()
        sizes.append(int(counts.max()))
    axes[2].barh(range(len(systems)), sizes, color="#3f8f5b")
    axes[2].axvline(8, color="k", ls="--", lw=1, label="minimum for Gibbs-Duhem")
    axes[2].set_yticks(range(len(systems)))
    axes[2].set_yticklabels([s[:28] for s in systems], fontsize=7)
    axes[2].set_xlabel("largest isothermal group (points)")
    axes[2].set_title("Isothermal grouping")
    axes[2].legend(fontsize=7, frameon=False)

    fig.suptitle(title or "Coverage of the toy-real split", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, filename)
