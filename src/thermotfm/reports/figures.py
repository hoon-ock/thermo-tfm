"""Figures, regenerated from saved results only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    # The released TFMs.
    "tabpfn": "#1baf7a",
    "tabicl": "#e34948",
    "causilo": "#e87ba4",
    "tabdpt": "#eda100",
    # Current practice: UNIFAC, and NRTL fitted to the k target points.
    "unifac": "#a0522d",
    "nrtl_fit_target": "#1a1a1a",
    # The generic machine-learning baseline.
    "xgboost": "#9085e9",
    # TabICL further pretrained on each prior. Separated by lightness.
    "tabicl_thermo": "#08414f",
    "tabicl_general": "#7fb6d6",
}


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
    "tabdpt": "TabDPT",
    "xgboost": "XGBoost", "unifac": "UNIFAC",
    "tabicl_general": "TabICL (control prior)",
    "tabicl_thermo": "TabICL (thermo prior)",
    "tabicl_s34": "TabICL (continued)",
    "nrtl_fit_target": "NRTL fit (k points)",
}


def method_label(method: str) -> str:
    """The name a legend should show for `method`; the key itself if unmapped."""
    return METHOD_LABELS.get(method, method)


#: Drawing and legend order, shared by every figure family so a reader moving
#: between them meets the methods in one order. The four released TFMs come
#: first, then the further-pretrained TabICL variants, then the generic
#: machine-learning baseline, then current practice. `sorted()` gives Causilo
#: first, which reads as a ranking nobody intended.
METHOD_ORDER = (
    "tabpfn", "tabicl", "causilo", "tabdpt",
    "tabicl_thermo", "tabicl_general", "tabicl_s34",
    "xgboost",
    "unifac", "nrtl_fit_target", "practice",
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
    "tabpfn": ("-", "^"),
    "tabicl": ("-", "v"),
    "causilo": ("-", "D"),
    "tabdpt": ("-", "P"),
    "unifac": ("-.", "+"),
    # Dashed: the line style marks the parametric physics family, and unlike
    # hue it survives a figure that contains only some of them.
    "nrtl_fit_target": ("--", "X"),
    "xgboost": ("-.", "d"),
    # Both further-pretrained variants are models under evaluation, so both
    # are solid.
    "tabicl_thermo": ("-", "o"),
    "tabicl_general": ("-", "s"),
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


def family_name(kind: str, split: str, rule: str,
                qualifier: str | None = None) -> str:
    """``parity_d1_spread``-style stem for one figure."""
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


