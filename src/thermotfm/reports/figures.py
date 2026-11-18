"""Figures, regenerated from saved results only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT

FIGURE_DIR = REPO_ROOT / "reports" / "figures"

#: Stable colour per method, so a method looks the same in every figure.
#:
#: Hues come from a validated categorical palette and are assigned in the order
#: the figures sort methods -- alphabetically -- because that is the order a
#: legend lists them and therefore the pairlist that has to separate. The
#: assignment was checked rather than chosen by eye: all ten chromatic slots sit
#: inside the lightness band, clear the chroma floor, and the worst adjacent
#: pair is ΔE 6.9 under deuteranopia with a normal-vision floor of 20.8.
#:
#: **Validate the subset, not just the whole set.** Which pairs are adjacent
#: depends on which methods a figure contains, and a palette that passes for ten
#: can fail for six -- see the `unifac` note below for the case that caught it.
#:
#: The previous six-entry map had two defects this replaces. Every method
#: outside it -- which after S2.1 meant *six* of eleven, including all four
#: frozen TFMs -- fell back to a single grey and was indistinguishable. And its
#: green/orange pair (`nrtl_fit` against `toy_tfm_general`) sat at ΔE 4.5 under
#: protanopia: two of the most-compared series in Stage 1 were the same colour
#: for a red-blind reader.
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
    # absent -- S2.4, where it is a category error -- `unifac` becomes adjacent
    # to `tabpfn`'s aqua, and the pair separates by only dE 5.4 to *normal*
    # vision. That is a hard failure no secondary encoding excuses, so `unifac`
    # moved to a hue that collides with nothing. The two are still marked as a
    # family by their line styles, which is the channel that survives a subset.
    "nrtl_fit": "#008300",
    "unifac": "#a0522d",
    # S3.6's "NRTL fitted to the k target points" -- `nrtl_fit` restricted to
    # the measurements on the system being predicted, which is the only form of
    # that baseline Framing B admits (see `baselines/target_only.py`).
    #
    # Deliberately **not** a green sibling of `nrtl_fit`. Measured with
    # `experiments/palette_check.py` on the methods an S3.6 figure draws, every
    # green candidate landed below the dE 6 floor for some reader -- #008300
    # itself at 2.9 against `unifac` under deutan, a yellow-green at 4.1
    # against `tabicl`, a blue-green at 3.1 and 3.3 against both. The red-green
    # region is crowded here because `unifac`'s brown, `tabicl`'s red and
    # `tabdpt`'s orange all project into it under dichromacy, and that is the
    # same trap the `unifac` note above records.
    #
    # Near-black introduces **no** new tight pair in that subset, and it reads
    # as what the method is: the reference line current practice draws.
    "nrtl_fit_target": "#1a1a1a",
    # Generic machine-learning baselines: likewise.
    "gp": "#4a3aa7",
    "xgboost": "#9085e9",
    # S3.3 prior-ablation arms. The hue encodes the knob: the four domain-ratio
    # arms are an ordered ramp from warm (no thermodynamics) through to dark
    # blue (all of it), echoing the orange/blue of the Stage 1 general/thermo
    # pair without reusing either value -- `test_method_colours_are_distinct`
    # forbids a shared hex, and rightly, since a shared colour is the same
    # silent failure as a missing one. The two model-count arms sit outside the
    # ramp because they are not points on it: `fb_ratio100` is the ramp's end
    # *and* the sweep's 2-model arm, so only the arms either side of it need
    # their own identity.
    "fb_ratio000": "#c25018",
    "fb_ratio025": "#a8c9ee",
    "fb_ratio050": "#6098dd",
    "fb_ratio100": "#1d5fae",
    "fb_nrtl": "#7b3fa0",
    "fb_three": "#0b7285",
    # S3.4's controlled pair at production scale. Separated by **lightness**
    # along one hue, not by hue: under dichromacy the space collapses toward a
    # blue-yellow axis plus lightness, so every hue-contrast candidate failed
    # the pair that matters most. Teal against purple came out at dE 0.9 under
    # deuteranopia; teal against amber cleared the pair but then collided with
    # `unifac` at 4.5. This pair measures dE 45.7 (deuteranopia), 46.3 (normal)
    # and 47.0 (protanopia), and in a figure holding these two plus every S2.4
    # method the worst pair involving either is 11.9 -- above the floor and
    # inside the band secondary encoding covers.
    #
    # Known non-overlap: `tabicl_general` sits at dE 5.5 from `fb_ratio025`
    # under protanopia. That is below the floor and it is accepted, because the
    # two cannot share a figure -- one is a toy-TFM ablation arm from S3.3, the
    # other a production arm from S3.4. Re-measure with
    # `experiments/palette_check.py` if that ever stops being true.
    "tabicl_thermo": "#08414f",
    "tabicl_general": "#7fb6d6",
    # References, deliberately neutral so they never read as a competitor.
    "constant": "#9a9a9a",
    "ground_truth": "#000000",
}

#: ``(linestyle, marker)`` per method -- a redundant channel, so identity never
#: rests on hue alone.
#:
#: Eleven series is past what any palette separates by colour; the validator
#: puts the worst adjacent pair in the 6-8 band, which is permitted *only* with
#: secondary encoding. This is that encoding, and it carries meaning of its own:
#: **solid is a model under evaluation, dashed is a baseline**.
#: Display names. A figure's legend is read by someone who did not write the
#: config, so `fb_three` and `tabicl_thermo` have to say what they are. Kept
#: here rather than in one script because two report scripts now draw the same
#: methods and a legend that disagrees with another legend is a defect.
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
    # Every S3.3 arm is a model under evaluation, so all six are solid; the
    # marker carries the ramp position where a reader needs it in print.
    "fb_ratio000": ("-", "s"),
    "fb_ratio025": ("-", "^"),
    "fb_ratio050": ("-", "v"),
    "fb_ratio100": ("-", "o"),
    "fb_nrtl": ("-", "D"),
    "fb_three": ("-", "P"),
    # Both S3.4 arms are models under evaluation, so both are solid; the
    # markers mirror the Stage 1 pair they are the production-scale version of.
    "tabicl_thermo": ("-", "o"),
    "tabicl_general": ("-", "s"),
    "constant": (":", "."),
    "ground_truth": ("-", ""),
}

#: Baselines are hatched in bar charts, the same solid/dashed split as the lines.
_HATCHED = {m for m, (ls, _) in METHOD_STYLES.items() if ls != "-"}


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#555555")


def _style(method: str) -> tuple[str, str]:
    return METHOD_STYLES.get(method, ("-", "o"))


#: Where the manuscript's own numbered figures live. Separate from the
#: per-step figures because the paper set is a *selection*: some of its
#: members are step figures promoted unchanged, and a reader assembling the
#: manuscript should not have to know which. `experiments/paper_figures.py`
#: is the only writer; every file in here is named F1..F7.
PAPER_FIGURE_DIR = FIGURE_DIR / "paper"

#: Sidecars for those figures -- one CSV of exactly what was plotted, so a
#: printed value can be checked without rerunning anything.
PAPER_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "paper"

#: Figures that study what a model is given and what that buys, and their
#: sidecars. There are eleven now, so they live together under names whose
#: first token says what the plot *is*:
#:
#:     <kind>_<dataset>_<rule>[_<qualifier>].png
#:
#: `<kind>`      parity -- predicted against measured, one panel per rung
#:               contextsize -- MAE against how much context was supplied
#: `<dataset>`   d1 | d2 | d3
#: `<rule>`      spread | random | onesided -- how the k shots are chosen
#: `<qualifier>` for onesided, the extrapolation axis (composition or
#:               temperature); otherwise omitted
#:
#: The directory is named `parity` after its first and largest family; a
#: plot that is not a parity grid must not borrow the prefix, which is why
#: `contextsize_d2_spread` says what it is instead.
PARITY_FIGURE_DIR = FIGURE_DIR / "parity"
PARITY_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "parity"

#: What the first token may be.
FIGURE_KINDS = ("parity", "contextsize")

#: Everything drawn in pressure rather than in `ln gamma` -- the quantity a
#: flash calculation consumes, computed from the same predicted curves the
#: demo family plots directly:
#:
#:     pxy_<kind>_<dataset>_<rule>.png
#:
#: `<kind>`  demo  -- one mixture's P-x-y diagram, before and after k
#:                    measurements
#:           error -- how far the implied pressure is from the measured one
#:           vle   -- the three quantities a VLE table reports together:
#:                    pressure, vapour composition, relative volatility
#: `<rule>`  spread | onesided for a demo; the swept axis for an error plot
#:
#: Its own family rather than a `demo_*` qualifier, because the sidecars are
#: a different thing -- pressures and vapour compositions, not `ln gamma` --
#: and `tests/test_s36t_report.py` checks every `demo_*_spread_*` sidecar
#: against the `ln gamma` demonstration's contract.
PXY_FIGURE_DIR = FIGURE_DIR / "pxy"
PXY_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "pxy"

#: What the second token may be.
PXY_KINDS = ("demo", "error", "vle")


def pxy_name(kind: str, split: str, rule: str) -> str:
    """``pxy_demo_d2_spread``-style stem for one pressure figure."""
    if kind not in PXY_KINDS:
        raise ValueError(f"unknown pxy figure kind {kind!r}")
    return f"pxy_{kind}_{split.split('_', 1)[0].lower()}_{rule}"


#: Figures that read accuracy against the uncertainty bought with it -- the
#: F6 question (is the interval honest, and how sharp is it) asked along an
#: axis rather than at one point. The axis is what the model was *given*:
#:
#:     balance_<kind>_<dataset>_<rule>.png
#:
#: `<kind>`  trajectory -- MAE against interval width, one path per method
#:           ladder     -- MAE, width and coverage against the axis
#:           tradeoff   -- NLL and width-per-MAE against the axis
#:
#: Separate from `parity/` because those plots answer "what did the model do
#: with what it was given"; these answer "what did more of it buy, and was
#: the uncertainty still honest after it".
BALANCE_FIGURE_DIR = FIGURE_DIR / "balance"
BALANCE_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "balance"


#: What the second token may be.
#: `practice` is the one cross-dataset member, and takes the dataset
#: token `d123` because it draws all three in one grid.
BALANCE_KINDS = ("trajectory", "ladder", "tradeoff", "practice")


def balance_name(kind: str, split: str, rule: str) -> str:
    """``balance_ladder_d2_spread``-style stem for one balance figure."""
    if kind not in BALANCE_KINDS:
        raise ValueError(f"unknown balance figure kind {kind!r}")
    ds = split.split("_", 1)[0].lower()
    return f"balance_{kind}_{ds}_{rule}"


#: Everything that grades the **coupling** between the two activity
#: coefficients -- Gibbs-Duhem and the area test -- and nothing else:
#:
#:     coupling_<kind>_<dataset>_<rule>.png
#:
#: `<kind>`  demo  -- one mixture: the model's own `ln gamma2` against the one
#:                    Gibbs-Duhem implies from its `ln gamma1` alone. The gap
#:                    is the violation, drawn rung by rung
#:           eval  -- every method's per-system distribution, not its median,
#:                    so "how big is it overall" has an answer with a spread
#:           area  -- the Redlich-Kister area test against the literature's
#:                    own `D <= 2%` band
#:           link  -- per system, the violation against the prediction error:
#:                    does a worse-coupled curve predict worse?
#:           fit   -- accuracy against consistency, with the floor a
#:                    Gibbs-Duhem-consistent fit to the *measurements* cannot
#:                    beat: the data is not consistent either
#:
#: Its own family rather than a `balance_*` or `parity_*` kind because the
#: question is different in a way that matters: those ask what the model did
#: with what it was given, and these ask whether its two answers describe one
#: mixture. **D2 only, and not by choice** -- the test needs both coefficients
#: on a composition axis, which D1 (at x1 = 0, no `ln gamma2`) and D3 (no
#: finite `ln gamma2`) do not have.
COUPLING_FIGURE_DIR = FIGURE_DIR / "coupling"
COUPLING_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "coupling"

#: What the second token may be.
COUPLING_KINDS = ("demo", "eval", "area", "link", "fit")


def coupling_name(kind: str, split: str, rule: str) -> str:
    """``coupling_area_d2_spread``-style stem for one coupling figure."""
    if kind not in COUPLING_KINDS:
        raise ValueError(f"unknown coupling figure kind {kind!r}")
    return f"coupling_{kind}_{split.split('_', 1)[0].lower()}_{rule}"


#: Curve demonstrations: one system's predicted ln gamma drawn against the
#: condition axis with its measurements on top, before and after k of them
#: enter the context. Named the same way, in their own directory because a
#: demonstration is read one at a time and a grid is read as a set:
#:
#:     demo_<dataset>_<rule>[_<qualifier>].png
DEMO_FIGURE_DIR = FIGURE_DIR / "demo"
DEMO_TABLE_DIR = REPO_ROOT / "reports" / "tables" / "demo"


def demo_name(split: str, rule: str, qualifier: str | None = None) -> str:
    """``demo_d2_onesided``-style stem for one curve demonstration."""
    ds = split.split("_", 1)[0].lower()
    stem = f"demo_{ds}_{rule}"
    return f"{stem}_{qualifier}" if qualifier else stem


def family_name(kind: str, split: str, rule: str,
                qualifier: str | None = None) -> str:
    """``parity_d2_onesided_composition``-style stem for one figure."""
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
    """Held-out loss against step for every seed of both arms.

    The two arms are only comparable if they ran the same number of steps with
    the same architecture, which ``experiments/s13_pretrain.py`` asserts.
    """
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
        title or "S1.3  Pretraining: identical architecture and step count, different prior",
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

    The qualitative counterpart to the consistency table: it shows *how* a
    method goes wrong -- drifting away from the pure-component limit,
    interpolating its context points piecewise, or oscillating.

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
        # A Framing B context is 1,000 rows from *other* systems, so there is
        # nothing to mark on this system's composition axis. Skipping the call
        # also keeps "context" out of the legend, which would otherwise key a
        # marker that was never drawn.
        if len(cx):
            ax.scatter(cx, cy, color="k", s=22, zorder=6, label="context")
        # Measurements of the system itself, which are *not* context when the
        # context came from other systems -- they are held-out truth, and the
        # only observed quantity a real-data panel can show (there is no exact
        # curve to draw). Hollow, so they never read as the filled context
        # marker above.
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
        suffix = f"  ({model_name})" if model_name else ""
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

    The eyeball check for S1.5, matching what ``s11_generator_curves`` does for
    the synthetic generators. Points are coloured by temperature, because an
    isobaric series moves ``T`` with composition and that is worth seeing
    rather than inferring: it is why strict constant-``T`` Gibbs-Duhem grouping
    barely works on real data.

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
        ax.set_title(f"{system}\nn={len(g)}  GE/RT={mean_ge:+.3f}", fontsize=7)
        ax.set_xlabel(r"$x_1$", fontsize=8)
        ax.set_ylabel(r"$\ln\gamma$", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(sc, ax=ax, label="T / K").ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(systems):]:
        ax.axis("off")

    fig.suptitle(
        (title or "Measured activity coefficients from ThermoML")
        + r"  ($\bullet$ = $\ln\gamma_1$, $\blacktriangle$ = $\ln\gamma_2$)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, filename)


def toy_real_coverage(
    df, *, filename: str = "s15_toy_real_coverage.png", title: str | None = None
) -> Path:
    """Where the measurements actually sit, in composition and temperature.

    Sparse regions are where S1.6's extrapolation tasks will have no ground
    truth to score against, so this is worth seeing before designing them.
    """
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
