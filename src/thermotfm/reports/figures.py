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
METHOD_COLORS = {
    "toy_tfm_thermo": "#1b6ca8",
    "toy_tfm_general": "#e07b39",
    "nrtl_fit": "#3f8f5b",
    "gp": "#8b5fa8",
    "constant": "#9a9a9a",
    "ground_truth": "#000000",
}


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#555555")


def _save(fig, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def pretraining_curves(pretrain_dir: Path, run_names: list[str]) -> Path:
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
        "S1.3  Pretraining: identical architecture and step count, different prior", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "s13_pretraining_curves.png")


def kshot_curves(kshot: pd.DataFrame) -> Path:
    """MAE against k, one panel per split, with +/- 1 std bands over seeds."""
    splits = sorted(kshot["split"].unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        sub = kshot[kshot["split"] == split]
        for method in sorted(sub["method"].unique()):
            m = sub[sub["method"] == method].sort_values("k")
            std = m["mae_std"].fillna(0.0).to_numpy()
            ax.plot(m["k"], m["mae_mean"], "o-", color=_color(method), label=method, lw=1.6, ms=4)
            ax.fill_between(
                m["k"], m["mae_mean"] - std, m["mae_mean"] + std, color=_color(method), alpha=0.15
            )
        ax.set_xscale("log")
        ax.set_xticks(sorted(sub["k"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("k measurements in context")
        ax.set_ylabel(r"MAE of $\ln\gamma$")
        ax.set_title(split)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("S1.4  k-shot learning curves (mean +/- 1 std over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "s14_kshot_curves.png")


def coverage_plot(calibration: pd.DataFrame) -> Path:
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
            )
        ax.axhline(0.90, color="k", ls="--", lw=1, label="nominal 90%")
        # Gate G4 asks for roughly 80-95% coverage.
        ax.axhspan(0.80, 0.95, color="0.85", alpha=0.5, zorder=0)
        ax.set_xticks(np.arange(len(tasks)) + 0.4 - width / 2)
        ax.set_xticklabels(tasks, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("observed coverage")
        ax.set_ylim(0, 1.05)
        ax.set_title(split)
        ax.legend(frameon=False, fontsize=7, ncol=3)
    fig.suptitle(
        "S1.4  Coverage of the nominal 90% interval (shaded = gate G4 band)", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "s14_coverage.png")


def example_curves(
    curves: list[dict], *, n_show: int = 6, filename: str = "s14_example_curves.png"
) -> Path:
    """Predicted vs exact ``ln gamma1`` curves for a few systems.

    The qualitative counterpart to the consistency table: it shows *how* a
    method goes wrong -- drifting away from the pure-component limit,
    interpolating its context points piecewise, or oscillating.

    Args:
        curves: dicts with ``system_id``, ``grid``, ``truth``, ``context``
            (an ``(x, y)`` pair) and ``predictions`` (method -> array).
        n_show: how many systems to draw.
    """
    curves = curves[:n_show]
    ncol = min(3, len(curves))
    nrow = int(np.ceil(len(curves) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)

    for ax, entry in zip(axes.ravel(), curves, strict=False):
        grid = entry["grid"]
        ax.plot(grid, entry["truth"], color="k", lw=2.0, label="exact", zorder=5)
        for method, values in entry["predictions"].items():
            ax.plot(grid, values, color=_color(method), lw=1.4, alpha=0.9, label=method)
        cx, cy = entry["context"]
        ax.scatter(cx, cy, color="k", s=22, zorder=6, label="context")
        ax.axhline(0.0, color="0.8", lw=0.6, zorder=0)
        ax.set_title(f"{entry['system_id']}  ({entry.get('model_name', '')})", fontsize=8)
        ax.set_xlabel(r"$x_1$", fontsize=9)
        ax.set_ylabel(r"$\ln\gamma_1$", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(curves):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("S1.4  Predicted curves on a dense composition grid", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, filename)


def accuracy_heatmap(acc: pd.DataFrame) -> Path:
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
    fig.suptitle("S1.4  Accuracy (mean over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "s14_accuracy_heatmap.png")
