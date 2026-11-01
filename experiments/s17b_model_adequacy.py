"""Option E: is a parametric GE model simply *correct* for these systems?

    python experiments/s17b_model_adequacy.py

Gate G3's third criterion asks the thermo arm to beat a 3-point NRTL fit. If
NRTL is the true model class for real low-pressure VLE, three well-spread points
nearly determine it and **no prior can win that comparison** -- the criterion
would be asking for something unachievable rather than detecting something
missing.

This fits each GE model to every system's *entire* dataset and compares the
residual against the measurement scatter estimated in S1.5. A residual at the
scatter level means the model is correct and nothing can do better.

Reads only `data/splits/toy_real.parquet`, the S1.5 summary table and the S1.6
predictions; writes `reports/tables/s17b_model_adequacy.{csv,md}` and a figure.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermotfm.config import REPO_ROOT
from thermotfm.eval.model_adequacy import fit_all
from thermotfm.reports.figures import FIGURE_DIR

SPLIT = REPO_ROOT / "data" / "splits" / "toy_real.parquet"
TABLE_DIR = REPO_ROOT / "reports" / "tables"
S15_SUMMARY = TABLE_DIR / "s15_toy_real_summary.csv"
S16_PREDICTIONS = REPO_ROOT / "results" / "eval" / "s16_toy_real" / "predictions.parquet"

#: Below this ratio the residual is at the measurement-scatter level and the
#: model is, for practical purposes, correctly specified.
ADEQUATE_RATIO = 1.5


def k3_errors() -> pd.DataFrame:
    """Per-system k=3 error for the thermo arm and the NRTL fit, from S1.6."""
    if not S16_PREDICTIONS.exists():
        return pd.DataFrame()
    d = pd.read_parquet(
        S16_PREDICTIONS, columns=["method", "task", "system_id", "y_true", "pred_mean"]
    )
    d = d[(d.task == "kshot_3_spread") & (~d.system_id.str.endswith("_swapped"))]
    err = (
        d.assign(ae=(d.y_true - d.pred_mean).abs())
        .groupby(["system_id", "method"])["ae"]
        .mean()
        .unstack("method")
    )
    return err[["toy_tfm_thermo", "nrtl_fit"]].rename(
        columns={"toy_tfm_thermo": "k3_thermo", "nrtl_fit": "k3_nrtl_fit"}
    )


def build() -> pd.DataFrame:
    """Fit every model to every system and join the reference quantities."""
    df = pd.read_parquet(SPLIT)
    fits = fit_all(df)

    noise = (
        pd.read_csv(S15_SUMMARY)
        .set_index("system")[["noise_ln_gamma", "signal_to_noise", "mean_GE_over_RT"]]
        .rename(columns={"noise_ln_gamma": "sigma_noise"})
    )
    out = fits.join(noise, on="system_id").join(k3_errors(), on="system_id")
    out["ratio"] = out.rmse / out.sigma_noise
    return out


def to_markdown(t: pd.DataFrame) -> str:
    nrtl4 = t[t.model == "nrtl_4param"].set_index("system_id")
    nrtl2 = t[t.model == "nrtl_2param"].set_index("system_id")
    measurable = nrtl4[nrtl4.ratio.notna()]

    lines = [
        "# S1.7b — Is a parametric GE model simply correct for these systems?",
        "",
        "Fits each excess-Gibbs-energy model to every system's **entire** dataset,",
        "jointly on `ln γ1` and `ln γ2`, and compares the residual against the",
        "measurement scatter estimated in S1.5.",
        "",
        "`ratio = rmse_full / sigma_noise`. **≈1 means the residual *is* the measurement",
        "noise — the model is correct and nothing can do better.**",
        "",
        "## The answer",
        "",
    ]

    if len(measurable):
        n_adequate = int((measurable.ratio <= ADEQUATE_RATIO).sum())
        lines += [
            f"Of the {len(measurable)} systems with a usable scatter estimate, "
            f"**{n_adequate} are described by a 4-parameter NRTL to within "
            f"{ADEQUATE_RATIO}× the measurement scatter** "
            f"(median ratio {measurable.ratio.median():.2f}).",
            "",
        ]

    lines += [
        "## Per system",
        "",
        "| system | GE/RT | σ_noise | NRTL-4 rmse | **ratio** | NRTL-2 ratio "
        "| k=3 thermo | k=3 nrtl_fit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    def fmt(v, d=3):
        return "—" if not np.isfinite(v) else f"{v:.{d}f}"

    for system in nrtl4.index:
        a, b = nrtl4.loc[system], nrtl2.loc[system]
        sigma = a.sigma_noise
        flag = " ⚠️" if np.isfinite(a.signal_to_noise) and a.signal_to_noise < 15 else ""
        lines.append(
            f"| `{system}`{flag} | {a.mean_GE_over_RT:+.3f} | {fmt(sigma, 4)} "
            f"| {a.rmse:.4f} | **{fmt(a.ratio, 2)}** | {fmt(b.ratio, 2)} "
            f"| {fmt(a.get('k3_thermo', np.nan), 4)} | {fmt(a.get('k3_nrtl_fit', np.nan), 4)} |"
        )

    lines += [
        "",
        "⚠️ marks systems with SNR < 15, where scatter is comparable to signal and the "
        "ratio is weak evidence either way.",
        "",
        "## By model",
        "",
        "| model | params | median ratio | systems within "
        f"{ADEQUATE_RATIO}× scatter |",
        "|---|---|---|---|",
    ]
    for model, g in t.groupby("model", sort=True):
        ok = g[g.ratio.notna()]
        lines.append(
            f"| `{model}` | {int(g.n_params.iloc[0])} "
            f"| {ok.ratio.median():.2f} | {int((ok.ratio <= ADEQUATE_RATIO).sum())}/{len(ok)} |"
        )

    lines += [
        "",
        "**`nrtl_2param` versus `nrtl_4param`** separates two questions. The "
        "4-parameter form answers *is NRTL the right model class*; the 2-parameter "
        "constant-τ form answers *is what three points can determine adequate*. The "
        "gap between them is the part of the k=3 error that is missing temperature "
        "dependence rather than a wrong functional form.",
        "",
        "**One identity worth knowing**: with `r = q = 1` UNIQUAC's residual term is "
        "exactly Wilson with swapped parameters. UNIQUAC is a distinct model here only "
        "because these are real molecules with real sizes; `sizes_resolved` records it.",
        "",
    ]
    return "\n".join(lines) + "\n"


def figure(t: pd.DataFrame) -> None:
    nrtl4 = t[(t.model == "nrtl_4param") & t.ratio.notna()].sort_values("ratio")
    nrtl2 = t[t.model == "nrtl_2param"].set_index("system_id")
    if nrtl4.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(nrtl4))
    ax.barh(y + 0.2, nrtl4.ratio, height=0.38, color="#1b6ca8", label="NRTL, 4 parameters")
    ax.barh(
        y - 0.2,
        [nrtl2.loc[s, "ratio"] for s in nrtl4.system_id],
        height=0.38, color="#9ecae1", label="NRTL, 2 parameters (what k=3 determines)",
    )
    ax.axvline(1.0, color="k", lw=1.2, label="residual = measurement scatter")
    ax.axvline(ADEQUATE_RATIO, color="k", ls="--", lw=1, label=f"{ADEQUATE_RATIO}× scatter")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            s[:34] + (" ⚠️" if r < 15 else "")
            for s, r in zip(nrtl4.system_id, nrtl4.signal_to_noise.fillna(99), strict=True)
        ],
        fontsize=8,
    )
    ax.set_xlabel("fit residual / measurement scatter")
    ax.set_title(
        "S1.7b  Is NRTL correctly specified?\n"
        "Bars at ~1 mean the model explains the data down to the noise",
        fontsize=11,
    )
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "s17b_model_adequacy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    t = build()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE_DIR / "s17b_model_adequacy.csv", index=False)
    (TABLE_DIR / "s17b_model_adequacy.md").write_text(to_markdown(t))
    figure(t)

    nrtl4 = t[(t.model == "nrtl_4param") & t.ratio.notna()]
    print(f"측정 산포 추정이 가능한 계: {len(nrtl4)}/12")
    print(f"NRTL-4 잔차 / 산포  중앙값 {nrtl4.ratio.median():.2f}  "
          f"범위 {nrtl4.ratio.min():.2f}-{nrtl4.ratio.max():.2f}")
    print(f"  {ADEQUATE_RATIO}배 이내: {int((nrtl4.ratio <= ADEQUATE_RATIO).sum())}/{len(nrtl4)}")
    print("\n모델별 중앙값 ratio:")
    for model, g in t.groupby("model", sort=True):
        ok = g[g.ratio.notna()]
        print(f"  {model:16s} {ok.ratio.median():6.2f}  "
              f"({int((ok.ratio <= ADEQUATE_RATIO).sum())}/{len(ok)} 적합)")
    print("\ntables -> reports/tables/s17b_model_adequacy.md")


if __name__ == "__main__":
    main()
