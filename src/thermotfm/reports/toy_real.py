"""Tables for the toy-real split, regenerated from the saved split alone.

Nothing here re-reads the 189 MB ThermoML archive: the inputs are
``data/splits/toy_real.parquet`` and its manifest, both written once by
``experiments/s15_build_toy_real.py``. That keeps S1.5 under the same rule as
S1.4 -- reports regenerate from saved results (plan Section 9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from thermotfm import schema
from thermotfm.eval.consistency import consistency_metrics

#: Minimum points at one temperature before Gibbs-Duhem is worth computing.
MIN_ISOTHERMAL_GROUP = 8

CONSISTENCY_KEYS = (
    "pure_limit_max",
    "gd_residual_norm",
    "gd_integral_mismatch_norm",
    "roughness_norm",
    "slope_oscillation",
)


def base_systems(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the component-swapped twins."""
    return df[~df[schema.SYSTEM_ID].str.endswith("_swapped")]


#: Two points this close in composition, at the same temperature, should lie
#: at almost the same ``ln gamma``; what separates them is scatter.
NEIGHBOUR_X_WINDOW = 0.02
#: Fewer neighbouring pairs than this and the noise estimate is not meaningful.
MIN_NEIGHBOUR_PAIRS = 5


def estimate_noise(g: pd.DataFrame) -> float:
    """Measurement scatter in ``ln gamma1``, from near-duplicate compositions.

    Pairs are formed **within a temperature group**. Without that condition the
    estimate silently absorbs real temperature dependence: acetone-methanol
    spans 313-337 K with visibly separated isotherms, and pooling across them
    reports scatter of 0.176 against a true 0.017 -- a tenfold overestimate
    that would make clean data look unusable.

    Returns NaN when too few pairs exist to estimate.
    """
    diffs = []
    for _, h in g.groupby(g[schema.T_K].round(0)):
        h = h.sort_values(schema.X1)
        x = h[schema.X1].to_numpy()
        y = h[schema.LN_GAMMA1].to_numpy()
        for i in range(len(x) - 1):
            if x[i + 1] - x[i] < NEIGHBOUR_X_WINDOW:
                diffs.append(y[i + 1] - y[i])
    if len(diffs) < MIN_NEIGHBOUR_PAIRS:
        return float("nan")
    # Each difference is of two noisy values, hence the sqrt(2).
    return float(np.std(diffs) / np.sqrt(2))


def summary_table(df: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """One row per system: coverage, non-ideality, provenance."""
    base = base_systems(df)
    rows = []
    for system, g in base.groupby(schema.SYSTEM_ID, sort=True):
        entry = manifest.get("per_system", {}).get(system, {})
        x = g[schema.X1].to_numpy()
        counts = g.groupby(g[schema.T_K].round(0)).size()
        rows.append(
            {
                "system": system,
                "family": entry.get("family", ""),
                "n_points": len(g),
                "n_publications": entry.get("n_source_publications", np.nan),
                "x1_min": x.min(),
                "x1_max": x.max(),
                "x1_span": x.max() - x.min(),
                "T_min_K": g[schema.T_K].min(),
                "T_max_K": g[schema.T_K].max(),
                "P_min_kPa": g[schema.P_PA].min() / 1000.0,
                "P_max_kPa": g[schema.P_PA].max() / 1000.0,
                "mean_GE_over_RT": float(
                    np.mean(x * g[schema.LN_GAMMA1] + (1 - x) * g[schema.LN_GAMMA2])
                ),
                "ln_gamma1_min": g[schema.LN_GAMMA1].min(),
                "ln_gamma1_max": g[schema.LN_GAMMA1].max(),
                "largest_isothermal_group": int(counts.max()),
                "n_isothermal_groups_ge_8": int((counts >= MIN_ISOTHERMAL_GROUP).sum()),
                "noise_ln_gamma": estimate_noise(g),
                "signal_to_noise": (
                    float(np.ptp(g[schema.LN_GAMMA1])) / n
                    if np.isfinite(n := estimate_noise(g)) and n > 0 else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def consistency_noise_floor(df: pd.DataFrame) -> pd.DataFrame:
    """Consistency scores of the **measured** curves, per isothermal group.

    These are a noise floor, not a target. Finite differences amplify
    experimental scatter, points are irregularly spaced and pooled across
    publications with differing systematic offsets, and an isobaric series
    moves ``T`` with composition, breaking the constant-``T`` premise of
    Gibbs-Duhem. A model predicting on a smooth dense grid scores better than
    the measurements it was conditioned on, which demonstrates nothing.

    S1.6 should therefore compare model against model on the dense grid, as
    S1.4 did, and read this table only as "how rough is the raw data".
    """
    rows = []
    for system, g in base_systems(df).groupby(schema.SYSTEM_ID, sort=True):
        for temperature, h in g.groupby(g[schema.T_K].round(0)):
            if len(h) < MIN_ISOTHERMAL_GROUP:
                continue
            h = h.sort_values(schema.X1)
            metrics = consistency_metrics(
                h[schema.X1].to_numpy(),
                h[schema.LN_GAMMA1].to_numpy(),
                h[schema.LN_GAMMA2].to_numpy(),
            )
            rows.append(
                {"system": system, "T_K": float(temperature), "n_points": len(h),
                 **{k: metrics.get(k, np.nan) for k in CONSISTENCY_KEYS}}
            )
    return pd.DataFrame(rows)


def to_markdown(summary: pd.DataFrame, noise_floor: pd.DataFrame, manifest: dict) -> str:
    """Render the S1.5 report."""
    lines = [
        "# S1.5 — toy-real split from ThermoML",
        "",
        f"**{int(summary.n_points.sum())} points across {len(summary)} binary systems**, "
        f"assembled from {manifest.get('n_vle_datasets_joined', '?')} joined VLE datasets "
        f"out of {manifest.get('n_files_scanned', '?'):,} archive files "
        f"({manifest.get('n_files_unparseable', '?')} unparseable).",
        "",
        "Regenerate with `python experiments/s15_build_toy_real.py --report-only`.",
        "",
        "## Per-system coverage",
        "",
    ]
    lines += [""]
    show = summary.assign(
        x1=lambda d: d.x1_min.map("{:.2f}".format) + "–" + d.x1_max.map("{:.2f}".format),
        T_K=lambda d: d.T_min_K.map("{:.0f}".format) + "–" + d.T_max_K.map("{:.0f}".format),
        P_kPa=lambda d: d.P_min_kPa.map("{:.0f}".format) + "–" + d.P_max_kPa.map("{:.0f}".format),
        GE_RT=lambda d: d.mean_GE_over_RT.map("{:+.3f}".format),
        SNR=lambda d: d.signal_to_noise.map(
            lambda v: "—" if not np.isfinite(v) else f"{v:.0f}"
        ),
    )[["system", "family", "n_points", "n_publications", "x1", "T_K", "P_kPa", "GE_RT",
       "largest_isothermal_group", "SNR"]]
    lines += [show.to_markdown(index=False), ""]

    noisy = summary[summary.signal_to_noise < 15]
    unknown = summary[~np.isfinite(summary.signal_to_noise)]
    lines += [
        "`SNR` is the span of `ln γ1` over the measurement scatter, estimated from "
        "near-duplicate compositions **within a temperature group**. Conditioning on "
        "temperature matters: pooling across isotherms reports acetone–methanol's scatter "
        "as 0.176 against a true 0.017.",
        "",
    ]
    if len(noisy):
        # Low SNR has two distinct causes and they mean different things.
        small_signal = noisy[noisy.mean_GE_over_RT.abs() < 0.05]
        large_scatter = noisy[noisy.mean_GE_over_RT.abs() >= 0.05]
        lines += [
            f"**{len(noisy)} systems have SNR below 15** "
            f"({', '.join('`' + s + '`' for s in noisy.system)}). Their S1.6 errors will be "
            "dominated by measurement scatter rather than model quality, so a model that "
            "looks worse there may simply be declining to fit noise.",
            "",
        ]
        if len(small_signal):
            lines.append(
                "- "
                + ", ".join("`" + s + "`" for s in small_signal.system)
                + ": low SNR because the **signal is small** — these are near-ideal systems "
                "where `ln γ` is close to zero by definition. Unavoidable."
            )
        if len(large_scatter):
            worst = large_scatter.loc[large_scatter.signal_to_noise.idxmin()]
            lines.append(
                "- "
                + ", ".join("`" + s + "`" for s in large_scatter.system)
                + f": low SNR because the **scatter is large** ({worst.noise_ln_gamma:.2f} in "
                f"`ln γ`), not because the signal is weak — `{worst.system}` has the widest "
                f"`ln γ1` span in the split ({worst.ln_gamma1_max - worst.ln_gamma1_min:.1f}). "
                "The scatter concentrates near infinite dilution, where `ln γ` is largest and "
                "hardest to measure."
            )
        lines.append("")
    if len(unknown):
        lines += [
            f"{len(unknown)} systems have too few same-temperature neighbouring pairs to "
            f"estimate scatter at all ({', '.join('`' + s + '`' for s in unknown.system)}).",
            "",
        ]

    lines += [
        "## Consistency of the measured curves — a noise floor, not a target",
        "",
        "Computed on the "
        f"{len(noise_floor)} isothermal groups of at least {MIN_ISOTHERMAL_GROUP} points.",
        "",
        "| metric | analytic curves (S1.2) | measured, median | measured, p90 |",
        "|---|---|---|---|",
    ]
    analytic = {
        "pure_limit_max": "0.0002", "gd_residual_norm": "0.0000",
        "gd_integral_mismatch_norm": "0.0000", "roughness_norm": "2.01",
        "slope_oscillation": "1.000",
    }
    for key in CONSISTENCY_KEYS:
        values = noise_floor[key].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        lines.append(
            f"| `{key}` | {analytic[key]} | {np.median(values):.3f} "
            f"| {np.quantile(values, 0.9):.3f} |"
        )
    lines += [
        "",
        "Finite differences amplify experimental scatter; the points are irregularly "
        "spaced and pooled across publications with differing systematic offsets; and an "
        "isobaric series moves `T` with composition, breaking the constant-`T` premise of "
        "Gibbs–Duhem. **A model predicting on a smooth dense grid will beat the "
        "measurements it was conditioned on, which proves nothing.** S1.6 compares model "
        "against model on the dense grid, exactly as S1.4 did.",
        "",
        f"Only {len(noise_floor)} such groups exist across all {len(summary)} systems, and "
        f"{int((summary.n_isothermal_groups_ge_8 == 0).sum())} systems yield none, because "
        "isobaric data moves `T` with `x` by construction.",
        "",
        "## Figures",
        "",
        "- `s15_toy_real_curves.png` — measured `ln γ` per system, coloured by temperature.",
        "- `s15_toy_real_coverage.png` — composition coverage, non-ideality spread, "
        "and isothermal grouping.",
        "",
        "See `docs/data_cards/toy_real.md` for provenance, exclusions and the leakage check.",
    ]
    return "\n".join(lines) + "\n"
