"""S1.1 deliverable: inspect what the generators actually produce.

Writes two figures to ``reports/figures/``:

* ``s11_generator_curves.png`` -- a grid of sampled ``ln gamma(x1)`` curve pairs
  per thermodynamic model, for eyeballing that the prior contains recognisable
  non-ideality: near-ideal, positive deviation, negative deviation, and
  strongly asymmetric systems.
* ``s11_prior_statistics.png`` -- the distribution of non-ideality over the
  prior, plus the consistency scores of the analytic curves (which must sit at
  ~0 for Gibbs-Duhem and the pure-component limits).

Also prints the generator rejection rate and its reasons (plan Section 7.6).

Usage:
    python experiments/archive/s11_generator_demo.py [--config configs/prior/thermo_acm.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermotfm.config import REPO_ROOT, load_config
from thermotfm.eval import consistency
from thermotfm.generators import base, registry
from thermotfm.utils.seeding import rng_for

DENSE_GRID = np.linspace(0.005, 0.995, 201)
FIGURE_DIR = REPO_ROOT / "reports" / "figures"


def analytic_curves(
    name: str, rng: np.random.Generator, cfg: base.GeneratorConfig, T: float
) -> tuple[np.ndarray, np.ndarray, str]:
    """Noise-free ``ln gamma`` curves on ``DENSE_GRID`` for one random system.

    Returns ``(ln_gamma1, ln_gamma2, label)``, where the label summarises the
    system's non-ideality for the figure title.
    """
    module = registry.get_generator(name)
    c1, c2 = base.sample_pair(rng, "demo")
    pmap = base.sample_param_map(rng)
    params = module.sample_params(rng, c1, c2, pmap, cfg)
    T_arr = np.full_like(DENSE_GRID, T)

    if name == "nrtl":
        g1, g2 = module.ln_gammas(DENSE_GRID, *params.taus(T_arr), params.alpha)
    elif name == "wilson":
        g1, g2 = module.ln_gammas(DENSE_GRID, *params.lambdas(T_arr))
    else:
        g1, g2 = module.ln_gammas(
            DENSE_GRID, params.r1, params.r2, params.q1, params.q2, *params.taus(T_arr)
        )

    ge_mean = float(np.mean(DENSE_GRID * g1 + (1 - DENSE_GRID) * g2))
    if abs(ge_mean) < 0.05:
        kind = "near-ideal"
    elif ge_mean > 0:
        kind = "positive dev."
    else:
        kind = "negative dev."
    return g1, g2, f"{kind} (GE/RT={ge_mean:+.2f})"


def figure_curves(cfg_generator: base.GeneratorConfig, seed: int, n_per_model: int = 6) -> Path:
    names = registry.available()
    fig, axes = plt.subplots(
        len(names), n_per_model, figsize=(2.3 * n_per_model, 2.5 * len(names)), sharex=True
    )
    axes = np.atleast_2d(axes)

    for row, name in enumerate(names):
        for col in range(n_per_model):
            ax = axes[row, col]
            rng = rng_for(seed, f"demo/{name}/{col}")
            g1, g2, label = analytic_curves(name, rng, cfg_generator, T=330.0)
            ax.plot(DENSE_GRID, g1, lw=1.6, label=r"$\ln\gamma_1$")
            ax.plot(DENSE_GRID, g2, lw=1.6, ls="--", label=r"$\ln\gamma_2$")
            ax.axhline(0.0, color="0.7", lw=0.6, zorder=0)
            ax.set_title(label, fontsize=7)
            if col == 0:
                ax.set_ylabel(f"{name}\n" + r"$\ln\gamma$", fontsize=8)
            if row == len(names) - 1:
                ax.set_xlabel(r"$x_1$", fontsize=8)
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        "S1.1  Sampled Framing A systems, random parameters, T = 330 K", fontsize=10
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / "s11_generator_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def figure_statistics(
    cfg_generator: base.GeneratorConfig, seed: int, n: int = 400
) -> tuple[Path, dict]:
    """Non-ideality distribution and analytic consistency scores over the prior."""
    names = registry.available()
    records: dict[str, dict[str, list[float]]] = {
        name: {"ge": [], "span": [], "gd": [], "limit": [], "osc": []} for name in names
    }
    for name in names:
        for i in range(n):
            rng = rng_for(seed, f"stats/{name}/{i}")
            g1, g2, _ = analytic_curves(name, rng, cfg_generator, T=330.0)
            too_big = np.max(np.abs(g1)) > cfg_generator.max_abs_ln_gamma
            if not np.all(np.isfinite([g1, g2])) or too_big:
                continue
            m = consistency.consistency_metrics(DENSE_GRID, g1, g2)
            records[name]["ge"].append(float(np.mean(DENSE_GRID * g1 + (1 - DENSE_GRID) * g2)))
            records[name]["span"].append(float(np.ptp(g1)))
            records[name]["gd"].append(m["gd_residual_norm"])
            records[name]["limit"].append(m["pure_limit_max"])
            records[name]["osc"].append(m["slope_oscillation"])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for name in names:
        axes[0].hist(records[name]["ge"], bins=50, histtype="step", lw=1.5, label=name)
        axes[1].hist(records[name]["span"], bins=50, histtype="step", lw=1.5, label=name)
        axes[2].hist(
            np.log10(np.maximum(records[name]["gd"], 1e-12)),
            bins=50, histtype="step", lw=1.5, label=name,
        )
        axes[3].hist(records[name]["osc"], bins=50, histtype="step", lw=1.5, label=name)
    axes[0].set_xlabel(r"mean $G^E/RT$ (non-ideality, signed)")
    axes[1].set_xlabel(r"span of $\ln\gamma_1$")
    axes[2].set_xlabel(r"$\log_{10}$ normalised Gibbs-Duhem residual")
    axes[3].set_xlabel("slope oscillation")
    for ax in axes:
        ax.set_ylabel("systems")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("S1.1  Prior statistics over 400 random systems per model", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / "s11_prior_statistics.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

    summary = {
        name: {
            "n": len(r["ge"]),
            "frac_positive_deviation": float(np.mean(np.array(r["ge"]) > 0.05)),
            "frac_negative_deviation": float(np.mean(np.array(r["ge"]) < -0.05)),
            "frac_near_ideal": float(np.mean(np.abs(np.array(r["ge"])) <= 0.05)),
            "median_span_ln_gamma1": float(np.median(r["span"])),
            "max_gd_residual_norm": float(np.max(r["gd"])),
            "max_pure_limit": float(np.max(r["limit"])),
            "max_slope_oscillation": float(np.max(r["osc"])),
        }
        for name, r in records.items()
    }
    return out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prior/thermo_acm.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-stats", type=int, default=400)
    args = parser.parse_args()

    cfg = load_config(REPO_ROOT / args.config)
    gen_cfg = base.GeneratorConfig.from_mapping(cfg.get("generator", {}))

    curves_path = figure_curves(gen_cfg, args.seed)
    stats_path, summary = figure_statistics(gen_cfg, args.seed, n=args.n_stats)

    # Rejection rate of the configured mixture (plan Section 7.6).
    from thermotfm.generators.mixture_prior import mixture_from_config

    mixture = mixture_from_config(cfg.to_dict())
    mixture.sample_dataset(rng_for(args.seed, "demo/rejection"), n_systems=200)

    print(f"wrote {curves_path.relative_to(REPO_ROOT)}")
    print(f"wrote {stats_path.relative_to(REPO_ROOT)}")
    print("\nprior statistics:")
    print(json.dumps(summary, indent=2))
    print("\nmixture generation stats:")
    print(json.dumps(mixture.stats.as_dict(), indent=2))


if __name__ == "__main__":
    main()
