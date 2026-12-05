# 2026-10-31 — S1.1 Generators, S1.2 Consistency checks

Status: **done**. Code in `src/thermotfm/generators/` and `src/thermotfm/eval/`;
figures regenerate with `python experiments/archive/s11_generator_demo.py`.

## S1.1 Generators

Three Framing A generators (NRTL, Wilson, UNIQUAC) sharing the layering of
plan Section 7:

1. latent component properties (molar volume, polarity, H-bond donor and
   acceptor strength), correlated through a shared class score so the
   population contains recognisable archetypes rather than independent noise;
2. a **randomized functional form resampled per table** mapping latent
   *differences* to a signed non-ideality magnitude and an asymmetry;
3. each model scaling that pair into its own parameter units.

Non-ideality is driven by `|Δpolarity|`, `|Δln V|`, and a hydrogen-bonding
term `|assoc1 − assoc2| − 0.5·cross`, where `assoc = donor·acceptor` and
`cross = min(d2,a2) + min(d1,a1)`. That last term is what lets the prior
contain *negative* deviations: a donor meeting an acceptor (the
acetone–chloroform case) pulls the magnitude below zero.

### Correctness anchor

Our closed-form `ln γ` is checked against `thermo` 0.6.1 for randomly drawn
parameters — `NRTL_gammas`, `Wilson_gammas`, and the `UNIQUAC` class — and
agrees to **1e-10**. This is the test that makes everything downstream
trustworthy, since a sign slip or a wrong denominator would otherwise
propagate silently into every result.

### What the prior actually contains

400 random systems per model, noise-free, at 330 K:

| model | positive deviation | negative deviation | near-ideal | median span of ln γ₁ |
|---|---|---|---|---|
| NRTL | 73% | 16% | 11% | 1.21 |
| Wilson | 29% | 35% | 36% | 0.45 |
| UNIQUAC | 66% | 12% | 22% | 0.73 |

Worth knowing: **Wilson contributes milder, more often negative systems** than
NRTL. Its `Λ_ij = (V_j/V_i)·exp(−λ_ij/RT)` prefactor means a large size
disparity can dominate the interaction term, which is the athermal regime — a
legitimate but gentle kind of non-ideality. The NRTL half of the mixture
supplies the strongly non-ideal systems.

Generator rejection rate (non-finite, `|ln γ| > 6`, or degenerate) is
**0.5%** for the NRTL+Wilson prior mixture and 1.0% for UNIQUAC, logged per
run as plan Section 7.6 requires.

### Leakage

Every parameter is randomly sampled from a physically plausible range. No real
UNIFAC or SPT parameter enters any generator. **UNIQUAC is deliberately
excluded from the pretraining prior** (`configs/prior/thermo_acm.yaml`) so it
can serve as the model-form OOD test set; `tests/test_pipeline.py` asserts it
never leaks in.

`sample_system()` also returns the exact parameters behind each draw, and the
frozen splits store them. That is what lets the consistency tables carry a
thermodynamically exact reference row instead of a noisy interpolation.

## S1.2 Consistency checks

Four metrics, all taking dense arrays so the *same code* grades a generator's
analytic curve and a model's predicted curve:

- `pure_limit_violation` — local linear extrapolation to `ln γ₁(x₁=1)` and
  `ln γ₂(x₁=0)`.
- `gibbs_duhem_residual` — RMS of `x₁·d(lnγ₁)/dx₁ + x₂·d(lnγ₂)/dx₁` by central
  differences, over `x₁ ∈ [0.05, 0.95]`, normalised by the curves' span.
- `gibbs_duhem_integral_mismatch` — the integral form, reported in `ln γ`
  units so it is readable next to MAE.
- `smoothness` — `roughness_norm` (RMS second derivative / span) and
  `slope_oscillation` (total variation of the first derivative / its range).

### Calibration of the metrics

Measured on analytic curves, which is what tells us a given score is good:

| statistic | analytic curves | piecewise-linear through 6 knots | visible wiggle |
|---|---|---|---|
| `gd_residual_norm` | < 5e-3 (finite-difference error only) | — | ≥ 10× worse |
| `pure_limit_max` | < 2e-3 | — | — |
| `roughness_norm` | median 2.1–2.8, **tail to 34** | ≥ 1.9× the clean value | ≥ 3.4× |
| `slope_oscillation` | max **2.66** over ~8900 systems, none above 3.0 | 1.0 (blind to kinks) | 5–10 |

Two consequences recorded here so they are not rediscovered later:

- **`roughness_norm` has no universal pass band.** Its median is stable across
  all three models, but near-ideal systems have a small span in the
  denominator and reach 14–34 legitimately. It is a *comparative* statistic
  only. `slope_oscillation` is the one with a real threshold.
- **`slope_oscillation` is blind to kinks** in an otherwise convex curve, so a
  piecewise-linear interpolant scores exactly 1.0. The two statistics are
  reported together because neither alone covers both failure modes.

### Component-order symmetry: a deviation from the plan

The plan lists "component-order symmetry violation" as a metric. In Framing A
the model maps `(T, x₁) → ln γ₁` for one ordering, and the two orderings of a
system are *different tables with different targets*: ordering 1 gives
`ln γ_A(x_A)`, ordering 2 gives `ln γ_B(x_B)`. There is no pure relabeling for
the model to be invariant to, so a naive "predict both and difference them"
metric would compare two different physical quantities.

Replaced by two well-defined checks that together cover the intent:

- the Gibbs–Duhem metrics, applied to `ln γ₁` from ordering 1 and `ln γ₂` from
  ordering 2, which ask whether the pair describes one coherent system;
- `ordering_error_gap`, the difference in accuracy between the two orderings,
  which catches a model that has learned an ordering-dependent shortcut.

Row-permutation invariance of the context is an architectural property rather
than a research metric, so it is asserted in
`tests/test_vendored_nanotabpfn.py` instead of reported.

## Figures

- `reports/figures/s11_generator_curves.png` — 18 sampled systems, 6 per
  model. Eyeball check: pure-component limits are hit, both deviation signs
  appear, curve asymmetry looks physical.
- `reports/figures/s11_prior_statistics.png` — distributions of non-ideality,
  span, Gibbs–Duhem residual and slope oscillation over the prior.
