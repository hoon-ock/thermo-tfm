# 2026-11-01 — S1.7c: does model scale move the small-k crossover?

Reproduce with `python experiments/archive/s17c_scaling.py --eval` (~1 h pretraining,
~2 min evaluation).

## Why this was run

Gate G3's three criteria split by kind:

| | criterion | kind | result |
|---|---|---|---|
| (a) | thermo beats general on consistency | **relative** | ✅ |
| (b) | thermo beats general on composition extrapolation | **relative** | ✅ |
| (c) | thermo beats k-point NRTL fitting at k ≤ 3 | **absolute** | ❌ |

The research plan states **twice, in advance**, that Stage 1 is judged on
relative gain and not absolute accuracy, and its risk table prescribes
*"increase toy size if needed"* when the toy model looks too weak. Criterion (c)
is the kind of absolute comparison the plan says not to judge a toy model on, so
the prescribed response is to test whether capacity is what limits it.

Run as a **scaling curve** rather than one larger model: a trend says whether
capacity is the binding constraint, where a single point only says whether 4×
happened to help.

| scale | arch (E / heads / mlp / layers) | params | seeds |
|---|---|---|---|
| 1× | 96 / 4 / 192 / 3 | 368,032 | 5 |
| 2× | 136 / 4 / 272 / 3 | 728,072 | 3 |
| 4× | 192 / 8 / 384 / 3 | 1,436,416 | 3 |

Everything else is held fixed by config inheritance — same prior, step count,
table shape and task seeds — and `assert_controlled` verifies each scale's two
arms differ only in the prior.

## Answer: scale is not the constraint, and the prior's advantage is robust

### The gate criterion does not move

`thermo / nrtl_fit` pooled error, by k:

| k | 1× | 2× | 4× |
|---|---|---|---|
| 1 | 1.486 | 1.198 | 1.256 |
| 2 | 1.895 | 1.903 | 1.904 |
| 3 | 1.340 | 1.422 | 1.479 |
| 5 | 1.155 | 1.097 | 1.193 |
| 10 | 0.700 | 0.658 | 0.682 |

**Flat.** No trend toward 1. The crossover stays at **k = 10 at every scale**.

Absolute error tells the same story — 4× is not better than 1× on anything:

| task | 1× | 2× | 4× |
|---|---|---|---|
| k=3 | 0.0774 | 0.0716 | 0.0744 |
| k=10 | 0.0445 | 0.0449 | 0.0465 |
| interpolation | 0.0334 | 0.0329 | 0.0354 |
| extrapolate T | 0.0916 | 0.0802 | 0.1119 |

And the differences sit inside seed scatter, so they are not even weak evidence
of a trend:

| scale | per-seed k=3 thermo MAE | mean ± std |
|---|---|---|
| 1× | 0.0707, 0.0816, 0.0749, 0.1003, 0.0595 | 0.0774 ± 0.0151 |
| 2× | 0.0658, 0.0775, 0.0714 | 0.0716 ± 0.0059 |
| 4× | 0.0807, 0.0696, 0.0731 | 0.0744 ± 0.0057 |

**Quadrupling the parameters produces no measurable change.** At 368k the toy
model is not capacity-limited for this task, so "the toy model is too small" is
not the explanation for the k ≤ 3 failure.

### The relative gain holds — and that is what the plan judges on

`general / thermo` at k = 3, per seed:

| scale | per-seed ratio | mean ± std |
|---|---|---|
| 1× | 1.725, 1.525, 1.712, 1.364, 1.957 | 1.657 ± 0.224 |
| 2× | 1.908, 1.673, 1.710 | 1.763 ± 0.127 |
| 4× | 1.567, 1.806, 1.778 | 1.717 ± 0.131 |

Stable across the whole range, with the per-system median edging up
(1.097 → 1.180 → 1.206). **The prior's advantage is not a small-model
artefact** — the outcome that would have been far more damaging than the gate
failure, and it did not happen.

## What this does and does not establish

**Establishes.** Over 368k–1.44M parameters, model size is not what limits the
small-k result, and the thermodynamic prior's relative advantage is robust to
scale. Option B — "scale the toy model" — is answered: it does not help.

**Does not establish** anything about scale in general. 4× is a narrow lever
arm, and production TFMs are two orders of magnitude larger again (TabPFN v2 is
~100M+). A flat curve over 368k–1.4M does not rule out a different regime at
100M; it only rules out the toy model being the problem *here*.

## Read with S1.7b

S1.7b found that a parametric GE model describes 5 of 9 real systems to within
1.5× their measurement scatter. Together the two results say the k ≤ 3 gap is
**not** a capacity problem and is **partly** an irreducible one: on the systems
where NRTL is correctly specified, a 3-point fit is near the noise floor and no
model of any size beats it.

Neither result explains the remaining half, where NRTL is clearly mis-specified
(ratios 3.4–8.0) and the thermo arm still does not reliably win. That is still
open.

## Figures

`reports/figures/s17c_scaling.png` — both ratios against parameter count. The
left panel is the gate criterion (flat, well above 1); the right is the relative
gain (flat, steadily above 1).
