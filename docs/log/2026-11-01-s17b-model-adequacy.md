# 2026-11-01 — S1.7b: is a parametric GE model simply correct for these systems?

Reproduce with `python experiments/archive/s17b_model_adequacy.py` (~30 s).

## The question

Gate G3's third criterion asks the thermo arm to beat a 3-point NRTL fit. If
NRTL is the **true model class** for real low-pressure VLE, three well-spread
points nearly determine it, and no prior can win that comparison — the criterion
would be asking for something unachievable rather than detecting something
missing.

The test: fit each excess-Gibbs-energy model to every system's **entire**
dataset, jointly on `ln γ1` and `ln γ2`, and compare the residual against the
measurement scatter estimated in S1.5.

```
ratio = rmse_full / sigma_noise
  ≈ 1   the residual IS the measurement noise; the model is correct
  >> 1  the model is mis-specified
```

Three choices keep this from flattering the models: both activity coefficients
are fitted from **one** parameter set (fitting only `ln γ1` would give twice the
freedom per observation); UNIQUAC's size parameters come from real liquid molar
volumes rather than being fitted; and the 2- and 4-parameter NRTL forms are
reported separately, since three points can only determine the first.

## Result: NRTL is adequate for about half the systems

| system | GE/RT | σ_noise | NRTL-4 ratio | NRTL-2 ratio | k=3 thermo | k=3 nrtl_fit |
|---|---|---|---|---|---|---|
| `cyclohexane–ethanol` ⚠️ | +0.277 | 0.3593 | **0.45** | 0.49 | 0.172 | 0.112 |
| `propan-2-ol–water` | +0.226 | 0.0729 | **0.81** | 0.89 | 0.157 | 0.062 |
| `ethyl acetate–ethanol` | +0.134 | 0.0261 | **0.94** | 1.34 | 0.035 | 0.031 |
| `cyclohexane–cyclohexene` ⚠️ | +0.006 | 0.0124 | **0.98** | 0.98 | 0.006 | 0.006 |
| `ethanol–water` | +0.169 | 0.0694 | **1.43** | 1.46 | 0.100 | 0.063 |
| `benzene–toluene` ⚠️ | −0.004 | 0.0118 | 1.74 | 2.13 | 0.010 | 0.010 |
| `2-methylbutan-2-ol–2-methyl-1-propanol` | −0.015 | 0.0057 | 3.41 | 4.89 | 0.024 | 0.021 |
| `ethanol–2,2,4-trimethylpentane` | +0.349 | 0.0212 | 5.82 | 6.36 | 0.078 | 0.040 |
| `acetone–methanol` | +0.155 | 0.0172 | **7.99** | 10.54 | 0.074 | 0.096 |

⚠️ SNR < 15: scatter comparable to signal, so the ratio is weak evidence either
way. Three further systems have no scatter estimate at all and are omitted.

**5 of 9 systems are described by a 4-parameter NRTL to within 1.5× the
measurement scatter**, median ratio 1.43. By model:

| model | params | median ratio | within 1.5× |
|---|---|---|---|
| `nrtl_4param` | 4 | 1.43 | 5/9 |
| `nrtl_2param` | 2 | 1.46 | 5/9 |
| `wilson_2param` | 2 | 1.64 | 4/9 |
| `uniquac_2param` | 2 | 1.64 | 4/9 |

All four agree closely, so this is a statement about parametric GE models in
general, not about NRTL specifically. The 2- and 4-parameter NRTL forms are also
close (1.46 vs 1.43), meaning **missing temperature dependence is not the main
source of error** — the functional form is.

## Does adequacy predict nrtl_fit's advantage? Suggestive, not confirmed

The hypothesis predicts: where NRTL is correct (low ratio), `nrtl_fit` should
beat the thermo arm at k = 3; where NRTL is mis-specified (high ratio), the
advantage should shrink or reverse.

| system | ratio | k3_thermo / k3_nrtl_fit | |
|---|---|---|---|
| cyclohexane–ethanol | 0.45 | 1.53 | nrtl_fit wins |
| propan-2-ol–water | 0.81 | 2.55 | nrtl_fit wins |
| ethyl acetate–ethanol | 0.94 | 1.15 | tie |
| cyclohexane–cyclohexene | 0.98 | 0.99 | tie |
| ethanol–water | 1.43 | 1.59 | nrtl_fit wins |
| benzene–toluene | 1.74 | 1.05 | tie |
| 2-methylbutan-2-ol–… | 3.41 | 1.14 | tie |
| ethanol–2,2,4-trimethylpentane | 5.82 | 1.94 | **nrtl_fit wins anyway** |
| acetone–methanol | 7.99 | **0.77** | **thermo wins** |

| | Spearman r | p |
|---|---|---|
| all 9 systems | −0.400 | 0.286 |
| SNR ≥ 15 only (n = 6) | −0.600 | 0.208 |

**The direction matches the hypothesis and the correlation is not significant.**
With nine systems there is not enough power to confirm it, and one case
contradicts it outright: `ethanol–2,2,4-trimethylpentane` has a poorly specified
NRTL (ratio 5.82) and `nrtl_fit` still wins by 1.94×.

The single clearest data point is on the hypothesis's side:
`acetone–methanol` is where NRTL fits worst (7.99) and is **the only system
where the thermo arm beats `nrtl_fit`**. But one system is an anecdote.

## What this does and does not settle

**Settles.** For roughly half the systems — including `ethanol–water`,
`propan-2-ol–water` and `ethyl acetate–ethanol`, which are the strongly
non-ideal ones that dominate the pooled numbers — **a parametric GE model
describes the data essentially down to its measurement noise**. On those
systems, a 3-point NRTL fit is close to the best anything can do, and asking a
TFM to beat it is asking it to beat the noise floor. G3's small-k criterion is
**partly** testing something unachievable.

**Does not settle.** Whether that explains the k = 3 gap overall. The
correlation is the right sign but not significant, and the counterexample is
real. For the other half of the systems NRTL is clearly mis-specified (ratios
3.4–8.0), and the thermo arm still does not reliably win there — which the
hypothesis does not account for.

**A caveat on the ratio itself.** It divides by the measurement-scatter
estimate, so a system with large scatter gets a flattering ratio.
`cyclohexane–ethanol`'s 0.45 comes with σ = 0.359, by far the largest in the
split; its NRTL fit is not unusually good, its noise is unusually large. The
three ⚠️ systems should be read this way.

## Method note

This is the third hypothesis offered for the small-k weakness; the first two
were refuted (commits `99996b5`, `922603e`). It is recorded here as **partially
supported** rather than confirmed, with the non-significant p-value stated
alongside the correlation and the counterexample named. The pattern in the
earlier two failures was an aggregate moving in the expected direction with its
confound unchecked; the confound here is the scatter estimate in the
denominator, and it is flagged rather than left implicit.
