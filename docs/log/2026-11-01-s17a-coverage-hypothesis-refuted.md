# 2026-11-01 — The prior-coverage hypothesis for the small-k weakness is refuted

Keeping this as its own entry because a refuted hypothesis with its evidence is
worth more than a deleted one: without it, the same fix will be proposed again
in Stage 3's prior ablations.

## The hypothesis

S1.4 found that the prior draws strongly non-ideal **Wilson**-shaped curves at
23.1% against NRTL's 62.8%, and that the thermo arm's synthetic error tracked
prior density (nrtl 0.0624 < wilson 0.0759 < uniquac 0.0820). The natural
extension: the thermo arm fails at small k on **real** data because real systems
sit where the prior is thin, i.e. out-of-distribution by non-ideality.

If true, raising `LAMBDA_SCALE_J_MOL` in `generators/wilson.py` would widen that
region and move the k-crossover from 5 toward 2–3. That was the S1.7 report's
recommended first action.

## The test

For each of the 12 real systems, compute its non-ideality (span of `ln gamma1`)
and its **rarity** — the fraction of 3,000 prior tables whose non-ideality is
*lower*. A system at 98% rarity sits in the prior's extreme tail. Then correlate
rarity with the thermo arm's k = 3 error.

| system | span | rarity | thermo MAE | thermo MAE / span | nrtl_fit / span |
|---|---|---|---|---|---|
| cyclohexane–cyclohexene | 0.095 | 7.3% | 0.006 | 0.067 | 0.068 |
| benzene–toluene | 0.106 | 8.3% | 0.010 | 0.097 | 0.093 |
| methanol–2-ethoxyethan-1-ol | 0.132 | 10.4% | 0.026 | 0.200 | 0.186 |
| hex-1-ene–hexane | 0.248 | 19.9% | 0.009 | 0.037 | 0.040 |
| 2-methylbutan-2-ol–2-methyl-1-propanol | 0.334 | 26.4% | 0.024 | 0.071 | 0.062 |
| tetrahydrofuran–1-chloropropane | 0.499 | 37.8% | 0.073 | 0.146 | 0.108 |
| ethyl acetate–ethanol | 1.093 | 65.5% | 0.035 | 0.032 | 0.028 |
| acetone–methanol | 1.348 | 73.6% | 0.074 | 0.055 | 0.071 |
| ethanol–2,2,4-trimethylpentane | 2.226 | 89.6% | 0.078 | 0.035 | 0.018 |
| ethanol–water | 2.269 | 89.9% | 0.100 | 0.044 | 0.028 |
| propan-2-ol–water | 2.894 | 94.5% | 0.157 | 0.054 | 0.021 |
| cyclohexane–ethanol | 3.951 | 98.1% | 0.172 | 0.044 | 0.028 |

| correlation with rarity | Spearman r | p |
|---|---|---|
| **absolute** MAE | +0.958 | <0.001 |
| **span-normalised** MAE | **−0.524** | 0.080 |

## Verdict: refuted

The absolute correlation is a **confound, not evidence**. Rarity and span are
near-synonymous here — a system is rare in the prior precisely because it is
strongly non-ideal — and a larger signal produces a larger absolute error for
any model. Reading +0.958 as support for the hypothesis would be circular.

Normalised by each system's own signal, the correlation **vanishes and changes
sign**. If anything the thermo arm does relatively *better* on the systems that
are rare in its prior. There is no coverage penalty to find.

Raising `LAMBDA_SCALE_J_MOL` would therefore very likely leave the k-crossover
where it is. The S1.7 report's recommendation has been corrected accordingly.

The prior distribution also overlaps the real data well, which the hypothesis
did not predict:

| | p10 | p50 | p90 |
|---|---|---|---|
| prior (NRTL + Wilson mixture) | 0.127 | 0.716 | 2.275 |
| real data | 0.109 | 0.796 | 2.831 |

Four real systems do sit in the prior's top 10% — but in the top 2–16% of the
**NRTL** half too, so it was never a specifically Wilson-shaped gap.

## What the data points at instead — untested

`nrtl_fit` beats the thermo arm **only on the strongly non-ideal systems**, and
ties or loses on the weak ones:

| system | thermo / span | nrtl_fit / span | winner |
|---|---|---|---|
| cyclohexane–cyclohexene | 0.067 | 0.068 | tie |
| benzene–toluene | 0.097 | 0.093 | tie |
| hex-1-ene–hexane | 0.037 | 0.040 | thermo |
| acetone–methanol | 0.055 | 0.071 | thermo |
| ethanol–water | 0.044 | 0.028 | nrtl_fit 1.6× |
| ethanol–2,2,4-trimethylpentane | 0.035 | 0.018 | nrtl_fit 1.9× |
| propan-2-ol–water | 0.054 | 0.021 | nrtl_fit 2.6× |

Those curves are smooth and strongly curved, so three well-spread points nearly
determine a two-parameter NRTL fit. **NRTL has the right functional form; the
TFM has to infer it.** If real low-pressure VLE is largely NRTL-shaped, this is
not a prior defect — it is a correctly-specified parametric model doing what
correctly-specified parametric models do.

**This is a hypothesis, not a finding.** A cheap test: fit a 2-parameter NRTL to
each real system's *full* dataset and measure the residual against the
measurement scatter estimated in S1.5. If NRTL describes these systems to within
their noise, no prior can beat it at k = 3, and G3's small-k criterion was
testing something unachievable rather than something missing.

## A note on method

This is the **second** causal explanation for the small-k weakness that the data
has refuted. The first — that `nrtl_fit` was an unfair baseline because NRTL
generates half of `synth_id` — was corrected in commit `99996b5` after the
per-generating-model breakdown showed its advantage was *larger* on systems NRTL
did not generate.

Both explanations were plausible, both were written down confidently, and both
were wrong. The pattern is the same each time: an aggregate number moved in the
expected direction, and the confound behind it went unchecked. The third
explanation above is therefore recorded as untested, with the test that would
settle it, rather than as a diagnosis.
