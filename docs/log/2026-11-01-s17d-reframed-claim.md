# 2026-11-01 — S1.7d: the core claim, reframed

Option C from the S1.7 feasibility report, taken after options E and B were run
and the remaining explanations exhausted. This changes **what is claimed**, not
what was measured; every number below is in `reports/tables/` and regenerates
from saved predictions.

## What changed

**Before** (written before any data):

> *"… they can deliver mixture property predictions that are **accurate,
> thermodynamically consistent, and well-calibrated**, simply by placing a few
> measurements in the context, with no retraining."*

**After**:

> *"… they gain what neither current practice nor general-purpose machine
> learning has on its own: **thermodynamically consistent, well-calibrated
> predictive distributions from a model that is not committed to a single
> functional form**, obtained by placing measurements in the context with no
> retraining. Accuracy is a secondary claim with a stated regime."*

Two of the three original sub-claims survive and are promoted; the third is
demoted and bounded rather than dropped.

## Why the accuracy sub-claim was demoted

On real data the toy TFM does not beat a k-point NRTL fit below k ≈ 10. **Four
explanations were tested and only one was even partly supported:**

| explanation | verdict | where |
|---|---|---|
| `nrtl_fit` is an unfair baseline, since NRTL generates half of `synth_id` | **refuted** — its advantage is *larger* on systems NRTL did not generate (0.88 / 0.74 / 0.68 for nrtl / wilson / uniquac) | `99996b5` |
| the prior under-covers strongly non-ideal curves | **refuted** — normalised error correlates *negatively* with prior rarity (r = −0.40) | `s17a` |
| the toy model is too small | **refuted** — 1× → 4× moves nothing; the crossover stays at k = 10 and differences sit inside seed scatter | `s17c` |
| a parametric GE model is simply correct, so a 3-point fit is near-optimal | **partially supported** — true for 5 of 9 systems | `s17b` |

The first three are closed. The fourth means part of the gap is **irreducible**,
and the remainder is still unexplained — which the new claim says rather than
papers over.

## What each surviving claim rests on

### Thermodynamic consistency — the strongest result

Real data, thermo versus an identically-trained general prior:

| metric | thermo | general | analytic ceiling |
|---|---|---|---|
| Gibbs–Duhem residual | **0.185** | 0.549 | 0 |
| roughness | **8.73** | 50.20 | ~2.0 |
| slope oscillation | **2.17** | 4.56 | ≤ 2.66 |

The margins match the synthetic ones almost exactly, so this is the part of the
prior that **transfers to real measurements intact**.

### Calibration — the clearest separation from every other method

Tasks with 90% intervals inside the 0.80–0.95 band, out of 8:

| thermo | general | constant | gp | `nrtl_fit` | UNIFAC |
|---|---|---|---|---|---|
| **7/8** | 6/8 | 5/8 | 3/8 | 1/8 | 0/8 |

This is the claim's load-bearing point. Parametric models get consistency free
from their functional form but are badly overconfident (`nrtl_fit` 0.570 at
k = 3); flexible data-driven models are neither consistent nor calibrated. **The
thermodynamic prior is the only route tested that delivers both at once.**

### Accuracy against a matched control — real, and scale-robust

7 of 8 real tasks, and the gain holds across a 4× parameter range
(general/thermo at k = 3: 1.66 ± 0.22 → 1.76 ± 0.13 → 1.72 ± 0.13). The
alternative — that the prior's advantage was a small-model artefact — was tested
and did not happen.

Two controls rule out the obvious objections: the **cross-prior crossover**
holds, so the prior specialised the model rather than generically improving it;
and the **prior-difficulty diagnostic** shows thermodynamic tables are ~4×
*harder* for a GP, so the gain is not an easy-task artefact.

## A finding in its own right: the noise-floor bound

For roughly half of real low-pressure binary VLE systems, a two-parameter
excess-Gibbs-energy model already describes the data **to within its measurement
scatter** (median residual/scatter 1.43; 5 of 9 within 1.5×). Wilson and UNIQUAC
agree, so this is about parametric GE models generally.

Where that holds, a three-point fit sits at the noise floor and **no model of any
size or prior can meaningfully beat it**. This is a property of the data, not of
any method, and it bounds how a "few measurements beat current practice" claim
can be posed at all. It is worth stating independently of this project's
results.

## What the reframing does *not* rescue

- **The other half of the systems.** Where NRTL is clearly mis-specified (ratios
  3.4–8.0) the thermo arm still does not reliably win, and nothing tested
  explains it. Open for Stage 3.
- **Anything about architectures.** One toy architecture was tested. RQ2's
  "does the gain hold across architectures" is untouched.
- **The UNIFAC comparison.** UNIFAC's Dortmund parameters were regressed on
  DDBST data that includes these classic systems, so it is not predicting blind;
  "UNIFAC wins the pooled table" cannot be read as structure-only prediction
  beating in-context learning.
- **Negative-deviation behaviour.** The ThermoML archive's low-pressure binary
  VLE has no strongly negative-deviation system; the most negative mean `GE/RT`
  among 80 well-covered systems is −0.022.

## Gate status is unchanged

Reframing the claim does not change a measurement. **G3 still fails its third
criterion as written**, and the go/no-go remains the user's decision. What the
reframing changes is the question the next stage should be asked to answer.
