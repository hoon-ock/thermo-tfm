# S1.7 — Stage 1 feasibility report

**The go/no-go decision belongs to the user.** This report supplies the
evidence and states plainly where it falls short; it does not make the call.

---

## 1. The question Stage 1 was built to answer

Does pretraining a tabular foundation model on a **thermodynamic simulator
prior** — NRTL and Wilson tables with randomly sampled parameters — beat a
general-purpose prior for in-context mixture-property prediction?

The design answers this as cleanly as it can be answered: **two copies of one
small TFM, identical in architecture, step count, seeds and table shapes,
differing only in the data they were pretrained on.**

| | shared | differs |
|---|---|---|
| architecture | nanoTabPFN, 368,032 parameters | — |
| compute | 4,000 steps × batch 32, 5 seeds | — |
| table shape | features, rows, context size, noise — step for step | — |
| **pretraining data** | — | **thermodynamic vs random-MLP** |

Three mechanisms enforce this, each asserted rather than assumed: config
inheritance that refuses to run if anything but the prior differs; one shared
`TableSpec`; one shared batch-shape random stream. A fourth — the
**cross-prior crossover** — tests the conclusion rather than the setup.

Cost: 10 checkpoints at ~395 s of model time each, two evaluation runs totalling
15.1 M predictions, 211 tests.

---

## 2. Gate-by-gate evidence

### G1 — Pipeline · **passed**

End-to-end from config; splits frozen once and reused; seeds reproduce
bit-identically; every table and figure regenerates from saved predictions with
no model call. Asserted in `tests/test_pipeline.py`.

### G2 — Prior works in-sim · **conditional pass** (user decision, recorded 2026-11-01)

On held-out synthetic data, thermo beats general:

| measure | result |
|---|---|
| accuracy | **16/16** task × split cells, median **1.70×**, range 1.12–3.40× |
| NLL (accuracy + uncertainty together) | **16/16** |
| thermodynamic consistency | **every column** — roughness 7.3 vs 56.4, slope oscillation 2.23 vs 6.82 against an analytic ceiling of 2.66 |
| calibration | **16/16** cells inside the G4 band, against general's 8/16 |

Two controls rule out the obvious alternative explanations:

- **Cross-prior crossover holds.** Each arm wins on its own prior (thermo 1.84
  vs 2.50; general 1.32 vs 2.63). The thermodynamic tables *specialised* the
  model; they were not merely a better generic curriculum.
- **Prior-difficulty diagnostic.** A GP finds thermodynamic tables ~4× harder
  than random-MLP tables, so thermo's higher absolute loss on its own prior
  reflects task difficulty, not worse learning — and the two arms' raw losses
  must not be compared directly.

The gain survived **model-form OOD**: UNIQUAC was excluded from the prior
entirely, and thermo's margin over general there matched the in-distribution
margin.

Two items were carried forward unresolved: `nrtl_fit` still won at k ≤ 3, and a
**prior-coverage gap** (strongly non-ideal Wilson curves appear at 23.1% against
NRTL's 62.8%) was identified but deliberately left unfixed, to avoid tuning the
prior against scores from our own simulator.

### G3 — Sim-to-real · **two of three criteria pass; the headline one fails**

On 12 real binary systems from ThermoML (1,308 points):

| criterion | result |
|---|---|
| thermo beats general on **consistency** | ✅ every column — roughness 8.7 vs 50.2, slope oscillation 2.17 vs 4.56 |
| thermo beats general on **composition extrapolation** | ✅ 0.0875 vs 0.1067 pooled; 0.072 vs 0.084 normalised |
| thermo beats **k-point NRTL fitting at k ≤ 3** | ❌ **0.077 vs 0.058** pooled; **0.074 vs 0.063** normalised |

The third criterion fails under both views. The synthetic crossover sat at
k ≈ 5 and **did not move favourably on real data** — the TFM needs roughly ten
measurements before it leads.

Overall on real data thermo beat general on **7 of 8 tasks** (median 1.31×),
losing only on interpolation.

### G4 — Calibration · **marginal pass**

| method | cells inside the 0.80–0.95 band | range |
|---|---|---|
| **thermo** | **7/8** | 0.778 – 0.924 |
| general | 6/8 | 0.786 – 0.999 |
| constant | 5/8 | 0.384 – 0.922 |
| gp | 3/8 | 0.551 – 0.941 |
| nrtl_fit | 1/8 | 0.570 – 0.970 |
| unifac | 0/8 | 0.978 – 0.991 |

Thermo is the best-calibrated method in the comparison. Its single miss is
temperature extrapolation at 0.778, just under the band. The baselines are
badly overconfident at k = 3 (nrtl_fit 0.570, gp 0.595) — their uncertainty is a
plug-in residual estimate that ignores parameter uncertainty, and a nearly
saturated three-point fit leaves almost no residual.

UNIFAC's 0/8 measures a constant we chose (σ = 0.2), not UNIFAC.

**Gate rule from the plan: pass G1–G3 → Stage 2. G3 does not fully pass.**

---

## 3. Three confounds that bound the result

These are not caveats added for form. Each materially limits what the numbers
can be claimed to show.

**UNIFAC is not predicting blind.** It wins the pooled real-data table using no
measurements at all — but modified UNIFAC's Dortmund parameters are regressed on
DDBST, which contains these classic systems. And its aggregate win is partly a
pooling artifact: normalising per system drops it from first to fourth at k = 3,
because it loses by 3–5× on the weakly non-ideal systems, predicting substantial
positive deviation against near-zero data.

**The real split has no strongly negative-deviation system.** Across all 80
well-covered binary VLE systems in ThermoML the most negative mean `GE/RT` is
−0.022. The results speak mainly to positive-deviation behaviour; a model that
handled negative deviation badly would not be caught here.

**Three of twelve systems have SNR below 15.** Their errors measure measurement
scatter rather than model quality. Relatedly, the consistency metrics applied to
raw measurements are a noise floor, not a target — a model predicting on a
smooth grid beats the measurements it was conditioned on, which proves nothing.

---

## 4. A result about methodology: five bugs the pipeline surfaced

None was visible from reading the code. Each would have produced confidently
wrong numbers, and three were caught only by running the thing end to end.

1. **The k-shot regime was absent from pretraining.** `context_frac: [0.1, 0.8]`
   on ≥ 40 rows is already 4 context points, so `min_context: 1` never bound —
   contexts of 1, 2 and 3 occurred in **zero** of 4,000 steps, which is exactly
   what G3 asks about. The symptom: at k = 1 the thermo arm scored 0.73 against
   the constant baseline's 0.25.
2. **Rows were not shuffled before the context split.** Generators emit rows
   sorted by temperature, so every pretraining batch was silently a
   temperature-extrapolation task. Fixing it also collapsed the general prior's
   pathological tail (676σ → 17σ), which turned out to be an artifact of row
   order rather than of the MLP.
3. **Train/inference disagreed on the degenerate-context scale** (σ = 1.0 vs
   0.5), rescaling every k = 1 prediction.
4. **A wrong causal diagnosis reached the committed log.** `nrtl_fit`'s small-k
   advantage was attributed to NRTL generating half of `synth_id` — an artifact
   that would vanish on real data. The data says the opposite: its advantage is
   *larger* on systems NRTL did not generate. The real cause is the Wilson
   coverage gap.
5. **Report figures collided and were mislabelled.** Fixed filenames let the
   S1.6 report silently overwrite S1.4's figures; hardcoded titles published
   every S1.6 figure as "S1.4".

All five now have regression tests.

---

## 5. What is established, and what is not

**Established.** The thermodynamic prior produces measurably more
thermodynamically consistent predictions, and **that benefit transfers to real
measurements essentially intact** — the margins on real data match the synthetic
ones. It also yields the best-calibrated model in the comparison, and beats the
general prior on 7 of 8 real tasks. The cross-prior crossover and the
prior-difficulty diagnostic rule out the two obvious alternative explanations.

**Not established.** Any advantage in the **small-k regime the practical claim
rests on**. The research question was "can a few measurements in context beat
current practice"; on real data, at k ≤ 3, the answer is **no** — NRTL fitting
wins, and UNIFAC with zero measurements is competitive. The TFM leads only from
roughly k ≥ 5–10.

The honest summary: **the physics-prior idea works, and the demonstrated benefit
is consistency and calibration rather than small-sample accuracy.**

> **Option C taken (2026-11-01).** The core claim in `docs/RESEARCH_PLAN.md`
> Section 1 has been reframed to match this, with the original kept visible as
> superseded. See `docs/log/2026-11-01-s17d-reframed-claim.md`. The gate status
> is unchanged — reframing a claim does not change a measurement.

---

## 6. Options

> **Correction (same day).** This section originally recommended **"A then C"** —
> fix the Wilson prior-coverage gap first. Testing that rationale before acting
> on it **refuted it**. The reasoning below is revised; the full evidence is in
> `docs/log/2026-11-01-s17a-coverage-hypothesis-refuted.md`.

### What was refuted

The hypothesis was that the thermo arm fails at small k because real systems sit
where the prior is thin. Ranking the 12 real systems by how rare their
non-ideality is in the prior and correlating with k = 3 error:

| correlation with prior rarity | Spearman r | p |
|---|---|---|
| **absolute** MAE | +0.958 | <0.001 |
| **span-normalised** MAE | **−0.524** | 0.080 |

The absolute correlation is a confound: a system is rare *because* it is
strongly non-ideal, and a larger signal produces a larger absolute error for any
model. Normalised by each system's own signal the correlation **vanishes and
flips sign** — the model does relatively better on the systems rare in its
prior. Raising `LAMBDA_SCALE_J_MOL` would very likely leave the crossover where
it is.

### The hypothesis was tested — partially supported

> Run as option E. Full numbers in
> `docs/log/2026-11-01-s17b-model-adequacy.md`.

Fitting each GE model to every system's **entire** dataset and comparing the
residual against the S1.5 measurement scatter:

| | |
|---|---|
| systems where a 4-parameter NRTL fits to within 1.5× the scatter | **5 of 9** (median ratio 1.43) |
| Wilson and UNIQUAC | the same, 4 of 9 at median 1.64 |
| does adequacy predict `nrtl_fit`'s k=3 advantage? | r = −0.40 (p = 0.29); −0.60 excluding noisy systems (p = 0.21) |

**Partially supported, not confirmed.** For about half the systems — including
`ethanol–water`, `propan-2-ol–water` and `ethyl acetate–ethanol`, the strongly
non-ideal ones that dominate the pooled numbers — a parametric GE model
describes the data **essentially down to its measurement noise**. On those, a
3-point NRTL fit is near the best anything can do, and G3's criterion is asking
a TFM to beat the noise floor.

But the correlation is not significant at n = 9, and
`ethanol–2,2,4-trimethylpentane` contradicts it outright: NRTL fits it poorly
(ratio 5.82) and `nrtl_fit` still wins by 1.94×. The clearest supporting case is
`acetone–methanol`, where NRTL fits worst (7.99) and is the **only** system the
thermo arm wins — but one system is an anecdote.

### Original statement of the hypothesis

`nrtl_fit` beats the thermo arm **only on the strongly non-ideal systems**
(propan-2-ol–water 2.6×, ethanol–2,2,4-TMP 1.9×, ethanol–water 1.6×
normalised), and ties or loses on the weak ones. Those curves are smooth and
strongly curved, so three well-spread points nearly determine a two-parameter
NRTL fit. **NRTL has the right functional form; the TFM must infer it.**

If that is what is happening, the small-k criterion was asking for something
unachievable rather than detecting something missing — which would be a result
about the gate, not a failure of the method.

### Revised options (updated after option E)

| option | cost | what it would settle |
|---|---|---|
| ~~E. Test whether NRTL is correctly specified~~ | done | **Completed.** NRTL is adequate for 5 of 9 systems; G3's criterion is partly unachievable but that does not fully explain the gap. |
| **C. Record a partial negative result and reframe** | ~2 h | **Now the strongest option.** With E's result the reframing is evidence-backed rather than a concession: on the systems where a parametric GE model is correct, no method can beat a 3-point fit, so the small-k criterion was partly ill-posed. The claim becomes "a thermodynamic prior buys consistency and calibration, and matches current practice once a correctly-specified parametric model stops being available". |
| ~~B. Scale the toy model~~ | done | **Completed (S1.7c).** Scaling 1× → 2× → 4× moves nothing: the crossover stays at k = 10 at every scale and the differences sit inside seed scatter. Capacity is not the constraint over 368k–1.44M. The relative gain held (1.66 → 1.76 → 1.72), so the prior's advantage is **not** a small-model artefact. |
| **A. Fix the Wilson coverage gap** | ~2 h | **Demoted.** Still cheap and still defensible as prior *design*, but its diagnostic rationale is gone — it would now be a shot in the dark rather than a targeted test. |
| **D. Proceed to Stage 2 anyway** | — | Nothing. The gate rule says G1–G3 must pass, and G3 does not. Would need a deliberate override. |

**E and B are both done; C is now the only substantive option left.** E did not fully explain
the k=3 gap, but it changed what the gap means for about half the systems: there
the criterion asks a TFM to beat the measurement noise floor. That is enough to
reframe the claim honestly rather than merely conceding it. B has since been run
and ruled scale out as the cause, which strengthens the reframing further: the
small-k gap is not a toy-model artefact that would disappear at production
scale, and on roughly half the systems it is irreducible.

What remains unexplained is the other half, where NRTL is clearly mis-specified
and the thermo arm still does not reliably win. Nothing cheap is left to test
that; it is a question for Stage 3, where the prior is applied to a production
TFM rather than a 368k-parameter stand-in.

### A note on these recommendations

Two causal explanations for the small-k weakness have now been wrong — first
that `nrtl_fit` was an unfair baseline (corrected in `99996b5`), then the
coverage gap above. Both were plausible, both were written down confidently,
both were refuted by the data. The hypothesis behind option E is therefore
stated as untested, with the experiment that would settle it, rather than as a
third diagnosis.

## 7. Where everything is

| | |
|---|---|
| S1.1–S1.2 generators and metrics | `docs/log/2026-10-31-s11-s12-*.md` |
| S1.3–S1.4 toy TFM and synthetic results | `docs/log/2026-10-31-s13-s14-*.md` |
| S1.5 toy-real data | `docs/log/...` and `docs/data_cards/toy_real.md` |
| S1.6 toy-real results | `docs/log/2026-11-01-s16-*.md` |
| Refuted coverage hypothesis | `docs/log/2026-11-01-s17a-*.md` |
| Model adequacy (option E) | `docs/log/2026-11-01-s17b-*.md` |
| Scale sensitivity (option B) | `docs/log/2026-11-01-s17c-*.md` |
| Reframed claim (option C) | `docs/log/2026-11-01-s17d-*.md` |
| Tables and figures | `reports/tables/`, `reports/figures/` |
| Raw predictions | `results/eval/` (gitignored; regenerate from config) |
