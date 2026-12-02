# Paper skeleton — narrative and section order

Working draft (user, 2026-11-19; process half added 2026-12-02). Evidence and
artifact pointers live in `PAPER_NARRATIVE.md` for the property half and in
`docs/log/2026-11-30-process-viability-tier-a.md` plus
`docs/log/2026-11-29-process-viability-pipeline.md` for the design half; their
section order is superseded by this file.

**Audience:** chemical engineering. **Target venue:** *Nature Chemical
Engineering*.

## Main message

> **(a)** A general-purpose tabular foundation model, trained on no chemistry
> and used as released, predicts mixture properties from a handful of
> measurements placed in its context — more accurately than current practice,
> with no retraining or fitting, and on chemistries where practice returns
> nothing.
>
> **(b)** The capability does not have to be built for the domain: it comes
> from generic pretraining, and adding thermodynamics to the training did not
> improve it.
>
> **(c)** Those predictions are good enough to size a distillation column. With
> one measurement spread across the composition range, a column designed on a
> TFM prediction reaches its specification as often as one designed on the
> measurements themselves — and more often than one designed on UNIFAC.

Conceded up front: the predicted curves fail the standard consistency test on
nine mixtures in ten — a measured trade, resolved in R5 and **priced in the
units of a design in R8**.

State (b) as **sufficiency**, never as "domain priors hurt" (one architecture,
one recipe). State (c) with its placement condition attached: the advantage is
real where the measurements are spread across the composition range and absent
where they are confined to one end.

## The paper is in two halves

| | question | unit of the answer |
|---|---|---|
| **I. Property** (R1–R5) | can a general TFM predict mixture thermodynamics from a few measurements? | ln γ, bubble pressure, y₁, α, consistency residuals |
| **II. Design** (R6–R8) | can those predictions be used to design the unit? | minimum reflux, distillate purity reached, reboiler duty, and whether a column comes out at all |

The halves are not a repeat at two scales. Half I measures *error in a
property*; half II measures *whether a decision taken on that property is the
decision the measurements would have given*. The project's recurring finding is
that the first overstates the second — S3.6c found it for Gibbs–Duhem against
bubble pressure, and half II finds it again for reflux against duty and purity.

## Title options

1. *General-purpose foundation models predict mixture thermodynamics from a
   handful of measurements*
2. *Mixture properties from a handful of measurements, without a thermodynamic
   model*
3. *Thermodynamics in context: a general tabular model as a mixture property
   estimator*
4. *No model needed: few-shot prediction of mixture properties with tabular
   foundation models*
5. *A spreadsheet model does mixture thermodynamics*
6. *From one measurement to a distillation column with a general-purpose
   tabular model* — names half II, which is the half a chemical engineer
   reaches for first
7. *Designing a separation from a handful of measurements, without a
   thermodynamic model*

If other property types are added (option 1 below), prefer a title that names
*properties* over *thermodynamics* or *VLE*. If half II leads, prefer 6 or 7.

## Introduction

- **P1 — Data scarcity, one structure.** Mixtures that matter far outnumber
  mixtures measured, for every property. Practice handles each the same way:
  a structure-based estimate (UNIFAC, COSTALD) when there is no data, a
  property-specific correlation (NRTL, Redlich–Kister) for a few points, a
  physical null (Raoult, ideal mixing). `DATASET_SCOPE.md`.
- **P2 — The gap.** The estimate cannot use measurements or new chemistry; the
  correlation breaks at two points. Nothing improves smoothly from 0 to 10.
- **P3 — The question.** Domain ML learns from databases but needs retraining
  to use a new point; general TFMs use data at prediction time but know no
  chemistry. Do they need it?
- **P4 — Why a property error is not an answer.** A separation is specified in
  purity and paid for in energy, and nothing in a property benchmark says how
  an error in ln γ lands there. The paper therefore ends at a column, not at a
  residual.
- **P5 — What we show.** (a), (b), (c), and the consistency trade in one
  sentence.

## Results — half I, the property

- **R1 — A general model as a property estimator.** Fig. 1 schematic (practice
  vs. measurements-as-context); setup in brief; consistency named and
  deferred to R5.
- **R2 — A handful of measurements beats practice.** Pressure, y₁, α over the
  k ladder; crossover per dataset; worst case; ionic liquids, where UNIFAC
  declines all 104 systems. → F4, `pxy_vle_d2_k`, F7
- **R3 — Measurements identify the mixture, not the chemistry.** Hedging at
  k = 0, removed by five points; placement and context-size checks.
  → F2, T1–T3
- **R4 — Building thermodynamics in does not help.** Matched pretraining
  control: worst of three in 13 of 13 cells; the evidence for (b).
  → F3, `s34_headline.csv`
- **R5 — Accurate but not consistent, and why.** Area test rejects 89–98%;
  the data itself is inconsistent; the consistent-fit floor (~0.013 ln γ) is
  where the models stand; a quarter-point of pressure; the differentiation
  limit (TabDPT). → F1, F5, F8, `gibbs_duhem_*`

## Results — half II, the design

All of half II is 33 industrially named low-pressure binaries from D2, seven
methods, k ∈ {0, 1, 2}, three shot placements, three seeds, five draws, and
**25,592 designs each simulated in a rigorous MESH column**.

- **R6 — From a property to a column, and what the answer is measured
  against.** The chain in one figure: predict ln γ on a (T, x₁) grid → solve
  the isobaric x–y curve → size the column by McCabe–Thiele → run that design
  in a MESH column under the reference thermodynamics and read what it
  reaches. **The standard is not another model.** It is a design built from
  the measured x–y curve alone — no thermodynamic model, no `Psat` — and the
  question is whether a design is inside *that* design's own resolution, which
  is its bootstrap over the measurement scatter (median 2.4% of `R_min`) and,
  for purity, the 0.0105 mole fraction by which a constant-molar-overflow
  design misses its own spec when simulated.
  → `process_chain` demo figures (one `works`, one `fails`),
  `docs/log/2026-11-29-process-viability-pipeline.md` §2

- **R7 — One measurement makes the column buildable.** Four panels on one
  ladder: *did a design come out at all*, then reflux, purity and duty inside
  the reference's band. On `spread` every TFM is **worse** than UNIFAC at
  k = 0 and **better** at k = 1 on all four at once — reflux pass 0.05–0.09 →
  0.28–0.32 against UNIFAC's unmoving 0.15, purity 0.41–0.53 → 0.80–0.86
  against 0.61, duty halved (0.018–0.026 against 0.045), and a column comes
  out **more often** than UNIFAC manages (0.93–0.97 against 0.909 — UNIFAC
  fails on three mixtures at every k, two by putting an azeotrope inside the
  required span and one by pinching while the stages are stepped).
  Paired on the same mixture, a TFM is the better of the pair on
  **67–76%** of mixtures against UNIFAC and **76–82%** against an NRTL fit to
  the same k points.
  → `process_viability.png`, `process_viability_process_tiera.csv`,
  `process_paired_process_tiera.csv`

  Three conditions stated in the same paragraph, not in a limitations list:
  **placement decides it** (confined to one end of the composition range the
  advantage vanishes — 0.21–0.59 of mixtures, a coin flip or worse); **the
  ladder stops at k = 2**, where the NRTL fit is improving fastest; and the
  **pass band is narrower than the reference's own uncertainty** — two
  independent re-derivations of the same reference differ from it by more
  than the band on 25 of 33 mixtures, so the headline is repeated on the 17
  where they agree, and the crossover holds there.

- **R8 — Consistency, priced in the units of a design.** R5's conceded trade,
  answered where it is paid. A process simulator will not take a predicted
  grid; it takes NRTL. Refitting the prediction to NRTL **projects out the
  Gibbs–Duhem violation R5 measured** — and on `spread`, k = 1, makes the
  design **3.9× worse** (reflux error 0.164 against 0.042, pass rate 0.075
  against 0.297). The control is UNIFAC, which is already consistent and so
  has nothing to project: its two paths agree to within 2.5%, so the gap is
  the prediction not being NRTL-shaped and not an artefact of fitting.

  The sign flips with placement — confined to one end, where the predicted
  curve goes wrong on the far side, NRTL's rigidity *protects* the design
  (0.127 against 0.171). **Read carefully, this does not say consistency is
  worthless.** It says the interface is expensive, and a simulator currently
  leaves no other option.
  → `process_viability_process_tiera.csv`, path `tfm_refit` vs `tfm_direct`

- **A result that belongs in R7 or the Discussion, wherever it reads better:
  the diagnostic overstates the consequence, for the third time in this
  project.** On `dimethyl carbonate + isopropanol` a TFM's minimum reflux is
  **+211%** wrong; its duty is **1.24×** the reference's and its distillate
  lands **inside** the ±0.0105 band. S3.6c found the same gap between the
  Gibbs–Duhem residual and the bubble point. Whatever a property benchmark
  says, the decision survives more than the residual suggests.

## Discussion

What changes for practice; the two halves' one shared lesson — that a property
residual is not a decision error, and the gap runs the same direction every
time it is measured; what is not covered (no flash, no dew point, no phase
split, low pressure only, nothing that differentiates the curve, no column
optimisation or capital cost, a constant-molar-overflow design checked rather
than optimised in the rigorous column); the G^E-headed architecture as the next
step; closing point — report consistency against what the data permits, in the
units of the decision.

## Figures, as currently planned

| | content | source |
|---|---|---|
| F1 | schematic: practice vs measurements-as-context | — |
| F2 | hedging at k = 0 and its removal | property half |
| F3 | matched pretraining control | `s34_*` |
| F4 | k ladder: pressure, y₁, α | `pxy_vle_d2_k` |
| F5 | area test, consistent-fit floor | `gibbs_duhem_*` |
| **F6** | **the chain for one mixture, works and fails side by side** | `reports/figures/process/demo/` |
| **F7** | **the four-panel design ladder** | `process_viability.png` |
| **F8** | **one row per mixture, three metrics** (shows the ranking reversing) | `process_systems_spread_k1.png` |

## Open before drafting

1. NRTL-fit pressure, y₁ and α — the property headline is currently against
   UNIFAC only. (Half II already has both baselines.)
2. A thermodynamics-specific ML baseline (GH-GNN on D1, HANNA on D2) for (b).
3. Breadth: **option 1** run C1 (h^E) or C2 (v^E), or C3 (ternary), so P1 is
   evidence; **option 2** keep VLE as the demanding case and move the rest to
   the Discussion.
4. Headline under random shot placement, not only spread — and in half II this
   is sharper than a robustness check, because placement is what decides R7.
5. Whether R4 stays in the main text (it is (b)'s only controlled evidence).
6. **Half II: the ladder beyond k = 2**, where the NRTL fit is improving
   fastest and the k = 1 crossover has never been tested against a practice
   that keeps getting better.
7. **Half II: the other 127 mixtures.** The 33 are the industrially named
   subset; extending needs step 4a inference re-run on the full set.
8. **Whether half II is the paper or a section of it.** It is the half a
   chemical engineer reaches for first, and it is currently one dataset, one
   unit operation and one pressure regime. Splitting it into its own paper
   would let it carry a flash and a second unit; keeping it here is what makes
   the property half mean something.
