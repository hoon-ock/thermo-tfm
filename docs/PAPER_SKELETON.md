# Paper skeleton — narrative and section order

Working draft (user, 2026-11-19). Evidence and artifact pointers live in
`PAPER_NARRATIVE.md`; its section order is superseded by this file.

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

Conceded up front: the predicted curves fail the standard consistency test on
nine mixtures in ten — a measured trade, resolved in R5.

State (b) as **sufficiency**, never as "domain priors hurt" (one architecture,
one recipe).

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

If other property types are added (option 1 below), prefer a title that names
*properties* over *thermodynamics* or *VLE*.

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
- **P4 — What we show.** (a), (b), and the consistency trade in one sentence.

## Results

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

## Discussion

What changes for practice; what is not covered (no flash, low pressure only,
nothing that differentiates the curve); the G^E-headed architecture as the
next step; closing point — report consistency against what the data permits,
in the units of the decision.

## Open before drafting

1. NRTL-fit pressure, y₁ and α — the headline is currently against UNIFAC only.
2. A thermodynamics-specific ML baseline (GH-GNN on D1, HANNA on D2) for (b).
3. Breadth: **option 1** run C1 (h^E) or C2 (v^E), or C3 (ternary), so P1 is
   evidence; **option 2** keep VLE as the demanding case and move the rest to
   the Discussion.
4. Headline under random shot placement, not only spread.
5. Whether R4 stays in the main text (it is (b)'s only controlled evidence).
