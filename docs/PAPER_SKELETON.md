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
> **(b)** Those predictions are good enough to size a distillation column. With
> one measurement spread across the composition range, a column designed on a
> TFM prediction reaches its specification as often as one designed on the
> measurements themselves — and more often than one designed on UNIFAC.

Conceded up front: the predicted curves fail the standard consistency test on
nine mixtures in ten — a measured trade, resolved in R5 and **priced in the
units of a design in R8**.

State (b) with its placement condition attached: the advantage is real where
the measurements are spread across the composition range and absent where
they are confined to one end.

**There is no longer a main message about the pretraining prior** (user,
2026-12-03). It read *"the capability does not have to be built for the
domain"*, and it is not a message of this manuscript: everything in (a) and
(b) is already obtained without a domain prior, so sufficiency is shown by
the paper rather than claimed by it, and a sentence that says "we also tried
adding thermodynamics" invites a reader to weigh one architecture and one
recipe as though it settled something. The matched control stays in the
supplement as **S-B / S3**, a supplementary result in its own right and not
the evidence for a headline. This also settles open item 5 below.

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
- **P5 — What we show.** (a), (b), and the consistency trade in one
  sentence.

## Results — half I, the property

Reordered on 2026-12-03 to follow the figures the user set: the mechanism
first, then where it works and where practice cannot answer, then what the
error means in the units a separation is specified in. The old R2 carried
the VLE quantities and the availability claim together; they are R3 and R4
now, and the old R3 is R2.

- **R1 — A general model as a property estimator.** What goes into the
  model (a table, with the row asked for left empty) and what comes back (a
  distribution, not a number — which is where the interval and the word
  *coverage* come from); then one mixture through it. Setup in brief;
  consistency named and deferred to R5. F1's third band previews half II,
  so the reader meets the column before R5 asks them to care about it.
  → F1
- **R2 — Measurements identify the mixture, not the chemistry.** Hedging at
  k = 0, removed by five points; placement checks. → F3, T1–T3
- **R3 — A handful beats practice, and answers where practice cannot.**
  **UNIFAC resolves no group assignment for a single one of D3's 104
  ionic-liquid systems**, and a correlation fitted to the target's own
  measurements has nothing to fit at k = 0 on any dataset, while the models
  answer every system and cross practice on all three — D1 at k = 2, D2 at
  k = 0, D3 at k = 1. More context keeps helping and the interval tracks
  the accuracy: 50 → 2,000 rows walks every method down and to the left,
  and coverage stays in band rather than ranking anything.
  → F2, `s36_unavailable.csv`, `s36_crossover.csv`
- **R4 — What the error means in the units a separation is specified in.**
  Bubble-point pressure, vapour composition and relative volatility over
  the k ladder; worst case. → F4, `pxy_vle_d1_k_ladder.csv`
- **R5 — Accurate but not consistent, and why.** Area test rejects 89–98%;
  the data itself is inconsistent; the consistent-fit floor (~0.013 ln γ) is
  where the models stand; a quarter-point of pressure; the differentiation
  limit (TabDPT). **The result stays in the main text and its figures do
  not** (user, 2026-12-03): the numbers are quoted from `gibbs_duhem_*`, and
  the figures are S1, which shows the violation on three mixtures, and S2,
  which counts it against the floor. → S1, S2, `gibbs_duhem_*`

## Results — half II, the design

All of half II is 33 industrially named low-pressure binaries from D1, seven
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
  → F5 (two mixtures × k = 1 and 2; one measurement moves the design that
  was already close and does not rescue the one that was not),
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
  → F6, S4, `process_viability_process_tiera.csv`,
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

## Supplement

Ordered by the body rather than by the main message (user, 2026-12-03): R4
reaches the coupling (R5) before anything reaches the pretraining control.

- **S-A — The coupling, shown and then counted.** First what the violation
  *is*: the model's second activity coefficient against the one integrating
  its first implies, on three mixtures at k = 0, 2 and 5, with the gap
  shaded — measurements shrink it and do not close it. Then the count:
  accuracy against the area test at every rung with the Redlich–Kister
  floor drawn, where a method below the band fits the measurements more
  closely than any Gibbs–Duhem-consistent description of them can, and at
  k = 5 the released models do, on 52–54% of mixtures. → S1, S2,
  `gibbs_duhem_fit_floor_summary.csv`, `gibbs_duhem_accuracy.csv`,
  `docs/log/2026-11-18-s36d-coupling-and-vle.md` §2, §7
- **S-B — Building thermodynamics in does not help.** Matched pretraining
  control: worst of three in 12 of 12 cells. A supplementary result in its
  own right — the main text makes no claim about domain priors, so this
  answers the reader who asks whether anyone tried, not a headline. One
  architecture, one recipe; state it as that. → S3, `s34_headline.csv`,
  `docs/log/2026-11-08-s34-continued-pretraining.md`
- **S-C — The design ladder, one row per mixture.** The distribution behind
  F6, and where the ranking reverses: the method that wins the aggregate is
  not the method that wins every mixture. → S4,
  `process_by_system_process_tiera.csv`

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

**This is the set (user, 2026-12-03).** Built by
`experiments/paper_figures.py` into `reports/figures/paper/`, with the
section, the claim, the owning script and a SHA-256 per panel in
`reports/tables/paper/figure_manifest.csv`. Six are step figures promoted
byte for byte; F1, F2, F5 and F6 are drawn for the paper from committed
tables and saved results.

| | content | file | source |
|---|---|---|---|
| F1 | two bands (user, 2026-12-05): **what the model is given** — the context rows marked, the asked-for row marked and empty — and what comes back, a distribution; then **one pipeline** from the predicted ln γ through the x–y curve, the McCabe–Thiele construction, the column and the three outcomes | `F1_context_schematic.png` | `paper_figures.py`, from `pxy/pxy_demo_d1_spread_*` |
| F2 | what practice cannot answer at all, the D1–D3 k ladder, and what more context buys | `F2_practice_and_context.png` | `s36_unavailable.csv`, `s36_learning_curve.csv`, `balance/balance_trajectory_*_spread_data.csv` |
| F3 | hedging at k = 0 and its removal: parity on D1, 7 methods × k = 0/2/5 | `F3_shrinkage_parity.png` | `parity/parity_d1_spread.png` |
| F4 | k ladder: pressure, y₁, α | `F4_vle_k_ladder.png` | `pxy/pxy_vle_d1_k.png` |
| **F5** | **the design half in one figure (user, 2026-12-05): (a, b) two mixtures at k = 1, read left to right — ln α₁₂, the McCabe–Thiele read-off, and the three outcomes in units of the reference design's own resolution; (c–f) the four-panel design ladder, spread placement.** k = 2 moved to S5 | `F5_process_chain.png` | `report_process_chain.py`, `process_viability_process_tiera.csv` |
| **F6** | **matched pretraining control (user, 2026-12-15): moved out of the supplement into the Discussion, where it answers whether a domain prior was tried.** Was S3 | `F6_pretraining_control.png` | `s36_variant_contrast.png` |
| S1 | the Gibbs–Duhem violation shown, k = 0/2/5 (with S-A) | `S1_gibbs_duhem_demo.png` | `gibbs_duhem/gibbs_duhem_demo_d1_spread.png` |
| S2 | area test, consistent-fit floor (with S-A) | `S2_area_test_floor.png` | `gibbs_duhem/gibbs_duhem_fit_d1_spread.png` |
| S4 | one row per mixture, three metrics (with S-C) | `S4_design_by_system_spread_k1.png` | `process/process_systems_spread_k1.png` |
| S5 | the two chains of F5 at the rungs above k = 1 | `S5_process_chain_rungs.png` | `report_process_chain.py` |

### What the captions must carry

Explanatory text was taken **out** of the figures on purpose (user,
2026-12-03): it belongs beside them, where whoever writes the caption can
edit it, and inside the axes it costs the space the data needs. What was
removed, and therefore what a caption has to say:

- **F1.** The McCabe–Thiele panel is drawn on a constant-relative-volatility
  curve, **not on a mixture** — it shows the method, and no axis there
  carries a number. The three middle panels are one real mixture, the
  **median** of three ranked demonstrations rather than the best.
- **F3.** The hexagon colour is the **logarithm of the bin count**; both
  axes are linear in ln γ. There is no colour bar.
- **F2.** The left panel holds **two different zeros**: UNIFAC's `0/104` on
  the ionic liquids holds at *every* rung, while the k-point NRTL fit's
  `0/N` holds **at k = 0 only** — it serves every system from k = 1, which
  is why the ladder's black line starts there. Its denominator is
  **distinct systems pooled over three seeds**, not per seed. Practice is
  absent from the lower row because its interval is *attached* (a hand-set
  σ, a residual plug-in) rather than intrinsic — plan §1's correction of
  2026-11-06.
- **F5.** The reference design is not drawn in either curve column; it is
  the **zero line of the third column**, and every deviation there is
  measured against it. The ±1 band is the reference's own resolution.
- **S4, F6.** The pass band is narrower than the reference's own
  uncertainty on 16 of 33 mixtures; the `corroborated` subset is the
  17 where two independent re-derivations agree.

**One method set across the property half** (user, 2026-12-03): the four
released models, XGBoost, UNIFAC and the k-point NRTL fit. XGBoost was in F4
and missing from F2 and F3; it is in all three now, because it is the only
method that reads the same table as the TFMs without being pretrained and so
is what separates "the model" from "the data it was given".

**Compound names in figures are capitalised** (user, 2026-12-03):
`Styrene + Ethylbenzene`, with the locant keeping its case —
`m-Xylene`, `tert-Butyl methyl ether`. One place:
`thermotfm.reports.figures.compound_label`. **All ten figures now carry the
same type and the same naming**: the `gibbs_duhem_*` family was regenerated
on 2026-12-03 so that S1 and S2 could pick them up, which moved the area
test rejected from 89.0–98.3% to 89.0–97.4% and the frozen models at k = 5
from 0.87–0.99× the consistent-fit floor to 0.85–0.98× (below it on 52–54%
either way, and the floor itself unchanged).
`docs/log/2026-12-03-s36-regenerated.md`.

**Dataset names in figures are the datasets, not `D1`/`D2`/`D3`** (user,
2026-12-03). The handles stay in the prose, the tables and the file names;
a panel is read before the text around it, so it is headed *Ionic liquids*
rather than *D3*. The one place the names live is
`thermotfm.reports.figures.dataset_label`.

**F2 is the only figure that leaves D1.** Everything else in the main text is
`d1_thermoml`, and half II's 33 mixtures are a D1 subset, so F2 is where D2
and D3 enter the argument at all. Its left panel is the availability claim in
main message (a) — *on chemistries where practice returns nothing* — which a
learning curve can only show as a line that is missing.

**The main-text numbering is first-mention order**: R1 → F1, R4 → F4,
R5 → F5, R6 → F6. A reader meeting the figures in order meets them in the
order the argument needs them. `test_the_main_text_is_numbered_in_first_mention_order`
and `test_the_main_text_is_numbered_without_a_gap` hold that.

**R2 and R3 traded figures** (user, 2026-12-17). `practice_and_context` is
F2 and `shrinkage_parity` is F3, because the written results section reaches
the availability claim before the parity grid. **The section order above has
not been changed to match**: this skeleton still lists R2 as the hedging
argument and R3 as the practice comparison, so on the numbering rule the
pairs now run R2 → F3 and R3 → F2. Either the sections swap or the plan
reads the way the paper does; that is a narrative call and has not been
made.

**The supplement follows its own section order, not first mention** (user,
2026-12-03): S-A takes S1 and S2, S-B takes S3, S-C takes S4. So S4 is
reached from R6 before S3 is reached from S-B. That is deliberate — the
supplement is read as its own document, in its own order — but it is the
one place the two orderings disagree, and a journal that renumbers
supplementary figures by first mention would move S3 after S4.

Two figures the earlier numbering carried are no longer in the set and keep
their step names: the Gibbs–Duhem mechanism panel
(`s36b_gibbs_duhem_mechanism.png`) and accuracy against interval width
without the context axis (`s24_accuracy_vs_coverage.png`) — F4 is the latter's
successor, with the axis it lacked.

## Open before drafting

1. ~~NRTL-fit pressure, y₁ and α — the property headline is currently against
   UNIFAC only.~~ **Closed (user, 2026-12-07).** It was never a data gap:
   `s36c_bubble_point.csv` carried `nrtl_fit_target` on the ladder family
   all along, on the same systems and seeds as the released models, and
   `report_vle.DRAWN` dropped it before the table was written. F4 now
   carries both halves of practice and no committed number moved.
   **R4's claim has to be stated at the rung**, because the fitted half is
   the harder one: at k = 1 the NRTL fit beats every released model on all
   three quantities (0.70–0.90×), at k = 2 it spikes on two parameters and
   two points, and at k = 5 the models lead by 1.0–1.4× — against UNIFAC's
   ~6×. `docs/log/2026-12-07-f4-nrtl-baseline.md`
2. A thermodynamics-specific ML baseline (HANNA on D1, GH-GNN on D2), which
   would sharpen (a) against domain ML rather than against practice alone.
3. Breadth: **option 1** run C1 (h^E) or C2 (v^E), or C3 (ternary), so P1 is
   evidence; **option 2** keep VLE as the demanding case and move the rest to
   the Discussion.
4. Headline under random shot placement, not only spread — and in half II this
   is sharper than a robustness check, because placement is what decides R7.
5. ~~Whether the matched pretraining control stays in the main text.~~
   **Decided (user, 2026-12-03): it does not, and the main message about
   domain priors is dropped with it.** The control is S-B in the
   supplement, with S3 as its figure; the main text claims nothing about
   pretraining priors and simply never uses one.
6. **Half II: the ladder beyond k = 2**, where the NRTL fit is improving
   fastest and the k = 1 crossover has never been tested against a practice
   that keeps getting better.
7. **Half II: the other 127 mixtures.** The 33 are the industrially named
   subset; extending needs step 4a inference re-run on the full set.
8. ~~The main text is D1 only.~~ **Addressed (user, 2026-12-03) by F2**,
   which carries the availability counts and the D1/D2/D3 ladder. What is
   still D1-only is every *other* main-text figure, so a reviewer asking
   "does the parity result hold on D2 and D3" is answered from the
   supplement or not at all; the D2/D3 twins of F3 and F2's lower row
   already exist in
   `reports/figures/parity/` and `reports/figures/balance/` and would be
   the cheapest supplement to add.
9. **Whether half II is the paper or a section of it.** It is the half a
   chemical engineer reaches for first, and it is currently one dataset, one
   unit operation and one pressure regime. Splitting it into its own paper
   would let it carry a flash and a second unit; keeping it here is what makes
   the property half mean something.
