# Paper narrative — claim-to-evidence map

**Not a draft.** This is the spine of the argument with every claim tied to the
committed table it came from, written so that drafting S3.7 is a matter of
expanding sentences rather than re-deriving numbers. Every figure quoted here
was checked against `reports/tables/` at the stated precision; where a number
appears in a log's prose and not in a table, it is not used.

**Framing decisions** (user, 2026-11-11/12, recorded in `RESEARCH_PLAN.md` §1):
core message *"Tabular Foundation Models as a thermodynamic engine"*, justified
by **generality** — a general-purpose tabular model doing mixture
thermodynamics — not by irony. Positive and negative results both in the body.
Audience: chemical engineering and applied thermodynamics.

---

## The claim, in one sentence

> Putting thermodynamics into the pretraining prior made a production tabular
> foundation model worse on every axis it was meant to fix; putting five
> measurements into the same model's **context** made the general-purpose
> version beat the standard engineering method six-fold on bubble-point
> pressure.

This splits the project's original claim — *physics as prior, data as context* —
exactly in half. **The prior half is refuted. The context half is confirmed.**
They were separated by matched controls, not by argument: the two
continued-pretrained arms start from the same checkpoint, take the same number
of steps, and differ only in prior content.

---

## Movement I — Diagnosis: what a frozen TFM already does, and where it breaks

Source: `stage2_rq1_verdict.csv`, `s24b_consistency.csv`, `s24_shrinkage.csv`,
`s25_deviation_bias.csv`. D1–D3, Framing B, four frozen Tier 1 models.

**Three of four thermodynamic constraints pass.**

| constraint | D2 verdict | value |
|---|---|---|
| calibration | **passed** (all three datasets) | coverage 0.879–0.950, inside the pre-registered 0.80–0.95 band |
| pure-component limits | **passed** | 0.0074–0.0093 in ln γ, 4.4% of the `constant` floor |
| component-order symmetry | **passed** | asymmetry 8.7e-05 – 8.5e-04, below the 1e-3 rule |
| **Gibbs–Duhem** | **failed** | 0.140–0.204 against UNIFAC's 1.68e-05 — **12,122×** |

**Curve shape splits by architecture, and not along family lines.** Fraction of
curves inside the analytic 2.66 oscillation ceiling: TabICL 0.691, TabDPT
0.634, Causilo 0.110, TabPFN **0.000**. TabICL and Causilo share a
column-then-row design and land at 0.69 and 0.11 — so this is a property of
*trained models*, not of architecture families. (`s24b_oscillation_pass_rate.csv`)

**And on D2 they shrink toward the mean.** The parity slope is 0.4976–0.5581 —
`shrinkage_fidelity: failed` — so the models express about half the variation
in the data. D1 and D3 pass the same check (0.92–1.02), which locates the
problem in finite-composition VLE rather than in the models generally.
(`s24_shrinkage.csv`)

**The shrinkage is concentrated where chemistry is hardest.** On D2's
negative-deviation systems at k = 0, the frozen TFMs have a parity slope of
**0.03–0.21** — effectively flat — a signed bias of **+0.196 to +0.227**, and
get the **sign** of ln γ wrong on **39–58%** of rows. UNIFAC on the same band
has slope 0.706. (`s25_deviation_bias.csv`; 6–8 held-out systems per seed, so
this is a direction, not a precise effect size.)

*This last finding is the mechanism Movement III pays off. Introduce it here.*

## Movement II — The remedy that failed

**Stage 1 made the thermodynamic prior look like the answer, and said so
precisely.** Restricted to methods whose uncertainty is intrinsic to their own
formulation — which excludes the two deterministic baselines this project
attached intervals to — the thermo-prior toy TFM is inside the calibration band
on **7 of 8** tasks at a median interval width of **0.359**, against the
identically-trained general-prior copy at 6/8 and 0.763, and a GP at 3/8 and
0.418. Best calibrated *and* sharpest, and the only route that also gave
consistency. (`stage1_calibration_band.csv`)

**The settings were chosen before the numbers were read.** S3.3 fixed a
selection rule in advance — consistency and coverage decide, MAE breaks ties —
and it returned `thermo_frac` 1.00 with three generators. So what follows is
not a hyperparameter failure. (`s33_*.csv`)

**At production scale it reverses.** Against a control that differs only in
prior content, the thermodynamic arm has lower MAE in **1 of 12** cells and
lower NLL in **1 of 12**; the control wins beyond the larger seed std in 3. It
covers more in all 12 cells and is wider in all 12 (median ratio **1.49**) —
coverage bought with width. On D2 consistency, the axis Stage 1 called the
prior's distinctive contribution, it is worse on Gibbs–Duhem, worse on the pure
limits, and 4× rougher, with **51.4%** of curves inside the oscillation ceiling
against the control's **99.1%**. (`s34_headline.csv`)

**No mechanism survived its own control.** S3.5 measured a continuous
model-form distance and found excess error rising with it (ρ = 0.717) — and a
magnitude control that changes difficulty without changing the equation rising
nearly as much (ρ = 0.512), with **64%** of the excess spread already present
at distance zero. The claim was retracted in the same paragraph as the number.
(`s35_rq4_*.csv`)

**On the practical axis it is unambiguous.** Counting only wins that clear the
seed scatter, the continued-pretrained thermodynamic arm beats current practice
in **1 of 12** cells and the toy TFM carrying the same prior at Framing B scale
in **0 of 12**. Of eight learned methods on the ladder, **the two carrying this
project's thermodynamic prior are two of the three that never beat practice**.
The third is XGBoost. (`s36_headline.csv`)

**And in engineering units it repeats.** Bubble-point error: the thermodynamic
variant is the worst TFM at every rung — 4.145 / 2.168 / 1.858% at k = 0/2/5 —
behind its own control (0.987% at k = 5) and 3.3× frozen TabICL.
(`s36c_bubble_point.csv`)

**The three-way contrast separates recipe from prior.** Across all **13 of 13**
(dataset, k) cells the thermodynamic variant is worst of frozen / control /
thermodynamic, and the **control is behind the released model in 12 of 13** —
so the recipe itself cost accuracy and the prior cost more on top.
(`s36_variant_contrast.csv`)

## Movement III — What works instead

**Frozen TFMs beat current practice, and early.** Practice is taken as
`min(UNIFAC, k-point NRTL)` at each k — whichever half a practitioner would
actually use, which is the strongest form of the baseline. Counting only wins
that clear the seed scatter, TabPFN, TabICL and Causilo win **10 of 12** cells
and TabDPT 9, with a sustained crossover on all three datasets: **k = 0 on D1,
k = 2 on D2, k = 1 on D3**. (`s36_headline.csv`, `s36_crossover.csv`)

**In pressure, the same result in units an engineer can act on.** Bubble-point
error on D2, median over systems, mean over three seeds:

| | k = 0 | k = 2 | k = 5 |
|---|---|---|---|
| Causilo | 3.670 | 0.809 | **0.518 ± 0.098** |
| TabPFN | 3.348 | 1.160 | **0.520 ± 0.084** |
| TabICL | 3.528 | 0.950 | **0.555 ± 0.172** |
| TabDPT | 3.581 | 1.163 | 0.655 ± 0.142 |
| **UNIFAC** | **3.287** | 3.297 | **3.109 ± 1.613** |

At k = 0 everything ties UNIFAC; at k = 5 the frozen models are **six times
better**, and UNIFAC cannot move because it cannot read a measurement. Within
that rung the worst system is 3.17–4.64% across the four frozen models against
UNIFAC's **28.71%**.
(`s36c_bubble_point.csv`)

**Coverage is a separate argument and may be the strongest one.** UNIFAC
declines **all 104** D3 ionic-liquid systems — it cannot resolve the cation
SMILES — so at k = 0 on that dataset practice does not have a poor answer, it
has **no answer**. Every TFM produces one (best: TabPFN 0.1679 MAE).
(`s36_unavailable.csv`, `s36_learning_curve.csv`)

**The mechanism is the shrinkage from Movement I, released.** On D2's
negative-deviation band, five measurements take the frozen TFMs from slope
0.03–0.21 to **0.762–0.877**, bias +0.196…+0.227 to **−0.003…+0.007**, and sign
error 39–58% to **4.4–5.0%**. UNIFAC over the same step moves from 0.706 to
0.708. The measurements are not adding information the model lacks about
chemistry in general; they are telling it *where this mixture sits*, which is
exactly what it was shrinking away from. (`s25_deviation_bias.csv`)

## Movement IV — The methodological result that ties the two together

This is the part with the broadest reach for the intended audience.

**A failing diagnostic can be nearly uninformative about the decision it is
supposed to inform.** The Gibbs–Duhem residual that Stage 2 marked `failed` at
12,122× the parametric reference is, translated into bubble-point pressure on
the *same curves*, worth **a quarter of a percentage point**: 3.528% for frozen
TabICL against UNIFAC's 3.287% at k = 0. P is a mole-fraction-weighted sum of two
terms, so where one component dominates the other's γ error barely reaches the
result. (`s36b_ladder.csv` + `s36c_bubble_point.csv`)

**Measurements relocate the curve; they do not make it obey thermodynamics.**
Over the same ladder, TabICL's Gibbs–Duhem residual improves **10%**
(0.1539 → 0.1377, still ~8,200× UNIFAC) while its bubble-point error improves
**84%** (3.528 → 0.555%). Four of six TFM-family methods improve the integral
mismatch beyond their seed scatter, and none comes close to closing the gap.

**So consistency metrics should be reported in the units of the decision they
support.** Reported as a ratio, this one mis-predicts usefulness by a factor of
six, in the direction that flatters the parametric method.

**And the converse is the warning.** A model can be accurate in pressure while
its two activity coefficients disagree with each other, so a workflow that
consumes γ₁ and γ₂ separately, or differentiates the curve, is not covered by
the pressure result. **TabDPT is the existence proof**: as k rises its curves
come apart — inside the oscillation ceiling 0.634 → 0.329 → **0.059**,
roughness 11.84 → 36.47 — while its bubble point improves to 0.655%.
(`s36b_ladder.csv`)

**A second dissociation points the same way.** The S3.4 general-prior control
has the smoothest curves of any learned method (99.1% inside the ceiling,
roughness 5.03, against frozen TabICL's 69.1% and 11.75) while being worse on
Gibbs–Duhem and 2.3× worse on the pure limits. S2.6 found the same in the GP:
0.992 inside the ceiling with the worst couplings of any method measured.
**Smoothness is not consistency**, now on two independent pairs.
(`s36b_ladder.csv`, `s26_consistency.csv`)

---

## Claim-to-evidence map

| # | Claim | Evidence | Log | Figure |
|---|---|---|---|---|
| 1 | Frozen TFMs are calibrated on D1–D3 | `stage2_rq1_verdict.csv` | S2.5 | — |
| 2 | They pass pure limits and order symmetry | `stage2_rq1_verdict.csv`, `s25_order_symmetry.csv` | S2.5 | — |
| 3 | They fail Gibbs–Duhem at 12,122× | `stage2_rq1_verdict.csv`, `s24b_consistency.csv` | S2.4b | `s36c_decoupling.png` (left) |
| 4 | Curve shape splits by trained model, not family | `s24b_oscillation_pass_rate.csv`, `s25_architecture_separation.csv` | S2.5 | — **needs one** |
| 5 | They shrink to the mean on D2 (slope 0.50–0.56) | `s24_shrinkage.csv` | S2.4 | — **needs one** |
| 6 | Shrinkage is worst on negative deviation; sign wrong 39–58% | `s25_deviation_bias.csv` | S2.5 | — |
| 7 | Stage 1: thermo prior best calibrated **and** sharpest among intrinsic-uncertainty methods | `stage1_calibration_band.csv` | Stage 1 synthesis | — |
| 8 | Prior settings chosen by a pre-registered rule | `s33_*.csv` | S3.3 | `s33_ratio_response.png` |
| 9 | At scale the prior loses to a matched control on accuracy, NLL and consistency | `s34_headline.csv` | S3.4 | `s34_arm_contrast.png` |
| 10 | No model-form distance effect survives its control | `s35_rq4_*.csv` | S3.5 | `s35_rq4_distance_vs_degradation.png` |
| 11 | The two proposed methods never beat practice | `s36_headline.csv` | S3.6 | `s36_learning_curves.png` |
| 12 | Thermo worst of three in 13/13; control behind frozen in 12/13 | `s36_variant_contrast.csv` | S3.6 | `s36_variant_contrast.png` |
| 13 | Frozen TFMs beat practice 10/12, crossover k ≤ 2 | `s36_headline.csv`, `s36_crossover.csv` | S3.6 | `s36_learning_curves.png` |
| 14 | UNIFAC has no answer at all on D3 | `s36_unavailable.csv` | S3.6 | — |
| 15 | Five measurements release the shrinkage | `s25_deviation_bias.csv` | S2.5 | — **needs one** |
| 16 | Bubble point: 3.5% → 0.56%, UNIFAC flat at 3.1% | `s36c_bubble_point.csv` | S3.6c | `s36c_decoupling.png` (right) |
| 17 | The round trip closes at 8.84e-15 % on all 108 systems, so the error is the model's γ | `s36c_round_trip.csv` | S3.6c | — |
| 18 | Coupling +10% while pressure +84% | `s36b_ladder.csv`, `s36c_bubble_point.csv` | S3.6b/c | `s36c_decoupling.png` |
| 19 | TabDPT: curves degrade as k rises while pressure improves | `s36b_ladder.csv`, `s36c_bubble_point.csv` | S3.6b | `s36b_consistency_ladder.png` |
| 20 | Smoothness ≠ consistency, on two independent pairs | `s36b_ladder.csv`, `s26_consistency.csv` | S3.6b, S2.6 | `s36b_consistency_ladder.png` |

**Four figures exist and are committed**: `s36_learning_curves.png`,
`s36_variant_contrast.png`, `s36b_consistency_ladder.png`,
`s36c_decoupling.png`. **Three claims in Movement I have no figure in the
narrative's order** (rows 4, 5, 15); S2.5 has figures for the diagnosis but
they were drawn for that step's argument, not this one, and should be
re-selected or redrawn when the paper's figure list is fixed.

---

## What the paper will **not** claim

- **Not a flash calculation.** A bubble point at known (T, x) is one evaluation
  of modified Raoult, not an equilibrium solve. No iteration, no dew point, no
  phase split, no LLE. The word *engine* is used for what was measured —
  pressure and vapour composition from a predicted γ — and the gap to a
  property package is stated, not elided.
- **Not a guarantee for γ-consuming or derivative-consuming workflows.** The
  pressure result does not transfer to them, and TabDPT shows why.
- **Not beyond low-pressure VLE.** Modified Raoult with an ideal vapour
  throughout, which is also how D2 was built — the loop is closed but narrow.
  D4 (high-pressure, EOS) and D5 (LLE) were never started.
- **Not a ranking among the frozen TFMs.** S2.6 measured 0.045 of MAE movement
  from a partition change alone, larger than the entire spread among the four
  (0.0033). Where this document names an ordering it is for completeness, not
  as a result.
- **Not a D2-wide consistency result.** 40 systems, S2.4b's `scored[:40]`
  cluster sample in `system_id` order, covering 8/8/12 chemical families
  against 15/14/14 for the 56 the cap dropped. The user declined a 96-system
  re-run (2026-11-04). The k comparison inside a method is paired and robust to
  this; the between-method column is not.
- **Not noise-free.** A 2% disagreement between Psat correlations is 0.02 in
  ln γ and is the floor under every number from D2.
- **Component identity is resolved from SMILES and validated, not assumed.**
  `chemicals.CAS_from_any` reads `O`, `N`, `C` and `CO` as the elements rather
  than water, ammonia, methane and methanol; 81 of D2's 956 systems carry such
  a component. The lookup now checks itself by round-tripping the resolved CAS
  back to a structure, and refuses what it cannot confirm. Any extension of
  this analysis must keep that check.
- **Not a claim about TFMs as a class for the prior.** Section 5's test — the
  same prior helping at least two architectures — is **not met**; the toy TFM
  and TabICLv2 point opposite ways, and the plan says so.
- **Negative-deviation findings are low-powered.** 6–8 held-out systems per
  seed on D2's negative band.

## Baselines a reviewer will ask for, and which do not exist

In the order they will be asked:

1. **HANNA** (Nat. Commun. 2026) — the plan calls it a required baseline. Never
   run.
2. **GH-GNN** — named for D1. Never run.
3. **SPT-NRTL** — the closest prior work to the synthetic-prior idea. Never run.
4. **Matrix completion** (Jirasek group) — never run.
5. **A GP with UNIFAC as the mean function** — the baseline §8 actually names.
   Scoped out by the user (2026-11-07); the plain GP that was built is not it.
6. **Mitra, TabFM** — Tier 1 models deferred for environment reasons (S2.1).
7. **Retained general performance (TabArena)** — §8 requires it; S3.4b carried
   it and was dropped (2026-11-08), so the ablation is unmet.
8. **Random vs. distilled prior parameters** — §8's leakage ablation. No
   `*_distill` generator exists; scoped out by the user (2026-11-06).

Items 1–4 are the ones that bear on the headline comparison, because they are
the methods that would contest "beats current practice". The present claim is
against UNIFAC and a k-point NRTL fit, which is current *industrial* practice;
it is not a claim against the best published model.

---

## Where this sits

`RESEARCH_PLAN.md` §1 carries the framing decisions and the narrowing notes.
This document is the evidence layer under them. **The core claim sentence in §1
is deliberately unchanged** — rewriting it is the user's decision and has not
been made; what has changed is that the evidence for making it is now in one
place.
