# Paper narrative — claim-to-evidence map

**What this is.** Not a draft. It is the argument in order, with every number
tied to the committed file it came from, so that writing the paper is a matter
of expanding sentences rather than re-deriving results.

**Framing decisions** (user, 2026-11-11/12; recorded in `RESEARCH_PLAN.md` §1):
the core message is *"Tabular Foundation Models as a thermodynamic engine"*,
justified by **generality** — a model built for spreadsheets, not for
chemistry, doing mixture thermodynamics. Positive and negative results both go
in the body. Audience: chemical engineering and applied thermodynamics.

---

## 0. The vocabulary, once

Five things get measured throughout. Each is stated as *what it would mean to
fail*, because that is what makes the later numbers readable.

**Accuracy.** How far the predicted activity coefficient ln γ is from the
measured one. Reported as MAE.

**Calibration.** A model here does not output a single number; it outputs a
range. Calibration asks whether that range is honest: *if the model says "90%
confident", is the truth inside that range 90% of the time?* A model that is
always right because its range is enormous is useless, so calibration is only
meaningful next to **sharpness** — how narrow the range is. Being honest *and*
narrow at the same time is the real test.

**The four thermodynamic constraints.** A mixture's two activity coefficients,
γ₁ and γ₂, are not free to be anything. Thermodynamics constrains them:

| constraint | what it demands | what a violation means physically |
|---|---|---|
| **pure-component limit** | as the mixture becomes pure component 1, γ₁ → 1 (ln γ₁ → 0) | the model thinks pure propanol is not quite propanol |
| **component-order symmetry** | calling the other component "number 1" must not change the physics | the answer depends on how you labelled the bottle |
| **curve smoothness** | ln γ against composition is a smooth curve, not a jagged one | the slope is noise, so anything computed from the slope is noise |
| **Gibbs–Duhem** | γ₁ and γ₂ are **tied to each other** — knowing one across the composition axis determines the other | the two coefficients tell inconsistent stories about the same mixture |

Gibbs–Duhem is the one that separates a thermodynamic model from a curve
fitter, and Section 2.1 is devoted to it.

**The area test**, which is how an applied thermodynamicist checks all of that
at once. Because `G^E/RT = x₁ ln γ₁ + x₂ ln γ₂` is zero at both pure ends and
its composition derivative is `ln(γ₁/γ₂)`, a consistent isothermal set
satisfies `∫₀¹ ln(γ₁/γ₂)dx₁ = 0`. The imbalance is reported as **D**, a
percentage of the curve's own area, and a set is accepted at **D ≤ 2**. One
number, a threshold from outside this project, and no reference method in the
denominator — which is what the Gibbs–Duhem ratio in §2.1 lacks. It is blind
to a symmetric wiggle, so curve smoothness is still reported beside it.

**The three VLE quantities.** A chemical engineer does not consume ln γ; they
consume what it implies. **Bubble-point pressure** `P = x₁γ₁P₁ˢᵃᵗ + x₂γ₂P₂ˢᵃᵗ`
is a weighted *sum* of the two coefficients, so one of them being wrong where
it is dilute barely reaches the answer. **Vapour composition** `y₁` is one
partial pressure over that sum. **Relative volatility**
`α₁₂ = γ₁P₁ˢᵃᵗ/(γ₂P₂ˢᵃᵗ)` — what decides whether a distillation is feasible —
is their *ratio*, and in logs the saturation pressures cancel between
prediction and measurement, so `|Δ ln α₁₂|` is exactly the error in the
**difference** of the two coefficients. It is the quantity with nothing to
cancel into, which makes it the sharpest test of a curve pair that disagrees
with itself.

**Parity slope.** Plot predicted ln γ against measured ln γ and fit a line.
The slope is **how far the prediction moves when the truth moves**: at 1 the
model follows one-for-one, below 1 it under-reacts. Concretely, a slope of
0.70 means a mixture whose true ln γ is 2.0 gets predicted at about 1.4.

The slope is two things at once, and the paper reports **R²** beside it for
that reason:

```
slope = corr(predicted, measured) × ( sd(predicted) / sd(measured) )
```

A slope below 1 can mean the predictions are too narrow, or merely noisy, or
both — the width on its own is `slope / √R²`. The distinction is not
pedantic. On D2 UNIFAC scores 0.927 at a width ratio of **1.003**: its
predictions span exactly the right range and the whole deficit is scatter, so
calling it hedging would be false. The same method on D1 scores 0.616 at
**0.800**, where the compression is real. The TFMs on D2 sit at 0.79–0.84, so
they are genuinely narrow *and* noisy. (`s36_shrinkage.csv`,
`dispersion_ratio`)

**Current practice**, the thing to beat. An engineer with no measurements of a
new mixture uses **UNIFAC**, a group-contribution method that estimates γ from
chemical structure alone. With a few measurements, they instead fit a
two-parameter **NRTL** equation to those points. We take practice to be
whichever of the two is better at each k, which is the strongest form of the
baseline.

**k** is the number of measurements of *the mixture being predicted* that the
model is allowed to see. k = 0 means the model has never seen that mixture.

---

## 1. The claim, in one sentence

> Building thermodynamics into the model's pretraining made a production
> tabular foundation model **worse** at every thermodynamic property it was
> supposed to improve. Giving the same family of models five measurements at
> prediction time — with no retraining — made the ordinary, chemistry-naive
> version predict bubble-point pressure **six times more accurately than
> current engineering practice**.

The project set out to test *physics as prior, data as context*. **The prior
half is refuted. The context half is confirmed.** The two were separated by a
controlled experiment, not by argument: the two continued-pretrained models
start from the same released checkpoint, take the same number of training
steps, and differ **only** in what their synthetic training data contained.

---

## 2. Movement I — What an off-the-shelf model already gets right, and the one thing it does not

Four released tabular foundation models (TabPFN, TabICL, Causilo, TabDPT), used
exactly as published, on three real datasets.

**Three of the four thermodynamic constraints are satisfied.**

| constraint | result | reading |
|---|---|---|
| pure-component limit | **passed** | off by 0.007–0.009 in ln γ, i.e. γ wrong by under 1% at the endpoints — and 23× smaller than the error of a model that just predicts the average |
| component-order symmetry | **passed** | relabelling the components changes the answer by under 0.001 |
| calibration | **passed on all three datasets** | the stated 90% range contains the truth 88–95% of the time |
| **Gibbs–Duhem** | **failed** | §2.1 |

(`stage2_rq1_verdict.csv`)

### 2.1 How it fails Gibbs–Duhem

**The law.** At fixed temperature and pressure,

    x₁ · d(ln γ₁)/dx₁  +  x₂ · d(ln γ₂)/dx₁  =  0

This is not an empirical correlation. γ₁ and γ₂ are the two partial derivatives
of a single quantity — the mixture's excess Gibbs energy G^E — so they are not
two separate properties that happen to be related. **They are two views of one
surface.** Fix the shape of one across composition and the other is determined.

**Why a parametric model cannot fail it.** NRTL, UNIQUAC and UNIFAC all write
down an expression for G^E and obtain both coefficients by differentiating it.
Consistency is structural: it holds for any parameter values, including wrong
ones. UNIFAC's measured residual of 1.68e-05 is therefore **not an
achievement** — it is the floor of the finite-difference arithmetic used to
check it: the exact, noise-free analytic curves of NRTL, Wilson and UNIQUAC
score **6e-06 to 5e-05** on the identical code, bracketing UNIFAC's value
(`s35_c5_consistency_vs_truth.csv`). In other words UNIFAC is as consistent as
it is *possible* to measure — as is any model written as a derivative of G^E,
because such a model is **incapable** of violating the law. A foundation model
has nothing stopping it.

**How the foundation model produces its two curves, which is the whole
story.** There is no G^E anywhere in these models. To get both coefficients,
the evaluation asks the model twice:

1. condition on the mixture labelled (A, B) and predict ln γ for component 1 →
   this is ln γ₁;
2. **separately** condition on the same mixture labelled (B, A) and predict ln γ
   for component 1 → this is ln γ₂.

Two independent forward passes, two independently fitted contexts
(`src/thermotfm/eval/runner.py`, `run_consistency`). Nothing in the
architecture, the training objective, or the context ties the first answer to
the second. The model is not failing to *learn* a constraint so much as having
no place to put one.

**What the failure looks like, concretely.** The two independent calls agree
about the **endpoints** and disagree about the **shape in between**:

- each call lands its own pure-component limit to within ~0.005 in ln γ, and
  the two disagree with each other by only 9e-05 – 8e-04 — which is why the
  order-symmetry check passes (`s25_order_symmetry.csv`);
- but over the interior of the composition range the two curves drift out of
  step, and that is what the residual measures.

So the picture is a pair of curves **pinned correctly at both ends and
inconsistent in the middle** — not a model that has lost the plot, but one that
has drawn two plausible curves without noticing they must be the same curve
seen twice.

**Two ways of measuring it, and why the project reports both.**

- *Derivative form.* Evaluate `x₁·d(lnγ₁)/dx₁ + x₂·d(lnγ₂)/dx₁` on the
  composition grid and take its RMS over x₁ ∈ [0.05, 0.95]. It should be zero.
  Units are ln γ per unit mole fraction, which are hard to feel.
- *Integral form.* Integrate the law outward from the dilute end to **predict**
  ln γ₂ from the ln γ₁ curve alone, and compare that prediction with the
  model's own ln γ₂. The mismatch comes out in ln γ — the same units as the
  prediction error — so it can be weighed against things one already knows.

**How big it is, in units that mean something.** The integral mismatch at k = 0
is **0.056 – 0.072** in ln γ (`s36b_ladder.csv`). Against two reference points:

- the dataset's own dominant systematic error — a 2% disagreement between
  saturation-pressure correlations — is **0.02** in ln γ
  (`src/thermotfm/datasets/thermoml/vle_to_gamma.py`), so the inconsistency is
  roughly **three times the data's own noise floor**;
- the models' total prediction error on the same cell is 0.112–0.115 MAE
  (`s26_accuracy.csv`), so the two coefficients disagree with each other by
  **roughly half to two-thirds of the total error**. The inconsistency is not a
  rounding artefact sitting under the signal; it is a large fraction of it.

**And the ratio everyone will quote.** Relative to UNIFAC the violation is
**about twelve thousand times** larger. That number is arithmetically correct
and rhetorically misleading, because the denominator is a discretisation floor
rather than a real error. **Section 5 converts it into pressure, and the answer
is the paper's main methodological point** — hold the ratio, do not act on it
yet.

**The same thing said without a ratio at all, on the test the audience already
runs** (S3.6d, 2026-11-18). An isothermal binary set satisfies
`∫₀¹ ln(γ₁/γ₂)dx₁ = 0` — Gibbs–Duhem and both pure-component limits in one
scalar — and the applied-thermodynamics literature accepts a set when the
imbalance is under **2% of the curve's own area**. That threshold comes from
outside this project and has no reference method in its denominator. Measured
on the learned methods' own curves, the imbalance is **10–32%** and the curves
are **rejected on 89 to 98.3 per cent of mixtures**, at every rung. UNIFAC
scores 0.0006% and passes all of them. (`coupling_area_ladder.csv`, three
seeds, 108 mixtures)

Three things make that number safe to print. The integral is **closed onto
[0, 1]** rather than taken as the grid lies: exact analytic NRTL, Wilson and
UNIQUAC curves score up to 5.21% truncated — past the literature's own limit,
from arithmetic — and 0.019% closed (`coupling_area_floor.csv`). The test is
**not fooled by a collapsed prediction**: `constant` scores 100%, where three
of the five consistency metrics score it perfect. And it is **blind to a
symmetric wiggle**, which is why the oscillation ceiling is reported beside it
rather than replaced by it.

**And the comparison a reviewer should insist on: consistency has a price on
this data, and it can be priced** (user, 2026-11-18). Satisfying Gibbs–Duhem
does not mean fitting the measurements, because the measurements do not satisfy
it. Fit a Redlich–Kister excess Gibbs energy — consistent by construction at
any order — directly to a measured pair, and the residual stops falling at
**0.013–0.016** in ln γ however many parameters it is given. Remove only the
coupling, keeping the same polynomial degree per curve, and the same fit
reaches **0.003–0.005**. The gap, about **0.009 in ln γ**, is the part of D2
that no consistent model can reproduce; the instrument reads exactly zero on
data generated from a consistent surface. (`coupling_fit_floor_summary.csv`)

Against that floor:

- **At five measurements the released models fit more closely than any
  Gibbs–Duhem-consistent description of the same points can** — 0.87–0.99× the
  floor, below it on 52–54% of mixtures. The only way to beat it is to not be
  one, so the trade-off is an identity rather than a complaint. The comparison
  is conservative: the floor was fitted *to* the points the model only predicts.
- **UNIFAC's fit deficit is not the price of consistency.** It sits at 2.9× the
  floor at every rung. What separates it from the floor is model form and
  parameters, not the constraint — so "it fits worse because it is constrained"
  is measured and false.
- **Being more consistent bought nobody a better fit.** XGBoost has the lowest
  violation of any learned method and the worst fit (5.9× the floor). There is
  no monotone exchange between the two axes across methods.
  (`coupling_accuracy.csv`)

**What the data's own score does and does not license.** The same test on D2's
measured ln γ gives a median 19.0% with 8.4% accepted — apparently as bad as
the models. It is not a licence to discount the model result. A *structurally
consistent* curve read at those same fourteen-or-so measured compositions
scores a median 0.47% and is accepted 62% of the time, so the sparse grid costs
something but nothing like 19%: the measured data is **40× past** what the grid
explains, and genuinely inconsistent at that level. The models are scored on a
dense 201-point grid where the same floor is 0.0006%. What follows is that the
area test cannot be used mixture by mixture against the measurements on this
dataset — not that the model verdict softens.
(`coupling_measured_summary.csv`)

**What would fix it, and why that was not done.** The structural fix is to
predict one excess-Gibbs-energy function and differentiate it, which is exactly
what SPT-NRTL does with an NRTL head and what HANNA does with hard constraints.
This project deliberately did not, because the question was whether a *general*
model acquires the coupling from data and context. It does not. That is a
result, and it also marks the obvious next architecture.

### 2.2 The rest of the diagnosis

**Smoothness splits the models, and not by architecture.** The fraction of
predicted curves smooth enough to differentiate: TabICL 69%, TabDPT 63%,
Causilo 11%, TabPFN **0%**. TabICL and Causilo are built on the *same* network
design and land at 69% and 11%. So this is a property of a **particular trained
model**, not of a design family — which also means it cannot be predicted from
the architecture paper. (`s24b_oscillation_pass_rate.csv`)

**On real VLE data the models hedge.** Predicted-versus-measured slope on D2
is **0.66–0.71** — a mixture whose true ln γ is 2.0 is predicted at about
1.4. Decomposed, the predictions span 79–84% of the measured range and track
it with R² 0.70–0.72, so the models are both narrow and noisy here. On the
other two datasets the same check passes (slope 0.92–0.99, **F2-2** and
**F2-3**), so this is specific to finite-composition VLE, not a general
defect.

**The baselines do not travel with them.** On D1 — infinite dilution, the
easiest of the three for every model — UNIFAC's parity slope is **0.616** at
a width ratio of 0.800, the lowest point anywhere in the figure set, while
the four released models sit at 0.968–0.986 with no measurement at all. On
D3 UNIFAC has no slope because it declines every ionic liquid. So the
sentence "the models hedge on VLE" has a companion that is easy to miss:
*current practice is further from parity on the data where the models are
closest to it.* (`s36_shrinkage.csv`)

> **The number depends on which D2 systems are scored, and both versions are
> here on purpose.** S2.4's draw gives **0.50–0.56** on all 1,912 systems;
> S3.6's gives 0.66–0.71 on the 1,416 with more than 15 measurements. The two
> populations are equally hard in the only model-free sense available —
> `constant` scores 0.300 and 0.304 — so the gap is that the models do better
> on data-rich systems, which is unsurprising and worth saying once.
> **F2 draws the S3.6 version**, for a reason that has nothing to do with the
> slope: S2.4 seeded each task's stream from a name containing k, so its
> k = 0 and k = 5 rows held out *different* systems (1 of 50 shared), and a
> figure whose content is a top-to-bottom contrast cannot rest on that.
> S3.6's ladder shares all 50 systems at every rung
> (`s36_pairing.csv`), which also makes UNIFAC a real control and lets the
> k-point NRTL fit into the figure at all.

**The hedging is worst exactly where chemistry is hardest.** On mixtures with
*negative* deviation from ideality — the harder, rarer class — the models at
k = 0 have a slope of **0.03–0.21**, which is to say almost flat, and they get
the **sign** of ln γ wrong on **39–58%** of rows. They are not mildly
uncertain; on that class they are predicting roughly a constant. UNIFAC on the
same mixtures has slope 0.71. (`s25_deviation_bias.csv`; only 6–8 mixtures per
seed, so this is a direction, not a precise number.)

*Remember the hedging. Movement III is about what removes it.*

## 3. Movement II — The remedy that failed

The project's proposal was to fix the thermodynamics by **pretraining on
simulated thermodynamics**: generate millions of synthetic mixtures from NRTL,
Wilson and UNIQUAC equations with random parameters, and train on those.

**At small scale it looked right.** Comparing only methods whose uncertainty
comes from their own formulation, the small in-house model trained on the
thermodynamic prior was honest on **7 of 8** tasks with an average range width
of **0.359** — against an identically-trained copy on generic data (6 of 8,
width 0.763) and a Gaussian process (3 of 8, width 0.418). Honest *and* the
narrowest. It was the only route that delivered thermodynamic consistency and
honest uncertainty together. (`stage1_calibration_band.csv`)

**The settings were fixed before the results were seen.** A selection rule was
written down in advance — consistency and coverage decide, accuracy breaks ties
— and it chose 100% thermodynamic content with all three equations. So what
follows is not a tuning failure. (`s33_*.csv`)

**On a real released model it reversed.** TabICLv2 was further trained on that
prior, against a control that differed **only** in the content of the synthetic
data — same starting weights, same number of steps. The thermodynamic version
was more accurate in **1 of 12** test cells and had better uncertainty in **1
of 12**. Its ranges covered more in all 12 cells and were wider in all 12
(median 1.49× wider), which is coverage bought by hedging rather than by
knowing more. And on thermodynamic consistency — the very thing the prior
existed to supply — it was worse: **4× rougher curves, with 51% of them smooth
enough to use against the control's 99%**. (`s34_headline.csv`)

**No explanation survived testing.** The natural hypothesis was that the model
fails on equations it never saw. Error does rise with a measured distance
between equations (rank correlation 0.72) — but a control that keeps the
equation identical and only makes the data harder rises nearly as much (0.51),
and **64% of the effect is already present at distance zero**, where nothing is
unfamiliar. The explanation was retracted in the same paragraph as the number
that suggested it. (`s35_rq4_*.csv`)

**On the practical question it is unambiguous.** Counting only wins larger than
the run-to-run noise, the thermodynamically-pretrained model beats current
practice in **1 of 12** cells, and the small model carrying the same prior in
**0 of 12**. Of eight learned methods tested, **the two carrying this project's
thermodynamic prior are two of the three that never beat practice**. The third
is gradient-boosted trees. (`s36_headline.csv`)

**And in pressure it repeats.** The thermodynamic version is the worst of all
the foundation models at every k — 4.1%, 2.2%, 1.9% error at k = 0, 2, 5 —
behind its own control and 3.3× worse than the untouched released model.
(`s36c_bubble_point.csv`)

**The three-way comparison separates two different costs.** Across all **13**
test cells the thermodynamic version is the worst of {released, control,
thermodynamic}, and the **control is behind the released model in 12 of 13**.
So further training at this recipe cost accuracy by itself, and the
thermodynamic data cost more on top of that. (`s36_variant_contrast.csv`)

## 4. Movement III — What works instead

**Off-the-shelf models beat current practice, and they do it early.** Counting
only wins larger than run-to-run noise, TabPFN, TabICL and Causilo beat
practice in **10 of 12** cells and TabDPT in 9. The number of measurements
needed before a model is ahead and stays ahead: **none on D1, two on D2, one on
D3**. (`s36_headline.csv`, `s36_crossover.csv`)

**In pressure — the quantity an engineer actually uses.** Predicted
bubble-point pressure on real binary VLE, as a percentage error:

| | no measurements | 2 measurements | 5 measurements |
|---|---|---|---|
| Causilo | 3.67% | 0.81% | **0.52%** |
| TabPFN | 3.35% | 1.16% | **0.52%** |
| TabICL | 3.53% | 0.95% | **0.56%** |
| TabDPT | 3.58% | 1.16% | 0.66% |
| **UNIFAC** | **3.29%** | **3.30%** | **3.11%** |

With no measurements everything ties UNIFAC. With five, the released models are
**six times more accurate**. UNIFAC does not improve because **it structurally
cannot read a measurement** — it computes from chemical structure alone, so
handing it data changes nothing. That flat row is also the experiment's
control: a method that should not respond, and does not.

The worst single mixture tells the same story more sharply. At five
measurements the foundation models' worst case is **3.2–4.6%**; UNIFAC's worst
case is **28.7%**. For process design the catastrophic mixture matters more
than the median one. (`s36c_bubble_point.csv`)

**On ionic liquids, practice has no answer at all.** UNIFAC refuses **all 104**
ionic-liquid mixtures in D3 — the method has no parameters for those chemical
groups, so it returns nothing. This is not practice performing badly; it is
practice being unavailable. Every foundation model produces an answer.
(`s36_unavailable.csv`)

**And here is why the measurements help so much.** They undo the hedging from
Movement I. On the hard negative-deviation mixtures, five measurements take the
models from slope 0.03–0.21 to **0.76–0.88**, bias from +0.20 to about zero,
and sign errors from 39–58% to **4–5%**. UNIFAC over the same step moves from
0.706 to 0.708. The measurements are not teaching the model chemistry; they are
telling it **where this particular mixture sits**, which is exactly what it was
hedging about. (`s25_deviation_bias.csv`)

## 5. Movement IV — The finding that ties the two halves together

Now return to the twelve-thousand-fold Gibbs–Duhem violation.

**Converted into pressure, it is worth a quarter of a percentage point.** Using
the *same predicted curves* that scored so badly on the thermodynamic law:
TabICL gives 3.53% pressure error at k = 0, UNIFAC 3.29%. The reason is
arithmetic. A bubble point is

    P = x₁·γ₁·P₁sat(T) + x₂·γ₂·P₂sat(T)

— a mole-fraction-weighted sum. In the composition region where one component
dominates, that component's own γ carries the result and the other's error is
multiplied by a small mole fraction before it ever reaches the pressure. The
inconsistency between the two curves is real, and the averaging largely hides
it.

**Measurements relocate the curve; they do not make it obey the law.** Over the
same ladder, TabICL's Gibbs–Duhem violation improves by **10%** and remains
roughly 8,000× UNIFAC's — while its pressure error improves by **84%**.
(`s36b_ladder.csv` + `s36c_bubble_point.csv`)

**And the decoupling survives its own two controls** (S3.6d).

*Per mixture, not in aggregate.* The obvious objection is that the medians
hide a pairing: the worst-coupled mixtures might also be the worst in
pressure. Within one rung the integral mismatch does correlate with the
bubble-point error, at ρ = +0.29 to +0.47 — but a mixture's plain ln γ error
predicts its pressure error at **ρ = +0.73 to +0.85**, and with that difficulty
regressed out the partial correlation at k = 0 is **zero within its own
spread** (−0.09 to +0.06). The raw correlation was difficulty, not coupling.

One residue does survive, and it is the strongest version of "the violation
costs something" this project has: that partial correlation grows monotonically
with k, to **+0.18 to +0.29** at k = 5 for all four released models. Once the
model is accurate, what is left of the pressure error begins to be the
coupling. It is still small beside the accuracy term. (`coupling_link.csv`)

*And not because a pressure is a weighted sum.* The arithmetic above is also
the obvious objection to it — averaging hides the inconsistency, so pick a
quantity that cannot average. The relative volatility is exactly that:
`ln α₁₂ = ln γ₁ − ln γ₂ + ln(P₁ˢᵃᵗ/P₂ˢᵃᵗ)`, where the saturation term is
identical for prediction and measurement and cancels, leaving **the error in
the difference of the two coefficients** — a ratio, with nothing to cancel
into. It behaves like the pressure. Over the ladder TabICL's volatility error
falls 0.109 → 0.023 while UNIFAC holds at 0.100 → 0.096; at five measurements
Causilo beats UNIFAC by **4.6× on volatility, 4.6× on vapour composition and
6.0× on pressure**. The only trace of the expected asymmetry is in the rate:
over the ladder the ratio quantity improves 4.7× where the sum improves 6.4×.
A factor of 1.4. (`pxy_vle_d2_k_ladder.csv`, three seeds)

**So a thermodynamic-consistency score should be reported in the units of the
decision it informs.** Read as a ratio, this one predicts that the models are
unusable. Read as pressure — or as vapour composition, or as relative
volatility — they match practice with no data and beat it four- to six-fold
with five points. The ratio is not wrong, it is simply not a measure of
usefulness — and reporting it alone flatters the parametric method.

**The converse is the warning, and it is the part a practitioner must keep.** A
model can be accurate in pressure while its two activity coefficients disagree
with each other. So any calculation that uses γ₁ and γ₂ *separately*, or that
differentiates the curve — liquid–liquid splits, activity-based reaction
equilibria, anything needing the slope — is **not** covered by the pressure
result. **TabDPT is the proof that this is not hypothetical**: as it receives
measurements its curves fall apart, from 63% usable down to **6%**, while its
bubble-point error improves to 0.66%. Better where you look, worse where you
did not.

**The warning is now narrower than it was, and the narrowing is a measured
result rather than a concession.** The relative volatility above *is* a
calculation that uses γ₁ and γ₂ separately, and it does not break. What the
pressure result fails to cover is therefore not "anything using both
coefficients" but specifically **anything that differentiates the curve** —
liquid–liquid splits, activity-based reaction equilibria, a column model that
needs dα/dx. That is where TabDPT fails, and the metric that sees it is
`slope_oscillation`, not the area test, which integrates a wiggle away.

**A second, independent case points the same way.** The control model trained
on generic synthetic data has the smoothest curves of anything learned here
(99% usable) and is simultaneously *worse* than the plain released model on
both coupling constraints. A Gaussian process shows the identical pattern: the
smoothest curves of any method measured, and the worst couplings. A GP knows
that nearby compositions should give similar answers; it has no way to know
that the two activity coefficients of one mixture are tied together.
**Smoothness is not consistency** — demonstrated twice, on unrelated models.
(`s36b_ladder.csv`, `s26_consistency.csv`)

---

## 6. Claim-to-evidence map

| # | Claim | Evidence | Log | Figure |
|---|---|---|---|---|
| 1 | Released models' uncertainty is honest on all three datasets | `stage2_rq1_verdict.csv` | S2.5 | — |
| 2 | They respect the pure-component limit and labelling symmetry | `stage2_rq1_verdict.csv`, `s25_order_symmetry.csv` | S2.5 | — |
| 3 | They violate Gibbs–Duhem by ~12,000×, because the two coefficients come from two independent model calls | `stage2_rq1_verdict.csv`, `s24b_consistency.csv`, `s25_order_symmetry.csv` | S2.4b | **F1** `F1_gibbs_duhem_mechanism.png` |
| 3b | The violation is 0.056–0.072 in ln γ — 3× the data's own noise, and half to two-thirds of total error | `s36b_ladder.csv`, `s26_accuracy.csv` | S3.6b | — |
| 3c | A parametric model cannot violate it; UNIFAC's 1.68e-05 sits inside the 6e-06–5e-05 that exact analytic curves score | `s35_c5_consistency_vs_truth.csv` | S3.5 | — |
| 4 | Curve smoothness is a property of the trained model, not the architecture | `s24b_oscillation_pass_rate.csv`, `s25_architecture_separation.csv` | S2.5 | — **needs one** |
| 5 | On VLE they under-react: parity slope 0.66–0.71, spanning 79–84% of the measured range at R² 0.70–0.72. Slope ~0.50 on S2.4's wider and unpaired draw | `s36_shrinkage.csv`, `s24_shrinkage.csv` | S3.6, S2.4 | **F2** (top row) |
| 6 | The hedging is worst on negative-deviation mixtures; sign wrong 39–58% | `s25_deviation_bias.csv` | S2.5 | — |
| 7 | At small scale the thermodynamic prior was honest *and* sharpest | `stage1_calibration_band.csv` | Stage 1 synthesis | — |
| 8 | Its settings were chosen by a rule fixed in advance | `s33_*.csv` | S3.3 | `s33_ratio_response.png` |
| 9 | At production scale it loses to a matched control on every axis | `s34_headline.csv` | S3.4 | `s34_arm_contrast.png` |
| 10 | The "unfamiliar equation" explanation does not survive its control | `s35_rq4_*.csv` | S3.5 | `s35_rq4_distance_vs_degradation.png` |
| 11 | Both proposed models fail to beat practice anywhere | `s36_headline.csv` | S3.6 | **F4** |
| 12 | Thermodynamic worst of three in 13/13; the recipe alone costs 12/13 | `s36_variant_contrast.csv` | S3.6 | **F3** |
| 13 | Released models beat practice in 10/12 cells, from 0–2 measurements | `s36_headline.csv`, `s36_crossover.csv` | S3.6 | **F4** |
| 14 | UNIFAC cannot answer at all on ionic liquids | `s36_unavailable.csv` | S3.6 | — |
| 15 | Five measurements undo the hedging, on the same 50 systems | `s36_shrinkage.csv`, `s36_pairing.csv`, `s25_deviation_bias.csv` | S3.6, S2.5 | **F2** (bottom row) |
| 16 | Pressure 3.5% → 0.56% while UNIFAC stays at 3.1% | `s36c_bubble_point.csv` | S3.6c | **F5** (right) |
| 17 | Feeding the measured γ back reproduces the measured pressure exactly (8.8e-15%), so the error is the model's | `s36c_round_trip.csv` | S3.6c | — |
| 18 | The law improves 10% while the pressure improves 84% | `s36b_ladder.csv`, `s36c_bubble_point.csv` | S3.6b/c | **F5** |
| 19 | TabDPT: curves degrade with k while pressure improves | `s36b_ladder.csv`, `s36c_bubble_point.csv` | S3.6b | `s36b_consistency_ladder.png` |
| 20 | Smoothness is not consistency, shown on two unrelated models | `s36b_ladder.csv`, `s26_consistency.csv` | S3.6b, S2.6 | `s36b_consistency_ladder.png` |
| 21 | Coverage cannot rank these methods: every one is inside 0.80–0.95, including the mean-predictor at width 1.44 | `s24_calibration.csv`, `s24_accuracy.csv` | S2.4 | **F6** |
| 21b | TabDPT's intervals become overconfident once it has measurements (0.621 on D1, 0.783 on D3 at k = 5) while every other released model stays in band | `s24_calibration.csv` | S2.4 | **F6** |
| 22 | With no measurement UNIFAC can be wrong in the *sign* of ln γ where the model is not, and it declines systems outright | `paper/F7_curve_demo_systems.csv`, `s25_deviation_bias.csv`, `s36_unavailable.csv` | S2.5, S3.6 | **F7** |
| 23 | On the literature's own area test the learned methods are rejected on 89–98.3% of mixtures at every rung; UNIFAC passes all of them | `coupling_area_ladder.csv` | S3.6d | `coupling_area_d2_spread.png` |
| 23b | The band is safe to print: the closed integral puts exact analytic curves at 0.019% where the truncated one reaches 5.21%, and `constant` scores 100% rather than zero | `coupling_area_floor.csv`, `coupling_area_ladder.csv` | S3.6d | — |
| 23a | Consistency costs ~0.009 ln γ on D2: a Redlich–Kister fit to the measurements floors at 0.013–0.016, the same polynomials without the coupling reach 0.003–0.005 | `coupling_fit_floor_summary.csv` | S3.6d | `coupling_fit_d2_spread.png` (right) |
| 23d | At k = 5 the released models beat that floor (0.87–0.99×, below it on 52–54% of mixtures); UNIFAC sits at 2.9× it at every rung, so its deficit is model form, not the constraint | `coupling_accuracy.csv` | S3.6d | `coupling_fit_d2_spread.png` (left) |
| 23e | γ₁ and γ₂ are missed about equally — the inconsistency is spread over composition, not concentrated in one answer | `coupling_accuracy.csv` | S3.6d | — |
| 23c | The measured data fails the same test (8.4% accepted) — but a structurally consistent curve read at the same sparse points scores 0.47% median against the data's 19.0%, so the data is genuinely inconsistent and the test still cannot be run mixture-by-mixture against it | `coupling_measured_summary.csv` | S3.6d | `coupling_area_d2_spread.png` (reference line) |
| 24 | Per mixture, the coupling violation does not predict the bubble-point error at k = 0 once the model's own ln γ error is regressed out; a partial correlation of +0.18…+0.29 appears only at k = 5 | `coupling_link.csv` | S3.6d | `coupling_link_d2_spread.png` |
| 25 | The decoupling is not an artefact of the pressure's weighted sum: relative volatility, a ratio with nothing to cancel into, improves 4.7× over the ladder and beats UNIFAC 4.6× at k = 5 | `pxy_vle_d2_k_ladder.csv` | S3.6d | `pxy_vle_d2_k.png` |
| 26 | Vapour composition reaches 0.0026–0.0029 in mole fraction at k = 5 while UNIFAC holds at 0.0119 | `pxy_vle_d2_k_ladder.csv` | S3.6d | `pxy_vle_d2_k.png` |
| 27 | Feeding the measured γ back reproduces the measured *vapour composition* to 2.2e-16, so the y₁ and α numbers are the model's | `s36c_round_trip.csv` | S3.6d | — |

### The seven paper figures

All seven live in **`reports/figures/paper/`**, named `F1`–`F7`, with their
sidecars in `reports/tables/paper/`. One command assembles the set:

```
python experiments/paper_figures.py
```

Four are rendered for the paper; **F3, F4 and F5 are step figures promoted
unchanged**, because the picture the step already drew is the one the paper
wants. The promotion is a copy, so `reports/tables/paper/figure_manifest.csv`
records both hashes and a test fails if a copy ever drifts from its source.

| | file | what it carries | movement |
|---|---|---|---|
| **F1** | `F1_gibbs_duhem_mechanism.png` | the model's two activity coefficients beside the one that integrating the first implies — the gap *is* the violation | I |
| **F2** | `parity_d2_spread.png`, promoted | parity on D2 at 0, 2 and 5 measurements of the same systems: slope 0.66–0.71 → 0.90–0.91 → 0.83–0.98, against a k-point NRTL fit and UNIFAC unmoving at 0.93 → 0.94. Two measurements close 64–74% of the gap when spread, **46–57% when drawn at random** | I + III |
| | the parity family | ten grids in `reports/figures/parity/`, named `parity_<dataset>_<rule>[_<axis>]`. F2 is `parity_d2_spread` promoted | I + III |
| **T2** | `T2_shot_placement.csv` (a table) | the same ladder with the k shots drawn instead of spread. The released models lose a third of the gain; the k-point NRTL fit *gains* (pooled MAE 0.402 → 0.166 at k = 2), so the spread rule was differentially favourable to the in-context learners | I + III |
| **T3** | `T3_curve_by_half.csv` (a table) | F7's curves with the measurements confined to x₁ ≤ 0.5. In the half it never saw, TabICL at k = 2 scores 0.0136 against 0.0120 spread and 0.0251 with no measurement — the curve still reaches, at 1.14× | I + III |
| **T1** | `T1_parity_by_dataset.csv` / `.md` (a table, not a figure) | slope **and** R² for every method on D1–D3 at k = 0/2/5 — the released models, this project's own three proposals, and the baselines in one place. Replaces F2's former lower panel, which could show one number per cell | I + II |
| **F3** | `F3_variant_contrast.png` (from `s36_variant_contrast.png`) | released / control / thermodynamic, with the recipe's cost and the prior's cost as separate bands | II |
| **F4** | `F4_learning_curves.png` (from `s36_learning_curves.png`) | every method against the practice envelope, crossovers ringed | III |
| **F5** | `F5_diagnostic_decoupling.png` (from `s36c_decoupling.png`) | the law barely moving while the pressure falls six-fold, on one k axis | IV |
| **F6** | `F6_accuracy_vs_coverage.png` | accuracy against interval width on **all three datasets**, 0 → 5 measurements. The mean-predictor is in band everywhere, so coverage ranks nothing and width is what separates the methods. Two cells are overconfident and both are TabDPT at k = 5 (0.621 on D1, 0.783 on D3) | I + III |
| **F7** | `demo_d2_spread.png`, promoted | the diagram a chemical engineer actually reads: ln γ against composition, model and UNIFAC over the measurements, without and with **two** points of the mixture — the rung F2 identifies as where most of the correction arrives | I + III |

**F6 and F7 answer the two questions the other five leave to a table.** F6
because "well calibrated" is the project's own claim and coverage alone cannot
support it — `constant`, which predicts the dataset mean and knows nothing,
is in band on all three datasets. F7 because every other figure is an
aggregate, and the one question a reader asks of a mixture model is whether
its curve goes through the points.

**Which figures are D2-only, and why.** F1, F5 and F7 need both activity
coefficients on a composition axis, and only D2 has one: D1 sits at x₁ = 0
exactly with no ln γ₂ at all, and D3 has no finite ln γ₂ and only 57 of its
8,881 systems span more than 0.3 in composition. Gibbs–Duhem, a bubble point
and a γ–x diagram are therefore undefined there rather than unmeasured. F2, F2-2 and
F2-3 are the same grid on each dataset in turn, and the cross-dataset
comparison they used to carry as a panel is now **T1**, which has room for
R² beside each slope. F3, F4 and F6 cover D1–D3 throughout.

**How much of this depends on where the measurements are** (user,
2026-11-13). Every k-shot result in this project places the k measurements
evenly across the system's composition range. `_spread_positions` defends
that — "a practitioner choosing k measurements would spread them" — and it is
also the best case: with the shots spread, a query between them is
interpolation. Three runs now bound what that assumption is worth, all on the
same systems.

| | what two measurements buy |
|---|---|
| spread, interpolating (F2) | 64–74% of the distance to parity |
| **drawn at random** (`parity_d2_random`, T2) | **46–57%** |
| one-sided, extrapolating (`parity_*_onesided_*`, S3.5 RQ3) | the k = 0 → 5 gain is only 18% as large to begin with, though 71–106% of it still arrives by k = 2 |

All three are the same grid and the same statistic, so they can be read
against each other directly. The one-sided grids are free of new inference: RQ3's
`cond_extrap_x` already places every shot below x₁ = 0.5 and every query row
above it, which *is* a one-sided parity.

**The parity family and how it is named** (user, 2026-11-14). There are
ten grids now and a number told a reader nothing about which one they were
holding, so they live in `reports/figures/parity/` under names that say it:

```
<kind>_<dataset>_<rule>[_<qualifier>]
  kind       parity      predicted against measured, one panel per rung
             contextsize MAE against how much context was supplied
  dataset    d1 | d2 | d3
  rule       spread | random | onesided
  qualifier  the extrapolation axis, for onesided only
```

**The coupling family lives in `reports/figures/coupling/`** (S3.6d), named
`coupling_<kind>_<dataset>_<rule>` with five kinds: `demo` (one mixture's own
ln γ₂ against the one Gibbs–Duhem implies, **rung by rung** — F1 draws three
mixtures at one rung, this is the other axis), `eval` (every method's
per-system distribution, median with the 10–90% range, so "the coupling
fails" has a rate and a spread attached), `area` (the area test against the
literature's band, with the acceptance rate below and the measured data's own
rate as a reference line) `link` (one marker per mixture: violation
against bubble-point error, with the partial correlation printed) and `fit`
(accuracy against consistency, with the floor a Gibbs–Duhem-consistent fit to
the measurements themselves cannot beat).

D2 only, and not by choice: the test needs both coefficients on a composition
axis, which D1 (at x₁ = 0, no ln γ₂) and D3 (no finite ln γ₂) do not have.

**`pxy` gains the kind `vle`** — `pxy_vle_d2_k` draws pressure, vapour
composition and relative volatility on one ladder, which is the triple a VLE
table reports and the form this result should be shown in to its audience.

**Curve demonstrations live in `reports/figures/demo/`**, named
`demo_<dataset>_<rule>`. Two so far, both D2: `demo_d2_spread` (F7) and
`demo_d2_onesided`, whose k shots come only from x₁ ≤ 0.5 so the right half
of every curve is extrapolation. **Only the shots are restricted there** —
the 1,000-row cross-system pool still spans the whole range, unlike the
one-sided *parity* grids where `cond_extrap_*` cuts the pool too; the two
are not the same experiment and the caption says so.

D1 and D3 have no curve demonstration and cannot have this one: it draws
ln γ₁ and ln γ₂ against composition, and D1 sits at x₁ = 0 with no ln γ₂
while D3 has no finite ln γ₂ either. A temperature-axis analogue would be a
different plot and needs a dense-grid task that sweeps T, which does not
exist.

The directory also holds `contextsize_d2_spread`, which is not a parity
grid and does not borrow the prefix: it answers the same question from the
other side — not what the model does with what it was given, but how much it
needs to be given. S3.6n.

Only one is a numbered paper figure: **F2 is `parity_d2_spread` promoted**,
by the same copy-with-hash-check the step figures use. The rest are a family
to be cited by name.

**Why the k = 0 row is not the same in every grid** (user, 2026-11-14).
With no shots, the shot *rule* cannot matter — and it does not: the spread
and random grids share their k = 0 row exactly, on all three datasets, by
construction and by test. The one-sided grids differ anyway, and the reason
is worth stating because it is easy to get backwards. **In Framing B the
context is two parts**: 1,000 rows from *other* mixtures, plus k rows from
this one. `k` counts only the second. At k = 0 the cross-system pool is
therefore the entire context, not an empty one — and
`ConditionExtrapolationTask._context_pool` draws that pool from inside the
cutoff too. So the one-sided k = 0 model has never seen a composition above
0.5 anywhere, and is then asked only about compositions above 0.5. On D2 its
slope is 0.26 against the spread grid's 0.70.

The intuition that k = 0 means "no context" is right for Framing A, where
the context *is* the k points — which is how Stage 1 was set up.

**Dataset coverage, and why it is uneven.** The random rule works on any
split; the one-sided rule does not. Composition extrapolation needs a
composition axis, and D1 sits at x₁ = 0 exactly while 57 of D3's 8,881
systems span more than 0.3 — which is why `s35_rq3_d{1,3}.yaml` carry
`cond_extrap_T` alone. **Temperature is the axis all three datasets share**,
and `parity_d{1,2,3}_onesided_temperature` draw it, all three now at the
full k = 0/2/5 ladder.

So the headline survives in direction and loses about a third of its
magnitude when the measurements are not chosen well. **Two things it does not
survive are worth saying plainly.** First, the spread rule is not merely
optimistic, it is *differentially* optimistic: the k-point NRTL fit is the
one method it hurts — two points at the ends of the range give a
two-parameter fit nothing to hold onto, and a random pair scores pooled MAE
0.166 against 0.402 at k = 2. The baseline was handicapped by the same choice
that flattered the models. Second, on composition *extrapolation* UNIFAC at
k = 0 beats every TFM at k = 5 except TabPFN and Causilo.

What does survive cleanly is F7's claim: with the shots confined to one half,
TabICL's error in the half it never saw is 0.0136 against 0.0120 spread and
0.0251 with no measurement at all. The curve reaches.

**Why that panel became a table** (user, 2026-11-13). A scatter of markers
can carry one number per cell, and the figure's own caption insists the
slope must be read with R² — a slope below 1 can be narrow predictions or
noisy ones. The clearest case is in T1 and was invisible in the panel:
`nrtl_fit_target` on D2 at k = 2 scores slope **0.79** with R² **0.18**.
The slope reads as a respectable fit; the R² says the panel is almost all
scatter, which is what two parameters on two points buys. T1 also has room
for `tabicl_thermo`, its matched control and the toy TFM, which trail the
released models in every one of the nine dataset × rung cells.

**Every value a figure prints is written to a committed sidecar and checked
against its source by `tests/test_paper_figures.py`.** For F1 the check is
decisive rather than merely consistent: the mismatch is *recomputed from the
plotted points* and asserted equal to the stored metric, which is possible
because the integration lives in one shared function
(`thermotfm.eval.consistency.gibbs_duhem_implied_ln_gamma2`) that both the
metric and the figure call. F1's three panels are the best, median and worst
of 40 mixtures **by rank**, and a test asserts the ranking, so the panels
cannot be chosen.

**Row 4 still has no figure** — that smoothness is a property of the trained
model rather than the architecture is carried by a table. If the paper wants
it drawn, the data is in `s24b_oscillation_pass_rate.csv` and needs no run.

F3–F5 are the diagnostic versions: eleven methods over three datasets, which
is right for a log and probably too dense for a page. **Trim them once the
venue's format is known**, not before.

---

## 7. What the paper will **not** claim

- **Not a flash calculation.** A bubble point at a known temperature and
  composition is one evaluation of a formula. It is not an equilibrium solve:
  no iteration, no dew point, no phase split. The word *engine* is used for
  what was measured, and the distance to a real property package is stated.
- **Not a guarantee for calculations that use γ₁ and γ₂ separately, or the
  slope of the curve.** The pressure result does not transfer; TabDPT shows why.
- **Not beyond low-pressure VLE.** The ideal-vapour assumption holds
  throughout, which is also how the dataset was built — the loop closes, but
  narrowly. High-pressure (D4) and liquid–liquid (D5) were never started.
- **Not a ranking among the four released models.** Simply re-drawing which
  mixtures are held out moves the error by more than the entire spread between
  them. Orderings here are reported for completeness, not as results.
- **Not a dataset-wide consistency result.** 40 mixtures, taken in identifier
  order rather than at random, covering fewer chemical families than the ones
  the cap dropped. Comparing a model *against itself across k* is paired and
  robust to this; comparing models to each other is not.
- **Component identity is resolved from structure and checked.** The standard
  lookup reads the SMILES strings `O`, `N`, `C` and `CO` as the chemical
  *elements* rather than as water, ammonia, methane and methanol, and 81 of
  D2's 956 mixtures contain one. The lookup now verifies itself and refuses
  what it cannot confirm; any extension must keep that check.
- **The negative-deviation findings rest on 6–8 mixtures per seed.**
- **Not a claim about foundation models as a class for the prior.** The test
  was whether the same prior helps two architectures. It does not: the small
  model and TabICLv2 point in opposite directions.

## 8. Baselines a reviewer will ask for, which do not exist

> **One thing a careful reviewer will notice first.** Stage 2's verdict table
> carries a gate `shrinkage_fidelity`, "failed if any TFM parity slope is
> below 0.75" (`experiments/stage2_summary.py`). The slope it thresholds mixes
> width and scatter, as §0 sets out, so the gate does not separate a model
> that hedges from one that is merely noisy. **The threshold and its verdicts
> are left exactly as recorded** — changing a committed Stage 2 judgement
> after the fact is not a decision to make quietly — but the ambiguity is
> stated here so the gate is read for what it measures.

In the order they will be asked:

1. **HANNA** — a hard-constrained network that already beats modified UNIFAC;
   the plan calls it a required baseline. Never run.
2. **GH-GNN** — the reference model for infinite-dilution data. Never run.
3. **SPT-NRTL** — the closest prior work to the synthetic-prior idea itself.
   Never run.
4. **Matrix completion** (Jirasek group). Never run.
5. **A Gaussian process using UNIFAC as its mean function** — the baseline the
   plan actually specifies. The plain GP that exists is not it.
6. **Mitra, TabFM** — released models deferred for environment reasons.
7. **Re-testing on general tabular benchmarks** to price the cost of
   specialisation. Required by the plan; the step was dropped.
8. **Real versus random thermodynamic parameters in the prior** — the
   leakage-control ablation. No such generator was built.

Items 1–3 are also the three works that *build the coupling into the
architecture* — SPT-NRTL through an NRTL head, HANNA through hard constraints
— which is exactly the fix §2.1 names. Not running them leaves the obvious
rejoinder open: *a model that cannot violate Gibbs–Duhem is available, so why
accept one that does?* The honest answer is the pressure result, and the paper
should make that argument explicitly rather than leave it implied.

**The present claim is against UNIFAC and a few-point NRTL fit — current
industrial practice — and is explicitly not a claim against the best published
model.** This belongs in the results section, not only in the limitations.

---

## 9. Where this sits

`RESEARCH_PLAN.md` §1 carries the framing decisions and the narrowing notes.
This document is the evidence beneath them. **The core claim sentence in §1 is
deliberately unchanged** — rewriting it is the user's decision and has not been
made. What has changed is that the evidence for making it is now in one place.
