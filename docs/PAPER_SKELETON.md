# Paper skeleton — main message and section order

**What this is.** The compact version: one main message, the sections that
carry it, and one line per section saying what goes in it. No numbers beyond
the few the message rests on. `PAPER_NARRATIVE.md` stays as the
claim-to-evidence map underneath; its *section order* is superseded by this
document, its evidence is not.

**Three framing changes from the user (2026-11-19), which this file
implements.**

1. **The pretraining prior is no longer the main topic.** It becomes a
   supplementary experiment whose job is to locate where the capability lives.
2. **Gibbs–Duhem is introduced late**, not in the first results section.
3. Set the message and the skeleton first; expand later.

---

## Main message

> A general-purpose tabular foundation model — built for spreadsheets, trained
> on no chemistry, used exactly as released — is a usable property engine for
> binary vapour–liquid equilibrium once a handful of measurements of the target
> mixture are placed in its context. From five measurements it predicts
> bubble-point pressure, vapour composition and relative volatility **four to
> six times more accurately than current engineering practice**, with no
> retraining and no fitting, and it answers on chemistries where practice
> returns nothing at all.

Two sentences qualify it, and both are in the abstract rather than held back:

- **The capability does not have to be installed, and could not be.** Further
  pretraining the same model on simulated thermodynamics — millions of tables
  from NRTL, Wilson and UNIQUAC, against a control differing only in the
  content of the synthetic data — made it worse on accuracy, on uncertainty,
  and on thermodynamic consistency itself.
- **The predicted activity coefficients fail the standard consistency test on
  nine mixtures in ten**, and that is not a defect sitting beside the accuracy;
  it is where the accuracy comes from. The measurements are not consistent
  either, and no consistent model can fit this data better than ~0.013 in ln γ.

### What the message is, in one line each

| | |
|---|---|
| **Claim** | general TFM + k measurements in context ≥ current practice, in the quantities a VLE table reports |
| **Novelty** | the generality: a model with no chemistry in it, doing mixture thermodynamics, with no gradient step |
| **What is already there** | the regression capability, in the weights, from generic pretraining |
| **What the measurements supply** | *which mixture this is* — not chemistry |
| **What transfers beyond this domain** | how a consistency violation should be reported: against what the data permits, in the units of the decision |

---

## Section order

**§1 Introduction.** The engineer's problem: γ for a mixture nobody has
measured much. Practice is UNIFAC from structure, or a two-parameter NRTL fit
to the few points you have. Tabular foundation models predict from a context
instead of from weights fitted to the task — so the few measurements become
the context. State the main message, including both qualifiers. Differentiate
from SPT-NRTL / HANNA / GH-GNN / matrix completion: all of them are models
trained *for* this, with a gradient step somewhere; none of them use
measurements of the target mixture at prediction time without one.

**§2 Setup.** D1–D3, the cross-system framing, the k = 0/1/2/5/10 ladder, the
eleven methods, and what "practice" means (the better of UNIFAC and a k-point
NRTL fit at each k — the strongest form of the baseline). Metrics: ln γ
accuracy, the three VLE quantities, calibration with sharpness beside it.
**Thermodynamic consistency is named here and deferred to §6**, in one
sentence, so the reader knows it is coming and is not ambushed by it.

**§3 Result — the engine works.** The three VLE quantities against practice on
real binary VLE over the k ladder: ties at k = 0, 4–6× better at k = 5, with
the flat UNIFAC row as the control that structurally cannot read a
measurement. Worst-case mixture, not just the median. The crossover points on
each dataset. The ionic liquids, where practice declines all 104 systems and
every TFM answers. One mixture's γ–x diagram, because that is the picture the
audience reads.
→ F4, `pxy_vle_d2_k`, F7, `s36_unavailable.csv`

**§4 Result — what the measurements actually do.** With no measurements the
models hedge: they under-react, and on negative-deviation mixtures they get
the *sign* wrong on 39–58% of rows. Five measurements remove it. UNIFAC over
the same step does not move. So the measurements are not teaching chemistry;
they are locating the mixture inside a capability the model already has. Then
the two honesty tests on that result: how much depends on *where* the k
measurements are taken (spread / random / one-sided), and how much context is
needed at all.
→ F2, T1, T2, T3, `contextsize_d2_spread`

**§5 Supplementary — can the capability be installed in the weights?**
*Demoted from the project's original main claim, and the demotion is the
result.* Continued pretraining on the thermodynamic prior, against a matched
control: worse in 11 of 12 cells, worst of {released, control, thermodynamic}
in 13 of 13, and the recipe alone costs accuracy in 12 of 13. The prior's
settings were fixed by a rule written down in advance, and at small scale the
same prior was the *best* of six variants — so this is not a tuning failure
but a reversal with scale and architecture. The "it never saw that equation"
explanation is retracted by its own control.

The reading, stated at the strength the evidence supports: a domain prior adds
nothing on top of what generic pretraining already supplies here, and the
direct evidence that it is already supplied is §3–§4, not this section. The
alternative readings are not closed — one architecture, one recipe, 64,000
tables against TabICL's own 512 × 60,000, and two recorded sim-to-real gaps in
the prior. Say so in the same paragraph.
→ F3, `s34_headline.csv`, `s36_variant_contrast.csv`, `s35_rq4_*.csv`

**§6 Is it thermodynamics, or is it curve fitting?** The constraint audit,
introduced here for the first time. Pure-component limits, labelling symmetry
and calibration pass. Gibbs–Duhem — stated as what it means physically, and
why a model built as a derivative of G^E cannot violate it — fails, and the
area test rejects the learned curves on 89–98% of mixtures where UNIFAC passes
all of them. Then the resolution, in order: the measured data fails the same
test and that is measurable against its own sparse-grid control; a
Gibbs–Duhem-consistent fit to these measurements floors at ~0.013 in ln γ while
the uncoupled version of the same polynomials reaches ~0.003; the released
models at five measurements are standing on that floor, and below it on half
the mixtures. There is one way to fit measurements more closely than any
consistent description of them. Then what the violation costs where it is
consumed — a quarter of a percentage point of pressure, and the same picture in
relative volatility, which has nothing to cancel into. Then the limit:
anything that differentiates the curve is not covered, and TabDPT is the
existence proof. Close with the methodological claim, which is the part that
leaves the domain.
→ F1, `coupling_*`, F5, F8, `s36b_ladder.csv`

**§7 Limitations and missing baselines.** Not a flash calculation. Not beyond
low-pressure VLE. Not a ranking among the four released models. The floor is a
bound, not a verdict on constrained models. HANNA, GH-GNN, SPT-NRTL and
matrix completion were never run — with §6's floor answering the quantitative
half of why that matters and not the qualitative half.

**§8 Conclusion.** The capability is already in the weights; the measurements
supply identity, not physics; the consistency violation has a published
exchange rate.

---

## What this ordering costs, recorded

**It reverses a decision from 2026-11-18** ("the audit comes before the
engineering result", `PAPER_NARRATIVE.md` §spine). That decision was made to
keep a reader from feeling misled, and the risk is real: a reviewer who meets
the 4–6× result in §3 and the 89–98% rejection rate in §6 can feel the order
was chosen to flatter. **The mitigation is that §1 carries both qualifiers**,
so nothing in §6 is news by the time it arrives, and §2 names the test and
says where it is answered.

**It also moves the paper's riskiest sentence earlier.** "Four to six times
better than practice" now lands before the reader has been told anything about
consistency, which makes §1's second qualifier load-bearing rather than
decorative. It should not be softened into a limitations clause.

**What it does not change.** No number, no figure, no artifact. Every
`reports/` file named above is already committed, and
`PAPER_NARRATIVE.md` remains the map from each sentence to the file it came
from.

## What is still the user's call

- **The title.** The working title (*Physics as Prior, Data as Context*) now
  advertises a half the paper refutes. Candidates: *Measurements as Context:
  a general-purpose tabular foundation model as a thermodynamic property
  engine*; *A spreadsheet model does thermodynamics*; *Thermodynamic property
  prediction without a thermodynamic model*.
- **Whether §5 is a section or an appendix.** It is written above as a short
  body section, because the demotion is itself a finding and an appendix hides
  it. Moving it out would make the paper purely positive, which the project's
  own records argue against.
- **`RESEARCH_PLAN.md` §1 is still unchanged** and still reads *physics as
  prior, data as context*. Rewriting it is a decision, not bookkeeping.
