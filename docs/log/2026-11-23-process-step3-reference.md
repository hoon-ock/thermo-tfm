# Process modelling, step 3: the model-free reference design and its uncertainty

Date: 2026-11-23. Branch `process-modeling`. Step 3 of
`docs/PROCESS_MODELING_MEMO.md` §6b, option A of §2.

Artifacts: `reports/tables/process/reference_designs.csv`,
`reference_agreement.csv`, `reference_shot_sensitivity.csv`,
`reference_profile.csv`; frozen as `data/splits/process_d2_reference.json`.
Code: `src/thermotfm/process/reference_design.py`,
`experiments/build_reference_designs.py`, 17 new tests.

## 1. Result

**160 of the 165 evaluable systems have a feasible reference design, all 33
Tier A among them.** The reference is the x–y curve the measurements imply, run
through McCabe–Thiele — no thermodynamic model, and in particular **no `Psat`**:
the curve is measured `(x₁, y₁)` and the construction consumes only that. Every
model-based path depends on the vapour-pressure correlations; the truth they are
scored against does not.

| | |
|---|---|
| reference design feasible | 160 of 165 (Tier A: 33 of 33) |
| `R_min` bootstrap relative sd | median **1.5%**, p95 7.2% |
| stage count, p05–p95 width | median **0.32** stages |
| bootstrap resamples that stay designable | ≥ 69% on every system, 100% on the median |
| reference vs the `y₁` it was fitted to | median **0.0064**, worst 0.031 |

The `R_min` spread is the number step 4 needs: it is what makes a difference
*indistinguishable* rather than small, which is what §2 asks for. At a median
1.5% it is tight enough that a method has to be close before the comparison
stops discriminating.

## 2. Two independent curves say the reference is not an artefact of smoothing

§2 asks the model-free reference to be cross-checked against full-data fits of
NRTL and a high-order Redlich–Kister. Both go through `Psat` and a
bubble-temperature solve, so where the three agree, the reference is not an
artefact of the smoothing, of the correlations, or of either functional form.

| | vs the model-free reference |
|---|---|
| full-data NRTL, `R_min` | median **3.5%**, p90 19.4% |
| full-data Redlich–Kister, `R_min` | median **1.7%**, p90 9.9% |
| azeotrope presence, NRTL | agrees on **156 of 156** |
| azeotrope presence, Redlich–Kister | agrees on 149 of 156 |

**The Redlich–Kister arm had to be fixed before it said anything, and the fix is
the most useful thing in this step.** Fitted without temperature dependence —
which is how a Redlich–Kister `G^E` is normally written — it disagreed with the
reference by a median **12.03%** in `R_min`, with a fit residual of 0.0323
against NRTL's 0.021. The cause is not the reference and not the polynomial
order: an isobar's temperature moves with composition by 2 to 87 K, and a
`T`-independent `G^E` cannot describe that. Giving each coefficient an `a + b/T`
term brings the disagreement to **1.68%** and the residual to **0.0111** —
better than NRTL's. Both fits are reproduced side by side on 30 systems in
`reference_rk_temperature.csv`.

Without that, the memo's "keep the systems where all three agree" rule would
have discarded good systems because a cross-check was mis-specified.

**That rule is recorded as a flag, not applied as a filter.** At a 10% `R_min`
and one-stage tolerance, 90 of 156 systems are corroborated by both curves (17
of 33 Tier A). But the model-free curve *is* the measurement, and a parametric
model disagreeing with it is at least as likely to mean the model is inadequate
for that mixture — S1.7b found a two-parameter `G^E` model at the noise floor on
only half of real systems, and S3.6d found D2 itself inconsistent at ~0.009 in
ln γ. So `corroborated` is a column, and step 4 reports the headline on the full
set and repeats it on that subset.

## 3. The k-shot question, measured instead of assumed

Step 1's log recommended building the reference from the measurements **minus**
the k points a method is shown. Designing step 3 reversed that, and the reversal
is recorded because it changes what the truth is:

> The reference should be the best estimate from all available data and should
> not depend on which points we happened to show a model. Excluding them makes
> "the truth" a different curve for each of the 15-odd draws per system, and the
> bootstrap has to be redone for each.

So the reference uses every point, and the cost is **measured** rather than
argued away. Refitting without the k shots, over 1,650 (system, k, draw)
combinations:

- `R_min` moves by a median **0.27%**, p90 1.5%, worst 18.3%
- that is a median **0.18×** the reference's own bootstrap sd — well inside the
  noise the reference already admits
- the integer stage count changes in 148 of 1,650 cases (9%)
- 53 of 1,650 thinned curves become infeasible, which is itself the reason not
  to make the reference depend on the draw

## 4. Two limits, both reported

**98 of 165 systems need the reference extrapolated**, because the spec reaches
past the measured composition range. It is a small extension: median 0.013 in
mole fraction, 6 systems beyond 0.05, **none beyond 0.071**. The bottoms spec at
0.02 is the usual cause (84 systems) rather than the distillate at 0.95 (25).
Tier A carries 20 of the 98.

**26 of 184 selected systems have a full-data NRTL sitting on a parameter
bound** (`|a| = 25`), **12 of the 33 Tier A**. Such a fit reproduces the data —
their residual median is 0.0171, *better* than the 0.0219 of the rest — but
`a` and `b` trade off along the boundary, so the parameters themselves are
arbitrary and extrapolate badly. Harmless for step 1's criterion, which reads
the residual. It matters for step 5, where these parameters **are** the
reference thermodynamics the simulator runs on, and it is now a committed column
(`nrtl_at_bound`).

## 5. Reproducibility

All four tables and the frozen JSON are byte-identical across runs, and step 1
and step 2 still reproduce after every change made here — step 2's summary moved
only in the tenth significant figure, from a different root-finding bracket
introduced by the solver speed-up in §6 below, with every quoted figure
unchanged.

## 6. Not done

- Step 4's runs. The scripts exist and are checked
  (`docs/log/2026-11-23-process-step4-scripts.md`); no model has been called.
- Step 5's rigorous MESH column.
- The five systems with no feasible reference design, and the decision in §2 on
  whether the headline should be the full set or the corroborated subset.
