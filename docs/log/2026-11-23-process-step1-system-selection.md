# Process modelling, step 1: which D2 systems the comparison runs on

Date: 2026-11-23. Branch `process-modeling`. Step 1 of
`docs/PROCESS_MODELING_MEMO.md` §6b.

Artifacts, which are the only place the numbers below come from:

- `data/splits/process_d2.json` — the frozen selection
- `reports/tables/process/selection_systems.csv` — one row per candidate, kept
  or not, with every criterion's measured value
- `reports/tables/process/selection_funnel.csv` — where the candidates went
- `reports/tables/process/selection_thresholds.csv` — what was fixed in advance
- `reports/tables/process/selection_profile.csv` — every aggregate quoted below
- `reports/tables/process/selection_psat_spread.csv` — the `Psat` risk register

Code: `src/thermotfm/process/{isobar,reference,nrtl_refit,spec,selection}.py`,
`experiments/select_process_systems.py`, `tests/test_process.py` (27 tests).

## 1. Result

**184 of 956 D2 mixtures are selected: 59 azeotropic, 125 zeotropic.** 156 are
near atmospheric (90–110 kPa), the whole set spans 5–150 kPa, and the series
carry 20–82 points (median 25) over an x₁ span of 0.85–0.99.

That is a main-text sample size, not a handful of case studies, which answers
the memo's §8 open decision in favour of a statistics section.

The funnel, in the order the criteria are applied:

| stage | excluded | remaining |
|---|---|---|
| candidates | — | 956 |
| too few points on the isobar (< 20) | 678 | 278 |
| composition span < 0.80 | 6 | 272 |
| isothermal, `y1` unusable, no `Psat`, malformed curve | 0 | 272 |
| reference unstable (bootstrap σ(y₁) > 0.01) | 19 | 253 |
| azeotrope location unstable | 3 | 250 |
| full-data NRTL misfit (RMSE > 0.05) | 55 | 195 |
| distillate spec below the feed | 11 | **184** |

Four criteria cost nothing. That is worth stating rather than hiding: `Psat`
resolved for **every** candidate that got that far, so the component-coverage
worry the memo raised does not apply to D2, and no curve produced more than one
`α = 1` crossing.

## 2. What the selected systems look like

- **The light key is component 2 in 96 of 184.** Nothing may assume component 1
  is the volatile one.
- **The reference needs curvature**: BIC picks polynomial order 4 for 89
  systems, 3 for 45, 2 for 37, 1 for 13.
- Reference stability is comfortable, not marginal: bootstrap σ(y₁) has median
  0.0019 and maximum 0.0087 against the 0.01 ceiling; for the 59 azeotropic
  systems σ(x_az) has median 0.0027 and maximum 0.0158 against 0.02.
- **The reference tracks the data it came from**: the worst gap between the
  smoothed curve and a measured `y₁` is 0.0068 for the median system and 0.031
  at the very worst, and no selected system misses a measured point by more
  than 0.05. That is the fidelity in the units a design consumes, which
  `reference_resid_sd` (in `ln α`) is not.
- Full-data NRTL RMSE runs 0.0051–0.0499 (median 0.0215). For scale, S3.6d put
  the floor for a structurally consistent fit on this data at 0.013–0.016, so
  the selected systems sit between one and three times that floor and the
  temperature-dependent `τ = a + b/T` form was used for all 184.
- Distillate targets: 0.95 for every zeotropic system by the fixed rule, and
  0.503–0.887 for the azeotropic ones, which is 0.9 × their own azeotrope.
- **Series selection earned its place**: 33 of the 184 are mixtures holding
  more than one pressure level, so filtering whole systems for a constant
  pressure would have discarded them.

## 3. Two findings that bound what step 1 delivered

### 3.1 Four of the memo's five named case studies are excluded

`docs/PROCESS_MODELING_MEMO.md` §2 names five data-rich classics. Only
**benzene–toluene** survives.

| system | outcome |
|---|---|
| benzene–toluene | selected |
| ethanol–water | `azeotrope_unstable` — σ(x_az) = 0.0217 against the 0.02 ceiling |
| methanol–water | `nrtl_misfit` — RMSE 0.0692 |
| acetone–methanol | `nrtl_misfit` — RMSE 0.1674 |
| ethyl acetate–ethanol | `distillate_spec_below_feed` — 0.9 × 0.548 = 0.493, under z_F = 0.5 |

**For two of the three misfits the cause is the data contradicting itself.**
D2's `system_id` is one per component pair and pools every source dataset for
that pair into one series — the `source` column is a semicolon-joined list of
DOIs, identical on every row, so per-row provenance is not in the frozen split.
One isobar can therefore hold the same composition measured by several
laboratories. `max_ln_gamma_conflict` measures that directly, as the worst
`|Δ ln γ|` between measurements closer than 1e-3 in mole fraction:
**1.47 for ethanol–water and 0.98 for acetone–methanol**. No functional form
can fit data that disagrees with itself by that much, so those two exclusions
are reading multi-source scatter rather than NRTL's adequacy.

**Methanol–water is not that, and the distinction matters.** Its worst internal
conflict is 0.11, well under its own 0.069 fit residual — so this one is a
genuine NRTL inadequacy on a strongly associating mixture, exactly the kind of
case the memo's §6b step 5 would want in the sample and exactly the kind the
"reference thermodynamics must describe the data" criterion is obliged to
exclude. Nothing is wrong with the criterion; it is a real cost of requiring
NRTL to carry the reference.

The selected set is not free of pooling either: `max_ln_gamma_conflict` runs
0.00–0.256 across the 184 with a median of 0.027, so the contradiction is
present but an order of magnitude below the excluded classics.

The perverse consequence is worth naming: under the pooled definition, the
best-studied mixtures are penalised *for having been measured more often*. The
same shape of problem appeared in S1.5, where the textbook toy-real systems
turned out not to be in ThermoML at all.

**Decision: (A), keep the pooled definition** (user, 2026-11-23). The 184
systems stand as selected. The two options as they were put:

- **(A) keep the pooled definition.** *Chosen.* The case-study figure uses
  benzene–toluene and whatever else the selection kept.
- **(B) split the series by source DOI.** This would likely restore
  ethanol–water and acetone–methanol and raise the count, since each
  laboratory's own series is self-consistent. `data/raw/ThermoML.v2020-09-30.tgz`
  is present, so it is feasible — but it changes what a "system" means, which every frozen split,
  hold-out and published Stage 2–3 number rests on. **Declined**, so the paper
  states plainly why ethanol–water is not a reference here rather than
  rebuilding the split to make it one.

Also noted: `src/thermotfm/schema.py:8` documents `system_id` as "unique per
(component pair, ordering, source table)". For D2 the source-table part is not
true. The comment was left alone rather than edited, because whether it is
wrong or D2 is wrong is the same question as the fork above.

### 3.2 `Psat` disagreement is reported, not gated

Vapour-pressure correlations disagree by more than 10% for 4 of the 109 distinct
components, touching 6 of the 184 systems; the worst is 4-heptanone at 41%.
A threshold here would have excluded water, whose correlations disagree by 18%
and which carries the mixtures this comparison most wants, so the criterion gates
on availability only and the spread is published per component. The reference
curve itself never touches `Psat` — it is built from measured (x₁, y₁) alone —
but the light-key decision and every method path in step 4 do, so this is the
register step 2 should read before trusting a bubble temperature.

## 4. Design decisions inside the step

- **The reference smooths `ln α₁₂`, not `y₁`.** `α` is finite and smooth at both
  pure limits, and inverting `y₁ = αx₁/(1 + (α−1)x₁)` returns `y₁(0) = 0` and
  `y₁(1) = 1` exactly and monotonically for any `α > 0` — which a polynomial in
  `y₁` cannot promise. The azeotrope is then a **root** of the fitted
  polynomial, so it comes out as a location with a bootstrap spread rather than
  the boolean S3.6d left open. Raising the polynomial cap from 3 to 6 moves the
  median bootstrap σ(y₁) by under 0.0005, so the cap is not load-bearing.
- **The NRTL estimator is not `NRTLFitRegressor`.** That class fits `ln γ₁`
  alone, because the `TFMRegressor` interface carries one target, and returns a
  distribution. A simulator needs one parameter pair producing *both*
  coefficients, so `process/nrtl_refit.py` fits them jointly. It is deliberately
  the same code that will be the TFM→NRTL interface in step 4, so the selection
  criterion and the method path cannot drift apart; a test asserts its `α` and
  bounds still match the practice baseline's.
- **Both orderings are withheld together.** `holdout_system_ids` carries 368
  ids for 184 mixtures. Withholding only the ordering the design runs on would
  leave its mirror image in the TFM's cross-system context, which is the answer.
- **Nothing here reads a method's score**, which is the memo's requirement. The
  selection is a pure function of the frozen split: two consecutive runs
  produce byte-identical artifacts, and the bootstrap seed is SHA-256 of the
  system id rather than `hash`, which is salted per interpreter.

## 5. Not done

- Step 2 onward (BioSTEAM design, reference design, method paths, MESH check).
- The D3 ionic-liquid pair count for memo §5.
- The 678 mixtures dropped for having fewer than 20 points on their largest
  isobar are dropped by a threshold chosen for reference quality, not measured
  against an alternative. If step 3 shows the reference is steadier than
  expected, lowering it is the cheapest way to grow the sample.
