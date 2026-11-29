# Process modelling, step 4: what each method's design actually costs

Date: 2026-11-28. Branch `process-modeling`. Step 4 of
`docs/PROCESS_MODELING_MEMO.md` §6b, written after the fact — the runs are from
2026-11-23/25 and the aggregation was corrected on 2026-11-26/28, so this
records the state the committed tables are in now.

Artifacts: `reports/tables/process/s4_headline_process_s4.csv`,
`s4_by_cell_process_s4.csv`, `s4_feasibility_process_s4.csv`,
`s4_refit_vs_direct_process_s4.csv`, `s4_azeotrope_process_s4.csv`,
`s4_crossover_process_s4.csv`, `s4_plan_process_s4.csv`,
`s4_demo_process_s4.csv`.
Figures: `reports/figures/process/s4_ladder_process_s4.png`,
`s4_vs_practice_process_s4.png`, `s4_refit_vs_direct_process_s4.png`, and the
two worked examples `s4_demo_*.png`.
Code: `experiments/predict_process_curves.py`, `score_process_designs.py`,
`report_process_designs.py`, `report_process_demo.py`,
`src/thermotfm/process/{bubble,mccabe,nrtl_refit,paths,shots,spec,task}.py`.
Config: `configs/eval/process_s4.yaml`.

**This is the first step in the project that reports a design rather than a
property.** Every number before it is an error in `ln γ`, in pressure, or in a
consistency residual. Here each method's predicted activity-coefficient surface
is solved into an isobaric x–y curve, a distillation column is designed on that
curve, and the metric is the error in **minimum reflux**, `|ΔR_min|/R_min`,
against a model-free reference built from the measurements.

## 1. What was run

33 industrially named mixtures (Tier A), seven methods, `k` ∈ {0, 1, 2}, three
shot placements, three seeds, five draws — 26,418 inference calls at 561 query
points each (`s4_plan_process_s4.csv`).

Four paths per method, and the pairs that matter:

| path | what it is |
|---|---|
| `unifac` | current practice with no measurements |
| `practice` / `nrtl_k` | current practice **with** them: NRTL fitted to the k points |
| `tfm_refit` | the proposal: the model's grid refitted to NRTL, the form a simulator accepts |
| `tfm_direct` | the ablation: the model's grid used as the activity-coefficient model itself |

Every path ends in the same construction against the same reference, so what is
compared is thermodynamics and not post-processing.

**Practice is the better of its two halves, chosen per rung** by their median
over systems — never per system, which would be an oracle no practitioner can
act on. It is UNIFAC at six of the seven rungs and the k-point NRTL fit at
`spread, k = 2`; `practice_half` records which.

## 2. The result: the frozen TFMs beat practice, on one placement, from k = 1

Counting only wins that clear the replicate scatter, **7 of 77 cells**
(`s4_headline_process_s4.csv`). All seven are the `tfm_direct` path and all
seven are the `spread` placement:

| k | method | method | practice | delta | scatter | vs |
|---|---|---|---|---|---|---|
| 1 | Causilo | 0.0395 | 0.0919 | **−0.0524** | 0.0055 | UNIFAC |
| 1 | TabDPT | 0.0383 | 0.0910 | **−0.0528** | 0.0123 | UNIFAC |
| 1 | TabICL | 0.0364 | 0.0910 | **−0.0547** | 0.0070 | UNIFAC |
| 1 | TabPFN | 0.0373 | 0.0910 | **−0.0537** | 0.0056 | UNIFAC |
| 2 | Causilo | 0.0498 | 0.0658 | −0.0159 | 0.0089 | NRTL fit |
| 2 | TabICL | 0.0510 | 0.0658 | −0.0148 | 0.0122 | NRTL fit |
| 2 | TabPFN | 0.0466 | 0.0658 | −0.0191 | 0.0089 | NRTL fit |

TabPFN, TabICL and Causilo achieve a **sustained crossover at k = 1** on
`spread` — they win there and do not lose again. TabDPT wins at k = 1 but its
k = 2 margin does not clear the scatter (`s4_crossover_process_s4.csv`).

**One measurement, placed across the composition range, is worth a factor of
five.** On the common subset the four frozen models go 0.1752–0.2131 at k = 0 to
0.0364–0.0411 at k = 1 (`s4_by_cell_process_s4.csv`, `rel_r_min_common_mean`).

### What the result does not say

**Placement is the whole story, and two of three placements lose.** The same one
measurement confined to one end of the composition range buys almost nothing —
on the common subset the frozen models reach 0.099–0.137 at `onesided_low` and
0.131–0.168 at `onesided_high`, where UNIFAC's own error is 0.0916. Zero wins
at either. (UNIFAC's common-subset column reads 0.085–0.096 across the rungs,
because the subset moves and UNIFAC does not.) At fixed pressure a composition window is also a temperature
window, so a one-sided placement extrapolates in both at once.

**`tfm_refit` wins nothing, anywhere.** The path a process simulator would
actually accept is 0 of 77. §4 is about why.

**`fb_three` wins nothing either**, which is this project's own toy TFM carrying
the thermodynamic prior. The same verdict S3.4 and S3.6 reached at the property
level now holds where an engineer reads it.

## 3. The bound: 30 paired mixtures, two rungs, and a baseline that stops improving

- **The ladder stops at k = 2.** The config's reason — that beyond it the NRTL
  fit stops being the binding half of practice — is the wrong way round: at
  `spread, k = 2` it is *already* binding (0.0658 against UNIFAC's 0.0916). So
  the ladder ends exactly where practice begins to get stronger, and the k = 1
  crossover has never been tested against a practice that keeps improving. The
  property-level ladder in S3.6 went to k = 10.
- **33 systems, 30 after pairing.** The Tier A subset by recorded decision
  (`docs/log/2026-11-23-process-tier-a-industrial-subset.md`); the full set is
  160 systems at roughly five times the cost.
- **The system set is conditioned on NRTL fitting well.** Step 1's `nrtl_misfit`
  threshold removed 55 of 250 candidates (`selection_funnel.csv`). Both the
  `nrtl_k` half of practice and the `tfm_refit` path are NRTL-shaped, so they
  are advantaged by construction — which means §4's cost of the refit is, if
  anything, understated.
- **No design here has been simulated.** Step 5 exists and has run on the
  reference designs only; `mesh_methods.csv` does not exist. Everything above
  is a constant-molar-overflow construction.

## 4. What the simulator interface costs

`tfm_refit` fits NRTL to the predicted grid, which projects out whatever
Gibbs–Duhem violation the prediction carries — NRTL is consistent at any
parameters. `tfm_direct` keeps it. The gap is what consistency costs at the
design level, and no property-level metric in this project could price it.

Over the four frozen models, **the refit is worse in 15 of 28 cells**, and the
sign flips with placement (`s4_refit_vs_direct_process_s4.csv`):

| placement | direct | refit |
|---|---|---|
| spread | **0.0545** | 0.1780 |
| onesided low | **0.1461** | 0.1696 |
| onesided high | 0.1672 | **0.1257** |

On `spread` the refit is **3.3× worse**. Where the measurements are spread and
the predicted curve is already good, forcing it into NRTL's shape damages it;
where they are confined to one end and the curve goes wrong on the far side,
NRTL's rigidity protects it.

The control is UNIFAC, which is already consistent and so has nothing to
project: its two paths agree to within 0.0067 at every rung. So the gap above is
not an artefact of the fit — it is the predicted curves not being NRTL-shaped.

**Read carefully, this does not say consistency is worthless.** It says the
NRTL interface is expensive, and a simulator leaves no other option. The
seven wins in §2 are all `tfm_direct`, which is the path a simulator cannot
take.

## 5. Failure is a result, and it had to be split in two

A method that misplaces an azeotrope produces no design at all. Counting those
is the point — but two different things were being counted as one.

`feed_vapour_meets_distillate_spec` means the predicted curve is steep enough
that the vapour leaving the feed already clears the distillate spec, so
`R_min = 0` and no column is stepped. That is **not** a thermodynamic failure;
it is a wrong prediction with a determinate value, and BioSTEAM designs the 19
reference systems in that state (`design_agreement_summary.csv`). It is also
strongly asymmetric: 571 of the run's 2,713 infeasible rows, with UNIFAC and
the constant predictor at zero and every learned method between 67 and 245.

It is now scored at `rel_r_min = −1` and excluded from the failure rate. At
`k = 0`, `tfm_direct` (`s4_feasibility_process_s4.csv`):

| method | feasible | R_min = 0 | failed | failure rate |
|---|---|---|---|---|
| TabPFN | 85 | 5 | 9 | 0.091 |
| UNIFAC | 90 | 0 | 9 | 0.091 |
| TabICL | 83 | 4 | 12 | 0.121 |
| TabDPT | 81 | 6 | 12 | 0.121 |
| Causilo | 82 | 4 | 13 | 0.131 |
| fb_three | 69 | 7 | 23 | 0.232 |

The dominant failure reason is `azeotrope_inside_spec` for every method
including UNIFAC — an azeotrope predicted strictly inside the required span
cannot be crossed at any reflux.

The azeotrope itself is a verdict rather than a boolean
(`s4_azeotrope_process_s4.csv`, `tfm_direct`, pooled over all cells). UNIFAC
**never invents** one and misses 126; TabICL invents 250 and misses 53; TabPFN
misses only 18 and invents 161. `constant` matches none of 927, which is what
makes it the floor.

## 6. Three corrections to the aggregation, all of them mine

Recorded because each changed a published number and none came from new data.

**The practice column reduced a system's draws by a minimum** where every
method used a median — handing practice the luckiest of five draws per system
while the method it was paired against got its typical one. That is the oracle
`_practice_column`'s own docstring rejects for halves, surviving one level
down. Fixed to a median: practice at `spread, k = 2` moved 0.0322 → 0.0711.

**The ladder's points rested on different mixtures** — 26 to 33 of the 33,
depending on method and cell — so a method that declined the hard ones sat
lower for declining them. `by_cell` now carries a common-subset column
intersected over the methods the figure draws, and the figure plots it: 22–30
mixtures per rung.

**The spread could not see the luck it existed to measure.** Each system's
draws were reduced by a median before the seeds were compared, so shot luck was
averaged away inside the system; at `k = 1` that left `nrtl_k` with a seed std
of exactly 0.000000 while 26 of its 33 systems did move. The spread is now
taken over (seed, draw) replicates on a system set fixed across them. Fourteen
of the fifteen remaining zeros are UNIFAC with `n_systems_moving = 0` — it
reads no measurement and genuinely cannot move; the fifteenth is that `nrtl_k`
cell, where `n_systems_moving = 26` says the median is a rank statistic rather
than the method being deterministic.

Deduplication was also re-weighting the statistics: 1,182 of 3,069 requested
draws (38.5%) were dropped as repeats, so every median was over distinct shot
sets rather than over the sampling distribution. `shot_positions` is a pure
function, so the weights were restored without recomputing anything.

Together these moved 70 of 77 headline cells and the win count from 8 to 7.
Evidence in commits `2c27224` and `ca07e05`.

## 7. Two worked examples

The aggregate tables reduce every curve to one number before they are written,
so they cannot say *what* a method got wrong about a mixture. Two systems are
drawn end to end (`s4_demo_*.png`), chosen by name rather than by rank:

- **methyl acetate + methanol**, the azeotrope that made reactive distillation
  an industrial technology. At k = 0 TabPFN flattens both coefficients, the
  azeotrope shifts from 0.66 toward 0.70, and `R_min` goes 0.1723 → 2.7042 against the reference's own 0.1723, a factor of
  **16**. One measurement returns it to 0.1758.
- **styrene + ethylbenzene**, the column that consumes 75–80% of the energy in
  styrene production. Nearly ideal, so all four curves overlap within the line
  width — and `R_min` still differs by about 1% between them (reference 3.7154, UNIFAC 3.7390,
  TabPFN 3.7576 at k = 0 and 3.7126 at k = 1). The pinch-point inset spans ±0.004 in y, and that is what 1%
  of a design looks like.

Panel (c)'s `R_min` is checked bit-for-bit against `s4_designs_process_s4.csv`
on every run and the script refuses to write the figure on a mismatch.

## 8. What is open

1. **Step 5 on the method designs**, which the memo marks main, not optional.
   The input path was pointing at a filename that step 4 stopped writing and is
   fixed as of this log; the run itself has not been made. Until it has, no
   design here has been checked in a column that solves an energy balance, and
   the translation from `R_min` error to purity is unmeasured — the same gap
   S3.6c found between the Gibbs–Duhem ratio and the bubble-point error, where
   the diagnostic overstated the engineering consequence six-fold.
2. **The ladder beyond k = 2**, where practice keeps improving and the k = 1
   crossover is untested.
3. **The full 160-system set**, against the 33 reported here.
4. **The demo panel's practice line.** Both halves are drawn as themselves;
   there is no line corresponding to practice as the headline defines it.
