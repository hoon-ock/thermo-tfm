# Process modelling, step 4: the scripts, checked but not run

Date: 2026-11-23. Branch `process-modeling`. Step 4 of
`docs/PROCESS_MODELING_MEMO.md` §6b. **No model has been called and there are
no results here.** This records what was built and the defects the build
exposed.

Code: `src/thermotfm/process/{shots,task,paths}.py`,
`experiments/predict_process_curves.py`, `experiments/score_process_designs.py`,
`configs/eval/process_s4.yaml`, `scripts/process_s4_predict.sbatch`, 18 tests.
Planned scale in `reports/tables/process/s4_plan_process_s4.csv`.

## 1. Two halves, and why

| | where | what |
|---|---|---|
| 4a `predict_process_curves.py` | cluster | inference only: `ln γ` on a `(T, x₁)` grid per configuration, written to disk |
| 4b `score_process_designs.py` | Mac | refit, solve, design, score. **Calls no model** |

The split is not organisational. Inference belongs on the cluster, the design
step needs the separate BioSTEAM environment, and — the reason that decides it —
every table in this project must regenerate from saved results without
re-running a model.

**The query is a grid on both axes, which is new here.** Every query this
project has built holds one condition and sweeps the other; the dense-grid
consistency task fixes a temperature. At fixed pressure the bubble temperature
moves with composition, so the design needs `γ` at temperatures not known until
the solve runs. Predicting on a rectangle and interpolating inside the solve
keeps one saved artifact per configuration; calling the model inside the
root-find would not.

## 2. Scale, from the dry run

33 systems × 93 configurations = 3,069, of which **1,887 are distinct**;
× 7 methods × 2 component orderings = **26,418 inference calls**, each
answering 51 × 11 = 561 query points from a 1,000-row context.

The 1,182 dropped configurations are duplicate shot sets within a seed. Two
draws that land on the same measurements are the same experiment, and running
one twice would inflate the apparent number of repeats while adding nothing —
so this is a **39% cost saving that costs no information**. What survives is a
median of 9 distinct (seed, shot-set) configurations per (system, k, placement)
cell out of up to 15, which is three seeds times about three distinct sets.

## 3. The shot placements, and a draw mechanism that did not work

Three placements on the chosen isobar: `spread`, and one-sided low and high.
**At fixed pressure a composition window is also a temperature window** — the
isobar's temperature falls monotonically with the light key — so a one-sided
placement is a composition *and* a temperature extrapolation at once. That is
what closes S3.6d's open "one-sided ladder" item.

Realised ranges confirm they do what they say: median shot compositions
0.14–0.20 for low, 0.80–0.86 for high, 0.38–0.63 for spread.

**The draw mechanism was changed, and measuring it properly showed the change
does less than first claimed.** Shots were originally placed by jittering the
row index by one; they are now drawn within a **composition window** of 0.05,
which is how the memo words it ("randomised among nearby measured points") and
which adapts to how densely a system was measured.

Compared like for like on the Tier A systems — distinct shot sets per
(system, k, placement) over 3 seeds × 5 draws — the two rules are
**indistinguishable: a median of 4 either way**. The first version of this log
claimed an improvement from 3 to 9, and that was wrong: it compared one rule's
distinct *sets* against the other rule's surviving *configurations*, which
counts seeds as well. `s4_build_checks.csv` now measures both the same way.

What the window rule does deliver is the end of a real pathology: **65 of 1,485
Tier A k = 2 draws collapsed to a single measurement** under row jitter, and
**none** do now. A k = 2 rung silently containing k = 1 experiments would have
flattened the ladder.

## 3a. The real path was exercised, with the methods that are not TFMs

The dry run calls no model, so it cannot catch a broken model call. The full
path -- predict, write, read back, refit, solve, design, score -- was therefore
run for real on two systems with **UNIFAC and the constant floor**, which are
not inference and can be run on the Mac. (TFM inference is not smoke-tested
locally; it goes to the cluster.)

That found the fourth defect in §4 below, and then behaved as it should:
UNIFAC produced a design for every configuration and landed inside the
reference's own bootstrap spread, while the constant floor was far worse and hit
the stage limit on half its refits -- which is what a floor is for. The
artifacts were deleted rather than committed, because two systems and two
non-learning methods are a wiring check and not a result.

## 4. Four defects the validation found

The scoring half was validated by generating grids from each system's **own
full-data NRTL** and checking that the whole path reproduces the design that
NRTL gives directly. It did not, three times.

### 4.1 The light-key flip was missing, and it failed totally

`design_path` solved the curve in component-1 terms and designed on it without
flipping to light-key terms. The light key is component 2 in 96 of 184 systems,
and for those the component-1 diagram has `y < x` everywhere — so **all 468 rows
of the validation run came back infeasible** with "no enrichment at the feed".

A total failure is the good case. Had it been a partial one it would have looked
like a method being bad at some systems. `light_key_curve` now lives in
`process/spec.py`, which owns the convention, and `design_path` applies it once
for every path so no caller can forget it.

### 4.2 The k-point NRTL fit could not fit k ≤ 2

`fit_nrtl` required three rows, and the ladder's whole point is k of 0, 1 and 2.
It now chooses a form from what the data can identify — one tied parameter at
k = 1, two at k = 2 — mirroring the practice baseline's rule, and reports
`n_params` and `dof` so the zero-degrees-of-freedom pathology at small k is
legible rather than hidden. That pathology is a result: S3.6 found a
two-parameter NRTL on two points reaching the accuracy of predicting a constant.

### 4.3 The three preparation hooks were missing

`eval.runner` calls `set_target_shots`, `set_feature_layout` and `set_system`
before every `fit`, and the step-4 predictor called none of them. UNIFAC
**refuses** to predict without its components rather than guessing a molecule,
so it failed loudly on the first real call; the layout hook is the one that
would have failed quietly, since a model reading `T` and `x1` by position needs
to know they sit at columns 0 and 1 of a 42-feature Framing B row.

The instance meta now carries `comp1`/`comp2` read from **its own** table, so
the swapped ordering gets the swapped pair -- otherwise UNIFAC would predict the
right mixture's wrong coefficient.

### 4.4 The refit was fitting grid corners no column visits

The query rectangle reaches 30 K beyond each pure boiling point on purpose,
because a minimum-boiling azeotrope boils below both. But no bubble point visits
those corners, and with a `τ = a + b/T` form they are where extrapolation is
wildest. On one glycol pair, refitting the whole rectangle put `R_min` **23.6%**
off while the same grid used *directly* was 0.08% off — the refit, not the
prediction, was wrong.

The refit is now windowed to the temperature band the solved curve actually
spans. After the fix the whole path reproduces the exact NRTL design to
**0.000%** on all three validation systems, and the interpolated path to
0.03–0.24%.

## 5. One performance fix that was load-bearing

The bubble solver rescanned a ~300 K bracket with 400 residuals at *every*
composition — 160,000 vapour-pressure evaluations per 201-point curve. Step 4b
needs some 26,000 curves and timed out. It now tries a 40 K window centred on
the **ideal** bubble temperature first, falling back to the full scan. A window
centred on the anchor that contains a root contains the *nearest* root, so this
cannot change which root is returned, and it does not: **1.055 s per curve
against 0.137 s**, with `y₁(0.5)` identical to nine decimals.

The change moved step 2's published summary in the tenth significant figure
only (different `brentq` bracket), with every quoted figure unchanged.

## 6. Not done, and what it needs from the user

- **4a has not run.** It needs a GPU-free but CPU-heavy cluster job;
  `scripts/process_s4_predict.sbatch` is one array task per method, seven
  shards. Shipping commits to HCC needs `git bundle`, not `git pull`.
- **4b has not run on real grids**, only on synthetic ones.
- The report script (`report_process_designs.py`) that turns `s4_designs.csv`
  into a headline table does not exist yet.
- Step 5's MESH column.
- `tier_a_only: true` in the config is the tiering decision; `PROCESS_S4_ALL=1`
  runs all 160 instead, at roughly five times the cost.
