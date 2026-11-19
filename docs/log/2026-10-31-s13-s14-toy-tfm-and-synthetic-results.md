# 2026-10-31 — S1.3 Toy TFM, S1.4 Toy-synthetic results

Status: **done**. Reproduce with

```bash
python experiments/archive/s13_pretrain.py --config configs/pretrain/toy_thermo.yaml
python experiments/archive/s13_pretrain.py --config configs/pretrain/toy_general.yaml
python experiments/archive/s14_build_splits.py
python experiments/run_inference.py   --config configs/eval/s14_toy_synth.yaml   # ~25 min
python experiments/archive/s17_report.py --run s14_toy_synth
```

Evaluation matrix: 5 methods × 8 tasks × 2 splits × 5 seeds → **14.6 M prediction rows**,
6000 consistency rows, 25 min. Raw predictions in `results/eval/s14_toy_synth/`; every table
and figure below regenerates from those files without calling a model.

## S1.3 — the toy TFM

`NanoTabPFNModel` is vendored **unmodified** from `automl/nanoTabPFN@6071eec`. Its decoder
emits `num_outputs` numbers and says nothing about their meaning, so regression needed no
architecture change — only a head, target standardisation, and a wrapper. 368,032 parameters;
4000 steps at batch 32 takes ~8 min on an M3.

Two arms, **identical in everything but the prior**: same architecture, same step count, same
seeds, same table shapes step for step. Enforced three ways, each asserted rather than assumed:
config inheritance from `_base.yaml` (`controlled_diff` refuses to run if anything but
`run_name`/`prior_config` differs), one shared `TableSpec`, and one shared batch-shape RNG
stream.

### Three bugs the pipeline surfaced, none visible from the code alone

1. **The k-shot regime was absent from pretraining.** `context_frac: [0.1, 0.8]` applied to
   ≥40 rows is already 4 context points, so `min_context: 1` never bound: contexts of 1, 2, 3
   occurred in **zero** of 4000 steps — exactly the cases gate G3 asks about. The symptom was
   stark: at k=1 the thermo arm scored MAE 0.73 against the constant baseline's 0.25, because
   it was being asked for something it had never seen. `TableSpec` now mixes in an explicit
   small-absolute-context regime (`small_context_prob: 0.3`, `small_context_range: [1, 12]`).
2. **Rows were not shuffled before the context split.** Generators emit rows sorted by
   temperature, so the context was always the coldest rows — every pretraining batch was
   silently a temperature-extrapolation task. Fixing this also collapsed the general prior's
   pathological tail (max standardised target 676σ → 17σ): those extremes were an artifact of
   the structured row order, not of the MLP.
3. **Train/inference mismatch in the degenerate-context scale.** The loader standardised a
   1-row context with σ=1.0 while the wrapper inverted with σ=0.5, rescaling every k=1
   prediction. Both now reference `DEGENERATE_CONTEXT_SIGMA`.

Each has a regression test. All three would have produced confidently wrong numbers.

### Final held-out loss (5 seeds)

| arm | loss on its own prior |
|---|---|
| `toy_thermo` | 1.831 ± 0.062 |
| `toy_general` | 1.341 ± 0.097 |

**These two numbers are not comparable.** Each arm is scored on its own prior, and the priors
have different intrinsic entropy — see the prior-difficulty diagnostic below. The comparison
that *is* valid is the cross-prior matrix.

## S1.4 — results

### Accuracy (MAE of ln γ, mean over 5 seeds)

`synth_id` = held-out NRTL/Wilson (in-distribution); `synth_ood_uniquac` = UNIQUAC, excluded
from the prior, so model-form OOD.

| method | interp | k=1 | k=2 | k=3 | k=5 | k=10 | extrap x | extrap T |
|---|---|---|---|---|---|---|---|---|
| **thermo** | **0.0195** | 0.2677 | 0.1393 | 0.0619 | **0.0349** | **0.0246** | 0.0573 | **0.0256** |
| general | 0.0239 | 0.3007 | 0.1746 | 0.1180 | 0.0740 | 0.0442 | 0.0925 | 0.0869 |
| nrtl_fit | 0.0227 | **0.1973** | **0.0846** | **0.0510** | 0.0425 | 0.0333 | **0.0201** | 0.0370 |
| gp | 0.0197 | 0.2735 | 0.2169 | 0.1350 | 0.0638 | 0.0362 | 0.1373 | 0.0287 |
| constant | 0.2070 | 0.2735 | 0.2199 | 0.2103 | 0.2065 | 0.2056 | 0.4036 | 0.2002 |

(`synth_id`; the UNIQUAC table is within ~10% of this one throughout.)

- **Thermo beats general in 16/16 task × split cells**, median advantage **1.70×**, range
  1.12–3.40×. Largest on temperature extrapolation (3.4×) and k=3 (1.9×).
- Seed spread is far smaller than the gap: at k=3, thermo 0.0619 ± 0.0041 vs general
  0.1180 ± 0.0026.
- **The gain survives model-form OOD essentially unchanged.** UNIQUAC was never in the prior,
  yet thermo's margin over general is the same there as in-distribution.
- Thermo overtakes NRTL-fit at k ≥ 5, on interpolation, and on temperature extrapolation
  (1.15–2.07×), but **loses to it at k ≤ 3 and on composition extrapolation**.

### Thermodynamic consistency of the predicted curves (`synth_id`, 10-point context)

| method | pure limit | Gibbs–Duhem | GD integral | roughness | slope osc. |
|---|---|---|---|---|---|
| *ground truth* | *0.0002* | *0.0000* | *0.0000* | *2.01* | *1.000* |
| **thermo** | 0.0228 | 0.1421 | 0.0583 | 7.28 | 2.231 |
| general | 0.0370 | 0.3432 | 0.0974 | **56.44** | **6.818** |
| nrtl_fit | 0.0002 | 0.0295 | 0.0221 | 2.09 | 1.000 |
| gp | 0.0434 | 0.2420 | 0.1014 | 3.51 | 1.332 |
| constant | 0.3018 | 0.0000 | 0.0000 | 0.00 | — |

Thermo is better than general on every consistency column, most dramatically on smoothness:
**roughness 7.3 vs 56.4, slope oscillation 2.23 vs 6.82.** Recall from the S1.2 calibration
that analytic curves never exceeded 2.66 slope oscillation over ~8900 systems — so the thermo
arm sits just inside the physical band while the general arm is far outside it. The curve
figures show why: the general arm chases individual noisy context points with sharp wiggles,
the thermo arm tracks the smooth exact curve.

Two reading caveats, both structural: `constant` scores 0 on Gibbs–Duhem and roughness because
a flat line satisfies them *trivially* — read those columns next to `pure_limit_max` (0.30,
by far the worst). And `nrtl_fit` scores near-perfectly on pure limits because it *is* an
activity-coefficient model, which guarantees them by construction rather than learning them.

### Calibration (nominal 90% interval)

| method | coverage range over 16 cells | inside G4's 0.80–0.95 band |
|---|---|---|
| **thermo** | 0.820 – 0.946 | **16/16** |
| general | 0.771 – 0.995 | 8/16 |
| nrtl_fit | 0.581 – 0.988 | 7/16 |
| gp | 0.508 – 0.923 | 7/16 |

The thermo arm is the only method whose 90% intervals stay inside the gate band on every task
and both splits. The baselines are badly overconfident at k=3 (nrtl_fit 0.594, gp 0.548) —
expected, since their uncertainty is a plug-in residual estimate ignoring parameter
uncertainty, and a nearly saturated 3-point fit leaves almost no residual.

### Cross-prior specialisation

Head loss on held-out tables from both priors (5 seeds):

| arm | on general prior | on thermo prior |
|---|---|---|
| `toy_general` | **1.321 ± 0.038** | 2.635 ± 0.095 |
| `toy_thermo` | 2.500 ± 0.008 | **1.841 ± 0.014** |

**The crossover holds: each arm wins on its own prior.** This is the signature of a genuine
domain prior. Had the thermo arm also won on random-MLP tables, the thermodynamic tables would
merely have been a better generic curriculum — a much weaker claim.

### Prior difficulty (fairness check)

GP held-out MAE on z-scored targets, 60 tables each: **thermo 0.164, general 0.039**. The
thermodynamic tables are roughly **4× harder** for a model-free reference. So the thermo arm's
higher absolute loss on its own prior reflects task difficulty, not worse learning — which is
exactly why this diagnostic exists, and why the two final losses in S1.3 must not be compared
directly.

### Component-ordering gap

Max MAE gap between the two component orderings: thermo 0.0246, general 0.0201 — both small
relative to the errors themselves. Neither arm has learned an ordering-dependent shortcut.

## What this does and does not establish

Establishes, on synthetic data: a thermodynamic prior beats a general prior at identical
architecture, compute and seeds, on **accuracy (16/16), consistency (every column), and
calibration (16/16 vs 8/16)** — and the gain survives a thermodynamic model the prior never
saw.

Does not establish: anything about **real** measurements. Two caveats matter for how far this
travels.

- **`nrtl_fit` still wins at k ≤ 3 and on composition extrapolation**, and the TFM only
  overtakes it at k ≈ 5. See the correction below for why — the first explanation written here
  was wrong.
- `synth_ood_uniquac` is model-form OOD but still a random-parameter activity-coefficient
  model from the same latent-property machinery. Real systems are a further step out.

### Correction: why `nrtl_fit` wins at small k

This section originally claimed `nrtl_fit` was an unfairly strong opponent *because NRTL is the
generator for half of `synth_id`* — i.e. an artifact that would vanish on real data. **That was
wrong.** Breaking the saved predictions down by generating model contradicts it directly.

Median per-system MAE at k=3, non-ideality top 50%:

| generating model | thermo | nrtl_fit | `nrtl_fit / thermo` |
|---|---|---|---|
| nrtl (n=139) | 0.0624 | 0.0549 | 0.88 |
| wilson (n=61) | 0.0759 | 0.0562 | **0.74** |
| uniquac, OOD (n=200) | 0.0820 | 0.0560 | **0.68** |

`nrtl_fit`'s relative advantage is **larger on systems NRTL did not generate**. The
unfair-baseline hypothesis predicts the opposite ordering. The result holds with means, with
medians, and with non-ideality matched to the 0.25-0.60 band.

**The actual cause is a prior-coverage gap.** Sampling 1000 systems per model from the prior:

| model | median non-ideality | fraction above 0.25 |
|---|---|---|
| NRTL | 0.335 | **62.8%** |
| Wilson | 0.127 | **23.1%** |

Strongly non-ideal Wilson-shaped curves are roughly a third as common as NRTL ones, and the
thermo arm's error follows **prior density rather than formula identity**:
nrtl 0.0624 < wilson 0.0759 < uniquac 0.0820, i.e. dense → sparse → outside.

Root cause in code: `generators/wilson.py` sets `LAMBDA_SCALE_J_MOL = 3000.0`, and Wilson's
`Λ_ij = (V_j/V_i)·exp(−λ_ij/RT)` prefactor lets the molar-volume ratio dominate the interaction
term, pushing most draws into the mild/athermal regime. NRTL's `TAU_B_SCALE_K = 900.0` has no
competing prefactor. The S1.1 prior-statistics figure already showed Wilson's distribution as
visibly narrower; it was noted at the time as harmless diversity, and that reading was wrong.

What this changes, both ways:

- **For the generalisation claim, better.** The model did not memorise NRTL — if it had, it
  would do disproportionately well on NRTL-generated systems, and it does not.
- **For the small-k claim, worse.** Losing to `nrtl_fit` at k ≤ 3 cannot be dismissed as a
  synthetic-data artifact. It is a real weakness with a specific, fixable cause.

**Deliberately not fixed.** Rebalancing the Wilson scale would mean tuning the prior against
scores from our own simulator, which optimises for the simulator rather than for reality. The
gap is recorded here and revisited only if real data (S1.6) shows the same weakness.

Gate **G2** asks whether the thermo prior beats the general prior on held-out synthetic data,
on accuracy and consistency. The evidence above is what that gate is decided on — **the
decision is the user's**, per `CLAUDE.md`. Gates G3 (sim-to-real) and G4 on real data require
S1.5–S1.7, which are not started.

## Figures

- `s13_pretraining_curves.png` — held-out loss per seed, both arms, and final-loss spread.
- `s14_kshot_curves.png` — MAE vs k, with ±1 std bands over seeds.
- `s14_coverage.png` — observed coverage against the G4 band.
- `s14_accuracy_heatmap.png` — MAE per method × task.
- `s14_example_curves_{synth_id,synth_ood_uniquac}.png` — predicted vs exact curves. The
  clearest qualitative evidence: `synth_id_00003` and `_00004` show the general arm
  oscillating between noisy context points where the thermo arm stays smooth, and
  `synth_id_00001` shows the GP diverging in the region it has no context for.
