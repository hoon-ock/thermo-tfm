# 2026-11-01 — S2.1: frozen Tier 1 wrappers behind the common interface

Reproduce with
`python experiments/run_inference.py --config configs/eval/s21_toy_real_frozen.yaml`
in the `thermo-tfm-frozen` env.

Stage 1's go/no-go was decided **GO** by the user on this date, with the gate
discrepancy recorded in `docs/RESEARCH_PLAN.md` rather than smoothed over: the
rule "pass G1–G3" was not met, and Stage 2 is entered on the reframed claim.
Scope at entry, also the user's: proceed with the four TFMs S2.0 verified, and
defer Mitra, TabFM, HANNA, GH-GNN and SPT-NRTL rather than drop them.

## What was built

Five new methods behind `TFMRegressor`, selected from a config by string:

```
tabpfn   tabicl   causilo   tabdpt        # Tier 1, frozen
xgboost                                   # the "strong tabular model, no physics" baseline
```

`src/thermotfm/eval/runner.py` is **unchanged**. That was the test: plan
Section 9 says expanding should mean adding a wrapper, never editing the
pipeline, and this is the first time that rule has been exercised by something
other than the model it was written around.

## The one real design decision: `QuantileDist`

All four packages expose their predictive distribution as **quantiles** and
nothing more structured. The evaluation metrics need `mean`, `std`,
`quantile(q)` and `log_prob(y)`, so the distribution has to be rebuilt from
those quantiles.

Collapsing them to a Gaussian would have been the easy shim and the wrong one:
the reframed claim leads with calibration, and a Gaussian cannot carry the skew
a non-ideal `ln gamma` posterior has. `RiemannDist` keeps shape but could not be
reused — its `edges` are shared across all query rows, while quantiles differ
row by row.

`QuantileDist` therefore interpolates the CDF piecewise-linearly between
per-row knots, with exponential tails beyond the outer ones. Validated against a
Gaussian it knows only through 23 quantiles:

| property | result |
|---|---|
| mean | exact to 1e-16 |
| std | 1.0% high — a piecewise-linear CDF is slightly over-dispersed |
| quantiles at knot levels | exact |
| density integral | 1.000 |
| 90% interval coverage | 0.900 ± 0.001 over 40,000 draws |

### A tail choice worth recording

The first implementation set each tail's scale by matching the density of the
adjacent segment, which makes the density continuous at the outer knot. That
was continuity with the wrong quantity. `dp / dy` is the segment's **mean**
density, which overshoots the true density at the outer end of a decaying tail;
an exponential carrying the fixed outer mass at that inflated density has to
decay too fast. Measured against a Gaussian it put 4σ a **full nat too far
out** — `-9.36` against a true `-8.23` — which NLL would have charged for on
every tail observation.

Fitting the log-slope through the **outer two knots** instead estimates the
decay from the data: 4σ then lands at `-7.18`, slightly *heavier* than the
Gaussian, which is the safe direction. Continuity is not lost by this, because
the interior density is piecewise constant and already discontinuous at every
knot — the outer knot was never special. `test_quantile_dist_tails_are_not_
lighter_than_the_gaussian` pins it.

## Two conventions applied identically to every method

**Degenerate contexts.** The k-shot tasks go down to k = 1, where there is no
target scale to infer and several of these packages divide by one internally.
Each wrapper falls back to a Gaussian on the context mean with
`DEGENERATE_CONTEXT_SIGMA` — the *same* constant the toy TFM uses, which is what
makes the k = 1 column comparable across methods at all. Stage 1 lost a full
pretraining run to a one-row context producing NaN, so this is tested for every
method rather than assumed.

**The sigma floor.** `MEASUREMENT_SIGMA_FLOOR` is applied by stretching the
distribution about its own mean, which lifts the width without symmetrising the
skew the quantile representation exists to preserve.

## Environment: two conflicts found

**XGBoost and torch could not share a process.** pip ships each with its own
bundled OpenMP runtime, and importing torch first made `xgboost.fit` segfault
inside `set_label`. The conda-forge build turned the segfault into an explicit
`OMP: Error #15` — more honest, equally fatal. Fixed properly by pointing
torch's bundled `libomp.dylib` at the conda one (same LLVM ABI, compatibility
version 5.0.0), leaving a single runtime in the process. The displaced file is
kept as `libomp.dylib.bundled-backup`.

This is an environment fix, not a code fix, and it will have to be repeated on
the CUDA box. It is recorded here because a segfault with no Python traceback
is otherwise an expensive thing to rediscover.

**`xgboost` also needs an OpenMP runtime at all** on macOS:
`conda install -c conda-forge llvm-openmp`.

## End-to-end validation on `toy_real`

`configs/eval/s21_toy_real_frozen.yaml`, 11 methods × 8 tasks × 3 seeds, 27 min
on CPU: **527,307 prediction rows and 396 consistency rows, zero NaN**. The
existing report code consumes the output unmodified.

**This is a pipeline validation, not a result.** Twelve binary systems in
Framing A, with no molecular descriptors, cannot diagnose anything about RQ1 —
and the frozen TFMs are being asked to do something they were not built for:
two features and contexts of 1–10 rows, where they are benchmarked at hundreds
of columns and tens of thousands of rows. S2.2 and S2.3 are what make the
question fair. Numbers below are reported to show the pipeline produced sane
output, and because one pattern is too large to leave unmentioned.

### The shared conventions behave as designed

Every method that routes through the degenerate-context fallback returns an
**identical** k = 1 MAE of 0.422 — the context mean under a shared sigma. That
is the intended behaviour, and it is what makes the k = 1 column a statement
about the task rather than about eleven different fallback heuristics.

### Calibration transfers to production models; the parametric baselines stay broken

90% interval coverage, nominal 0.90:

| method | interp | k=3 | k=10 | extrap_x | extrap_T |
|---|---|---|---|---|---|
| `tabpfn` | 0.899 | 0.896 | 0.855 | 0.991 | 0.910 |
| `tabdpt` | 0.878 | 0.967 | 0.867 | 0.992 | 0.829 |
| `causilo` | 0.854 | 0.885 | 0.823 | 0.729 | 0.863 |
| `tabicl` | 0.834 | 0.840 | 0.751 | 0.902 | 0.888 |
| `toy_tfm_thermo` | 0.918 | 0.893 | 0.875 | 0.869 | 0.784 |
| `gp` | 0.891 | **0.579** | **0.646** | 0.941 | 0.720 |
| `nrtl_fit` | 0.917 | **0.556** | 0.727 | 0.963 | 0.713 |
| `xgboost` | 0.922 | 0.675 | 0.820 | **0.191** | 0.675 |

Mean log density tells the same story more sharply: `nrtl_fit` reaches −99.999
and −97.3 on temperature extrapolation and k = 3, `gp` −72.6, `xgboost` −144.4,
while every frozen TFM stays positive. A least-squares fit that reports its
residual as its uncertainty is **catastrophically overconfident the moment it is
wrong** — the Stage 1 finding, reproduced against production models.

### The one pattern too large to leave unmentioned

Thermodynamic consistency — **median over systems within a seed, then mean over
seeds**, which is the summary every Stage 1 table uses. Lower is better.

| method | roughness (norm) | slope oscillation | Gibbs–Duhem (norm) | pure-limit |
|---|---|---|---|---|
| `unifac` | 2.2 | 1.00 | 0.000 | 0.000 |
| `nrtl_fit` | 3.0 | 1.00 | 0.113 | 0.000 |
| `gp` | 8.5 | 1.99 | 0.398 | 0.046 |
| **`toy_tfm_thermo`** | **8.9** | **2.25** | **0.199** | **0.039** |
| `tabdpt` | 51.8 | 3.69 | 0.490 | 0.067 |
| `toy_tfm_general` | 53.1 | 4.73 | 0.540 | 0.041 |
| `xgboost` | 439.3 | 4.07 | 2.552 | 0.100 |
| `tabicl` | 136.3 | 5.29 | 1.139 | 0.071 |
| `causilo` | 74.9 | 5.94 | 0.837 | 0.058 |
| `tabpfn` | 292.1 | **29.4** | 0.834 | 0.047 |

Slope oscillation has an analytic ceiling of 2.66 over ~8,900 generated systems
(`eval/consistency.py`); `tabpfn` sits at **29.4**, an order of magnitude past
anything a real excess-Gibbs-energy curve does. The toy TFM with the
thermodynamic prior — 368k parameters — beats all four production models on
**every** consistency column.

Note `gp` is marginally *smoother* than the thermo arm (8.5 against 8.9) while
being far worse on Gibbs–Duhem (0.398 against 0.199). Smoothness alone is not
consistency, which is why the columns are reported separately.

This is what RQ1 predicts, and the architectures do fail differently, which is
the other half of RQ1. **It is not yet the diagnosis.** Framing A gives these
models two columns and no molecular information, which is close to the worst
case for them, and twelve systems is not a benchmark. What it does establish is
that the consistency metrics discriminate sharply between methods on real
data — so S2.4 is worth running, and `eval/consistency.py` does not need
rebuilding first.

### What this does **not** show

`toy_tfm_thermo` wins every k-shot task, and the obvious reading — "our toy TFM
is the best TFM here" — is one this run cannot support. Ranking the six
TFM-class methods by MAE and sorting the tasks by **context size** shows why:

| task | median context rows | best method | `toy_tfm_thermo` |
|---|---|---|---|
| `interpolation_50` | 59 | `tabdpt` 0.0236 | 0.0345 — **last of six** |
| `extrap_T` | 82 | `tabdpt` 0.0860 | 0.0904 ± 0.0089 — a tie |
| `extrap_x_50` | 63 | `tabdpt` 0.0731 | 0.0830 |
| `kshot_10` | 10 | `toy_tfm_thermo` | 0.0453 |
| `kshot_5` | 5 | `toy_tfm_thermo` | 0.0577 (next 0.0890) |
| `kshot_3` | 3 | `toy_tfm_thermo` | 0.0757 (next 0.1248) |

The split is by **rows available, not by model quality**. Given tens of rows the
frozen models win; starved of rows the thermodynamic prior carries the toy
model. The crossover sits somewhere between 10 and ~59 context rows.

`kshot_1` is not evidence at all: all four frozen models return an identical
0.4220 ± 0.0649, which is *our* degenerate-context fallback rather than anything
they predicted.

Three structural reasons the comparison is tilted:

1. **Only `toy_tfm_thermo` against `toy_tfm_general` is controlled** — same
   architecture, compute, seeds and table shapes, differing only in the prior.
   Against TabPFN every variable moves at once, so that comparison licenses no
   causal claim about the prior, which is the claim this project makes.
2. **This is the toy model's home turf.** It was pretrained on Framing A tables
   with exactly these two columns. The frozen models have never seen a
   thermodynamic table.
3. **It is the frozen models' worst case** — two feature columns and 1–10
   context rows, against models documented for 2–100 columns and benchmarked at
   tens of thousands of rows.

Point 3 applies to the consistency table above as well: those violations are
measured where the frozen models are weakest, which makes them **suggestive of
RQ1 rather than a test of it**. S2.2 and S2.3 are what make the question fair.

What the data does support is narrower and already the project's stated
position: **the prior buys the few-measurement regime.** That is what RQ5 asks
and what Section 10's risk table commits to ("focus on the few-measurement
regime + uncertainty"). It is not a claim about beating production models, and
the `interpolation_50` row is why — given a real context, all four beat us.

`xgboost` is weak everywhere, for the reason it was included: boosting fits
piecewise-constant functions and `ln gamma` is smooth in `x1`. Its 0.191
coverage on composition extrapolation is the clearest single illustration in
the table of what "no physics" costs.

## What S2.2 inherits

* `TFMRegressor` now has eleven implementations and the runner still has no
  per-model branch. The design rule holds under its first real test.
* `QuantileDist` is the single path from any quantile-returning model to the
  metrics, so a new Tier 1 model needs only `_build_estimator` and
  `_predict_quantiles`.
* Adding Mitra means one wrapper plus its own environment — the interface work
  is done.

## Deferred, with reasons

* **Mitra** — needs `autogluon.tabular[mitra]`, whose dependency tree should not
  share an environment with this one. The only Tier 1 model whose distribution
  API is still unverified.
* **TabFM, HANNA, GH-GNN, SPT-NRTL, matrix completion** — out of scope by the
  entry decision; HANNA and GH-GNN matter most, and belong with D2 in S2.2.
* **Native binned logits for TabPFN and TabICL.** Both expose
  `output_type="full"`, the same bar-distribution representation the toy TFM's
  Riemann head uses, which would avoid the quantile round-trip entirely. Not
  taken: it reaches into package internals, is version-fragile, and would make
  two of the four structurally different from the others. Worth revisiting only
  if the quantile grid is shown to cost accuracy.

## Where these numbers come from

Regenerated from the saved predictions alone, never from a model:

```
python experiments/archive/s17_report.py --run s21_toy_real_frozen
```

| table above | file |
|---|---|
| accuracy | `reports/tables/s21_toy_real_frozen_accuracy.csv` |
| coverage, NLL | `reports/tables/s21_toy_real_frozen_calibration.csv` |
| consistency | `reports/tables/s21_toy_real_frozen_consistency.csv` |
| k-shot curve | `reports/tables/s21_toy_real_frozen_kshot.csv` |
| component-ordering gap | `reports/tables/s21_toy_real_frozen_ordering_gap.csv` |
| readable summary | `reports/tables/s21_toy_real_frozen.md` |

Figures: `reports/figures/s21_toy_real_frozen_{kshot_curves,coverage,accuracy_heatmap,example_curves_toy_real}.png`.
The raw predictions stay in `results/eval/s21_toy_real_frozen/` (18 MB), which
is gitignored like every other run; re-running the report reproduces the tables
and figures byte for byte.

### Correction to the consistency table

**The consistency numbers first written in this log were the wrong statistic.**
They were a flat mean over every (system, seed) row of the raw `roughness`
column, computed in a throwaway snippet. Every Stage 1 table instead reports the
**median over systems within a seed, then mean over seeds**, on the
size-normalised `roughness_norm`. The table above has been replaced with the
generated values.

The ordering and the conclusion are unchanged, but several figures moved enough
to matter: `tabpfn`'s Gibbs–Duhem residual 1.909 → 0.834, `gp`'s 0.853 → 0.398,
`toy_tfm_thermo`'s pure-limit 0.066 → 0.039, and every roughness value, since
the raw and normalised columns are different quantities. Accuracy and
calibration were unaffected — coverage is an average of an average, so pooling
and per-seed averaging agree there.

This is the second time in this project that a hand-computed aggregate
disagreed with the pipeline's own summary (the first was `pooled` in S1.7c), and
the cause is the same both times: a statistic invented at the terminal instead
of taken from `reports/`. The rule in plan Section 9 — tables regenerated from
saved results only — exists for this, and skipping it is what let the error into
a committed log.

## Figure palette

The first version of these figures was unreadable, and the cause was not
cosmetic. `METHOD_COLORS` held six entries and everything else fell back to a
single grey — so after S2.1 **six of eleven methods were drawn in the same
colour**, including all four frozen TFMs, which are the subject of the run. The
only symptom was a figure that looked fine at a glance.

Checking the old palette with a validator turned up a second defect that had
been in every Stage 1 figure: `nrtl_fit` green against `toy_tfm_general` orange
separated by ΔE 4.5 under protanopia — two of the most-compared series in the
project, the same colour for a red-blind reader.

The replacement is validated rather than chosen by eye. Hues are assigned in
the order the figures sort methods (alphabetically, which is the order a legend
lists them and therefore the pairlist that must separate): all ten chromatic
slots sit inside the lightness band, clear the chroma floor, and the worst
adjacent pair is ΔE 6.9 under deuteranopia with a normal-vision floor of 20.8.

Eleven series is past what hue alone can separate, so colour is no longer the
only channel. `METHOD_STYLES` adds line style and marker, and the split carries
meaning: **solid is a model under evaluation, dashed is a baseline**; bar charts
hatch the same set. Legends moved outside the axes, where with eleven entries
they no longer cover the curves they label.

Three tests guard this, and each was checked to fail against the old map: every
method in `registry.BUILDERS` must have a colour and a style, no two methods may
share a colour, and the solid/dashed split must hold.

The Stage 1 figures were regenerated on the new palette. Only `.png` files
changed — every committed `.csv` is byte-identical, since this touched
presentation and nothing else.

One thing the fix made visible rather than merely measurable: in
`s21_toy_real_frozen_example_curves_toy_real.png`, the benzene–toluene panel
shows `tabpfn` and `tabicl` oscillating across the whole composition range while
`toy_tfm_thermo` stays smooth. That is the slope-oscillation figure of 29.4
against a ceiling of 2.66, drawn instead of tabulated.
