# S2.4b — Thermodynamic consistency of frozen TFMs on D1 (2026-11-04)

The half of RQ1 that S2.4 left out. S2.4 measured accuracy and calibration;
this measures whether the curves those models draw could have come from a
thermodynamic model at all.

**Run.** 3 seeds × 7 methods × ~40 held-out D1 systems, each scored on both
component orderings over a 201-point composition grid: 818 curves, 2033 s +
2114 s + 2048 s. D1 only — the metrics need both activity coefficients across
composition, and D2/D3 sit at `x1 → 0` where they are undefined rather than
passed.

All numbers below are in `reports/tables/s24b_consistency.csv`,
`s24b_oscillation_pass_rate.csv` and `s24b_framing_a_vs_b.csv`; the figure is
`reports/figures/s24b_d1_consistency_curves.png`.

## The setup, and why it is not S2.1 again

S2.1 ran these same four frozen TFMs through the same metrics and found every
column violated, TabPFN at slope oscillation 29.4 against an analytic ceiling
of 2.66. That log flagged its own caveat: *"It is the frozen models' worst
case — two feature columns and 1–10"* context rows. Framing A is the toy
model's home turf and the production models' disadvantage.

S2.4b removes that excuse. Framing B: 42 feature columns (20 descriptors per
component, plus `T_K` and `x1`), and a **1,000-row context drawn from other D1
systems** on the same `pair` hold-out the S2.4 accuracy sweep used. The target
system contributes nothing (`k = 0`), so this is cross-system generalisation,
not interpolation.

## Result 1 — the Framing A severity was substantially an artefact

Every frozen TFM improves on every consistency column, most of them several
fold (`s24b_framing_a_vs_b.csv`, ratio = Framing B / Framing A):

| metric | causilo | tabdpt | tabicl | tabpfn |
|---|---|---|---|---|
| `pure_limit_max` | 0.128 | 0.139 | 0.124 | 0.162 |
| `gd_residual_norm` | 0.167 | 0.367 | 0.135 | 0.245 |
| `roughness_norm` | 0.295 | 0.229 | 0.086 | 0.230 |
| `slope_oscillation` | 0.685 | 0.636 | 0.404 | 0.460 |

TabPFN's oscillation falls 29.41 → 13.54, its roughness 292 → 67.1, its
Gibbs–Duhem residual 0.834 → 0.204. Pure-component limits improve by roughly
8× for all four. **A diagnosis resting on S2.1 alone would have overstated how
badly these models behave**, which is the main reason this run was required
before S2.5.

**This is not a clean ablation and must not be quoted as one.** Three things
change between the columns at once: the feature set, the context, and the
systems. Of toy_real's 12 systems, 8 appear somewhere in D1 but only **1 of
the 108 scored here** — D1's `pair` hold-out was drawn without reference to
Stage 1 (`s24b_framing_overlap.csv`). The comparison bounds the direction and
rough size of the effect; isolating the framing would need Framing A re-run on
these same systems, which was not done.

## Result 2 — the violations survive anyway, and differ sharply by architecture

`slope_oscillation` is the one metric with a universal bound: over ~8,900
random analytic NRTL/Wilson/UNIQUAC systems the maximum was **2.66** and none
exceeded 3.0. So the fraction of curves inside the band is a pass rate, not a
ranking — and a median hides it.

| method | slope oscillation | pass rate (≤ 2.66) |
|---|---|---|
| `unifac` | 1.000 ± 0.000 | **1.00 ± 0.00** (37 systems) |
| `tabicl` | 2.139 ± 0.705 | 0.69 ± 0.24 |
| `tabdpt` | 2.345 ± 0.183 | 0.64 ± 0.10 |
| `causilo` | 4.072 ± 1.126 | 0.11 ± 0.13 |
| `xgboost` | 9.605 ± 3.249 | **0.00 ± 0.00** |
| `tabpfn` | 13.540 ± 1.029 | **0.00 ± 0.00** |

**RQ1 asks whether different architectures fail in different ways. They do, and
the spread is not subtle**: two of the four frozen TFMs put roughly two thirds
of their curves inside the physically attainable band, and TabPFN puts *none*
there across 3 seeds and 118 curves. This is not a small-margin difference
between similar models.

Three qualifications on that table:

1. **TabICL's seed std is 0.24** — one seed behaves much worse than the other
   two. With 3 seeds that ordering against TabDPT is not established.
2. **UNIFAC's 1.00 is free.** It is a two-parameter functional form; it cannot
   oscillate. This is the Stage 1 finding (parametric models get consistency
   from their form and pay for it in rigidity) reappearing unchanged, not
   evidence that UNIFAC predicts well. Its D1 accuracy is in `s24_accuracy.csv`.
3. **XGBoost got *worse* than in Framing A** (ratio 2.36, the only ratio above
   1 among the data-driven methods). A tree model answers with a step function;
   given 42 columns it has more places to put steps. The figure shows this
   directly — its curve is a visible staircase in all six panels.

## Result 3 — Gibbs–Duhem is still violated by four orders of magnitude

| method | `gd_residual_norm` | `pure_limit_max` |
|---|---|---|
| `unifac` | 1.68e-05 ± 4.7e-06 | 9.29e-05 ± 2.4e-05 |
| `causilo` | 0.140 ± 0.014 | 0.0074 ± 0.0008 |
| `tabicl` | 0.154 ± 0.017 | 0.0089 ± 0.0022 |
| `tabdpt` | 0.180 ± 0.016 | 0.0093 ± 0.0036 |
| `tabpfn` | 0.204 ± 0.025 | 0.0076 ± 0.0030 |
| `xgboost` | 0.537 ± 0.090 | 0.1071 ± 0.0088 |
| `constant` | 3.0e-14 ± 4.5e-15 | 0.2135 ± 0.0087 |

The four TFMs sit within a factor of 1.5 of each other on Gibbs–Duhem and are
**~10⁴ times further from satisfying it than a parametric model is**. Unlike
the oscillation column, Framing B does not rescue this: the improvement was
real (0.13–0.37×) and still leaves the residual four orders of magnitude out.

`constant` is the control that keeps this honest. It satisfies Gibbs–Duhem and
smoothness *perfectly* and has by far the worst pure-component limits (0.214) —
a flat line through the middle of the data cannot reach `ln γ = 0` at either
end. **No consistency column may be read on its own**; a method can buy any one
of them by predicting nothing.

## What the curves show that the table cannot

> **Corrected 2026-11-04, after the figure was rebuilt.** The first version of
> this section read:
>
> > *"**2-methylpentane + 3-methylthiophene**: every TFM draws a fuzzy band
> > rather than a line. At curve scale the oscillation is visible without any
> > metric — this is what an oscillation of 13 looks like."*
>
> **That was a plotting artifact, not a result.** The report concatenated
> `curves.parquet` from all three per-seed runs and grouped by `system_id`
> alone; that system was scored in seeds 0 *and* 1, so the panel held 402 rows
> per method instead of 201, and sorting by `x1` interleaved the two seeds into
> a zigzag. On that system the recorded metrics are **tabicl 1.44 and tabdpt
> 2.02 — both smooth, both inside the 2.66 band**; only tabpfn (14.82) and
> xgboost (16.68) genuinely oscillate there.
>
> **No table changed.** `consistency_table` groups by `['split','method','seed']`
> before aggregating, and recomputing `smoothness()` from a single seed's saved
> curve reproduces the recorded value exactly for all five methods checked. The
> figure was wrong; the numbers were not. `tests/test_s24b_report.py` now fails
> against the old grouping with exactly the 402-vs-201 shape.

`reports/figures/s24b_d1_consistency_curves.png`, rebuilt: 6 systems chosen by
**stratified sampling on measured `GE/RT`** (two per band, listed with their
values in `s24b_curve_systems.csv`) rather than the first six in `system_id`
order, which had given six panels with two distinct first components. Each
panel now also carries the system's **own measured points within 8 K of the
grid isotherm** — with `k = 0` and the context drawn from other systems, those
are held-out truth the model never saw. They are the only observed quantity a
real-data panel can show: there is no exact curve, and the runner deliberately
refuses to fake one by interpolating noisy measurements.

With the measurements visible the figure says something the consistency table
cannot, and it is **not** about consistency:

- **Positive deviation (`GE/RT` +0.322, +0.354 — 1-pentanol + 1-hexene,
  1-propanol + dodecane): every TFM tracks the measurements closely**, and
  does so better than UNIFAC, which overshoots at low `x1`.
- **Negative deviation is where they fail, and the failure includes the sign.**
  At `GE/RT` −0.142 (1-methoxy-2-propanol + amylamine) the measurements reach
  ln γ₁ ≈ −0.78 at low `x1`; every TFM predicts between 0 and +0.35. At
  −0.015 the measurements sit slightly positive and the TFMs predict −0.25 to
  −0.45. UNIFAC is closer in both.
- **XGBoost is a visible staircase in all six panels**, which is the same
  property its oscillation score reports.

This is a qualitative reading of six panels, not a measurement — accuracy is
S2.4's job and was measured there properly. But it points the same way as
S2.4's shrinkage finding on the identical condition (`s24_shrinkage.csv`,
D1 `xsys_pair_k0` slopes 0.498–0.558), and D1 is the only one of the three
datasets with negative-deviation systems at all. **If it holds up under
measurement it is a sharper statement than "the models shrink": they shrink
toward the positive-deviation behaviour that dominates the data.** Worth
testing properly in S2.5.

## Bugs fixed on the way

1. **The run that was supposed to produce this crashed and wrote nothing.**
   `run_consistency` calls `paired_dense_grid` directly, and unlike
   `instances()` it did not skip a system whose swapped twin has fewer than two
   rows near the chosen isotherm. `InsufficientRows` killed seed 2 after seeds
   0 and 1 had finished; results are written only at the end, so all of it was
   lost. Now skipped and counted — and it fired on **seed 2 only** (2 systems),
   which is why it surfaced two thirds of the way in.
2. **Split into one run per seed**, as S2.4 was, so an interrupted machine
   costs one seed rather than three.
3. **`run_consistency` never called `set_feature_layout`**, so in Framing B
   UNIFAC read descriptor columns as temperature and composition and returned a
   flat line — which then scored a perfect roughness of 0. A consistency pass
   earned by a bug. Fixed before this run; UNIFAC's numbers here are real.
4. The dense-grid progress print had no `flush=True`, so under redirection a
   34-minute run was indistinguishable from a hung one.
5. The curve figure drew context points from `X_ctx[:, 1]` — `x1` in Framing A,
   a **descriptor** in Framing B. Dropped rather than mislabelled: the context
   here is 1,000 rows from other mixtures, so there is nothing to mark on this
   system's composition axis. The system's own held-out measurements are drawn
   instead, which is a different thing and is labelled as such.
6. **The figure overlaid seeds** (see the correction above): curves from the
   three per-seed runs were grouped by `system_id` alone, so a system scored
   twice was drawn as a zigzag between its two seeds. Found only because the
   selection question was asked. Now one seed per panel, with a test.

## Status and what this does not settle

RQ1 now has both halves on D1: accuracy and calibration in S2.4, consistency
here. Ready for the **S2.5 direction decision, which is the user's to make**.

Carried forward, unresolved:

- **40 of 96 held-out systems, and the 40 are a cluster sample, not a random
  one.** `scored[:max_systems]` takes systems in `system_id` order, and
  `system_id` is `INCHIKEY1|INCHIKEY2`, so systems sharing component 1 sit
  adjacent. Measured in `s24b_sample_coverage.csv`:

  | seed | group | systems | chemical families | distinct comp-1 | median \|ln γ₁\| |
  |---|---|---|---|---|---|
  | 0 | scored | 40 | 8 | 20 | 0.129 |
  | 0 | dropped by cap | 56 | 15 | 40 | 0.142 |
  | 1 | scored | 40 | 8 | 22 | 0.158 |
  | 1 | dropped by cap | 56 | 14 | 38 | 0.165 |
  | 2 | scored | 40 | 12 | 28 | 0.198 |
  | 2 | dropped by cap | 56 | 14 | 47 | 0.142 |

  Median non-ideality is comparable, so the sample is not systematically
  easier or harder — but it covers **roughly half the chemical families** the
  cap dropped. The pass rates above describe a chemically narrower slice than
  "D1 held-out". Removing this would mean scoring all 96 systems (~82 min/seed
  against 34); **the user decided on 2026-11-04 not to re-run**, so it is
  recorded rather than fixed.
- **3 seeds**, and TabICL's pass-rate std of 0.24 is large against the gap it
  would need to beat TabDPT.
- **No toy-TFM arm.** The Stage 1 thermo-prior model scored 2.25 oscillation on
  Framing A toy-real, better than every frozen TFM here, but it cannot consume
  42 descriptor columns — that is Stage 3's Framing B prior (S3.2). So this run
  says what frozen general-prior TFMs do; it does **not** show the thermodynamic
  prior fixing it in Framing B.
- **The clean framing ablation** (Framing A on these same 40 systems) was not
  run.
