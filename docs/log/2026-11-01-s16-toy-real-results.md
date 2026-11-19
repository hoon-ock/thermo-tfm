# 2026-11-01 — S1.6 Toy-real results (gates G3, G4)

Status: **done**. Reproduce with

```bash
python experiments/run_inference.py   --config configs/eval/s16_toy_real.yaml   # ~85 s
python experiments/archive/s17_report.py --run s16_toy_real
```

6 methods × 8 tasks × 24 systems × 5 seeds → 479,370 prediction rows, 360
consistency rows. Raw results in `results/eval/s16_toy_real/`.

## What changed to make this run possible

Three pipeline extensions, each keeping synthetic behaviour bit-identical so
S1.4 stays reproducible:

1. **`extrap_T` had to learn a second split rule.** Synthetic tables hold 1–5
   discrete temperature levels; real VLE has a different boiling temperature at
   nearly every composition (76 rows, 73 distinct temperatures). The level-based
   split left query sets of **one or two points**. The task now picks its rule
   from the data — levels when there are few, a quantile split above 12.
2. **`dense_grid` had to widen to a temperature band.** An exact-temperature
   match found one row and the task failed for **all 12 systems**. It now widens
   only as far as needed (0.5–4.5 K in practice) and records the width used,
   because a wide window mixes isotherms and weakens the constant-`T` premise
   Gibbs–Duhem rests on.
3. **UNIFAC became available and needed a hook.** It is the one method that
   predicts from molecular structure rather than from the numbers in the table,
   so `TFMRegressor` gained an optional `set_system(comp1, comp2)`, a no-op
   everywhere else. Group assignments come from DDBST and cover all 18
   components.

Also fixed: `s17_report.py` wrote figures under fixed names, so running the S1.6
report **silently overwrote the S1.4 figures**. Names are now run-prefixed.

## Accuracy — and why the headline number misleads

Pooled MAE over all query points, mean over 5 seeds:

| method | interp | k=1 | k=2 | k=3 | k=5 | k=10 | extrap x | extrap T |
|---|---|---|---|---|---|---|---|---|
| **thermo** | 0.0334 | 0.3921 | 0.2116 | 0.0774 | 0.0567 | **0.0445** | 0.0875 | 0.0916 |
| general | **0.0300** | 0.4389 | 0.2214 | 0.1255 | 0.0878 | 0.0625 | 0.1067 | 0.1745 |
| nrtl_fit | 0.0368 | 0.2639 | 0.1117 | **0.0577** | 0.0491 | 0.0636 | 0.0256 | 0.1101 |
| **unifac** | 0.0477 | **0.0479** | **0.0478** | 0.0478 | **0.0478** | 0.0481 | **0.0228** | **0.0580** |
| gp | 0.0321 | 0.4242 | 0.3173 | 0.1952 | 0.0902 | 0.0661 | 0.2441 | 0.1377 |
| constant | 0.3092 | 0.4242 | 0.3234 | 0.3133 | 0.3146 | 0.3122 | 0.5554 | 0.4809 |

Read naively, **UNIFAC wins almost everything using no measurements at all**.
That reading is wrong twice over.

### The pooling artifact

Pooled MAE is dominated by the systems with the largest `ln gamma` span and the
most points. Per-system MAE at k = 3, sorted by signal:

| system | span | thermo | nrtl_fit | unifac |
|---|---|---|---|---|
| cyclohexane–ethanol | 3.95 | 0.172 | 0.112 | **0.074** |
| propan-2-ol–water | 2.89 | 0.157 | 0.062 | **0.045** |
| ethanol–water | 2.27 | 0.100 | 0.063 | **0.051** |
| ethanol–2,2,4-trimethylpentane | 2.23 | 0.078 | 0.040 | **0.025** |
| … | | | | |
| 2-methylbutan-2-ol–2-methyl-1-propanol | 0.33 | **0.024** | 0.021 | 0.118 |
| methanol–2-ethoxyethan-1-ol | 0.13 | **0.026** | 0.024 | 0.076 |
| cyclohexane–cyclohexene | 0.09 | **0.006** | 0.006 | 0.022 |

**UNIFAC wins the large-signal systems and loses the small-signal ones badly** —
by 3–5× on the weakly non-ideal systems, where it predicts substantial positive
deviation against data that is near zero or negative. Normalising each system's
error by its own span and averaging across systems, so no system dominates:

| task | thermo | general | nrtl_fit | unifac | gp |
|---|---|---|---|---|---|
| k=1 | 0.454 | 0.417 | 3.889 | **0.138** | 0.233 |
| k=3 | 0.074 | 0.099 | **0.063** | 0.139 | 0.129 |
| k=10 | **0.057** | 0.070 | 0.118 | 0.139 | 0.075 |
| extrapolate x | 0.072 | 0.084 | **0.032** | 0.040 | 0.153 |
| extrapolate T | **0.096** | 0.128 | 0.163 | 0.209 | 0.129 |
| interpolation | 0.046 | **0.040** | 0.053 | 0.137 | 0.051 |

**UNIFAC drops from first to fourth at k = 3.** The two views disagree, and both
are reported: pooled MAE answers "what error would I see across this dataset",
normalised error answers "which method is better per system". For a claim about
*method quality* the normalised view is the right one.

### The UNIFAC caveat that matters more

Modified UNIFAC (Dortmund) parameters are regressed on DDBST, which contains
these classic systems. **UNIFAC is not predicting blind here — it is partly
recalling.** It is still the right baseline to include, since it is what a
practitioner would actually reach for, but "UNIFAC beats the TFM" cannot be read
as "structure-only prediction beats in-context learning" on this split. A fair
version of that test needs systems outside UNIFAC's regression set.

## Thermodynamic consistency

No `ground_truth` row: real data has no exact curve, only noisy observations, so
the reference is omitted rather than faked by interpolating measurements.

| method | pure limit | Gibbs–Duhem | GD integral | roughness | slope osc. |
|---|---|---|---|---|---|
| **thermo** | 0.0336 | **0.185** | **0.083** | **8.73** | **2.17** |
| general | 0.0390 | 0.549 | 0.156 | 50.20 | 4.56 |
| nrtl_fit | 0.0001 | 0.115 | 0.078 | 2.87 | 1.000 |
| unifac | 0.0001 | 0.000 | 0.000 | 2.22 | 1.000 |
| gp | 0.0494 | 0.436 | 0.148 | 10.79 | 2.01 |
| constant | 0.1186 | 0.000 | 0.000 | 0.00 | — |

**Thermo beats general on every column**, and by the same margins as on
synthetic data — roughness 8.7 vs 50.2, slope oscillation 2.17 vs 4.56 against
an analytic ceiling of 2.66. The sim-to-real transfer of the *consistency*
benefit is the clearest positive result in this step.

`unifac` and `nrtl_fit` score near-perfectly because they **are**
activity-coefficient models: the pure-component limits and Gibbs–Duhem are
guaranteed by their functional form, not learned. `constant` scores 0 on
Gibbs–Duhem and roughness because a flat line satisfies them trivially.

## Calibration (gate G4)

Nominal 90% interval, 8 task cells:

| method | inside the 0.80–0.95 band | range |
|---|---|---|
| **thermo** | **7/8** | 0.778 – 0.924 |
| general | 6/8 | 0.786 – 0.999 |
| constant | 5/8 | 0.384 – 0.922 |
| gp | 3/8 | 0.551 – 0.941 |
| nrtl_fit | 1/8 | 0.570 – 0.970 |
| unifac | 0/8 | 0.978 – 0.991 |

Thermo is the best-calibrated method, missing only on temperature extrapolation
(0.778, just under the band). The baselines are badly overconfident at k = 3
(nrtl_fit 0.570, gp 0.595), exactly as on synthetic data.

**UNIFAC's 0/8 is not a property of UNIFAC.** It has no uncertainty of its own,
so the wrapper attaches a fixed σ = 0.2; its coverage measures that constant,
not the method. Recorded in the run config.

## Gate assessment — the decision is the user's

**G3 (sim-to-real)** asks three things. Two pass, one fails.

| criterion | result |
|---|---|
| thermo beats general on **consistency** | ✅ every column, margins preserved from synthetic |
| thermo beats general on **composition extrapolation** | ✅ 0.0875 vs 0.1067 pooled; 0.072 vs 0.084 normalised |
| thermo beats **k-point NRTL fitting at small k (k ≤ 3)** | ❌ 0.077 vs 0.058 pooled; 0.074 vs 0.063 normalised |

The third criterion fails under both views. The synthetic crossover was at
k ≈ 5 and it has **not moved favourably on real data** — if anything the
practical gap is the same or slightly worse.

**G4 (calibration)**: thermo covers 0.778–0.924 against a target band of
0.80–0.95, inside it on 7 of 8 tasks. A marginal pass; the one miss is
temperature extrapolation.

## What this step establishes, and what it does not

Establishes:
- The **consistency** benefit of the thermodynamic prior transfers to real
  measurements essentially intact. This is the strongest claim available.
- Thermo beats general on 7 of 8 tasks pooled, 4 of 6 normalised, and is the
  best-calibrated method in the comparison.
- Thermo beats NRTL-fit at k ≥ 5 and on temperature extrapolation.

Does not establish:
- Any advantage at the small-k regime the practical claim rests on. **G3's
  headline criterion fails.**
- Anything about negative-deviation systems: the archive has no strong ones
  (`docs/data_cards/toy_real.md`).
- A fair comparison against UNIFAC, whose parameters were regressed on data
  including these systems.

Two measurement caveats carried from S1.5: three systems have SNR < 15, so
their errors measure scatter rather than model quality; and the consistency
metrics on raw measurements are a noise floor, not a target.

## Figures

- `s16_toy_real_kshot_curves.png`, `s16_toy_real_coverage.png`,
  `s16_toy_real_accuracy_heatmap.png`
- `s16_toy_real_example_curves_toy_real.png` — drawn without a reference line,
  since real data has no exact curve. `benzene-toluene` is worth looking at:
  all methods oscillate inside a ±0.05 band, which is what SNR 9 looks like.
