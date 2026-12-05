# S2.5a — the deviation-class failure is the model, not the context

**Answer: prevalence is causally implicated and fixing it buys nothing.**
Rebalancing the context halves the negative-deviation bias, pays for it with
an equal regression on the positive band, and leaves overall accuracy
unchanged. The mechanism is shrinkage toward the context mean, not a failure
of coverage — so Stage 3's thermodynamic prior still has the job S2.5 said it
had.

Reproduce with `python experiments/run_inference.py --config configs/eval/s25a_s{0,1,2}.yaml`
(~53 min per seed) then `python experiments/archive/s25a_report.py` (~1 min).
Tables `reports/tables/s25a_*.csv` and `s25a.md`. Figures:
`reports/figures/s25a_relocation.png` carries the conclusion;
`s25a_dose_response.png` carries the dose-response the three arms were for.

---

## 1. The question, and why it needed its own run

S2.5 measured that every frozen TFM on D1 is biased by about +0.20 on
negative-deviation systems, tracks almost none of the within-band variation,
and gets the sign wrong on 39–58% of rows. S2.4b proposed a mechanism —
the models shrink toward the positive-deviation behaviour that dominates the
data — and S2.5 refuted it as *sufficient*, since D2 and D3 are equally
positive-dominated and do not fail.

It could still be **necessary**. This run changes the one thing the
hypothesis names, the class mix of the context, and nothing else.

Three arms on one partition, 3 seeds, 7 methods:

| arm | negative rows in a 1,000-row context |
|---|---|
| `natural` | 105 (0.105) |
| `balanced` | 333 (0.333) |
| `neg_enriched` | 700 (0.700) |

### Balancing is itself a confound, and the design is built around it

Rebalancing moves the context's own mean `ln γ₁` from **+0.213 to −0.108**. A
model that merely shrinks toward that mean would look less biased on the
negative band *without having learned anything*. Two signatures had to be
separated, and this was written down before the numbers arrived:

| | negative-band bias | positive-band bias | within-band slope |
|---|---|---|---|
| **genuine fix** | → 0 | stays ≈ 0 | rises |
| **mean shift only** | falls | goes negative | flat |

---

## 2. The three guards, all passed

Stated first because every number below is void without them
(`s25a_query_pairing.csv`, `s25a_invariance_check.csv`,
`s25a_context_composition.csv`).

1. **The arms are paired.** All three score **identical** query systems at
   every seed, 50 of 50, 9 of 9 arm-seed cells. The stratified sampler draws
   its pool from a spawned sub-stream precisely so that it cannot move the
   query draw.
2. **`unifac` does not move.** It ignores the context, so its delta across
   arms must be zero; measured **exactly 0.0** on every band and arm. An
   independent route to the same alarm as the pairing check.
3. **The manipulation did what it claims.** Negative-row fraction
   0.105 → 0.333 → 0.700; context mean `y` +0.213 → +0.028 → −0.108.

Scored bands per seed: **8 negative systems** (213 rows), 7 near-ideal, 35
positive (902 rows). Same systems in every arm.

---

## 3. The bias does respond to the context · **but it is relocated, not removed**

Negative band, mean ± std over 3 seeds (`s25a_deviation_bias.csv`):

| method | natural | balanced | neg_enriched |
|---|---|---|---|
| `tabpfn` | +0.183 ± 0.005 | **+0.105 ± 0.029** | +0.114 ± 0.034 |
| `tabicl` | +0.182 ± 0.006 | **+0.108 ± 0.078** | +0.132 ± 0.038 |
| `causilo` | +0.172 ± 0.021 | **+0.093 ± 0.055** | +0.148 ± 0.019 |
| `tabdpt` | +0.169 ± 0.024 | **+0.114 ± 0.035** | +0.118 ± 0.036 |
| `constant` | +0.348 ± 0.028 | +0.163 ± 0.010 | +0.027 ± 0.026 |
| `xgboost` | +0.339 ± 0.014 | +0.147 ± 0.004 | +0.032 ± 0.023 |
| `unifac` | +0.038 ± 0.090 | +0.038 ± 0.090 | +0.038 ± 0.090 |

Taken alone this reads as a success: the bias roughly halves. **It is not.**

### The positive band regresses by the same mechanism

| method | natural | balanced | neg_enriched |
|---|---|---|---|
| `tabpfn` | −0.014 ± 0.024 | −0.053 ± 0.038 | −0.054 ± 0.011 |
| `tabicl` | −0.007 ± 0.030 | −0.057 ± 0.050 | −0.047 ± 0.026 |
| `causilo` | −0.020 ± 0.031 | −0.045 ± 0.047 | −0.055 ± 0.012 |
| `tabdpt` | −0.013 ± 0.025 | −0.032 ± 0.044 | −0.050 ± 0.014 |

That is the **mean-shift signature**, exactly as pre-registered: the negative
band improves and the positive band goes negative. And the positive band's
within-band slope *falls* while this happens — `tabicl` 0.92 → 0.78, `tabpfn`
0.88 → 0.80 — so fidelity on the band that was working degrades.

### Overall accuracy does not move

MAE over **all** query rows (`s25a_overall_accuracy.csv`), which is the number
that decides whether the intervention was worth anything. D1's held-out set is
~35 positive systems against 8 negative, so the bands do not weigh equally.

| method | natural | balanced | neg_enriched |
|---|---|---|---|
| `tabpfn` | 0.112 | 0.112 (+0.000) | 0.129 (+0.017) |
| `tabicl` | 0.115 | 0.125 (+0.010) | 0.126 (+0.011) |
| `causilo` | 0.112 | 0.113 (+0.001) | 0.128 (+0.016) |
| `tabdpt` | 0.112 | 0.116 (+0.005) | 0.127 (+0.015) |
| `unifac` | 0.107 | 0.107 (+0.000) | 0.107 (+0.000) |

**Balancing the context buys nothing on balance, and enriching past balance
costs.** The negative band gains ~0.05 MAE on 8 systems; the positive band
loses ~0.02 on 35. Those cancel.

Panel A of `s25a_relocation.png` is this paragraph as a picture: per method,
the negative-band marker sits left of zero, the positive-band marker right of
it, and the overall marker on it. A bias plot cannot show this, because the
cancellation comes from the system counts rather than from the magnitudes.

---

## 4. The dose-response splits the methods in two

The third arm earns its place here. A two-point comparison would have shown
"more negative context → less bias" and concluded the mechanism was coverage.

* **`constant` and `xgboost` fall monotonically to zero** on the negative band
  (0.348 → 0.163 → 0.027 and 0.339 → 0.147 → 0.032) and straight down on the
  positive band (to −0.409 and −0.351). They are tracking the context mean and
  nothing else.
* **The TFMs bottom out at balance and rebound** (`causilo` +0.093 → +0.148,
  `tabicl` +0.108 → +0.132). They are not pure mean-trackers — but what they
  add on top is not enough to make the negative band work.

### How much of the output is just the context mean

Moving the context mean by a known amount and watching the bias follow
measures shrinkage **causally**: `w = Δbias / Δcontext_mean`, where w = 1 means
the output *is* the context mean (`s25a_paired_delta.csv`, balanced arm,
negative band).

| method | w (causal, here) | 1 − parity slope (observational, S2.4) |
|---|---|---|
| `tabpfn` | 0.438 ± 0.223 | 0.493 |
| `tabicl` | 0.431 ± 0.450 | 0.470 |
| `causilo` | 0.455 ± 0.436 | 0.502 |
| `tabdpt` | 0.321 ± 0.331 | 0.442 |
| `constant` | **1.000 ± 0.000** | 0.998 |
| `unifac` | **0.000 ± 0.000** | — |

The controls land exactly where they must, which is what validates the
statistic. The four TFMs agree with S2.4's independently-measured shrinkage in
point estimate — every one within 0.12, and well within one seed std — which
upgrades that finding from a parity-slope correlation to a causal statement:
**about half of what these models emit on this band is the context mean.**

Panel B of `s25a_relocation.png` draws this with its two reference lines, so
the TFMs can be seen sitting between a pure mean-tracker and a model that
ignores the context entirely.

**The precision is poor and must not be overstated.** At 3 seeds the TFM seed
stds are 0.22–0.45, comparable to the estimates themselves, so `w` is
established in sign and rough magnitude only, and no ordering among the four
is supported. An earlier read of seed 0 alone showed agreement to 0.04; that
was a coincidence of one seed, and it is recorded here because the tighter
number is the one a reader would want to quote.

### The slope, which a mean shift cannot fake

Negative-band within-band slope rises under balancing — `tabdpt` 0.17 → 0.44,
`tabpfn` 0.13 → 0.31, `causilo` 0.18 → 0.33, `tabicl` 0.21 → 0.32 — against
`constant`'s 0.00 in every arm. Something real is learned from a balanced
context. But the seed stds are 0.11–0.32, the gain does not survive to the
enriched arm, and it does not reach the 0.75–0.90 these same models achieve on
the positive band. Sign errors move the same way and no further: `tabpfn`
0.446 → 0.304, `tabicl` 0.424 → 0.333.

---

## 5. What this settles

**Established.**

* **The negative-deviation bias is causally sensitive to the context's class
  mix.** Prevalence is implicated: the bias is not a fixed property of the
  model.
* **The mechanism is shrinkage toward the context mean**, measured directly
  and agreeing with S2.4's observational estimate. The TFMs are roughly half
  mean-tracker on this band; `constant` and `xgboost` are entirely so.
* **Rebalancing is not a remedy.** It relocates error from 8 systems to 35 and
  leaves overall MAE unchanged (+0.000 to +0.010); going further costs
  (+0.011 to +0.017).
* **Therefore the model is the limit, not the data.** A model that understood
  negative deviation would improve that band without paying for it on the
  other one. None of the four does.

**Not established.**

* **A precise value for `w`**, or any ordering of the four TFMs on it.
* **Whether the slope improvement under balancing is real** — the direction is
  consistent across all four models, the magnitude is inside seed scatter.
* **Anything outside D1**, which is the only dataset with a composition axis.
* **Whether a thermodynamic prior fixes it.** That is Stage 3 and this run
  does not speak to it; it only confirms the target is still there.

---

## 6. Confounds that bound the result

These are not caveats added for form.

* **8 negative systems per seed**, 213 rows. Larger than S2.5's 4–8 because
  the partition differs, but still small, and it is why `w` and the slope
  carry seed stds comparable to their means.
* **Three seeds.**
* **Row-level balancing costs positive-system diversity**: distinct positive
  systems in the context fall 389 → 231 → 127 across the arms, while negative
  ones rise 63 → 98 → 106. The `neg_enriched` arm's regression is therefore
  partly a diversity effect and not purely a class-mix effect. This was the
  third outcome the plan prepared for and it is recorded rather than explained
  away.
* **`natural` here is not S2.4's `natural`.** It was re-run on the current
  code, so it holds out different systems than `s25_deviation_bias.csv` does;
  the arms are paired with each other, not with S2.5. Comparing a number here
  to a number there compares two samples.
* **UNIFAC's Dortmund parameters were regressed on data including D1**, so it
  is not predicting blind — relevant to its flat 0.107 MAE.
* **The context cap of 1,000 rows** is a TabPFN CPU constraint, not an optimum.

---

## 7. What this means for the direction

The user's recorded decision was **Option E, then A** (2026-11-05). E is done
and its answer points at A without qualification: the failure the Stage 2
diagnosis found is a property of the models, the obvious data-side fix does
not work, and a prior that teaches a model what negative deviation *is* remains
the right remedy. Stage 3 proceeds with a sharper target than S2.5 could state:
not "TFMs are biased on negative-deviation systems" but **"TFMs resolve roughly
half of this band's signal and fill the rest in with the context mean, and no
rebalancing of the context changes that."**

---

## 8. Where everything is

| what | where |
|---|---|
| Bias, slope, sign error, coverage per arm × band × method | `reports/tables/s25a_deviation_bias.csv` |
| Deltas from `natural`, net of the control, and `w` | `reports/tables/s25a_paired_delta.csv` |
| MAE over all rows — did it help on balance | `reports/tables/s25a_overall_accuracy.csv` |
| Guard 1: the arms are paired | `reports/tables/s25a_query_pairing.csv` |
| Guard 2: `unifac` does not move | `reports/tables/s25a_invariance_check.csv` |
| Guard 3: what the context contained | `reports/tables/s25a_context_composition.csv` |
| Narrative tables | `reports/tables/s25a.md` |
| Figure — the conclusion (ΔMAE by band and overall, `w`, Δslope) | `reports/figures/s25a_relocation.png` |
| Figure — the dose-response across the three arms | `reports/figures/s25a_dose_response.png` |
| Sampler and labels | `src/thermotfm/tasks/cross_system.py`, `src/thermotfm/datasets/deviation.py` |
| Configs | `configs/eval/s25a_d1.yaml`, `s25a_s{0,1,2}.yaml` |
| Tests | `tests/test_s25a_stratified.py` (14), `tests/test_s25a_report.py` (8) |
| The measurement this tests | `docs/log/2026-11-05-s25-diagnosis-report.md` §4 |


---

## 9. Addendum (2026-11-05): the figures now carry the conclusion

As first committed, this step had one figure and it plotted signed bias and
nothing else. It showed the negative band improving — which, read alone, says
the intervention worked, the opposite of what §3 concludes. The two results
the conclusion actually rests on were in CSVs only: **overall MAE does not
move**, and **`w` sits at 0.32–0.46 between its controls**. The positive-band
regression was drawn but occupied about 6% of a y-axis that `constant` and
`xgboost` stretch to ±0.4, so it was not legible either.

`s25a_relocation.png` was added for exactly the three discriminators this run
pre-registered, and `s25a_dose_response.png` gained a second row rescaled to
the TFMs so the positive-band regression can be seen. `tests/test_s25a_report.py`
now pins both figures' inputs against the committed tables.

**No number, table or claim in this log changed** — this added pictures of
numbers that were already here, and two tests so they cannot drift from them.
Recorded rather than quietly fixed because the failure mode is a known one in
this project: the S2.4b curve figure was described wrongly for the same
reason, and a figure that disagrees with its own log is worse than no figure.
