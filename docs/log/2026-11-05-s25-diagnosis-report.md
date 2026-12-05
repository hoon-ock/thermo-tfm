# S2.5 — Stage 2 diagnosis report (RQ1)

**The paper-direction decision belongs to the user.** This report supplies the
evidence, states where it points in two directions at once, prices the options
and names a recommendation; it does not make the call.

Reproduce with `python experiments/archive/s25_report.py` (~40 s, no model calls).
Tables: `reports/tables/s25_*.csv` and `s25.md`. Figures:
`reports/figures/s25_failure_fingerprint.png`, `s25_deviation_bias.png`.
Everything here reads saved results and already-committed tables; nothing in
this step ran a model.

---

## 1. The question Stage 2 was built to answer

RQ1 has two clauses. *Do general-prior TFMs respect thermodynamic constraints
on real activity-coefficient/VLE data?* S2.4 and S2.4b answered that.
*Do different architectures fail in different ways?* That is this report, and
it needed one thing the benchmark did not produce: a statistic that separates a
model being **wrong** from a model being **biased**, which MAE cannot do.

S2.4b also handed forward a hypothesis in so many words — with held-out
measurements overlaid, every TFM tracked positive-deviation systems and got
negative-deviation systems wrong, sign included, and the proposed reason was
that "they shrink toward the positive-deviation behaviour that dominates the
data. **Worth testing properly in S2.5.**" It is tested below. The phenomenon
replicates. The proposed mechanism does not survive.

---

## 2. Scope, restated rather than rediscovered

### 2.1 Methods that are absent by decision

**GP** is absent (user, 2026-11-03): 114 s/system, 57 h against 12 h for
everything else (`reports/tables/s23_cost.csv`). **`nrtl_fit`** is absent as a
category error — it fits a parametric model to the target system's own points,
which is not a cross-system method. Six methods plus the `constant` control
carry the comparison. Deferred wrappers — Mitra, TabFM, **HANNA**, GH-GNN,
SPT-NRTL, matrix completion — were never run and matter to the options in §8.

### 2.2 Where RQ1 can be asked at all — undefined is not passed

From `s25_rq1_coverage.csv`:

| constraint | D2 | D1 | D3 |
|---|---|---|---|
| `accuracy` | measured (50/6416) | measured (50/956) | measured (50/8881) |
| `calibration` | measured (50/6416) | measured (50/956) | measured (50/8881) |
| `shrinkage_fidelity` | measured (50/6416) | measured (50/956) | measured (50/8881) |
| `deviation_class_bias` | measured (50/6416) | measured (50/956) | measured (50/8881) |
| `pure_component_limits` | **undefined** | measured (40/956) | **undefined** |
| `gibbs_duhem` | **undefined** | measured (40/956) | **undefined** |
| `curve_shape_oscillation` | **undefined** | measured (40/956) | **undefined** |
| `component_order_symmetry` | **undefined** | measured (40/956) | **not measured** |

**A metric that is undefined on a dataset is not a metric that dataset passed.**
D2 sits at `x1 = 0` and 96.8% of D3 does, so the four composition-axis
constraints have no definition there. Every thermodynamic-consistency claim in
Stage 2 rests on **40 of D1's 956 eligible systems** — the two columns above
are adjacent precisely so that ratio cannot be read past.

### 2.3 The sample the consistency numbers describe

Those 40 are a cluster sample: `scored[:40]` in `system_id` order, so systems
sharing component 1 are adjacent. They cover 8/8/12 chemical families against
15/14/14 for the 56 the cap dropped, at comparable median non-ideality
(`s24b_sample_coverage.csv`) — narrower chemistry, not easier chemistry. The
user decided on 2026-11-04 not to re-run at 96 systems.

### 2.4 Three partition confounds, carried by decision

The three S2.4 sweeps ran 2026-11-04 00:11–06:30. Commit `519d59a` ("fix a
partition confound") landed at 14:49, **after** them; the UNIFAC re-run (14:52)
and all three S2.4b consistency runs (17:14+) landed after it. The sweeps were
never re-run. From `s25_overlap_audit.csv`:

| confound | measured | consequence |
|---|---|---|
| `pair_k0` vs `pair_k5` hold out different systems | 0–1 shared of 50, every dataset | the k-effect is confounded with a sample change; `constant` is the control |
| **UNIFAC is scored on a near-disjoint sample from the TFMs** | **0 of 50 on D2** (all seeds), 2–4 of 50 on D1, 0 of 50 on D3 | **every UNIFAC-vs-TFM cell in S2.4 and here is cross-sample** |
| S2.4b consistency systems ∩ S2.4 query systems | 1–3 per seed | a per-system consistency-vs-accuracy correlation is not computable (§7) |

The middle row was not previously documented; a dated note has been added to
the S2.4 log. **No committed number changes** — what changes is what may be
compared with what. Every table here carries `sample_matched`, and
`bias_over_constant` is left empty for UNIFAC rather than computed against a
floor from a population UNIFAC was not scored on.

---

## 3. The per-architecture failure-mode ledger

From `s25_failure_fingerprint.csv` and `s25_architecture_separation.csv`.
`separated` means a gap exceeding twice the pooled seed std over three seeds;
**an unseparated pair is not a tie, it is an ordering this run cannot
establish.**

| architecture | signature failure | what it passes | separated from | where |
|---|---|---|---|---|
| `tabpfn` (prior-fitted transformer) | **curve shape: 0.00 of curves inside the attainable band**, oscillation 13.5; worst GD residual of the four (0.204); 21 rows ruling the truth out | pure-component limits (5.7e-03), order symmetry, coverage 0.88 | `tabicl`, `tabdpt`, `unifac` on shape — **not** from `causilo` (1.2σ) or `xgboost` (both 0.00) | `s25_failure_fingerprint.csv` |
| `tabicl` (column-then-row) | GD residual 1.5e-01, ~10⁴ above a parametric model; within-band slope 0.03 on D1's negative band | **best curve shape, 0.69 of curves inside the band**; limits; symmetry; coverage 0.90 | `tabpfn`, `xgboost`, `causilo` on shape — **not** from `tabdpt` (0.26σ) or even `unifac` (1.8σ) | same |
| `tabdpt` (architecture `unverified`) | GD residual 1.8e-01; **22 rows ruling the truth out**, the most of any method; worst D1 negative-band coverage (0.72) | curve shape 0.64; limits; symmetry; best D1 MAE of the TFMs (0.148) | `tabpfn`, `xgboost`, `causilo`, `unifac` on shape — **not** from `tabicl` | same |
| `causilo` (column-then-row) | **curve shape 0.11**, far below its architectural twin `tabicl`'s 0.69; GD 1.4e-01 | best GD of the four; limits; symmetry; coverage 0.91, the best of the TFMs | `tabicl`, `tabdpt`, `unifac` — **not** from `tabpfn` or `xgboost` | same |
| `xgboost` (gradient-boosted trees) | **worst on every axis**: shape 0.00, GD 5.4e-01, limits 1.1e-01, slope 0.19; the only method Framing B made *worse* (2.36×) | coverage 0.90, which it buys with wide intervals | everything except `tabpfn` on shape | same |
| `unifac` (parametric) | D3 chemistry: serves 1 of 50 query systems | **everything, for free** — shape 1.00, GD 1.7e-05, limits 5.8e-05 | — (and **cross-sample**, §2.4) | same |

The headline of the whole ledger: **on curve shape the architectures split into
two groups — {`tabicl`, `tabdpt`} at 0.69 and 0.64, and {`tabpfn`, `xgboost`} at
0.00 — and within each group nothing is separated.** `causilo` sits between and
is separated from the top group but not from the bottom. Ten of fifteen pairs
separate on shape, twelve of fifteen on GD residual, but only **five of fifteen**
on negative-band bias and five of fifteen on shrinkage slope. Any per-architecture
ranking on the latter two is not supported by three seeds.

### 3.1 Curve shape · **split, and the split is not subtle**

Against the analytic ceiling of 2.66 (≈8,900 random NRTL/Wilson/UNIQUAC
systems), pass rates run `unifac` 1.00, `tabicl` 0.69 ± 0.24, `tabdpt`
0.64 ± 0.10, `causilo` 0.11 ± 0.13, `tabpfn` 0.00, `xgboost` 0.00. That
`causilo` and `tabicl` — which the plan records as sharing a column-then-row
design — sit at 0.11 and 0.69 is the strongest evidence in Stage 2 that these
failures are properties of trained models, not of architecture families. It is
also a caution against the label: `s25_failure_fingerprint.csv` carries
`architecture_source` for exactly this reason, and `tabdpt`'s family is
recorded as `unverified` rather than guessed.

### 3.2 Gibbs–Duhem · **universal failure, ~10⁴ from a parametric model**

TFMs 1.40e-01 to 2.04e-01 against UNIFAC's 1.68e-05 and `constant`'s 3.0e-14.
No TFM is close, Framing B improved it without rescuing it, and the one method
that satisfies it trivially does so by predicting a flat line. **No consistency
column may be read on its own.**

### 3.3 Pure-component limits · **passed, and `constant` shows why that is cheap**

TFMs 5.5e-03 to 7.0e-03, `xgboost` 1.1e-01, `constant` 2.1e-01. A real pass,
and the one axis in §4.4 that survives the normalisation control. Note the
inversion against §3.2: `constant` wins Gibbs–Duhem by 10¹³ and loses
pure-component limits by 40×. A single consistency column can always be bought.

### 3.4 Component-order symmetry · **passed, and never measured before now**

RQ1 names four constraints and this project had **no committed number** for
this one. `tables.ordering_gap_table` returns empty on Framing B because there
are zero swapped query rows. The well-posed check is the paired dense grid's
two pure-component anchors, which come from two independent model calls — the
swapped twin is fitted separately and queried at `1 − x1` — and both must
vanish. From `s25_order_symmetry.csv`, the signed asymmetry is 8.7e-05
(`causilo`), 8.4e-04 (`tabicl`), 8.5e-04 (`tabpfn`), −2.0e-04 (`tabdpt`),
against each model's own limit violation of ~5e-03. **The two orderings agree
with each other roughly an order of magnitude better than either agrees with
physics**, and for `tabicl` the seed std (1.2e-03) exceeds the mean. No model
treats `x1` as privileged. This passes.

### 3.5 Calibration · **passed out of the box, with two qualifications**

90% coverage on D1 `pair_k0`: `causilo` 0.91, `tabicl` 0.90, `tabpfn` 0.88,
`tabdpt` 0.88 — all inside Stage 1's pre-registered G4 band of 0.80–0.95,
with no thermodynamic pretraining. The qualifications are that `tabdpt` and
`tabpfn` rule the truth out on 22 and 21 D2 family-holdout rows, and §4.2
below: the coverage that passes pooled **fails on the band where the models are
wrong**.

### 3.6 Fidelity to the signal · **failed on D1 at k = 0, cured by five measurements**

D1 `pair_k0` parity slopes are 0.50–0.56 for the TFMs against UNIFAC's 0.82;
at `pair_k5` they recover to 0.95–0.99. The models shrink toward the mean, and
five target measurements undo it.

---

## 4. The measurement S2.4b handed forward

### 4.1 What the hypothesis predicted, and what would have refuted it

If models shrink toward the dominant positive-deviation behaviour, then the
mean signed residual `pred − truth` should be large and **positive** on
negative-deviation systems and near zero on positive ones. A null result —
comparable bias in both bands, or error that is scatter rather than offset —
would have refuted it. MAE cannot make this call; a signed mean can. Bands come
from D1's committed `deviation` label, never re-derived here.

### 4.2 The result on D1 · **confirmed, and sharper than the hypothesis**

From `s25_deviation_bias.csv`, D1 `xsys_pair_k0`, mean ± std over 3 seeds:

| method | band | bias | bias/mae | bias/constant | within-band slope | sign-error rate | coverage 90 |
|---|---|---|---|---|---|---|---|
| `tabpfn` | negative | **+0.227 ± 0.108** | 0.79 | 0.51 | 0.14 | **0.58** | 0.70 |
| `tabicl` | negative | **+0.218 ± 0.088** | 0.82 | 0.49 | 0.03 | 0.47 | 0.77 |
| `causilo` | negative | **+0.224 ± 0.094** | 0.82 | 0.51 | −0.04 | 0.58 | 0.80 |
| `tabdpt` | negative | **+0.196 ± 0.078** | 0.75 | 0.45 | 0.21 | 0.39 | 0.72 |
| `xgboost` | negative | +0.413 ± 0.088 | 0.98 | 0.94 | −0.12 | 0.93 | 0.55 |
| `constant` | negative | +0.437 ± 0.093 | 0.98 | 1.00 | −0.00 | 0.95 | 0.83 |
| `tabpfn` | positive | −0.012 ± 0.021 | 0.15 | 0.26 | 0.54 | 0.06 | 0.91 |
| `tabicl` | positive | +0.009 ± 0.024 | 0.09 | 0.05 | 0.55 | 0.07 | 0.91 |

Four things, in order of how much they add:

1. **`bias/mae` is 0.75–0.82 on the negative band and 0.09–0.16 on the positive
   one.** On negative-deviation systems the error *is* the bias. This is not
   noise.
2. **The within-band slope is ≈ 0** (−0.04 to 0.21, against 0.53–0.57 on the
   positive band). Inside the negative band the TFMs track essentially none of
   the variation — a stronger statement than any bias number, and one no
   pooled parity plot shows.
3. **The sign is wrong on 39–58% of testable rows**, against 6–7% on the
   positive band. The S2.4b curves said "wrong, sign included"; this is that
   claim as a number.
4. **Coverage falls to 0.70–0.80 on the band where the models are wrong**, from
   0.90–0.91 on the positive band. `tabpfn` 0.70 and `tabdpt` 0.72 are *outside*
   the G4 band. The pooled calibration pass in §3.5 is partly an average over a
   band the models handle and a band they do not.

The TFMs sit at roughly half the `constant` floor (`bias/constant` 0.45–0.51),
i.e. they recover about half the negative-deviation offset. **Internal
validation**: that ratio should land near `1 − slope` from the independently
computed `s24_shrinkage.csv`, and it does — 0.506/0.448/0.492/0.511 against
0.502/0.442/0.470/0.493 for `causilo`/`tabdpt`/`tabicl`/`tabpfn`. Two
separately-written artifacts agree to ~0.02.

**Power, stated plainly.** The D1 negative band is **4, 7 and 8 held-out
systems** across the three seeds (95/184/169 rows); `n_systems_min` is printed
in `s25.md`'s headline table rather than a footnote. The bias is 2–3× its own
seed-to-seed std, it survives widening the band cut from 0.05 to 0.10
(`tests/test_s25_report.py`), it replicates on D2 and D3 under a *different*
band definition (§4.3), and it appears again on the consistency axis (§4.4).
**Those replications, not the n, are why this is reported as a finding.** What
is *not* established at this n is any ordering among the four TFMs: only 5 of
15 pairs separate on this axis.

### 4.3 The same asymmetry on D2 and D3 — and the mechanism it refutes

Every TFM is positively biased on the negative band of all three datasets:
D2 +0.162 to +0.210, D1 +0.196 to +0.227, D3 +0.064 to +0.094. The direction
replicates. The *severity* does not, and that is the interesting part:

| dataset | TFM bias/constant, negative band | within-band slope | sign-error rate | positive-band mean truth |
|---|---|---|---|---|
| D2 | 0.087–0.113 | 0.56–0.69 | 0.20–0.22 | +1.744 |
| **D1** | **0.448–0.511** | **−0.04–0.21** | **0.39–0.58** | **+0.286** |
| D3 | 0.033–0.048 | 0.56–0.80 | 0.05–0.10 | +2.030 |

On D2 and D3 the TFMs remove ~90–97% of the negative-deviation offset and track
the within-band variation. **Only on D1 does the failure bite.**

This **refutes the proposed mechanism in its stated form.** All three datasets
are positive-dominated — by system count on `pair_k0`, D2 is 37 positive to 11
negative, D1 is 37 to 6, D3 is 40 to 9 — so if prevalence of positive-deviation
behaviour were sufficient, D2 and D3 would fail too. They do not.

Simple signal size does not rescue it either: on the negative band D1 has the
*largest* ratio of mean truth to the `constant` floor (0.224/0.446 = 0.50,
against D2's 0.19 and D3's 0.32), so D1's negative systems are the *least*
buried of the three, and still the worst served.

What distinguishes D1 is recorded as a **hypothesis, not a result**: it is the
only dataset with a composition axis, so its target varies within a system from
≈ 0 near `x1 → 1` to its extreme at infinite dilution, and its two bands sit
close together (+0.286 against −0.224) rather than far apart (+1.744 against
−0.358 on D2). Resolving the sign of a small quantity that changes along `x1` is
a different task from placing one large number per system. **Untested.**
Option E in §8 is the experiment that would settle it.

### 4.4 On the consistency axis, and the normalisation that nearly fooled it

From `s25_consistency_by_deviation.csv`, D1. On `gd_residual_norm` the negative
band looks 2–3× worse than the positive one for every TFM — `tabpfn` 0.417
against 0.165, `tabicl` 0.413 against 0.129. **That gap is largely the
denominator.** On the un-normalised `gd_residual` the same comparison is 0.198
against 0.136 and 0.217 against 0.125: the normaliser divides by a curve's
peak-to-peak span, and negative-deviation systems have small spans. Reporting
only the normalised column would have reproduced, in a new place, the exact S2.1
bug CLAUDE.md names — which is why both columns are in the table.

The axis that survives the control is `pure_limit_max`, which has no span
denominator: `tabpfn` 3.0e-02 on the negative band against 6.9e-03 on the
positive, `tabicl` 1.7e-02 against 7.6e-03. **Negative-deviation systems are
genuinely harder to anchor at the pure-component limits, by 2–4×.** That is the
defensible consistency half of the deviation finding, and it is smaller than the
normalised column first suggested.

### 4.5 Five measurements cure it, with the sample control

D1 negative band, `pair_k0` → `pair_k5`: TFM bias +0.196…+0.227 → **−0.003 to
+0.007**, within-band slope 0.03–0.21 → **0.76–0.88**, sign-error rate
0.39–0.58 → **0.044–0.050**. The cure is essentially complete.

It must be read against the control, because `pair_k0` and `pair_k5` hold out
different systems (§2.4). `constant` ignores `k`, so its own movement is the
pure sample effect: **+0.437 → +0.380, a ratio of 0.87**, with its slope still
0 and its sign-error rate still 0.94. `xgboost`, which has a context it cannot
learn from in-context, moves 0.413 → 0.327. The sample change accounts for
about 13%; the TFMs move by 97–100%. **This is in-context learning doing the
work, not the sample.**

---

## 5. Confounds that bound the result

These are not caveats added for form. Each materially limits what the numbers
can be claimed to show.

* **UNIFAC is not predicting blind on D2 or D1.** Its Dortmund parameters were
  regressed on data that includes these systems. Where it wins, that is part of
  the reason.
* **UNIFAC is also not on the same sample** (§2.4): 0 of 50 shared query
  systems on D2, 2–4 on D1. Every UNIFAC-vs-TFM number in Stage 2 is
  cross-sample and is flagged `sample_matched = False`.
* **UNIFAC serves 1 of 50 D3 query systems**, so "TFMs beat UNIFAC on unseen
  chemistry" barely exists as a comparison there.
* **`toy_real` ⊂ D1**, so no D1 result independently replicates a Stage 1
  number.
* **Consistency rests on 40 of 956 systems**, a cluster sample (§2.3).
* **Three seeds.** Enough to separate 10 of 15 pairs on curve shape; not enough
  for 10 of the 15 on negative-band bias.
* **The D2/D3 bands are a different quantity** from D1's — ln γ at infinite
  dilution, not composition-averaged `GE/RT`. They are a directional control,
  not a replication, and `s25_rq1_coverage.csv` says so in its own row.
* **The Framing A→B comparison changes three things at once** (features,
  context, system set) and remains not a clean ablation.
* **`n_context = 1000`** is a cap chosen because TabPFN warns above it on CPU,
  not an optimum.

---

## 6. What is established, and what is not

**Established.**

* Frozen general-prior TFMs **violate Gibbs–Duhem by ~10⁴** relative to a
  parametric model, on every architecture tested, in the framing most
  favourable to them.
* They **pass pure-component limits and component-order symmetry**, the latter
  measured here for the first time in this project.
* They are **roughly calibrated out of the box** (0.88–0.91 against 0.90) —
  but not on the band where they are wrong, where coverage falls to 0.70–0.80.
* **Architectures fail differently, and the split is large**: 0.69 and 0.64 of
  curves inside the attainable band against 0.00 and 0.00, same data, same
  context. Two models sharing a published design (`tabicl`, `causilo`) land at
  0.69 and 0.11, so this is a property of trained models rather than of
  architecture families.
* **A deviation-class failure on D1**: positive bias of about half the
  predict-the-mean floor on negative-deviation systems, within-band slope ≈ 0,
  sign wrong on 39–58% of rows, confirmed by an independent cross-check against
  `s24_shrinkage.csv`.
* **Five in-context measurements remove it**, with the sample effect controlled.

**Not established.**

* **Any ordering among the four TFMs on negative-band bias or shrinkage slope**
  (5 of 15 pairs separated), or between `tabicl` and `tabdpt` on curve shape
  (0.26σ), or between `causilo` and `tabpfn` (1.2σ).
* **Why D1 and not D2/D3.** Prevalence of positive-deviation systems is
  refuted as a sufficient explanation; the composition-axis candidate is
  untested.
* **Whether consistency violations predict accuracy per system** — not
  computable here (§7).
* **Anything about a thermodynamic prior.** There is no Tier 2 arm in Stage 2.
  This report shows the problem; it does not show the remedy.

---

## 7. What this report could not measure, and why

A per-system correlation between a model's consistency violation and its error
on that system is the natural next question, and it is **not computable from
saved results**. The S2.4b consistency sweep and the S2.4 accuracy sweep sit on
either side of the `519d59a` partition fix, so they share **1, 2 and 3 systems
across the three seeds** (`s25_overlap_audit.csv`, `consistency_vs_query_set`),
against 40 and 50 in the two sets. The saved-curve fallback covers 8 systems per
seed. Pooling seed A's consistency against seed B's accuracy to reach a usable n
would break the per-seed-then-across-seeds invariant that CLAUDE.md names three
past bugs for, so it is not done. `s25_architecture_separation.csv` gives the
method-level comparison instead, without pretending to a coefficient.

Closing this costs one paired D1 run (Option D).

---

## 8. Options

### The tension the evidence creates

The plan's branch rule is: *large consistency violations → Stage 3 as planned;
frozen TFMs already pass most checks → consider an evaluation/benchmark paper.*
**The evidence satisfies both antecedents, so the rule does not decide.**

Toward Stage 3: Gibbs–Duhem is violated by about four orders of magnitude by
every architecture, Framing B improves it without rescuing it, and the
deviation-class failure in §4 is exactly the kind of error a thermodynamic
prior is meant to fix.

Toward the benchmark reading: two of four put roughly two thirds of their
curves inside the physically attainable band, pure-component limits and
component-order symmetry pass, calibration lands inside the pre-registered G4
band with no domain pretraining, and five target measurements restore full
fidelity. This is not a set of models that fails every check.

And the thing neither branch anticipated: **the spread between architectures is
larger than the gap between some of them and the parametric baseline** — 0.69
and 0.64 against 0.00 and 0.00 on the same metric, and `tabicl` is not even
separated from UNIFAC on it (1.8σ). The plan's own risk row calls the
evaluation pivot "still useful because of the architecture comparison"; the
measurement says the architecture comparison is the strongest novel thing
Stage 2 produced. That is an asset to either paper, so it does not by itself
choose.

### The options

| option | cost | what it would settle |
|---|---|---|
| **A. Proceed to Stage 3 as planned** (S3.1 → S3.2 → S3.4) | the remaining plan; S3.1 is the gate and its cost is unknown until pretraining access is confirmed | **RQ2 at scale** — whether a thermodynamic prior fixes the Gibbs–Duhem violation and the deviation-class bias. The remedy still has a target. Risk: S3.1 may fail for three of four architectures, and the Stage 1 fallback cannot consume 42 descriptor columns without S3.2 first. |
| **B. Full multi-model benchmark paper** | priced by its baselines, not its analysis: **HANNA** is a "Required baseline" in the plan, plus GH-GNN, SPT-NRTL, Mitra (own `autogluon` env), TabFM, matrix completion. Engineering estimate, not measured | **Whether frozen TFMs are competitive with purpose-built thermodynamic ML.** A benchmark paper omitting HANNA is not defensible, so this option is priced by its baselines. Would also want Option D's measurements. |
| **C. Short diagnosis paper on what exists** | ~1–2 weeks writing, no new runs | **Nothing new.** Banks the architecture fingerprint and the deviation-class finding as the thermodynamics-specific counterpart to Tenachi et al., which the plan notes "stops at a general diagnosis". Does not foreclose A. |
| **D. Close the two measurement gaps, then re-decide** | one paired D1 run at all 96 systems on current code (`s24b.md` prices 96 systems at ~82 min/seed against the 34 run); ~5–7 h estimate, config only | **(i)** does consistency predict accuracy per system (now 1–3 overlapping systems); **(ii)** is the `tabicl`/`tabdpt` ordering real (0.26σ now). Also removes the 40-of-96 cluster sample and the UNIFAC cross-sample confound. Both A and B want these. |
| **E. Test the deviation-class mechanism** | one D1 `pair_k0` run with a deviation-balanced cross-system context (D1 is 684/152/120 positive/near-ideal/negative) plus a separately-named stratified sampler so main results stay comparable; ~1 h model + ~2 h code, estimates | **Whether the §4 failure is a data-prevalence effect or a model effect.** §4.3 already refutes prevalence as *sufficient*; this tests whether it is even *necessary*. If balancing removes the bias, Stage 3's prior has a smaller job than it looks; if it survives, the prior is the right remedy. Highest information per hour available. |
| **F. Record the direction as undecided and stop Stage 2** | — | Nothing. Listed for completeness, as S1.7 listed its null option. |

### My recommendation

**E, then A** — with C as the fallback if S3.1 fails.

Run **E first** because it is ~3 h and it changes what Stage 3 is for. §4.3
established that the obvious mechanism is wrong; E is the cheapest experiment
that distinguishes "the context is unbalanced" from "the model cannot represent
this", and those two answers imply different priors. Doing Stage 3 without it
risks building a remedy for a problem that a stratified context would have
fixed.

Then **A**, because the evidence for the remedy having a target is strong and
specific: Gibbs–Duhem fails universally by 10⁴, and the deviation-class failure
is a concrete, now-quantified thing a thermodynamic prior should repair.

**D is worth deferring, not skipping.** Its two questions are real, but neither
blocks Stage 3, and its cost is ~2× E's for an answer that refines a caveat
rather than redirecting the work.

**Against B, for now.** Its cost is dominated by baselines nobody has run, and
HANNA is non-negotiable for it. It also spends the architecture comparison —
the strongest Stage 2 result — on a paper that cannot say whether the failures
are fixable. If S3.1 fails for most architectures, B and C become the live
options and the Stage 2 material is still there.

> **Option E taken, then A (user, 2026-11-05).**
>
> Recorded here because the branch rule in the plan did not decide it: both of
> its antecedents hold (§8), so this is a judgement on top of the evidence
> rather than a reading of it.
>
> **E becomes its own step, `S2.5a`, with its own log** — the pattern `s17a`–
> `s17d` established, and what later let the S1.7 options table be annotated
> with a result. It is the first experiment in Stage 2 to run a model since
> S2.4b, and it needs a stratified context sampler under its own name so the
> main results stay comparable.
>
> **What E can return, and what each answer means.** If a deviation-balanced
> context removes the D1 negative-band bias, the failure is a property of the
> context distribution and Stage 3's prior has a smaller job than §4 suggests —
> and the finding becomes a statement about how to *use* a frozen TFM. If the
> bias survives balancing, the failure is in the model, the prior is the right
> remedy, and A proceeds with a sharper target. **Both answers are publishable
> and both are useful; that is why it is worth 3 h before committing to Stage 3.**
>
> A third outcome is possible and must not be explained away: balancing could
> make it *worse*, by shrinking the context's effective sample. If so, record
> it as the measurement it is.
>
> **D is deferred, not dropped.** Its two questions stay open and are carried
> on the Stage 2 entry; neither blocks Stage 3. **B and F are declined for now**
> — B's cost is dominated by baselines nobody has run, and if S3.1 fails for
> most architectures, B and C become live again with this report's material
> intact.

### A note on these recommendations

This project has now had four causal explanations reach a committed artifact
and turn out wrong or mis-stated: the `nrtl_fit` small-k diagnosis, the Wilson
prior-coverage hypothesis, UNIFAC's D2/D3 coverage attributed to missing groups
rather than an aromatic-SMILES lookup bug, and the S2.4b curve-figure zigzag
described as oscillation. §4.3 of this report makes five, by refuting the
mechanism S2.4b proposed for its own observation.

So §4 is stated as **a measurement with four independent replications**, and
its mechanism as **untested**, with Option E naming the experiment that would
settle it. The pattern is consistent enough by now to be the lesson rather than
modesty: in this project the measurement survives and the story about it does
not.

---

## 9. Where everything is

| what | where |
|---|---|
| Deviation-class bias, 3 datasets × 4 tasks × 3 bands | `reports/tables/s25_deviation_bias.csv` |
| Consistency by band, normalised **and** un-normalised | `reports/tables/s25_consistency_by_deviation.csv` |
| Component-order symmetry | `reports/tables/s25_order_symmetry.csv` |
| Where RQ1 is defined at all | `reports/tables/s25_rq1_coverage.csv` |
| Per-architecture fingerprint (a view over S2.4/S2.4b) | `reports/tables/s25_failure_fingerprint.csv` |
| What three seeds separate | `reports/tables/s25_architecture_separation.csv` |
| The three partition confounds | `reports/tables/s25_overlap_audit.csv` |
| Narrative tables | `reports/tables/s25.md` |
| Figures | `reports/figures/s25_failure_fingerprint.png`, `s25_deviation_bias.png` |
| Script (reads saved results only) | `experiments/archive/s25_report.py` |
| Tests | `tests/test_s25_report.py` (15) |
| Accuracy and calibration | `docs/log/2026-11-04-s24-benchmark.md` |
| Consistency | `docs/log/2026-11-04-s24b-consistency.md` |

**Status: S2.5 complete.** Evidence above; direction decision recorded in §8
(Option E then A, user, 2026-11-05). The next step is `S2.5a`, which tests the
deviation-class mechanism; Stage 3 follows it.
