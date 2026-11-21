# S3.6d — the coupling as its own evaluation, and the two quantities beside the pressure

**Date**: 2026-11-18
**Scripts**: `experiments/report_gibbs_duhem.py` (new), `experiments/report_vle.py` (extended)
**Tables**: `reports/tables/gibbs_duhem/*.csv`, `reports/tables/pxy/pxy_vle_d2_k_ladder.csv`
**Figures**: `reports/figures/gibbs_duhem/gibbs_duhem_{demo,eval,area,link}_d2_spread.png`,
`reports/figures/pxy/pxy_vle_d2_k.png`
**Tests**: `tests/test_report_gibbs_duhem.py` (new, 24), additions to
`tests/test_consistency.py` (7) and `tests/test_report_vle.py` (3).

**Coverage: all 27 dense-grid cells, three seeds** — base pass plus both S3.4
checkpoints at k = 0/2/5 (`gibbs_duhem_cells.csv`). `results/eval/` was rsynced
from Swan mid-step; the first pass of this step ran on 3 of 27 cells and every
number below is the three-seed version. **S3.6c's pressure numbers reproduce
bit-for-bit** after the extension — all 115 rows of `report_vle.csv`
within 5.3e-15 of the committed values — so the new columns were added without
moving anything.

---

## 1. Why this step exists

Three gaps, named in the order they matter.

**The consistency verdict had no scale of its own.** Every consistency number
this project has published is a ratio — the frozen TFMs at 12,122× UNIFAC's
Gibbs–Duhem residual — and S3.6c showed that denominator is a discretisation
floor. The ratio is arithmetically correct and tells a reader nothing about
whether a curve is usable.

**The Gibbs–Duhem evidence was a demonstration.** F1 draws three mixtures;
`s36b_ladder.csv` reports medians. Neither answers *how often* and *how
spread*.

**Two of the three quantities a VLE table reports had never been computed.**
S3.6c produced a pressure. The vapour composition was drawn in the P–x–y demos
and never scored; the relative volatility — the quantity that decides whether a
separation is feasible — did not exist.

---

## 2. The area test, and the pass band it brings

For an isothermal binary, `G^E/RT = x₁ ln γ₁ + x₂ ln γ₂` vanishes at both pure
ends and differentiates to `ln(γ₁/γ₂)`, so

    ∫₀¹ ln(γ₁/γ₂) dx₁ = 0

**One scalar that bundles Gibbs–Duhem and both pure-component limits**, reported
as `D = 100·|net area| / |gross area|` — a percentage of the curve's **own**
area, with no reference method in the denominator. The applied-thermodynamics
literature accepts a set at `D ≤ 2`. This is the second metric in the project
with a threshold nobody here chose; the first is `smoothness`'s 2.66 oscillation
ceiling.

`consistency.area_test`, wired into `consistency_metrics`, so every future run
carries it.

### 2.1 The integral is closed onto [0, 1], and that is not cosmetic

The model grid runs 0.005–0.995. On **exact** analytic NRTL, Wilson and UNIQUAC
curves the truncated statistic has median **0.399%** and reaches **5.21%** —
past the literature's own limit, from arithmetic alone, because a near-ideal
pair has little area in the denominator. Extending the integrand linearly to
both pure ends (it is finite there: `ln γ₁^∞` and `−ln γ₂^∞`) drops the same
curves to median **0.0008%**, worst **0.019%** — a hundredfold below the limit.
`gibbs_duhem_area_floor.csv`, 300 systems, regenerated deterministically.

Both forms are reported per system (`area_test_D_pct`,
`area_test_D_pct_grid`), so the size of the correction stays visible.

### 2.2 What it is blind to, asserted rather than noted

A perturbation symmetric about the true curve integrates away: adding
`0.05 sin(8πx)` to an exact `ln γ₂` *lowers* `D`. The area test grades the
coupling, not the shape, and `slope_oscillation` is the metric that sees the
difference. A test asserts both halves.

### 2.3 It is not fooled by a collapsed prediction

Three of the five consistency metrics are satisfied exactly by a flat curve —
the trap S3.3 fell into, where two collapsed arms held the best Gibbs–Duhem
residual in the table. The area test does the opposite: `constant` scores
**D = 100%** at k = 2 and k = 5, and at k = 0 is **undefined** (zero area both
ways) rather than perfect. `gibbs_duhem_area_ladder.csv`.

---

## 3. The coupling, evaluated over every mixture

`gibbs_duhem_area_ladder.csv`, `gibbs_duhem_distribution.csv`. Median over systems,
mean over three seeds; 40 systems per seed, 108 distinct.

| method | D at k=0 / 2 / 5 (%) | accepted (D ≤ 2%) at k=0 / 2 / 5 |
|---|---|---|
| TabICL | 30.2 / 23.4 / 23.4 | 5.9% / 6.8% / 8.5% |
| TabPFN | 27.7 / 20.1 / 22.1 | 1.7% / 5.1% / 8.5% |
| Causilo | 31.6 / 22.0 / 21.2 | 7.6% / 6.8% / 9.3% |
| TabDPT | 25.6 / 22.7 / 22.3 | 3.4% / 6.8% / 11.0% |
| TabICL (control prior) | 29.2 / 19.2 / 18.4 | 5.1% / 9.3% / 5.0% |
| TabICL (thermo prior) | 29.2 / 23.4 / 19.9 | 5.8% / 7.7% / 8.5% |
| XGBoost | 12.5 / 11.3 / 10.4 | 6.8% / 5.1% / 11.0% |
| **UNIFAC** | **0.001 / 0.001 / 0.001** | **100% / 100% / 100%** |
| `constant` | undefined / 100 / 100 | 0% / 0% / 0% |

**The headline this gives the paper, in units a reviewer already reads.** On
the standard consistency test for VLE, every learned method's own curves are
**rejected on 89 to 98.3% of mixtures**, at every rung — while the same curves
at k = 5 give a bubble point six times better than practice (§5). That is
S3.6c's decoupling stated without a ratio.

**Measurements do not repair it.** `D` falls for every learned method over the
ladder — TabICL 30.2 → 23.4, Causilo 31.6 → 21.2 — and acceptance rises from
1.7–7.6% to 5.0–11.0%, but the seed stds on `D` are 0.6–8.9 points, so most of
that movement does not clear its own scatter. Direction agrees with S3.6b's
integral mismatch, which improved ~10% over the same ladder.

**The thermodynamic prior does not help here either.** `tabicl_thermo` and
`tabicl_general` are indistinguishable at k = 0 (29.19 vs 29.17) and the
control is *ahead* at k = 5 (18.4 vs 19.9) — one more axis on which S3.4's
negative result holds, now on the metric the prior was supposed to supply.

**XGBoost is the odd one and the reason is legible.** It has the *worst*
derivative residual of any learned method (`gd_residual_norm` median 0.576
against the TFMs' 0.138–0.217) and the *best* area test of them (12.5%). Its
curves are step functions: the steps wreck the derivative and cancel in the net
integral. Two metrics, two different things — the same lesson S3.6b drew from
TabDPT and S2.6 from the GP. (`gibbs_duhem_distribution.csv`)

---

## 4. Does the violation predict anything? — with its control

`gibbs_duhem_link.csv`, `gibbs_duhem_link_d2_spread.png`. Per mixture, within one
rung, joining the coupling metric to S3.6c's committed per-system bubble-point
error. Ranges are over the four frozen TFMs. **Base pass only**: the two S3.4
checkpoints score their pressure under their own run families, and joining
across families would pair a coupling metric with a bubble point computed on a
different context pool.

| | raw ρ | ρ with the model's own ln γ error regressed out |
|---|---|---|
| area test `D` — k = 0 / 2 / 5 | +0.12…+0.21 / −0.22…−0.11 / −0.30…−0.21 | −0.16…−0.02 / −0.14…+0.00 / −0.23…−0.07 |
| integral mismatch — k = 0 / 2 / 5 | +0.29…+0.43 / +0.43…+0.47 / +0.35…+0.42 | −0.09…+0.06 / +0.09…+0.18 / **+0.18…+0.29** |

And the control variable itself: **ln γ accuracy vs pressure error is ρ = +0.73
… +0.85** at every rung. A mixture a model gets wrong, it gets wrong in every
way at once.

**Reading.** The integral mismatch looks like it predicts the pressure error at
ρ ≈ +0.4 until the difficulty is removed, at which point the partial
correlation at k = 0 is **zero within its own spread**. The raw correlation was
carried by how hard the mixture is, not by the coupling — the same shape of
error S3.5 had to retract on RQ4, caught here by its own control before it was
claimed. The area test shows no relation at any rung and changes sign along the
ladder.

**What does survive, and it is a real one at three seeds**: the partial
correlation for the integral mismatch grows monotonically with k, to
**+0.18…+0.29** at k = 5 for all four frozen TFMs. Once the model is accurate,
what is left of the pressure error does start to be the coupling. It is still
small beside the accuracy term, and it is the strongest version of "the
violation costs something" this project has.

---

## 5. Δy₁ and the relative volatility

`pxy_vle_d2_k_ladder.csv`, `pxy_vle_d2_k.png`. Median over systems, mean over
three seeds, k shots excluded from the score.

| | P error (%) | | | Δy₁ (mole fraction) | | | \|Δ ln α₁₂\| | | |
|---|---|---|---|---|---|---|---|---|---|
| k | 0 | 2 | 5 | 0 | 2 | 5 | 0 | 2 | 5 |
| TabICL | 3.53 | 0.95 | 0.55 | 0.0131 | 0.0050 | 0.0028 | 0.109 | 0.037 | 0.023 |
| Causilo | 3.67 | 0.81 | **0.52** | 0.0126 | 0.0049 | **0.0026** | 0.108 | 0.037 | **0.021** |
| TabPFN | 3.35 | 1.16 | 0.52 | 0.0133 | 0.0050 | 0.0029 | 0.111 | 0.036 | 0.022 |
| TabDPT | 3.58 | 1.16 | 0.66 | 0.0141 | 0.0053 | 0.0028 | 0.103 | 0.041 | 0.025 |
| **UNIFAC** | 3.29 | 3.30 | 3.11 | 0.0117 | 0.0123 | 0.0119 | 0.100 | 0.096 | 0.096 |
| XGBoost | 7.55 | 6.76 | 5.78 | 0.0200 | 0.0168 | 0.0162 | 0.157 | 0.133 | 0.132 |

**Why α₁₂ is the one that should have broken.** `ln α₁₂ = ln γ₁ − ln γ₂ +
ln(P₁ˢᵃᵗ/P₂ˢᵃᵗ)`, and the saturation term is identical for prediction and
measurement, so it cancels **exactly**: the third block is the error in the
*difference* of the two coefficients. The pressure is their mole-fraction
weighted **sum**, where a dilute component's error is scaled down before it
arrives. A pair that disagrees with itself should therefore be caught by the
ratio and partly hidden by the sum. A test asserts the cancellation by moving
the Psat path and checking only the pressure moves.

**It did not break, and that is the result.** All three quantities improve
together and every frozen TFM beats UNIFAC on every one at k = 5. Taking
Causilo against UNIFAC at that rung: **6.0×** on pressure, **4.6×** on y₁,
**4.6×** on relative volatility. The expected asymmetry survives only in the
*rate*: TabICL's pressure improves **6.4×** over the ladder and its volatility
**4.7×**. A factor of 1.4 — not an order of magnitude, and smaller than the
seed scatter on several cells.

**So the decoupling is not an artefact of the pressure's weighted sum.** That
was the obvious objection to S3.6c and it is now measured, not argued. The
warning in the narrative stands for *derivatives* — TabDPT's curves falling
apart as k rises — but it does not extend to the volatility, which is an
algebraic combination of the two coefficients and behaves like the pressure.

**Vapour composition in context.** 0.0026–0.0029 at k = 5 is at the level a
VLE correlation is usually judged by; UNIFAC sits at 0.0119 and does not move,
because it cannot read a measurement. That flat row is the control in all three
panels.

---

## 6. The data's own score, and why it needs a control

`gibbs_duhem_measured_summary.csv`, `gibbs_duhem_measured_reference.csv`. The area
test applied to **D2's own measured ln γ** in the same 8 K window the grid was
built in: 95 of 108 systems have the 6 rows it takes to integrate.

- measured `D`: **median 19.0%**, 75th percentile 48.3%, **8.4% accepted**
- **sparse control** — UNIFAC's own dense curve, which *cannot* be inconsistent,
  read at those same measured compositions: **median 0.47%**, max 27.0%,
  **62.1% accepted**
- Herington's thermal term `J` (the data is mostly isobaric): median 3.9%;
  `|D − J| < 10` accepted on 38.9%

**Both halves belong in the same sentence.** A measured set can look
inconsistent because it is, or because fourteen points cannot resolve an
integral two hundred can. The control says the sparse grid alone costs a median
0.47% and still fails the 2% band on 38% of systems — so the band is **not
reliably attainable on a sparse measured set** — while the measured data's 19.0%
is **40× past** what the grid explains. The data is genuinely inconsistent at
that level, and the test cannot be used mixture by mixture against it.

**What this does and does not bound.** It does **not** soften the model verdict
in §3: the models are scored on the *dense* 201-point grid, where the floor is
UNIFAC's 0.001%.

### 6.1 What consistency costs on this data, and who pays it

**The question (user, 2026-11-18): satisfying Gibbs–Duhem does not mean
fitting the measurements, because the measurements do not satisfy it either.**
So a model's accuracy cannot be read against zero. It has to be read against
the best any consistent description of *these* points could do.

That best is computable, and it needs no model run. A Redlich–Kister excess
Gibbs energy, `G^E/RT = x₁x₂ Σ Aᵢ(x₁−x₂)ⁱ`, gives both coefficients as its
partial molar derivatives, and both are **linear in the Aᵢ** — so the best
possible consistent description of a measured pair is one least-squares solve,
and it satisfies Gibbs–Duhem and both pure limits at any order, for any
coefficients. The control removes only the coupling: each curve gets its own
polynomial of the **same degree**, so the constrained model is exactly a
subspace of it and the residual gap can only be non-negative.
(`gibbs_duhem_fit_floor.csv`, `gibbs_duhem_fit_floor_summary.csv`, 83 systems, fitted
**in sample** — generous in the right direction, since a curve fitted to the
answer is the easiest case.)

| RK order | params (coupled / control) | coupled | control | gap |
|---|---|---|---|---|
| 1 | 2 / 6 | 0.0226 | 0.0090 | 0.0141 |
| 2 | 3 / 8 | 0.0192 | 0.0066 | 0.0111 |
| 3 | 4 / 10 | 0.0174 | 0.0055 | 0.0097 |
| 4 | 5 / 12 | **0.0164** | 0.0049 | 0.0097 |
| 6 | 7 / 16 | 0.0136 | 0.0037 | 0.0083 |
| 8 | 9 / 20 | 0.0129 | 0.0033 | 0.0066 |

**D2's measured activity-coefficient pairs are Gibbs–Duhem-inconsistent at
roughly 0.009 in ln γ.** The coupled fit stops improving around 0.013–0.016
however many parameters it is given; drop the coupling alone and the same
polynomials reach 0.003–0.005. The data is smooth and fittable — it is not
*coupled*. And the instrument reads zero when it should: on measurements
generated from an exact Redlich–Kister surface the coupled fit is exact to
1e-16 and the gap closes, which is asserted in the tests.

**Who pays that cost, in units of the same fit** (`gibbs_duhem_accuracy.csv`;
ratio is the method's median ln γ MAE over the floor on the same scored rows):

| | k = 0 | k = 2 | k = 5 | below the floor at k = 5 |
|---|---|---|---|---|
| TabICL | 3.96× | 1.72× | **0.92×** | 53% of mixtures |
| TabPFN | 3.85× | 1.68× | **0.87×** | 54% |
| Causilo | 3.89× | 1.70× | **0.92×** | 53% |
| TabDPT | 4.09× | 1.75× | **0.99×** | 52% |
| TabICL (control prior) | 4.35× | 1.94× | 1.20× | 39% |
| TabICL (thermo prior) | 4.38× | 2.35× | 1.85× | 22% |
| XGBoost | 7.11× | 6.67× | 5.93× | 2% |
| **UNIFAC** | **2.91×** | 2.87× | 2.97× | 1% |

**Three readings, and the first is the one that answers the question.**

1. **At five measurements the released models fit the measurements more
   closely than any Gibbs–Duhem-consistent description of those measurements
   can** — 0.87–0.99× the floor, below it on 52–54% of mixtures. There is only
   one way to do that: by not being one. The trade-off is now an identity
   rather than a complaint, and the comparison is conservative, because the
   floor was fitted *to* the held-out points the model only predicts.
2. **UNIFAC's fit deficit is not the price of consistency.** It sits at
   2.9× the floor at every rung and never improves, so what separates it from
   the floor is model form and parameters, not the constraint. The easy
   defence — "it fits worse because it is constrained" — is measured and
   false.
3. **Being more consistent did not buy anyone a better fit.** XGBoost has the
   lowest `D` of any learned method (10.5%) and the worst fit (5.9× the
   floor); the thermodynamic variant is more consistent than its control at
   k = 5 (19.9 vs 18.4 — within scatter) and 1.5× worse at fitting. Across the
   methods there is no monotone exchange between the two axes.

**And the two coefficients are missed about equally.** Reported separately
because a pair that disagrees with itself could fit one curve and miss the
other; it does not. The gap between MAE(ln γ₁) and MAE(ln γ₂) is 0.005–0.011
for the frozen TFMs at k = 5 against their own MAE of 0.011–0.014, and it
shrinks with k. The largest asymmetry at that rung belongs to **UNIFAC**
(0.031 on a 0.056 error). So the inconsistency is distributed over the
composition axis, not concentrated in one of the two answers — which is what
§2.1's picture already showed: pinned at the ends, out of step in between.

---

## 7. Guards, and the one bug the full set exposed

- **The recomputation is checked against what S3.6b published.** Every
  consistency column is recomputed here from `curves.parquet` rather than read
  from `consistency.parquet`, because the area test did not exist when those
  were written and a table half recomputed and half loaded cannot be checked
  against itself. `gibbs_duhem_recompute_check.csv` over 3,870 rows:
  `gd_integral_mismatch`, `gd_residual_norm` and `slope_oscillation` differ by
  **exactly 0**, `pure_limit_max` by 1.8e-15 — and the script **refuses** on
  anything above `1e-12 + 1e-9·|stored|`.
- **Three defects the full cell set exposed and the three-cell subset hid**,
  all the same shape: a key that is not a key.
  *`per_system` grouped on `(method, k, seed, system_id)`* — but all three
  passes score `constant` and `unifac` on the same systems, so two cells'
  curves landed in one group and `_sorted_unique` averaged them into a curve
  nobody predicted. They are identical here, since neither method reads a
  checkpoint, but "happens to be identical" is not a grouping rule. The key
  now carries the run, and `dedupe_passes` keeps the base pass for the
  aggregates so those two methods are not weighted triple.
  *The verification merged on the same non-unique key*, comparing one cell
  against a different one. *And its tolerance was purely relative*, which is
  meaningless where a flat prediction's residual is floating-point noise:
  3.5e-14 against 1.7e-14 reads as a 100% disagreement about nothing. All
  three are fixed and tested; the absolute tolerance sits nine orders below
  the smallest real value in these columns (UNIFAC's residual at ~2e-5).
  **No published number moved**: the ladder is identical before and after,
  because the rows that were being averaged were copies.
- **The round-trip gate now covers the vapour composition.** `y1` is a ratio of
  one partial pressure to their sum, so a Psat error that cancels in the
  pressure need not cancel in it. Feeding D2's own γ back returns the measured
  `y1` to **2.22e-16** over all 108 systems, and the script refuses to print a
  `y1` or α number if it does not close.
- **The accuracy control excludes the k shots**, reconstructed with S3.6c's own
  `shot_rows`, so the difficulty variable in §4 is not computed on the model's
  own context.
- **The demo mixture is ranked, not chosen** — the median of its rung by
  integral mismatch, with the best and worst in
  `gibbs_duhem_demo_d2_spread_ranks.csv`.
- **Pass rates are computed per seed before averaging**, with a test, so a seed
  holding more systems cannot weight the rate.

---

## 8. The new figure family

`reports/figures/gibbs_duhem/`, sidecars in `reports/tables/gibbs_duhem/`, named
`gibbs_duhem_<kind>_<dataset>_<rule>`:

| kind | what it carries |
|---|---|
| `demo` | one mixture, the model's ln γ₂ against the one Gibbs–Duhem implies from its ln γ₁ — **rung by rung**, so the question is whether measurements close the gap. F1 draws three mixtures at one rung; this is the other axis |
| `eval` | every method's per-system distribution of both Gibbs–Duhem views, median with the 10–90% range |
| `area` | the area test against the literature's band, plus the acceptance rate with the measured data's own rate as a reference line |
| `link` | one marker per mixture: coupling violation against bubble-point error, with the partial correlation printed |
| `fit` | accuracy against consistency, with the floor a Gibbs–Duhem-consistent fit to the *measurements* cannot beat (§6.1) |

In `fit` the rung is drawn as **marker fill and size** — open and small at
k = 0, solid and large at k = 5 — rather than as a shape or a text label.
Shape was the obvious choice and `experiments/archive/palette_check.py` ruled it out:
on exactly the six methods that figure draws, `tabicl` against `unifac`
separates by **ΔE 6.4 under protanopia**, inside the band `figures.py` permits
*only* with a secondary channel. Moving shape onto k would leave those two as
one colour for a red-blind reader. Fill and size were both free and are both
monotone, so the ladder reads in order without a legend lookup.

D2 only, and not by choice: the test needs both coefficients on a composition
axis, which D1 (at x₁ = 0, no ln γ₂) and D3 (no finite ln γ₂) do not have.

`pxy` gains the kind `vle`: pressure, vapour composition and relative
volatility on one ladder.

---

## 9. What is open

1. **The one-sided ladder** (`s36bx_d2_k{2,5}`) is on disk and not yet read by
   S3.6d — the coupling under composition extrapolation is a free addition.
2. **The azeotrope is still a boolean.** `azeotrope_agreement` says whether a
   crossing was predicted, not how far off in x₁. Upgrading it is cheap and
   would turn the P–x–y figures into a distillation-feasibility statement.
3. **§4's k = 5 residue deserves one more look.** The partial correlation grows
   monotonically with k across all four frozen TFMs, which is more structure
   than noise usually produces; whether it is the coupling or the shrinking
   dynamic range of the pressure error is not settled here.
4. **The floor is D2-only and in-sample.** An out-of-sample version — fit the
   consistent model on the k shots alone and predict the rest — would be the
   exact parametric baseline at each rung, and is a few lines from here.
5. **Δy₁ and α have no one-sided or context-axis version yet** — the machinery
   now exists, and `s36nc_*` is on disk, so both are a re-run away.
