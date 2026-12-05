# S3.6b — measurements in the context improve the coupling slightly, and wreck one architecture's curves

**Every consistency number this project had was measured at k = 0.** S2.4b,
S2.6, S3.3, S3.4 and S3.5 all condition on other mixtures alone, while S3.6's
accuracy win happens at k ≥ 2 and S2.5 recorded five target measurements
erasing the negative-deviation bias outright — and said, in the same log, that
no consistency metric was re-measured at k = 5. This closes that gap on D1.

**The coupling improves, and "improves" is the strongest word the numbers
allow.** On the Gibbs–Duhem integral mismatch — the one reported in ln γ units
— every method in the TabICL/TabPFN/Causilo/TabDPT family falls as k rises, and
**4 of 6 clear their own seed scatter**: TabICL 0.0719 → 0.0441, Causilo
0.0628 → 0.0427, the S3.4 control 0.0642 → 0.0425, the S3.4 thermodynamic
variant 0.0552 → 0.0442. On the normalised residual, 3 of 7 clear. But TabICL
at k = 5 still sits at 0.1377 against UNIFAC's 1.68e-05 — **about 8,200×**.
Five measurements move the violation by a tenth and leave it four orders of
magnitude from a parametric model. *Repaired* is not the word.

**TabDPT goes the other way, and the mechanism is legible.** Its curves come
apart as it is given measurements: inside the 2.66 oscillation ceiling
**0.634 → 0.329 → 0.059**, roughness 11.84 → 36.47, oscillation 2.345 → 4.664
— the only method whose curve-shape change clears its seed scatter, and it
clears it downward. Its normalised Gibbs–Duhem worsens (+0.0490) **while its
integral mismatch still improves** (0.0560 → 0.0507). Derivatives degrade,
integrals do not: the model is fitting the target points and thrashing between
them.

**And the smoothest learned curves belong to a model that is worse at the
couplings.** The S3.4 general-prior control is inside the ceiling 99.1% of the
time with roughness 5.03 — better than frozen TabICL's 69.1% and 11.75 — while
being worse on Gibbs–Duhem (0.188 vs 0.154 at k = 0) and 2.3× worse on the pure
limits (0.0202 vs 0.0089). S2.6 found the same dissociation in the GP.
**Smoothness is not consistency**, now on a second pair of models.

Reproduce: `python experiments/report_consistency.py`. Tables
`reports/tables/s36b_{pairing,collapse,ladder,response}.csv`; figure
`reports/figures/s36b_consistency_ladder.png`. Runs:
`scripts/s36b_consistency.sbatch`, 27 cells (3 passes × k ∈ {0, 2, 5} × 3
seeds), configs `configs/eval/s36b_d1.yaml`, `s36b_s34_d1.yaml`.

---

## 1. What ran, and the bug that had to be fixed first

D1 only — the metrics need both activity coefficients on a composition grid,
and D2/D3 sit at x₁ → 0. 40 held-out systems per seed (38 at seed 2), the
dense grid at one temperature per system, both component orderings, a 201-point
grid, a 1,000-row cross-system context, and k ∈ {0, 2, 5} measurements of the
target system appended to it. Three passes, because `--model-path` rewrites
every tabicl-typed method in a config.

**The first 18 cells were discarded.** They returned *bit-identical* metrics at
every rung — Gibbs–Duhem 0.1880 and 0.2148, ceiling 0.991 and 0.514, the same
to the last digit at k = 0, 2 and 5. That reads as "k has no effect on
consistency" and was really "k was never applied": `run_consistency` built the
grid context from the cross-system pool alone, and `cross_system.k` reached the
partition and the eligibility floor and stopped there.

`DenseGridTask.build` now takes `k` and appends that many measurements of the
system, each half of a pair drawing from its own ordering, chosen by the same
`_spread_positions` rule the accuracy ladder uses so that k means the same
thing in both. **k = 0 is bit-identical to the old path**, pinned by a test,
because S2.4b, S2.6 and S3.4 all measured there and their committed numbers
have to stay reproducible — and they do: this run's k = 0 seeds average to
0.2148 for the thermodynamic variant, the number the pre-fix table carried.

**Nothing else was affected.** All fifteen dense-grid configs in the repository
set `cross_system_context.k: 0`, so every prior consistency result asked for
k = 0 and got it. S3.6's accuracy ladder uses a different code path
(`CrossSystemTask`, which stacks the shots at `cross_system.py:389`) and never
touches `DenseGridTask`.

## 2. Guards

**The ladder is paired.** All three seeds report `ladder_identical`, sharing
40 / 40 / 38 systems across the three rungs. So movement along k is k and not
the partition.

**Nothing collapsed.** Predicted curve spans run 0.44–0.68 against the data's
own median span of 0.563 — 78% to 121% of it. 0 of 24 (method, k) cells fall
below the 10% threshold.

That threshold is new, and the old one was worse than useless: the guard
compared each span to **ten times `constant`'s**, and `constant`'s span is
exactly zero, so the test was `span < 0` and could never fire. It had been
reporting "nothing collapsed" without checking. The criterion is now the
measured spread, and a test asserts that a curve of zero range is actually
flagged.

**The control behaves exactly as designed.** UNIFAC cannot read a context, and
its Gibbs–Duhem delta from k = 0 to k = 5 is **exactly 0.000000e+00**, with
roughness, oscillation and pure limits identical to the digit at every rung.
Anything moving in another row is a response to k, not drift in the
measurement.

## 3. The ladder

`reports/tables/s36b_ladder.csv`, median over systems then mean ± std over
three seeds.

### Gibbs–Duhem, normalised residual

| method | k=0 | k=2 | k=5 | Δ clears scatter |
|---|---|---|---|---|
| Causilo | 0.1400 | 0.1226 | 0.1182 | no |
| TabICL | 0.1539 | 0.1505 | 0.1377 | no |
| `tabicl_general` | 0.1880 | 0.1507 | 0.1429 | **yes** |
| `tabicl_thermo` | 0.2148 | 0.2002 | 0.1800 | **yes** |
| TabPFN | 0.2036 | 0.1776 | 0.1650 | **yes** |
| TabDPT | 0.1797 | 0.2216 | 0.2287 | no (**worse**) |
| XGBoost | 0.5764 | 0.5793 | 0.5862 | no |
| UNIFAC | 1.68e-05 | 1.68e-05 | 1.68e-05 | — (control) |

### Integral mismatch, in ln γ units

The more interpretable of the two: integrate Gibbs–Duhem from x₁ = 0 to predict
ln γ₂ from the ln γ₁ curve, and RMS-compare it to the model's own ln γ₂.

| method | k=0 | k=5 | Δ | clears |
|---|---|---|---|---|
| TabICL | 0.0719 | 0.0441 | −0.0278 | **yes** |
| `tabicl_general` | 0.0642 | 0.0425 | −0.0217 | **yes** |
| Causilo | 0.0628 | 0.0427 | −0.0202 | **yes** |
| `tabicl_thermo` | 0.0552 | 0.0442 | −0.0110 | **yes** |
| TabPFN | 0.0599 | 0.0486 | −0.0113 | no |
| TabDPT | 0.0560 | 0.0507 | −0.0053 | no |

Every one falls. For scale, S2.5 put the dataset's own dominant systematic
error — a 2% disagreement between Psat correlations — at 0.02 in ln γ, so
TabICL at k = 5 is about twice the data's noise floor, down from 3.6× at k = 0.

### Curve shape, fraction inside the 2.66 ceiling

| method | k=0 | k=2 | k=5 |
|---|---|---|---|
| `tabicl_general` | 0.991 | 0.983 | 0.992 |
| TabICL | 0.691 | 0.664 | 0.725 |
| `tabicl_thermo` | 0.514 | 0.583 | 0.557 |
| **TabDPT** | **0.634** | **0.329** | **0.059** |
| Causilo | 0.110 | 0.076 | 0.118 |
| TabPFN | 0.000 | 0.000 | 0.000 |
| UNIFAC | 1.000 | 1.000 | 1.000 |

`reports/figures/s36b_consistency_ladder.png` draws all four axes against
k. The crossing is the reason it exists: TabDPT's line falls away in the
third panel while every other line is flat, and in the second panel its
integral mismatch keeps improving — two columns of a CSV say *compare
these*; one line going the wrong way says it.

Only TabDPT's change clears its seed scatter. TabPFN is outside the ceiling on
every curve at every k — unchanged from S2.4b, and it means any
derivative-consuming calculation on a TabPFN curve is operating on noise.

## 4. What continued pretraining did to consistency, at every k

S3.4 measured this at k = 0 and the ladder does not overturn it.

- The thermodynamic variant is **worse than its control on the pure limits at
  every rung** — 0.0388 / 0.0351 / 0.0348 against 0.0202 / 0.0187 / 0.0190 —
  and both are far worse than frozen TabICL's 0.0089. Continued pretraining
  costs the anchors, and the thermodynamic prior costs twice what the general
  one does.
- On Gibbs–Duhem the thermodynamic variant is worst of the three at k = 0 and
  k = 2 and remains behind the control at k = 5 (0.1800 vs 0.1429).
- On curve shape the ordering is reversed and stark: the control is inside the
  ceiling 99% of the time, the thermodynamic variant 51–58%. S3.4 reported
  exactly this at k = 0; measurements do not close it.

## 5. What this does **not** show

- **Not a repair.** The best improvement leaves the coupling ~8,200× a
  parametric model. The honest reading is that target measurements move a
  violation that stays large.
- **Not a statement about D2 or D3.** Neither has a composition axis, so these
  metrics are undefined there rather than passed.
- **Not a clean cross-method ranking.** The 40 systems are S2.4b's
  `scored[:40]` cluster sample in `system_id` order, covering 8/8/12 chemical
  families against 15/14/14 for the 56 the cap dropped. This run compares a
  method **against itself across k**, which is paired and robust to that bias;
  the between-method column inherits S2.4b's caveat unchanged.
- **No GP.** The dense grid costs it 390 s/system, which S2.6 priced at 33
  GP-hours for one k.
- **k = 10 was not run.** `min_rows` is 10, so the floor would have to move and
  the ladder would stop being paired.

## 6. Where everything is

| content | file |
|---|---|
| pairing guard | `reports/tables/s36b_pairing.csv` |
| collapse guard, against the data's own span | `s36b_collapse.csv` |
| every metric against k | `s36b_ladder.csv` |
| k = 0 → k = 5, with the seed-scatter column | `s36b_response.csv` |
| the four axes against k | `reports/figures/s36b_consistency_ladder.png` |
| runs | `scripts/s36b_consistency.sbatch`, `configs/eval/s36b_{d1,s34_d1}.yaml` |
| the k plumbing and its k = 0 identity test | `src/thermotfm/tasks/dense_grid.py`, `tests/test_tasks.py` |
| what this costs in pressure | `docs/log/2026-11-12-s36c-bubble-point.md` |
