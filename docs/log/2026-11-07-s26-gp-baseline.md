# S2.6 — the GP is smooth and calibrated, and thermodynamically uncoupled

**Answer: Stage 1's sentence about the GP does not survive Framing B as
written.** Given 42 descriptor columns and 1,000 context rows from other
mixtures, the Gaussian process is **calibrated** (coverage 0.823, inside gate
G4) and produces **the smoothest curves of any learned method in this project**
— 99.2% of them inside the 2.66 oscillation ceiling, against 69% for the best
frozen TFM and 0% for TabPFN. What it fails is the *coupling*: Gibbs–Duhem
0.338 against 0.140–0.204 for the frozen TFMs, and pure-component limits 0.059
against their 0.0074–0.0093. The plan's *"flexible data-driven models are
neither consistent nor calibrated"* needs narrowing to the half that holds.

**And the run bought something it was not designed for.** S2.6 and S3.3 drew the
**identical** 50 query systems in every seed — verified, not assumed — so the
comparison the Stage 2 synthesis explicitly forbade is now licensed on the
partition axis. On the same systems the toy thermodynamic-prior arm loses MAE
to the GP (0.204 against 0.157) and to every frozen TFM, while beating the GP
6× on pure-component limits.

Reproduce with `python experiments/archive/s26_report.py` (seconds). Tables
`reports/tables/s26_*.csv` and `s26.md`; figures
`reports/figures/s26_consistency_dissociation.png` — which carries the first
claim — `s26_vs_s33_landscape.png`, which carries the second, and
`s26_coverage_vs_width.png`. The run
itself cost **27.1 h** across three cluster seeds (`s26_cost.csv`).

---

## 1. Why this ran at all

The GP was excluded from S2.4 by recorded decision (user, 2026-11-03) on cost,
and that decision stands for the full grid. What it left behind is a hole in a
load-bearing place: plan §1 says *"flexible data-driven models are neither
consistent nor calibrated (GP 3/8, general-prior TFM 6/8)"*, and after the
2026-11-06 correction the GP is one of only **three** Stage 1 methods whose
uncertainty is intrinsic enough to be compared at all. Every GP number in the
project came from Framing A on 12 toy-real systems — the frozen TFMs' worst
case, which S2.4b showed was overstating their failure several-fold.

So: one cell, run properly. D2, `pair` hold-out, k = 0, Framing B, 1,000-row
cross-system context, three seeds. Scoped to the plain GP by the user
(2026-11-07); see §8 for what that leaves open.

## 2. Guards, stated first

**All eight methods saw the same query systems** (`s26_pairing_check.csv`): 50
of 50 shared with the subject in every seed, for every method. `unifac` serves
44, which is the method and not the partition — `s26_availability.csv` accounts
for all **13** missing cells under one reason class, `UNIFACUnavailable`, e.g.
*"no MODIFIED_UNIFAC group assignment for CAS 4394-85-8"*.

This pairing is the reason the other seven methods were re-run at all, and it
is not free: `CrossSystemTask.stream_key` stopped including `k` after the S2.4
sweeps, so a GP-only run would have been cross-sample with the numbers it
exists to be compared against.

**The consistency grid is complete for every method except UNIFAC**
(`s26_coverage_audit.csv`): 4, 3 and 1 systems missing across the three seeds,
all UNIFAC. The audit exists because `run_consistency` swallows per-system
failures into a counter it never prints, and the GP — a 42-length-scale ARD
kernel on 1,000 rows — was the method most likely to die quietly. It did not.

**The GP has not collapsed** (`s26_prediction_spread.csv`). Its predictions
vary by **1.12×** the measured data's own spread, against `constant`'s 1.3e-16
— the same statistic S3.3 defined, imported rather than rewritten so the two
runs' columns can sit in one table. This matters because three of
the five consistency metrics are satisfied for free by a prediction that has
stopped varying (S3.3), so a 99% oscillation pass rate had to be checked
against that before it could be read as smoothness.

## 3. Accuracy · **mid-table: beaten by every frozen TFM, beating XGBoost**

Mean ± std over 3 seeds, 50 systems per seed (`s26_accuracy.csv`):

| method | MAE | skill vs `constant` |
|---|---|---|
| `unifac` | **0.1065 ± 0.0069** | 0.625 |
| `tabdpt` | 0.1117 ± 0.0077 | 0.606 |
| `tabpfn` | 0.1121 ± 0.0089 | 0.605 |
| `causilo` | 0.1122 ± 0.0138 | 0.605 |
| `tabicl` | 0.1150 ± 0.0073 | 0.595 |
| **`gp`** | **0.1565 ± 0.0041** | **0.449** |
| `xgboost` | 0.1921 ± 0.0402 | 0.323 |
| `constant` | 0.2838 ± 0.0536 | 0.000 |

The GP sits between the frozen TFMs and XGBoost, 40% worse than the best TFM
and 19% better than XGBoost. Its seed std is the smallest in the table
(0.0041), which is **not** stability in the sense a TFM's would be:
`GPRegressor` hardcodes `random_state=0` and `_simple_factory` ignores the
seed, so the GP is deterministic given the partition and its spread measures
the split alone. The column `seed_varies_model` carries that distinction.

## 4. Calibration · **in band, and the narrow end of it**

`s26_calibration.csv`, nominal 90%, G4 band 0.80–0.95:

| method | coverage | width | median NLL |
|---|---|---|---|
| `constant` | 0.930 | 1.508 | +0.234 |
| `causilo` | 0.920 | 0.563 | −1.081 |
| `unifac` | 0.917 | 0.658 | −0.673 |
| `tabicl` | 0.910 | 0.515 | −1.116 |
| `tabpfn` | 0.898 | 0.511 | −1.077 |
| `tabdpt` | 0.883 | **0.450** | **−1.126** |
| `xgboost` | 0.865 | 0.666 | −0.208 |
| **`gp`** | **0.823** | 0.548 | −0.578 |

`s26_coverage_vs_width.png` is the picture, and it is the first figure in this
project to draw the two together. Every mark is inside the shaded G4 band; the
result is the *vertical* spread inside it, from TabDPT's 0.450 to `constant`'s
1.508.

**That figure fills a gap that is not specific to S2.6.** Five calibration
figures exist — four from `figures.coverage_plot` (S1.4, S1.5, S1.6, S2.1) and
`s24_calibration.png`, which `s24_report.py` builds separately — and **none of
them plots interval width**. Meanwhile the 2026-11-06 Stage 1 correction turns
on reading width beside coverage, S3.3 found a collapsed arm posting 0.951
coverage at width 1.768, and the Stage 2 synthesis notes `constant` holding the
most in-band cells of any method. The principle is stated everywhere and drawn
nowhere. Fixing that properly means changing `coverage_plot` and regenerating
those five, which is its own change and not this one.

Every method lands inside the band, which is why the band alone decides
nothing — `constant` is in it too, at three times the GP's width. Read with
width, the GP is **honestly calibrated at a competitive interval size**: 0.823
coverage at width 0.548, against TabDPT's 0.883 at 0.450. Its NLL (−0.578) is
the worst of the learned methods, so its intervals are the right size on
average while being less informative point by point.

**This is a change from Stage 1 and the change is the result.** In Framing A
the GP was in band on 3 of 8 tasks with median coverage 0.718. Framing B
improved frozen-TFM consistency several-fold (S2.4b); it improves GP
calibration similarly. The 12-system Framing A result was the GP's worst case
as much as it was the TFMs'.

## 5. Consistency · **the smoothest curves here, and the weakest couplings**

Median over systems within a seed, then mean across seeds
(`s26_consistency.csv`, `s26_oscillation_pass_rate.csv`):

| method | GD residual | pure limit | roughness | oscillation | pass rate ≤ 2.66 |
|---|---|---|---|---|---|
| `constant` | 3.0e-14 | 0.2135 | 4.3e-12 | undefined | undefined |
| `unifac` | **1.68e-05** | **9.3e-05** | 2.73 | 1.000 | **1.000 ± 0.000** |
| `causilo` | 0.140 | 0.0074 | 22.1 | 4.071 | 0.110 ± 0.128 |
| `tabicl` | 0.154 | 0.0089 | 11.7 | 2.139 | 0.691 ± 0.239 |
| `tabdpt` | 0.180 | 0.0093 | 11.8 | 2.345 | 0.634 ± 0.112 |
| `tabpfn` | 0.204 | 0.0075 | 68.4 | 13.886 | 0.000 ± 0.000 |
| **`gp`** | **0.338** | **0.0593** | **3.79** | **1.102** | **0.992 ± 0.014** |
| `xgboost` | 0.576 | 0.0281 | 219.8 | 10.571 | 0.000 ± 0.000 |

Two readings, and they point opposite ways.

**On curve shape the GP is second only to UNIFAC**, and it is not close: 99.2%
of its curves sit inside the band that 0% of TabPFN's and 11% of Causilo's
reach. Its roughness (3.79) is the lowest of any learned method by 3×. That is
what an RBF kernel is — a smoothness prior — and on the axis that splits the
frozen TFMs by architecture, a smoothness prior simply wins.

`s26_consistency_dissociation.png` puts the two axes together: right is
smoother, down is more consistent, and the only mark in the bottom-right is
the parametric model. The GP is far right and high; TabPFN and XGBoost are far
left. Nothing about that picture is visible in either table alone.

**On the thermodynamic couplings it is worse than every frozen TFM.**
Gibbs–Duhem 0.338 is 2.4× the best TFM's and 20,000× UNIFAC's; the
pure-component limit violation 0.0593 is 6–8× the TFMs'. Smoothness is not
consistency. A GP knows that neighbouring compositions should give similar
answers; it has no way to know that the two activity coefficients of a binary
mixture are tied to each other, or that each must approach 1 at its own pure
limit.

**Read `constant`'s row before reading any of this as a ranking.** It holds the
best Gibbs–Duhem residual and the best roughness in the table while being the
worst predictor in it. Three of these five columns are trivially satisfiable by
collapse, which is why §2 checks the GP's spread first.

## 6. The comparison that was forbidden, and now is not

The Stage 2 synthesis says of the toy thermo-prior arm against the frozen TFMs:

> *different runs, different code versions and different partitions … **That is
> not a comparison and must not be quoted as one.***

**The partition half of that is now measured and false** (`s26_partition_match.csv`):

| against | seed 0 | seed 1 | seed 2 | identical |
|---|---|---|---|---|
| `s33_ablation` | 50 / 50 shared | 50 / 50 | 50 / 50 | **yes** |
| `s24_d2` | 3 / 50 | 0 / 50 | 3 / 50 | no |

Both S2.6 and S3.3 ran after the `stream_key` fix; S2.4 predates it. The proof
the join is sound is `constant`, which is the partition and nothing else: its
row is **identical across the two runs on every column** — MAE 0.283784,
coverage 0.930444, width 1.508367, GD 3.0e-14, pure limit 0.213510.

So, on the same 50 systems (`s26_vs_s33.csv`), ordered by MAE:

| method | run | MAE | coverage | width | GD | pure limit | oscillation |
|---|---|---|---|---|---|---|---|
| `unifac` | S2.6 | 0.1065 | 0.917 | 0.658 | 1.7e-05 | 9.3e-05 | 1.00 |
| `tabdpt` | S2.6 | 0.1117 | 0.883 | 0.450 | 0.180 | 0.0093 | 2.35 |
| `tabpfn` | S2.6 | 0.1121 | 0.898 | 0.511 | 0.204 | 0.0075 | 13.89 |
| `causilo` | S2.6 | 0.1122 | 0.920 | 0.563 | 0.140 | 0.0074 | 4.07 |
| `tabicl` | S2.6 | 0.1150 | 0.910 | 0.515 | 0.154 | 0.0089 | 2.14 |
| `gp` | S2.6 | 0.1565 | 0.823 | 0.548 | 0.338 | 0.0593 | 1.10 |
| `xgboost` | S2.6 | 0.1921 | 0.865 | 0.666 | 0.576 | 0.0281 | 10.57 |
| `fb_nrtl` | S3.3 | 0.2032 | 0.864 | 0.808 | 0.540 | 0.0291 | 3.07 |
| `fb_three` | S3.3 | 0.2039 | 0.854 | 0.732 | 0.358 | 0.0105 | 2.08 |
| `fb_ratio100` | S3.3 | 0.2194 | 0.848 | 0.903 | 1.603 | 0.0207 | 2.42 |
| `fb_ratio000` | S3.3 | 0.2827 | 0.951 | 1.768 | 9.9e-06 | 0.2110 | 36.05 |
| `constant` | both | 0.2838 | 0.930 | 1.508 | 3.0e-14 | 0.2135 | — |

`s26_vs_s33_landscape.png` draws it: accuracy against the one consistency
column a collapsed predictor cannot fake, lower-left better, filled marks this
run and open marks S3.3's arms. The four frozen TFMs are one cluster, the three
collapsed rows are another, and `constant` is drawn once because it is
identical in both runs.

**What this licenses, and what it does not.** The partition caveat is gone; the
scale and regime caveats are not. `fb_three` is a 368k-parameter model trained
from scratch on a synthetic prior; `tabicl` and the rest are production models
with roughly a thousand times the parameters, and `unifac` is a fitted physical
correlation. Saying "the toy arm loses to the GP on MAE" is now a fair
statement about these 50 systems; saying "a thermodynamic prior is worse than
an RBF kernel" is not, because the prior has never been given to a model of
comparable size. **S3.4 is that test and it has not run.**

What the table does say plainly: among models in the 0.10–0.20 MAE band, the
toy thermo-prior arm is not competitive on accuracy, and its distinctive
column is `pure_limit_max` — 0.0105, better than the GP's 0.0593 and XGBoost's
0.0281, and within a factor of 1.2 of the frozen TFMs despite the size gap.

## 7. Why these numbers cannot be added to the S2.4 and S2.5 figures

The obvious next thought is to drop a GP bar into `s24_calibration.png` or a GP
row into `s25_failure_fingerprint.png`. It would be wrong three times over, and
this run is what measures how wrong.

**The grid is 12 cells and the GP has one.** S2.4 spans three datasets × four
tasks; S2.6 ran `d2_thermoml` × `xsys_pair_k0`. Eleven empty slots in a figure
read as *"the GP failed there"*, not *"the GP was not run there"* — the same
confusion §2 of the Stage 2 synthesis exists to prevent, running in the
opposite direction.

**Even the one shared cell is a different sample.** S2.6 and S2.4 share 3, 0 and
3 of 50 query systems (`s26_partition_match.csv`). Placing a GP mark beside
S2.4's marks would compare scores earned on different problems — precisely the
UNIFAC cross-sample confound S2.5 flagged and the S2.4 log records in its
addendum, and the thing re-running all eight methods here was meant to avoid.
**The price is now known rather than guessed**: a change of partition alone
moves MAE by up to 0.045, while the four frozen TFMs span 0.0033 between them.
An imported GP point could be wrong by more than thirteen times the gap it
would appear to settle.

**Some of those figures have no slot for it at all.** `s24_k_effect.png` plots
`k5_over_k0`; the GP has no k = 5. Same for `s24_parity_k5.png`. These are not
blanks, they are undefined quantities.

The trap worth naming is `s25_failure_fingerprint`, because its columns are
keyed on `d2_pair_k0` — *the same cell* S2.6 measured. That makes a GP row look
like a one-line addition. It is the same cell and a different sample, which is
the most expensive kind of near-miss. The GP's numbers live in the S2.6 tables
and figures, and nowhere else.

## 8. Limits

- **The baseline plan §8 specifies was not built.** It names *"GP with UNIFAC
  as the mean function"*; the implemented GP is zero-mean RBF + white noise on
  standardised features, and `gp.py`'s own docstring says it *"knows nothing
  about pure-component limits or Gibbs-Duhem"*. §5 is the measured consequence
  of exactly that. **The nearest competitor to this project's approach — a
  physics prediction with a data-driven residual correction — therefore remains
  unmeasured.** Scoped out by the user (2026-11-07); recorded, not closed.
- **One cell.** D2, `pair`, k = 0. Nothing here speaks to D1, D3, the component
  or family hold-outs, or k > 0.
- **S2.6 is not poolable with S2.4**, and the size of that gap is now known
  rather than assumed: every shared method's MAE is *lower* in S2.6, by 0.012
  to 0.045, median 0.037 (`s26_vs_s24.csv`). `constant` moved too (0.302 →
  0.284), so it is the sample and not the methods. **That bound is larger than
  the entire spread among the four frozen TFMs here (0.0033)**, which retires
  any cross-run comparison of TFMs at this granularity.
- **40 of 96 held-out systems** for consistency, the same cluster sample S2.4b
  used and recorded.
- **Three seeds**, and the GP's seed std measures the partition only.
- **UNIFAC is not predicting blind on D2** — its Dortmund parameters were
  regressed on data including these systems.

## 9. Cost

27.1 h across three cluster seeds — 7.45, 10.09 and 9.60 h (`s26_cost.csv`),
against the 20.5 h the plan predicted from a local smoke.

The gap is the node, not the estimate's shape. † On the cluster the GP's dense
grid ran at 466, 603 and 660 s/system against the 390 s/system measured
locally, and its prediction stage at 132, 214 and 160 s/system against the
114 s/system `s23_cost.csv` reports. Every job logged `threads: torch=8` and
1455–1529 GFLOP/s, so this is not the throttling S3.3 hit — the node is simply
slower per core than the dev machine. **This is the first direct
cluster-versus-laptop rate measurement in the project**, and it says: size
cluster time at roughly 1.5× a local estimate.

*† Per-method and per-system rates are read from `logs/slurm-s26-18848018_*.out`.
They exist in no `reports/` artifact — the logs are the only place the runner
prints them — and no claim in this log rests on them beyond this paragraph.*

## 10. What this settles

**Established.**

- The GP in Framing B is **calibrated** (0.823, in band, width 0.548) and
  **smooth** (99.2% inside the 2.66 ceiling, second only to UNIFAC), and it is
  **not collapsed** (1.12× the data's spread).
- It is **worse than every frozen TFM on accuracy** (0.157 against 0.112–0.115)
  and on both thermodynamic couplings (GD 2.4×, pure limits 6–8×).
- Plan §1's *"neither consistent nor calibrated"* is **too strong for the GP in
  Framing B**; the half that survives is the coupling half.
- S2.6 and S3.3 share a partition exactly, so toy-arm-versus-production
  comparisons on this cell are sampling-fair.
- Run-to-run MAE movement from partition alone reaches 0.045 on this task.

**Not established.**

- **Anything about a UNIFAC-mean GP**, the baseline the plan actually names.
- Whether the GP's smoothness advantage survives on D1, D3, or other hold-outs.
- Whether the four TFMs differ in calibration at all: their coverage error bars
  overlap heavily in `s26_coverage_vs_width.png`, and this run does not
  separate them.
- Whether a thermodynamic prior at production scale beats any of this — S3.4.
- Any ordering among the four frozen TFMs: they span 0.0033 in MAE here, well
  inside the 0.037 a change of partition produces.

## 11. Where everything is

| what | where |
|---|---|
| runs | `results/eval/s26_gp_s{0,1,2}/`, 31,192 prediction rows, 936 consistency rows |
| tables | `reports/tables/s26_*.csv` (12), `s26.md` |
| figures | `reports/figures/s26_consistency_dissociation.png`, `s26_coverage_vs_width.png`, `s26_vs_s33_landscape.png` |
| report | `experiments/archive/s26_report.py` |
| configs | `configs/eval/s26_gp_s{0,1,2}.yaml`, `s26_gp.yaml` |
| cluster | `scripts/s26_gp.sbatch`, `logs/slurm-s26-18848018_*.out` |
| tests | `tests/test_s26_report.py` |
| builds on | `docs/log/2026-11-06-stage2-synthesis.md`, `2026-11-06-s33-prior-ablations.md` |
