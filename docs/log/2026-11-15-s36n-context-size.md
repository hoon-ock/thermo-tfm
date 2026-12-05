# S3.6n — 1,000 context rows was a hardware limit, not a measurement, and the curve has not saturated there

**`DEFAULT_N_CONTEXT` has never been swept, and its own docstring said it
had.** The comment read *"It is a knob, not a claim about what is optimal —
S2.4 sweeps it."* S2.4 does not. Every eval config in the repository set
1,000 and every saved prediction carried 1,000 (+k). The only reason on
record is S2.2a's note that **TabPFN warns above 1,000 samples on CPU** — a
hardware limit that became a design constant and then described itself as a
measured one. The comment is corrected; this step supplies the measurement.

**Six sizes, D1, k = 0 and k = 2, three seeds, paired.** Pooled MAE of ln γ:

| n_context | 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| **k = 0** | | | | | | |
| TabPFN | 0.2413 | 0.1753 | 0.1458 | 0.1214 | 0.1093 | **0.1051** |
| TabICL | 0.2686 | 0.1822 | 0.1580 | 0.1241 | 0.1145 | **0.1062** |
| Causilo | 0.2428 | 0.1796 | 0.1592 | 0.1233 | 0.1148 | **0.1053** |
| TabDPT | 0.2418 | 0.1927 | 0.1762 | 0.1242 | 0.1165 | **0.1083** |
| UNIFAC | 0.0842 | 0.0842 | 0.0842 | 0.0842 | 0.0842 | 0.0842 |
| **k = 2** | | | | | | |
| TabPFN | 0.1279 | 0.1020 | 0.0790 | 0.0726 | 0.0652 | **0.0596** |
| TabICL | 0.1141 | 0.0985 | 0.0781 | 0.0753 | 0.0611 | **0.0576** |
| Causilo | 0.1195 | 0.0949 | 0.0775 | 0.0681 | 0.0602 | **0.0570** |
| TabDPT | 0.1403 | 0.1236 | 0.1042 | 0.0771 | 0.0697 | **0.0639** |
| UNIFAC | 0.0798 | 0.0798 | 0.0798 | 0.0798 | 0.0798 | 0.0798 |

Reproduce: `python experiments/report_context_size.py`. Tables
`reports/tables/s36n_{pairing,realised,curve,flatness,saturation}.csv`;
figure `reports/figures/parity/contextsize_d1_spread.png`. Runs:
`scripts/s36_context.sbatch`, config `configs/eval/s36n_d1.yaml`.

---

## 1. The answer to "is 1,000 too much"

**No — if anything it is too few.** 2,000 beats 1,000 in **8 of 8**
(method, rung) cells, median gain 7.2%. Each cell on its own is inside its
seed scatter, so no single comparison is decisive; all eight moving the same
way is not something seed scatter produces. The curve is flattening on a log
axis but has not levelled off anywhere it was measured.

So the number that was chosen because TabPFN starts warning is costing
accuracy, in every method and at both rungs — including the three methods
that have nothing to do with TabPFN's limit.

## 2. The crossover against practice is not only about k

S3.6 reported the crossover against current practice as a property of k: on
D1 the released models overtake practice at k = 2. **That is conditional on
having enough context, which was never stated because it was never varied.**

At k = 2, against UNIFAC's 0.0798:

| | crosses UNIFAC at |
|---|---|
| TabPFN, TabICL, Causilo | **200 rows** |
| TabDPT | **500 rows** |

Below 200 context rows, practice wins at k = 2 — however many target
measurements are supplied. At n = 50, TabICL scores 0.1141 against UNIFAC's
0.0798.

At k = 0 no TFM beats UNIFAC at any context size tested, which is consistent
with S3.6: D1's crossover is k = 2, not k = 0.

## 3. Why the curve means what it says

**The instruments are flat to the digit** (`s36n_flatness.csv`). UNIFAC
scores exactly 0.08419 at k = 0 and 0.07978 at k = 2 at all six sizes;
`nrtl_fit_target` exactly 0.40164. Neither reads a cross-system context, so
a tilt in either would mean this sweep measures something other than context
size. `constant` varies by 0.014 — inside its 0.057 seed scatter, and it is
re-fitted per seed rather than per size.

**The sweep is paired.** The partition and the target draw consume `rng`
before the pool is sampled from a spawned stream, so the context size cannot
move which systems are scored. Checked on the saved predictions, not argued:
one distinct system set across all six sizes, at both rungs, every seed
(`s36n_pairing.csv`). Delivered context rows track the request exactly
(`s36n_realised.csv`): 52, 102, 202, 502, 1002, 2002 — the request plus the
k shots.

## 4. What this does **not** show

- **D1 only.** D2 and D3 were not swept. D2's systems are far smaller, so
  its curve could saturate much earlier.
- **Not a ceiling.** 2,000 is the largest size tested and it is still the
  best. Where the curve actually flattens is unknown.
- **Not a cost measurement.** Wall-clock was not recorded per size. TabICL
  and TabPFN attend over rows, so the cost of 2,000 is not twice that of
  1,000.
- **Not a statement about k > 2.** Only k = 0 and k = 2 were run.
- **The crossover sizes are grid points**, not interpolated thresholds. "200
  rows" means 200 was the smallest size tested at which the method won.

## 5. Consequence for the claim

The paper says that putting *other mixtures* in the context beats current
practice. It can now say how many: **a few hundred rows on D1, and more is
still better at 2,000.** That is a weaker statement than "it saturates
early" — which would have been the better news — but it is the one the data
supports.

---

## 6. The uncertainty half of the same runs (added 2026-11-15)

Sections 1-5 read the accuracy column only. **F6's question — is the interval
honest, and how sharp is it — was never asked along this axis**, and a context
sweep is exactly where a model could buy MAE with a wider interval and have it
pass unnoticed. Nothing was re-run; these are the calibration columns of the
same six prediction files.

Reproduce: `python experiments/report_balance.py` (add `--dataset d1` for
this dataset alone). Tables
`reports/tables/balance/balance_{cells,movement,flatness}_d1.csv` plus one
sidecar per figure; figures
`reports/figures/balance/balance_{trajectory,ladder,tradeoff}_d1_spread.png`.

### 6.1 The interval narrows with the error, not instead of it

Over 50 → 2,000 rows the four released models shed a median **54.8%** of their
MAE and **55.1%** of their 90% interval width (`balance_movement.csv`). The
ratio of width to the method's own MAE therefore barely moves: it stays inside
**2.2–6.2** across a 40× change in context, against the 4.12 a Gaussian would
give. More context is not being spent on hedging.

Neither of the two methods that fail S3.6n's accuracy test moves on this axis
either. The toy TFM under the thermodynamic prior goes 0.239 → 0.213 at k = 0
and **0.117 → 0.179 at k = 2** — more cross-system context makes it *worse*
once it has two measurements of the target, by 0.062 against a seed std of
0.021–0.048. XGBoost goes 0.282 → 0.198 and 0.200 → 0.184.

### 6.2 F6's "coverage ranks nothing" is conditional on the context size

63 of 72 cells with an interval of the method's own are inside the nominal
0.80–0.95 band, which is F6's reading again. The nine that are not are not
spread evenly:

- **Four below the band**, all at 50–200 rows, all belonging to the toy TFM
  (0.748 / 0.752 / 0.698 at k = 0) and XGBoost (0.739 at k = 0) — the two
  methods whose error barely moves across the sweep.
- **Five above it**, all released models at k = 2 and 100–200 rows, covering
  0.952–0.967 (Causilo at 100 and 200, TabDPT at 100, TabICL at 200, TabPFN at
  100). Conservative, not misleading.

So at 1,000 rows coverage separates nothing, as F6 says. At 50 rows it
separates the methods in the same order the error does.

### 6.3 Coverage cannot see the tails that NLL prices

The sweep's worst cell is **TabPFN at 50 rows, k = 0: NLL 20.50 while its 90%
interval covers 0.835** — inside the band. TabDPT (3.02) and XGBoost (4.47) sit
at the same corner. By 2,000 rows all four released models are at −1.52 to
−1.58 at k = 2; at k = 0 they spread from −1.16 (TabICL) to +0.04 (TabPFN), so
the tails close with context but not uniformly. Coverage counts how often the interval is wrong; NLL counts how badly, and only
the second notices a confident outlier. A small-context model is not merely
less accurate — it is occasionally certain and wrong.

### 6.4 The instruments, on the new axes

`s36n_flatness.csv` checked the no-context methods on MAE. The same check on
width, coverage and NLL (`balance_flatness.csv`): UNIFAC and `nrtl_fit_target`
are identical to five digits at all six sizes; `constant` moves 0.015 in
coverage and 0.148 in width, which is its per-seed refit, not the context size.
Their intervals were attached by this project rather than produced by the
method (`stage1_calibration_band.csv`), so they are drawn and not ranked.

### 6.5 What this does not show

D1 only, k = 0 and k = 2 only, and the same six grid points — every bound in §4
still applies. The coverage band is read at the pooled level; per-system
coverage was not computed.

### 6.6 D2 and D3 (run 2026-11-16)

Nothing in these three figures is D1-specific — they need a prediction, an
interval and a log density, which all three datasets have. Only the runs were
missing. Array `18973236` (12 tasks, 5–13 min each) supplied them:
`configs/eval/s36n_{d2,d3}.yaml`, `scripts/s36n_d2d3.sbatch`, six figures in
`reports/figures/balance/` and their tables alongside D1's.

**Both sweeps are paired, checked on the saved predictions** — identical
system sets at all six context sizes, both rungs, every seed
(`balance_pairing_{d2,d3}.csv`): 23/19/14 systems per seed on D2 and 42/37/34
on D3, against D1's 50. Delivered context rows are the request plus the k
shots, exactly (`balance_realised_*.csv`). `report_balance.py` now refuses to
draw an unpaired sweep rather than captioning one.

**The main D1 finding holds on both, and is larger.** Over 50 → 2,000 rows the
four released models shed, in median:

| | MAE | 90% interval width |
|---|---|---|
| D2 | **−60.0%** | −66.3% |
| D1 | −54.8% | −55.1% |
| D3 | −55.0% | −69.2% |

Width falls at least as fast as error everywhere, so none of the three buys
accuracy by hedging. `balance_movement_{d2,d1,d3}.csv`.

### 6.7 The crossover against practice is a context-size question on every dataset

S3.6 reported the crossover as a property of k. §2 above showed it is also a
property of context size on D1. It is on D2 and D3 too, and the thresholds
differ (`balance_crossover_*.csv`, practice = `min(unifac, nrtl_fit_target)`
as in S3.6):

| | k = 0 | k = 2 |
|---|---|---|
| **D2** | all four cross UNIFAC (0.645) at **100 rows** — at 50 they score 0.777–1.035 | all four beat the 2-point NRTL fit (0.254) already at **50 rows** |
| **D1** | never, at any size | **200 rows** (TabDPT 500) |
| **D3** | **undefined — practice cannot answer at all**: UNIFAC declines every ionic-liquid system and a k = 0 fit has nothing to fit | **50–500 rows**: TabDPT 50, Causilo 100, TabPFN 200, TabICL 500, against 0.157 |

So S3.6's "D2 crosses at k = 0" carries a condition nobody had measured: it
needs about a hundred rows of other mixtures. With 50 it does not cross.

The crossover table deliberately records D3's k = 0 as empty rather than as a
win from 50 rows. Comparing against an absent baseline would have printed the
most favourable number in the project on exactly the dataset where current
practice cannot be run.

### 6.8 Where D1's coverage reading does **not** generalise

D1 said: every intrinsic-interval cell is in band except at 50–200 rows, and
the misses belong to the two methods context does not help. **That is a D1
sentence.** In band: D2 61/72, D1 63/72, D3 56/72 — but on D2 and D3 the
misses are neither confined to small contexts nor to the stuck methods.

- **TabDPT falls below the band at the large end**, where it is most accurate:
  D2 k = 2 covers 0.797 / 0.775 / 0.782 at 200 / 1,000 / 2,000 rows; D3 k = 2
  covers 0.620 and 0.561 at 1,000 and 2,000. Its error keeps falling while its
  interval stops containing the truth.
- **TabICL is below band at the small end on D3** (0.773 and 0.744 at 50 and
  100 rows, k = 0), which is the D1 pattern.
- **The toy TFM under the thermodynamic prior is conservative, not
  overconfident, on D3**: covering 0.955–0.997 at five of six sizes at k = 2,
  with intervals 4.2–4.9 wide against TabPFN's 0.43. It is in band on one size
  of six.

The figure captions are built from the numbers rather than from D1's wording,
so each says what its own dataset did.

### 6.9 Coverage cannot see the tails, by nine orders of magnitude

D1's worst cell was NLL 20.5 at coverage 0.835. On D2 and D3 the same
mechanism is enormous: **TabPFN at 50 rows, k = 2 on D2 scores a mean NLL of
1.07e+10**, and TabDPT is between 2.9e+08 and 3.1e+09 at *every* size on D2 at
k = 0 — with coverage 0.830–0.933, inside the band throughout.

**It is a tail, not uniform miscalibration, and the distinction is in the
data.** The median NLL over the same frozen cells stays between **−0.70 and
+1.52** on D2 (D1: −1.84 to −0.11). A handful of query points are placed far
into a vanishing density; the typical point is priced normally.
`balance_cells_*.csv` now carries `nll_median_mean` beside `nll_mean` for
exactly this comparison, which is what
`calibration.median_nll_from_log_prob` was written for.

D2 and D3 are ln γ∞ data with a much wider target range than D1's
finite-composition ln γ, which is the obvious suspect; this step does not
test it.

### 6.10 What these two sweeps do not show

- **Six grid points, as on D1.** Crossover sizes are grid points, not
  interpolated thresholds.
- **k = 0 and k = 2 only**, and on D3 k = 0 has no practice baseline at all.
- **Thin system pools**: 13–24 systems per seed on D2 and 34–42 on D3, against
  D1's 50, so the seed scatter is larger — `max_seed_std` reaches 0.52 on D2
  against 0.054 on D1, and single-cell differences on D2 should not be read.
- **2,000 is still the best size on both**, as on D1. Nothing saturates.
- **Not a cost measurement.** D2's tasks ran in 5–13 minutes each and D3's
  longer, but wall-clock per size was not recorded.
