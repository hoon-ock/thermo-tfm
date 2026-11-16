# S3.6n — 1,000 context rows was a hardware limit, not a measurement, and the curve has not saturated there

**`DEFAULT_N_CONTEXT` has never been swept, and its own docstring said it
had.** The comment read *"It is a knob, not a claim about what is optimal —
S2.4 sweeps it."* S2.4 does not. Every eval config in the repository set
1,000 and every saved prediction carried 1,000 (+k). The only reason on
record is S2.2a's note that **TabPFN warns above 1,000 samples on CPU** — a
hardware limit that became a design constant and then described itself as a
measured one. The comment is corrected; this step supplies the measurement.

**Six sizes, D2, k = 0 and k = 2, three seeds, paired.** Pooled MAE of ln γ:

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

Reproduce: `python experiments/s36n_report.py`. Tables
`reports/tables/s36n_{pairing,realised,curve,flatness,saturation}.csv`;
figure `reports/figures/parity/contextsize_d2_spread.png`. Runs:
`scripts/s36_context.sbatch`, config `configs/eval/s36n_d2.yaml`.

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
D2 the released models overtake practice at k = 2. **That is conditional on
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
with S3.6: D2's crossover is k = 2, not k = 0.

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

- **D2 only.** D1 and D3 were not swept. D1's systems are far smaller, so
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
practice. It can now say how many: **a few hundred rows on D2, and more is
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

Reproduce: `python experiments/balance_report.py` (add `--dataset d2` for
this dataset alone). Tables
`reports/tables/balance/balance_{cells,movement,flatness}_d2.csv` plus one
sidecar per figure; figures
`reports/figures/balance/balance_{trajectory,ladder,tradeoff}_d2_spread.png`.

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

D2 only, k = 0 and k = 2 only, and the same six grid points — every bound in §4
still applies. The coverage band is read at the pooled level; per-system
coverage was not computed.

### 6.6 D1 and D3 (configured 2026-11-16, not yet run)

Nothing in these three figures is D2-specific — they need a prediction, an
interval and a log density, which all three datasets have. **Only the runs
were missing**, so the sweep is now configured for D1 and D3:
`configs/eval/s36n_{d1,d3}.yaml`, submitted by `scripts/s36n_d1d3.sbatch`
(array of 2 datasets × 6 sizes). `balance_report.py` takes `--dataset` and
skips a dataset whose runs are absent rather than drawing a partial sweep.

Both configs take `min_rows: 10` from `s36_{d1,d3}.yaml` rather than D2's 15,
so each sweep scores the same systems as the S3.6 ladder on its own dataset.
Checked locally on the frozen splits before submission: **13–24 query systems
per seed on D1 and 31–38 on D3** against D2's 50, identical at k = 0 and
k = 2, and the 2,000-row request is met in full on both.

**Two limits to carry into the reading, both already in the configs.** The
system pools above are a third to a half of D2's, so the seed scatter will be
correspondingly larger. And **D3 loses the flatness instrument**: UNIFAC
declines all its ionic-liquid systems and `nrtl_fit_target` is undefined at
k = 0, leaving `constant` — which is re-fitted per seed — as the only
no-context line. The figure captions are built from the methods actually
present, so they say this rather than naming three instruments regardless.
