# S3.6 — frozen production TFMs beat current practice from k ≤ 2; this project's own two proposals do not beat it anywhere

**RQ5 gets a yes and a no, and they point in opposite directions.**

**The frozen Tier 1 TFMs win, and the crossover is far earlier than Stage 1
allowed.** Counting only wins that clear the larger seed std, TabPFN, TabICL
and Causilo beat practice in **10 of 12** cells and TabDPT in 9, with a
sustained crossover on **all three** datasets: k = 0 on D1, k = 2 on D2, k = 1
on D3. Stage 1's bound — *"no below k ≈ 10"* — was a property of the toy
architecture in Framing A, not of the problem.

**The two methods this project proposes are the two that fail.** The
continued-pretrained `tabicl_thermo` beats practice in **1 of 12** cells and
`fb_three` in **0 of 12**; neither achieves a crossover on any dataset. They sit
in the same column as XGBoost (0 of 12). Every reference TFM is above them.

**The three-way TabICL contrast says which ingredient did it.** Across all
**13 of 13** (dataset, k) cells the thermodynamic variant is the worst of
frozen / control / thermodynamic — worse than the released model by
+0.008 to +0.101 and worse than its own matched control by +0.007 to +0.093,
every cell the same sign. S3.4 measured this on its own hold-outs; the k ladder
reproduces it with practice in the same frame.

**And practice has a pathology of its own that the baseline's definition
absorbed.** On D2 at k = 2 the k-point NRTL fit reaches 0.2301, level with
predicting a constant (0.2074): two parameters fitted to exactly two points,
zero degrees of freedom. Because practice is taken as `min(unifac,
nrtl_fit_target)` at each k, that cell's practice is UNIFAC's 0.0580 and the
comparison keeps the strongest form of the baseline.

Reproduce: `python experiments/report_learning_curves.py`. Tables
`reports/tables/s36_{pairing,coverage,unavailable,per_seed,learning_curve,vs_practice,crossover,headline,variant_contrast}.csv`;
figures `reports/figures/s36_learning_curves.png`, `s36_variant_contrast.png`.
Runs: `scripts/s36_kshot.sbatch`, 27 cells (3 passes × D1–D3 × 3 seeds),
configs `configs/eval/s36_*.yaml`.

---

## 1. What ran

Framing B, `pair` hold-out, cross-system context, k = 0, 1, 2, 5, 10 on D2 and
k = 0, 1, 2, 5 on D1 and D3. Three passes, because `--model-path` rewrites
every tabicl-typed method in a config and so the two S3.4 checkpoints cannot
share a run with each other or with the frozen `tabicl` row:

| pass | methods | weights |
|---|---|---|
| `base` | UNIFAC, `nrtl_fit_target`, TabPFN, TabICL, Causilo, TabDPT, `fb_three`, XGBoost, `constant` | released |
| `s34_thermo` | `tabicl_s34` → `tabicl_thermo`, `constant` | S3.4 thermodynamic, `step-2000` |
| `s34_general` | `tabicl_s34` → `tabicl_general`, `constant` | S3.4 control, `step-2000` |

27 cells, every one `SUMMARY: ok`, no failures. The checkpoint each cell loaded
and the prior it was trained on are printed in its own slurm log — the
provenance gap that cost the first S3.4 attempt a re-run.

`nrtl_fit_target` is `TargetOnlyRegressor` wrapping `nrtl_fit`: it fits the
parametric model to the k measurements on **this** mixture and ignores the
thousand context rows from others. S2.4's reason for dropping plain `nrtl_fit`
from Framing B stands — one parameter set fitted to a thousand rows of
different binaries is a category error — and this wrapper fills the hole that
left, which was that Framing B had no representative of the practice RQ5 is
posed against.

## 2. Guards, stated first

**The ladder is paired.** Every row of `s36_pairing.csv` — 39 cells, one per
(dataset, seed, k) — is `True` on both `ladder_identical` and
`passes_identical`. So the rungs of each ladder rest on the same mixtures, and
the three passes queried the same mixtures at each k. This is not decoration:
without `min_rows` the eligibility floor moves with k, and on these splits
k = 0 and k = 10 would have shared 27 of 50 query systems on D2 and 1 of 50 on
D1, while S2.6 measured 0.045 of MAE movement from a partition change alone —
larger than most of the k effects below. `report_learning_curves.py` refuses to write a
learning curve if this check fails.

**Coverage, and a denominator that is not in the artifacts.** Systems scored
per seed: D1 14 / 19 / 23, D2 **50** every seed, D3 34 / 37 / 42. D2's 50 is
the `n_query_systems` cap biting (`DEFAULT_N_QUERY_SYSTEMS = 50`), not its
eligible pool, which is larger — and the saved predictions carry no
eligibility column, so no S3.6 artifact records it. **D2's 50 must not be read
as "50 of 50".** On D1 and D3 the cap does not bind, so there the two counts
coincide. A D1 cell from 14 systems and a D2 cell from 50 are not the same
evidence, and the per-cell counts are in `s36_coverage.csv`.

**Refusals are recorded, not silently dropped** (`s36_unavailable.csv`):

- `nrtl_fit_target` declines every system at k = 0 on all three datasets —
  51 on D1, 140 on D2, 104 on D3. Nothing to fit. That is the comparison, not
  a hole in it: practice at k = 0 *is* UNIFAC.
- UNIFAC declines 6 of 51 systems on D1 and 8 of 140 on D2 (no modified-UNIFAC
  group assignment), and **all 104 on D3** — it cannot resolve the
  phosphonium-cation SMILES. So on D3 practice has no k = 0 answer at all, and
  `s36_vs_practice.csv` has no D3 k = 0 rows. Every TFM produces one there
  (best: TabPFN 0.1679).

## 3. The statistic, and why it is not the pooled one

Per-system MAE, median over systems, then mean ± std over the three seeds:
`median_mae`. `pooled_mae` is carried in `s36_learning_curve.csv` alongside it
for continuity with S2.4 and S3.5 but is not the headline. D2 systems run from
16 to several hundred query rows, so a row-weighted pooled mean lets the
largest few decide every comparison — the substitution that produced three
recorded errors in this project.

`clears_seed_scatter` is the honesty column throughout: a gap smaller than the
larger of the two seed stds is not counted as a win, whatever its sign.

## 4. The answer · **frozen TFMs, 10 of 12**

From `s36_headline.csv` — cells are (dataset, k) pairs where practice exists,
12 of them:

| method | role | beats practice | clears seed scatter | datasets with crossover (clearing) |
|---|---|---|---|---|
| TabPFN | reference | 11 | **10** | 3 |
| TabICL | reference | 11 | **10** | 3 |
| Causilo | reference | 11 | **10** | 3 |
| TabDPT | reference | 10 | **9** | 3 |
| `tabicl_general` | reference | 10 | 4 | 1 |
| `tabicl_thermo` | **proposed** | 1 | **1** | **0** |
| `fb_three` | **proposed** | 0 | **0** | **0** |
| XGBoost | reference | 0 | 0 | 0 |

Crossover k, clearing scatter (`s36_crossover.csv`): **D1 = 0** for TabPFN,
TabICL, Causilo and TabDPT; **D2 = 2** for all four; **D3 = 1** for TabPFN,
TabICL and Causilo, 5 for TabDPT.

`reports/figures/s36_learning_curves.png` draws all three ladders. Two things
live in its geometry and not in the tables: **how** the crossover is reached —
on D2 the frozen TFMs almost touch practice at k = 1 and clear it at k = 2,
which is a different claim from "crossover = 2" — and the **kink in the
envelope** at that same k, where practice reverts to UNIFAC because the
two-point fit has blown up (§8). Each method's crossover is ringed.

On D1 the TFMs beat practice with **no measurements at all** — TabICL 0.1766
against UNIFAC's 0.2245 at k = 0, outside UNIFAC's own 0.0246 seed std. D1 is
infinite dilution, the regime where UNIFAC is weakest and where cross-system
context is most informative. On D2, where UNIFAC is strongest (0.0593 at k = 0,
better than every learned method), the TFMs need two measurements; from k = 2
TabICL runs 0.0299 → 0.0160 → 0.0113 against a practice that moves 0.0580 →
0.0233 → 0.0174.

**UNIFAC does not move with k**: 0.0593 → 0.0581 on D2 across the whole ladder,
with an interval width fixed at 0.658 at every k. S3.5 reported the same thing
as a k delta of exactly +0.000. It is the reason practice needs its second
half at all.

## 5. The two proposals · **1 of 12 and 0 of 12**

`tabicl_thermo` wins exactly one cell — D2 at k = 2, −0.0134 against UNIFAC —
and then loses again at k = 5 (+0.0052) and k = 10 (+0.0079), so it has no
crossover by Stage 1's sustained-win rule. On D1 it loses all four cells and on
D3 all three.

`fb_three` — the toy architecture carrying the Framing B thermodynamic prior
S3.3 selected (`thermo_frac` 1.00, three models) — never wins a cell on any
dataset. Its D2 curve is 0.1569 → 0.0771 where frozen TabICL runs 0.0686 →
0.0113, a factor of 2.3 at k = 0 widening to 6.8 at k = 10. On D1 and D3 it is
further behind still (0.8165 and 0.6891 at k = 0). The toy architecture scaled
to Framing B does not compete with production TFMs, and S3.3's choice of prior
settings does not change that.

**This is the clearest statement RQ5 can make about the proposal: of eight
learned methods on the ladder, the two carrying this project's thermodynamic
prior are two of the three that never beat current practice.** The third is
XGBoost.

## 6. Which ingredient · **thermo is worst of three in 13 of 13**

`s36_variant_contrast.csv` puts the three TabICL columns side by side. The two
continued-pretrained variants differ from each other only in prior content, and
from `tabicl` only in having been trained further at all, so the three-way gap
separates *the prior* from *more training* from *the released model*.

`reports/figures/s36_variant_contrast.png` draws it as two shaded bands: the
band between the released model and the control is what the **recipe** cost,
and the band above it, between the control and the thermodynamic variant, is
what the **prior** cost on top. Practice runs through as a dashed line, so the
k at which the thermodynamic variant falls behind it is visible per dataset.

| | D1 k=0 | D1 k=5 | D2 k=0 | D2 k=10 | D3 k=0 | D3 k=5 |
|---|---|---|---|---|---|---|
| frozen | 0.1766 | 0.0996 | 0.0686 | 0.0113 | 0.1819 | 0.0713 |
| control | 0.2334 | 0.1073 | 0.0728 | 0.0158 | 0.2072 | 0.0982 |
| thermodynamic | 0.2752 | 0.2003 | 0.0793 | 0.0253 | 0.2329 | 0.1603 |

`thermo_is_worst` is `True` in **every one of the 13 cells**. `thermo` −
`frozen` runs +0.0082 to +0.1008 and `thermo` − `control` +0.0065 to +0.0931,
all positive. The ordering frozen < control < thermodynamic holds in all 13
cells but one: D2 at k = 1, where the control (0.0351) edges the frozen model
(0.0363) — by 0.0012, which is inside both seed stds.

Two things follow. **Continued pretraining at this recipe costs accuracy even
with a general prior** — the control is behind the released model in 12 of 13
cells, so 2,000 steps at batch 32 is a perturbation, not an improvement, which
is the open reading S3.4 §7 listed first. **And the thermodynamic prior costs
more than the general one, in every cell.** The second is not explained by the
first.

## 7. Calibration, briefly

`s36_learning_curve.csv` carries `median_coverage_90` and
`median_interval_width_90`. Most methods over-cover with wide intervals;
nominal 90% coverage sits at 1.000 for the majority of cells, so the ranking
information is in width, not coverage.

Two things worth recording. **TabDPT's coverage collapses as it sharpens**:
on D3 it runs 1.000 → 0.738 → 0.650 → 0.495 as k goes 0 → 5, with width 1.189 →
0.099. It becomes the sharpest method and badly overconfident at the same time.
**`tabicl_thermo` buys coverage with width**, exactly as S3.4 found: 1.000
coverage in every cell at widths 0.473 → 0.181 on D2 against the frozen model's
0.336 → 0.075 — roughly double, for coverage that is already saturated.
`nrtl_fit_target` is the only method that under-covers while being accurate
(0.815 at k = 5 and 0.872 at k = 10 on D2), which is the overconfidence the
Stage 1 synthesis predicted for a residual plug-in interval that ignores
parameter uncertainty.

## 8. The pathology in practice, and why `min()` was the right definition

`nrtl_fit` adapts its form to what the context supports: one point → the
`symmetric` form with `tau12 = tau21` (one parameter); two or more → the
`constant` form with `tau12`, `tau21` independent of T (two parameters). On D2
the switch happens one point too early:

| k | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| `nrtl_fit_target` | 0.0415 | **0.2301** | 0.0233 | 0.0174 |
| `constant` baseline | 0.2068 | 0.2074 | 0.2109 | 0.2105 |

At k = 2 a two-parameter model is fitted to exactly two points — zero degrees
of freedom, an exactly determined system that interpolates its two points and
is unconstrained everywhere else. The result is level with predicting a
constant, and the gap to `constant` (0.0227) is inside `constant`'s own seed
std (0.0252), so the honest statement is *as bad as the floor*, not *worse than
it*. D1 and D3 do not show this because their targets span far more (their
`constant` baselines are 1.4806 and 1.3591), so even a wild fit beats the floor
there.

Taking practice as `min(unifac, nrtl_fit_target)` at each k means a
practitioner's actual choice is the baseline, so this cell's practice is
UNIFAC's 0.0580 rather than the degenerate fit. Had practice been defined as
"the NRTL fit once k > 0", every TFM would have won k = 2 on D2 by a factor of
8 and the comparison would have been measuring a conditioning failure.

## 9. What this does **not** show

- **Not a verdict on the thermodynamic prior as an idea.** It is a verdict on
  two implementations: one recipe of continued pretraining on one architecture
  (2,000 steps at batch 32, about 0.2% of TabICL's own 512 × 60k), and one toy
  architecture at Framing B scale. S3.4 §7's open readings are untouched by
  this step, and §6 above adds weight to the first of them.
- **Not a calibration comparison between parametric and learned methods.** The
  Stage 1 synthesis restricted that to methods whose uncertainty is intrinsic
  to their own formulation; `nrtl_fit`'s interval here is still the residual
  plug-in, and the delta-method or bootstrap interval the synthesis asked for
  before ranking it was not built.
- **Not a statement about k > 10, or about k = 10 outside D2.** D1 and D3 stop
  at k = 5 by design: only **94 of 6,416** D1 systems and **96 of 8,881** D3
  systems carry more than the 15 rows a k = 10 rung needs, which would leave
  8–16 systems per seed — less evidence than the seed scatter it would be read
  against. (The ladder as run needs only 11 rows, which 190 and 382 systems
  clear; those two counts were attached to the 15-row sentence in the configs
  until this was measured. `s36_ladder_eligibility.csv`.)
- **Not a D2-wide result.** 50 systems per seed, the cap, out of a larger
  eligible pool this step did not record.
- **Not a consistency or OOD result.** No dense grid was run; those axes are
  S2.4b, S2.6, S3.3 at k = 0 and S3.5.
- **No GP.** Excluded on cost: 3 seeds × ~70 systems is about 33 GP-hours
  against roughly 6 for everything else (`configs/eval/s36_d2.yaml`). The
  UNIFAC-mean-function GP that plan §8 actually names remains unbuilt.
- **The optional half of the step was not done**: refitting NRTL to TFM
  predictions for process simulators (`RESEARCH_PLAN.md` S3.6).

## 10. Where everything is

| content | file |
|---|---|
| guards | `reports/tables/s36_pairing.csv`, `s36_coverage.csv`, `s36_unavailable.csv` |
| per-seed raw | `s36_per_seed.csv` |
| learning curves (MAE, coverage, width, NLL) | `s36_learning_curve.csv` |
| against practice, per cell | `s36_vs_practice.csv` |
| crossover k | `s36_crossover.csv` |
| headline counts | `s36_headline.csv` |
| the three TabICL columns | `s36_variant_contrast.csv` |
| learning curves, with the practice envelope and the crossovers | `reports/figures/s36_learning_curves.png` |
| frozen / control / thermodynamic, as two cost bands | `reports/figures/s36_variant_contrast.png` |
| runs | `scripts/s36_kshot.sbatch`, `configs/eval/s36_*.yaml` |
| k-point practice baseline | `src/thermotfm/models/baselines/target_only.py` |
