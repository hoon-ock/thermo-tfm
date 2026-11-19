# S3.3 — both knobs point the same way, and a general prior does not predict at all

**Answer: `thermo_frac = 1.00` with all three thermodynamic models (`fb_three`).**
The domain-ratio sweep is not a gentle gradient. At `thermo_frac` 0.00 and 0.25
the toy TFM **collapses to a constant** on cross-system D2 — its predictions
vary by **4.3e-09** and **3.6e-09** within a system against the measured data's
**0.1388**, and its MAE (0.2827, 0.2834) is indistinguishable from the
`constant` baseline's **0.2838**. The transition happens between 0.25 and 0.50.
At the other end `fb_three` matches the data's own variation almost exactly
(**99.8%** of it), and wins every consistency column in the table.

**The pre-registered eligibility guard is what made this answer possible rather
than the opposite one.** The two collapsed arms have the *best* Gibbs–Duhem
residual in the whole table — **1.0e-05**, against 0.358 for the selected arm —
because a horizontal line satisfies Gibbs–Duhem exactly. A rule that ranked on
consistency alone would have selected a model that had stopped predicting.

Reproduce with `python experiments/run_inference.py --config configs/eval/s33_ablation.yaml`
(917 s) then `python experiments/archive/s33_report.py` (1.7 s). Tables
`reports/tables/s33_*.csv` and `s33.md`; figure
`reports/figures/s33_ratio_response.png`, whose second panel is the one that
carries the conclusion. Deleting the tables and re-running reproduces them
byte-identically from the saved predictions, with no model call.

---

## 1. The question, and why it had to run before S3.4

`configs/prior/s34_thermo.yaml` ships with two values marked
*"PLACEHOLDERS UNTIL S3.3 REPORTS"*: `thermo_frac` and the model `weights`.
S3.4 stage 1 writes ~33 GB of prior from whatever they say, and stage 2 spends
six GPU allocations training on it. This step measures them on a model cheap
enough to run six arms × three seeds for 21.8 CPU-hours
(`s33_pretrain_cost.csv`).

Six arms, two knobs, nothing else moving:

| sweep | arms | knob |
|---|---|---|
| domain ratio | `fb_ratio000` / `025` / `050` / `100` | `thermo_frac` 0 → 1 at a fixed 2-model set |
| model count | `fb_nrtl` / `fb_ratio100` / `fb_three` | 1 / 2 / 3 models at `thermo_frac` 1 |

`fb_ratio100` is the hinge: the ratio sweep's 100% arm **is** the count sweep's
two-model arm, so one run serves both and the two sweeps share a corner rather
than being two experiments bolted together.

**The decision rule was fixed before the numbers were read** (user, 2026-11-06):
consistency and 90% coverage decide, MAE breaks ties, with an eligibility stage
first. That ordering follows the reframed claim in plan Section 1. Section 4
below is the reason the eligibility stage was written into the rule in advance
rather than added once the table looked wrong.

## 2. Guards, stated first

Every number below is void if these fail.

**The arms are a controlled comparison, checked two ways**
(`s33_controlled_check.csv`, 24 rows, all `ok`). The committed
`configs/pretrain/fb_*.yaml` agree outside the prior, each finding its 5
siblings — the check `s13_pretrain.assert_controlled` ran at submission time.

> **The sibling count changed on 2026-11-08, and the check did not.** S3.5 added
> four more variants over the same `configs/pretrain/_base_fb.yaml`, so
> regenerating this table now reports **9** siblings per arm rather than 5, and
> carries an extra `covers_the_ablation` column. Nothing about S3.3 moved: the
> requirement is that every arm of the sweep agrees with every sibling outside
> the prior, and it still holds — against a *larger* group, so the check is
> strictly stronger than when this was written. The guard previously asserted
> `n_siblings == len(ARMS) - 1`, which said "the sibling group is exactly
> S3.3"; that was an accident of timing, not a property of the comparison, and
> it now asserts coverage instead. `fb_ratio100` belongs to both sweeps by
> design, which is why the two groups cannot simply be separated by
> `run_group`.
And, newly, the 18 **saved** `config.yaml` snapshots agree with each other
outside `{run_name, prior_config, prior, seed}` plus the three post-hoc outputs.
The second check is the one that matters for a report: a config on disk today
is not necessarily the config a checkpoint was trained under, and nothing in
this project had ever verified the result directories themselves.

**Each arm drew the mixture it asked for** (`s33_prior_rejections.csv`):
`thermo_frac_realised` is 0.000 / 0.250 / 0.501 / 1.000 against requested
0.00 / 0.25 / 0.50 / 1.00.

**All 18 runs completed** — 4000 steps, batch 8, one `table_spec`, one
architecture, one train config.

## 3. Domain ratio · **a general prior at 42 features does not predict at all**

Mean ± std over 3 seeds, 50 held-out D2 systems per seed, `xsys_pair_k0`
(`s33_domain_ratio.csv`, `s33_prediction_spread.csv`).

| arm | `thermo_frac` | MAE | prediction spread | spread / data | 90% coverage |
|---|---|---|---|---|---|
| `constant` | — | 0.2838 ± 0.0536 | 0 by construction | 0 | 0.930 |
| `fb_ratio000` | 0.00 | 0.2827 ± 0.0538 | **4.3e-09** | 3.1e-08 | 0.951 |
| `fb_ratio025` | 0.25 | 0.2834 ± 0.0527 | **3.6e-09** | 2.6e-08 | 0.951 |
| `fb_ratio050` | 0.50 | 0.2453 ± 0.0859 | 0.0873 | 0.629 | 0.896 |
| `fb_ratio100` | 1.00 | **0.2194 ± 0.0469** | 0.0866 | 0.623 | 0.848 |

The first two rows are not "worse", they are **not predicting**. A spread of
4e-09 means the model emits one number per system to nine decimal places, and
the MAE confirms it: 0.2827 against `constant`'s 0.2838 is a 0.4% difference on
a column whose seed std is 0.054.

**This is a stronger statement than "the thermodynamic prior helps", and also a
narrower one.** It says that on *this* task — cross-system, zero target-system
measurements, 42 descriptor columns — a general random-MLP prior gives the toy
model nothing to generalise from, so it falls back on the context mean. Whether
a production TFM does the same is untested here and is exactly what S3.4 asks.

**25% thermodynamic content buys nothing.** `fb_ratio025` is inside seed noise
of `fb_ratio000` on every column in the table. Whatever the mechanism, it is not
linear in the mixing fraction, and the useful region starts somewhere in
(0.25, 0.50) — this sweep does not locate it more precisely than that.

## 4. The trap · **the collapsed arms have the best Gibbs–Duhem residual**

Median over systems within a seed, then mean ± std over seeds — the corrected
S2.1 statistic (`s33_consistency.csv`).

| arm | GD residual (norm.) | pure-limit violation | roughness (norm.) | spread / data |
|---|---|---|---|---|
| `constant` | 3.0e-14 | 0.2135 | 4.3e-12 | 0 |
| `fb_ratio000` | **1.0e-05** | 0.2110 | 0.0021 | 3.1e-08 |
| `fb_ratio025` | **1.0e-05** | 0.2125 | 0.0022 | 2.6e-08 |
| `fb_ratio050` | 0.634 | 0.0852 | 121.6 | 0.629 |
| `fb_ratio100` | 1.603 | 0.0207 | 214.2 | 0.623 |
| `fb_three` | 0.358 | **0.0105** | 17.8 | **0.998** |

Read on its own, the first column says the general-prior arms are five orders of
magnitude more thermodynamically consistent than anything else tested. They are
— in the sense that a horizontal line is. `tables.consistency_table` carries
this warning in its own docstring, and S3.3 is where it would have done real
damage: the pre-registered rule names consistency as the *primary* criterion,
so without the eligibility stage the selected arm would have been one with
`pred_spread = 4e-09`.

**The pure-component limit column is the one that does not fall for it**
(0.211 for the collapsed arms against 0.010 for `fb_three`), because a constant
cannot satisfy both pure limits at once. That is worth carrying into Stage 3's
reporting: of the five consistency metrics, **three** are trivially satisfiable
by collapse — `gd_residual_norm`, `gd_integral_mismatch_norm`, `roughness_norm`
— and two are not. `pure_limit_max` resists because a constant cannot sit at
both pure limits; `slope_oscillation` resists for the opposite reason, since a
flat curve plus numerical jitter changes slope sign constantly and the
collapsed arms score **36.1** and **37.7** against a ceiling of 2.66, the worst
in the table.

## 5. Model count · **three models, and the third one is not free**

At `thermo_frac` 1.00 (`s33_model_count.csv`).

| arm | models | MAE | spread / data | GD residual | pure limit | roughness | oscillation |
|---|---|---|---|---|---|---|---|
| `fb_nrtl` | 1 | **0.2032 ± 0.0184** | 0.907 | 0.540 | 0.0291 | 57.4 | 3.07 |
| `fb_ratio100` | 2 | 0.2194 ± 0.0469 | 0.623 | 1.603 | 0.0207 | 214.2 | 2.42 |
| `fb_three` | 3 | 0.2039 ± 0.0121 | **0.998** | **0.358** | **0.0105** | **17.8** | **2.08** |

`fb_three` wins every consistency column, has the narrowest intervals (0.732
against 0.808 and 0.903, `s33_calibration.csv`), the tightest seed spread, and
is the only arm whose predictions vary as much as the measurements do.

**The count axis is not monotone and this should not be smoothed over.** The
two-model arm is worse than both its neighbours on MAE, GD residual and
roughness. With three seeds and a 0.047 seed std on its MAE, that dip is not
separable from noise, so the honest reading is "1 and 3 are good, 2 is not
distinguishable from either" rather than a U-shape with a mechanism.

**Adding UNIQUAC costs generation throughput** (`s33_prior_rejections.csv`):
`fb_three` rejects **0.227** systems per thermo table attempt against **0.099**
for NRTL-only. About two thirds of that increase is `ln_gamma_out_of_range`
(4257 against 1243 per run), the rest `degenerate` (3437 against 2015). S3.4
stage 1 generates more draws per accepted table on the selected setting and its
CPU budget should allow for it; this ablation does not measure the throughput
cost in seconds.

## 6. Calibration · **four arms in the G4 band, and the band alone decides nothing**

`s33_calibration.csv`, nominal 90% intervals, G4 band 0.80–0.95.

| arm | coverage | width | median NLL |
|---|---|---|---|
| `constant` | 0.930 | 1.508 | +0.234 |
| `fb_ratio000` | 0.951 | 1.768 | +0.348 |
| `fb_ratio025` | 0.951 | 1.776 | +0.224 |
| `fb_ratio050` | 0.896 | 1.019 | −0.231 |
| `fb_ratio100` | 0.848 | 0.903 | **−0.485** |
| `fb_nrtl` | 0.864 | 0.808 | −0.375 |
| `fb_three` | 0.854 | **0.732** | −0.444 |

The collapsed arms reach 0.951 by being **twice as wide**, and `fb_ratio000`'s
NLL is *worse than `constant`'s*. Meanwhile `constant` itself sits inside the
G4 band at 0.930. **Coverage is not a ranking statistic without width beside
it**, which is the same lesson the 2026-11-06 Stage 1 correction records, here
arriving from the opposite direction.

## 7. The decision · **`fb_three`, with the accuracy disagreement on the record**

`s33_arm_selection.csv` shows every intermediate.

| arm | order | eligible | MAE | gap to best | gap > seed std | in band | osc ≤ 2.66 | cons. rank |
|---|---|---|---|---|---|---|---|---|
| `fb_three` | **1 (selected)** | yes | 0.2039 | 0.0007 | no | yes | yes | 2.0 |
| `fb_ratio100` | 2 | yes | 0.2194 | 0.0162 | no | yes | yes | 4.0 |
| `fb_nrtl` | 3 | yes | 0.2032 | 0.0000 | — | yes | **no** (3.07) | 3.5 |
| `fb_ratio050` | 4 | yes | 0.2453 | 0.0421 | no | yes | **no** (2.66) | 4.5 |
| `fb_ratio000` | 5 | **no** | 0.2827 | 0.0795 | yes | no | no | 3.0 |
| `fb_ratio025` | 6 | **no** | 0.2834 | 0.0802 | yes | no | no | 4.0 |

**The rule's two halves nominally disagree, and the disagreement is slight.**
`fb_nrtl` is the accuracy-best arm, but by **0.000704** — smaller than its own
seed std (0.0184) and than `fb_three`'s (0.0121), so
`mae_gap_exceeds_seed_std` is false. The primary criterion then separates them
cleanly: `fb_nrtl`'s slope oscillation is 3.07, above the 2.66 ceiling measured
in S2.4b, and it is worse on every other consistency column. Calling this a
"disagreement" overstates it; the two arms are tied on accuracy and `fb_three`
wins the tiebreak that was declared primary.

`fb_ratio050` fails the oscillation check at **2.660345** against a ceiling of
2.66. That is a knife-edge, not a verdict, and nothing in this report rests on
it — the arm ranks fourth on consistency regardless.

**Recommended for `configs/prior/s34_thermo.yaml`:** `thermo_frac: 1.00`,
`weights: {nrtl: 0.34, wilson: 0.33, uniquac: 0.33}` — `fb_three`'s settings.
The file is deliberately **not** edited by this step: its own header asks the
S3.4 log to say which arm the values came from, and
`configs/prior/s34_general.yaml` must not inherit the tuning or it stops being
a control. **That edit is the user's.**

## 8. A bug fixed on the way

`CrossSystemMixture.sample_table` recorded rejections but never incremented
`stats.accepted`: it inlines what Framing A gets from `base.sample_valid_table`
and carried over only the reject half. `rejection_rate` was therefore
structurally **1.0** in every arm that drew a thermo table and 0.0 in the one
that did not — it measured nothing, and all 18 runs wrote that value into their
`prior_stats.json`.

Fixed, and pinned by
`tests/test_cross_system_prior.py::test_rejection_rate_has_a_denominator`, which
uses a seed that actually rejects — a seed with no rejections passes at rate 0.0
without exercising the denominator at all. A counter consumes no RNG draw, so
no generated table and no checkpoint changed, and the 21.8 CPU-hours were not
re-run. The S3.2 log said rejection accounting was "reused untouched"; it was
not, and that log now carries the correction in place. **This report reads the
per-reason counts, which were always sound, and never the rate.**

Two other saved numbers are not read, for the same class of reason:
`final_eval_loss` is each arm's loss on **its own prior**, so its clean fall
from 3.67 to 2.05 with `thermo_frac` mostly says thermodynamic tables are more
predictable than random-MLP ones — it is carried in `s33_pretrain_cost.csv`
under the name `final_eval_loss_on_own_prior` with
`loss_comparable_across_arms = False` beside it. And `n_thermo_tables` counts
table *attempts* including resample retries, so it appears only as a
denominator.

## 9. What this settles

**Established.**

- `thermo_frac = 1.00` and three models is the best of the six settings tested,
  by a rule fixed before the numbers were seen (`s33_arm_selection.csv`).
- A general random-MLP prior at 42 features **collapses to a constant** on
  cross-system D2, and 25% thermodynamic content does not rescue it
  (`s33_prediction_spread.csv`).
- Three of the five consistency metrics are trivially satisfiable by collapse
  (`gd_residual_norm`, `gd_integral_mismatch_norm`, `roughness_norm`);
  `pure_limit_max` and `slope_oscillation` are not (`s33_consistency.csv`).
- Adding UNIQUAC roughly doubles the generation rejection load, to 0.227 per
  thermo table attempt (`s33_prior_rejections.csv`).
- The 18 runs are a controlled comparison, verified from the saved configs and
  not only from the committed ones (`s33_controlled_check.csv`).

**Not established.**

- **Random vs. distilled parameters**, the plan's third S3.3 ablation, **was not
  measured.** No `*_distill` generator exists —
  `src/thermotfm/generators/base.py:18` only reserves the name. Scoped out by
  the user on 2026-11-06; it carries forward as its own step.
- **RQ4 / model-form OOD is not answered here**, as
  `configs/eval/s33_ablation.yaml` records in its own header: the synthetic
  splits are Framing A and carry no descriptors, so a 42-feature model cannot
  read them. That is S3.5's job.
- **Where between 0.25 and 0.50 the useful region begins.** Four points do not
  locate a threshold.
- **Why** the low-thermo arms collapse. That they do is measured; the mechanism
  is not.
- **Whether any of this transfers to TabICLv2.** Different architecture, ~1000×
  the parameters, and a continued-pretraining regime rather than training from
  scratch. S3.4 is the test, and these settings are its input, not its result.
- The non-monotone dip at two models is inside seed noise; no mechanism is
  claimed.

## 10. Where everything is

| what | where |
|---|---|
| this run | `results/eval/s33_ablation/` (27,517 prediction rows, 826 consistency rows, 917 s) |
| checkpoints | `results/pretrain/fb_*_seed{0,1,2}/`, 18 runs, all `COMPLETE` |
| tables | `reports/tables/s33_*.csv` (9), `reports/tables/s33.md` |
| figure | `reports/figures/s33_ratio_response.png` |
| report script | `experiments/archive/s33_report.py` |
| eval config | `configs/eval/s33_ablation.yaml` |
| prior configs | `configs/prior/fb_*.yaml`, pretrain `configs/pretrain/fb_*.yaml` |
| cluster driver | `scripts/s33_ablations.sbatch` |
| tests | `tests/test_s33_report.py` (12), `tests/test_cross_system_prior.py` (14) |
| the bug's correction | `docs/log/2026-11-05-s32-framing-b-prior.md`, §1 |
| builds on | `docs/log/2026-11-05-s32-framing-b-prior.md`, `docs/log/2026-11-05-s31-pretraining-access.md` |
