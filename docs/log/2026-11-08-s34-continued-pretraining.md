# S3.4 — the thermodynamic prior made a production TFM worse, on accuracy *and* on consistency

**Answer: negative, and not close.** TabICLv2 continued-pretrained on the
thermodynamic prior has **lower MAE in 1 of 12 cells** and **lower NLL in 1 of
12** against a control that differs only in what the prior contained. The
control wins by more than the larger seed std in 3 cells; the thermo arm never
does. On D2 consistency — the axis Stage 1 identified as the prior's
distinctive contribution — the thermo arm is worse on Gibbs–Duhem (**0.2148**
against **0.1880**), worse on pure-component limits (**0.0388** against
**0.0202**) and **four times rougher** (21.4804 against 5.0296), with
**51.4%** of its curves inside the 2.66 oscillation ceiling against the
control's **99.1%**.

It covers more in all 12 cells and is wider in all 12, median width ratio
**1.49**. That pairing is the shape of coverage bought with width rather than
earned, which is why NLL — which scores both together — is the column that
settles it, and NLL says the same thing as MAE.

**This is a real negative result about the approach at production scale, and
the plan said in advance it would have to be reported as one** (§10, "Domain
prior has no effect → analyze why; the failure analysis is itself a result";
and the Stage 1 go/no-go note: "If the production TFMs in Stage 3 also fail …
that is a real negative result about the approach and must be reported as
one"). It is **not** a repeat of Stage 1's small-*k* accuracy gap. Stage 1 lost
accuracy and kept consistency and calibration. Here all three go the wrong way.

Reproduce: `sbatch scripts/s34_eval.sbatch` (18 cells, 3.34 h CPU total) then
`python experiments/archive/s34_report.py`. Tables `reports/tables/s34_*.csv` and
`s34.md`; figure `reports/figures/s34_arm_contrast.png`.

---

## 1. What ran, and what it ran on

| stage | job | what |
|---|---|---|
| prior | 18861453 | 24 CPU tasks, 2000 batch files × 3 thermo seeds, ~26 min wall |
| pretrain | 18861704 | 3 × L40S, 2000 steps at batch 32, ~36 min each |
| eval | 18862127 | 18 CPU cells, 3.34 h total, median 9.8 min per cell (`s34_cost.csv`) |

The control arm was **not** re-run: its prior is `thermo_frac: 0.00` and its
three checkpoints are the ones from the first S3.4 attempt. That reuse is
sound, and it was checked rather than assumed — setting the control config's
(inert) `weights` block to three models reproduces `general_s0/batch_000000.pt`
byte for byte, so `thermo_frac: 0.00` means the thermodynamic sub-prior is
built but neither sampled nor RNG-consuming.

**The prior each checkpoint learned is recorded, not claimed**
(`s34_provenance.csv`). All three thermo seeds carry
`thermo_frac 1.00` with `{nrtl: 0.34, wilson: 0.33, uniquac: 0.33}` — S3.3's
`fb_three` answer — evidenced by the resolved config in each prior directory's
`_slice_*.json`. All three control seeds are `thermo_frac 0.00`, evidenced by
byte-identification. This matters because **the first S3.4 attempt trained on
the wrong prior and nothing in its artifacts said so** — it took regenerating a
batch file and comparing bytes to find out. That attempt's evidence is kept in
`reports/tables/s34_prior_discarded.csv`, and `s34_make_prior.py` now writes the
resolved config into each `_slice_*.json` so the question cannot recur.

## 2. Guards, stated first

A two-arm comparison fails quietly in three ways, and all three are checked
before any delta below is read.

| guard | table | verdict |
|---|---|---|
| each cell scored the checkpoint it names | `s34_checkpoint_match.csv` | 18/18 |
| the arms saw the same query points | `s34_arm_pairing.csv` | 36/36 cells identical, targets included |
| neither arm has stopped predicting | `s34_prediction_spread.csv` | thermo 0.0361, general 0.0322, truth 0.0539 |
| the consistency grid scored everything | `s34_coverage_audit.csv` | 12/12 complete, 0 missing |

The pairing guard is the one that makes the headline a comparison rather than
two runs: S2.6 measured run-to-run MAE movement from partition alone at
**0.045**, which is larger than the entire median effect reported here
(**0.0302**). Had the arms drawn different samples, nothing below would mean
anything.

The spread guard is the one S3.3 taught us to run. At 42 features a general
prior collapsed to a constant there, and a collapsed model holds the *best*
Gibbs–Duhem residual in any table, because a horizontal line satisfies
Gibbs–Duhem exactly. Neither arm collapsed here: both predict about 60–67% of
the data's own within-system variation. **The thermo arm's bad consistency
scores are therefore real, not an artifact of a model that stopped varying —
and so are the control's good ones.**

## 3. Accuracy · **1 of 12**

`s34_headline.csv`, `s34_arm_contrast.csv`, figure `s34_arm_contrast.png`.

| statistic | value |
|---|---|
| cells, all paired | 12 |
| thermo lower MAE | 1 |
| thermo lower MAE beyond the larger seed std | 0 |
| control lower MAE beyond the larger seed std | 3 |
| median MAE delta (thermo − general) | **+0.0302** |

The single thermo win is D2 `unseen family` at −0.0031, which is inside both
arms' seed std. The three control wins beyond seed scatter are D1 `pair k=0`
(+0.0612), D1 `pair k=5` (+0.0692) and D3 `pair k=5` (+0.0360).

Both arms are far above the `constant` floor — on D2 `pair k=0`, skill 0.563
(thermo) and 0.596 (general) against the floor's 0.2838
(`s34_accuracy.csv`) — so this is not a broken model. It is a model that
learned something slightly worse.

## 4. Calibration · **coverage bought with width**

| statistic | value |
|---|---|
| cells where thermo covers more | **12 / 12** |
| cells where thermo is also wider | **12 / 12** |
| median width ratio thermo ÷ general | **1.4877** |
| widest cell | 1.9324 |
| cells inside the 0.80–0.95 band: thermo | 7 |
| … control | 10 |
| cells where thermo has lower NLL | **1 / 12** |

Every one of the thermo arm's band misses is an **over**-coverage: 0.977 on D1
`pair k=5`, 0.981 on D2 `pair k=5`, 0.988 on D3 `pair k=5`
(`s34_calibration.csv`). Read coverage alone and the thermo arm looks better
calibrated in every cell. Read it with width, as the 2026-11-06 Stage 1
correction and S3.3 both insist, and it is an under-confident model, and NLL
agrees.

## 5. Consistency · **the axis the prior exists to fix, and it is worse**

D2 only; D1 and D3 sit at x₁ → 0 and have no composition curve
(`s34_consistency.csv`, `s34_oscillation_pass_rate.csv`).

| metric | control | thermo | better |
|---|---|---|---|
| `gd_residual_norm` | 0.1880 | 0.2148 | control |
| `pure_limit_max` | 0.0202 | 0.0388 | control |
| `slope_oscillation` | 1.1168 | **2.6861** | control |
| `roughness_norm` | 5.0296 | **21.4804** | control |
| `gd_integral_mismatch_norm` | 0.1525 | 0.1199 | thermo |
| curves inside the 2.66 ceiling | **99.1% ± 1.5** | **51.4% ± 20.5** | control |

The thermo arm's mean oscillation sits *outside* the analytic ceiling derived
from ~8,900 generated systems, and the pass rate says why: roughly half its
curves are outside it, with a seed std of 0.205 — unstable as well as rough.

This is the finding that hurts most, because consistency is what Stage 1
concluded the prior contributes even where accuracy does not. **That
conclusion does not survive contact with this architecture and this recipe.**
The one thermo win, the Gibbs–Duhem *integral* mismatch, is the metric least
sensitive to local roughness, which is consistent with the rest: the arm has
roughly the right curve on average and the wrong curve point to point.

## 6. Against the frozen model — a weaker column than it looks

`s34_vs_s24.csv`, `s34_partition_match.csv`. Both arms beat S2.4's frozen
TabICL in 5 of 12 cells. **That comparison is cross-sample and should not be
quoted as a delta**: across 36 cells, **0** share S2.4's partition and the
median overlap is **1 query system in 50**, exactly the effect S2.6 found when
`CrossSystemTask.stream_key` stopped including `k`.

What survives the caveat is only a direction: in every one of the 12 cells the
thermo arm is further from the frozen model's score than the control is, in
the worse direction. That is consistent with the paired result and adds no
independent evidence.

## 7. Four readings, and the one measurement that would separate them

None of these is settled by this run. They are listed so the next step is
chosen against them rather than around them.

1. **Equal steps are not equal perturbation.** Both arms took 2000 steps at
   batch 32 from the same checkpoint, which is the right control for *amount
   of training*. It is not a control for *distance travelled*. TabICL's native
   prior is `mlp_scm`-family; the control's random-MLP tables are close
   relatives of it, while the thermodynamic tables are a different
   distribution. The control may have barely moved while the thermo arm moved
   a long way — and 64,000 tables (32 × 2000) is about 0.2% of TabICL's own
   512 × 60,000 recipe (S3.1), far too few to arrive somewhere new. On this
   reading the result is about the recipe, not the prior.
2. **The prior is wrong for this data.** S3.2 recorded two sim-to-real risks
   before any of this ran: the prior carries 2.7× D2's share of
   negative-deviation systems, and its molecules are about half D2's size.
   Both stand.
3. **The architecture does not take this prior.** The toy TFM was pretrained
   from scratch; TabICLv2 is being bent away from an existing competence. A
   prior that helps when it is the *only* prior may hurt when it overwrites one.
4. **The claim is wrong.** Possible, and it has to stay on the list.

**The measurement that separates (1) from (2)–(4) is already paid for.** Each
arm kept checkpoints at steps 250, 500, 1000, 1500 and 2000. Scoring
`thermo_s*` and `general_s*` at intermediate steps on one D2 cell turns "does
continued pretraining help?" into a curve. If the thermo arm degrades
monotonically with steps, reading (1) is in trouble and the prior is the
problem; if it improves to a point and then turns, the recipe overshot; if it
is flat and bad from step 250, the prior never transferred at all. That is
~8 CPU cells, about 2 hours on the queue as it ran today.

## 8. What this does not show

- **Not** that continued pretraining is useless: both arms beat the `constant`
  floor comfortably and beat the frozen model in 5 of 12 cells, though that
  last count is cross-sample.
- **Not** a result about the toy TFM. S3.3's `fb_three` selection stands on its
  own data; nothing here revises it.
- **Not** a result about TabArena. No TabArena harness exists in this
  repository, so the "cost of domain specialisation" the plan asks for is
  unmeasured and S3.4 cannot be ticked for it.
- **Not** a result at converged scale. See reading (1).

## 9. The decision · **record it and proceed** (user, 2026-11-08)

**Chosen: B.** The negative result stands as measured, and the core claim in
`RESEARCH_PLAN.md` §1 is narrowed to the one toy architecture it is
established for — explicitly *not* to TFMs as a class, which is what it
claimed. RQ2's "does it hold across architectures" is no longer untested; it
has one production answer and that answer is no. Section 5's test — the same
prior helping at least two architectures — is not met.

The step sweep in §7 was **not run**. It stays cheap and available: the
intermediate checkpoints (steps 250–2000, six arms) are kept on `/work`, and
re-running it is ~8 CPU cells. If S3.5 or a reviewer makes the
recipe-versus-prior question worth settling, it is one `sbatch` away.

The options, recorded as they were put:

- **A — run the step sweep in §7** before concluding anything (cheap, CPU only,
  and it discriminates the one reading that would change the meaning).
  *Declined.*
- **B — accept the negative result and report it**, moving to S3.5/S3.6 with the
  claim narrowed to what Stage 1 supports. **Chosen.**
- **C — change the recipe** (more steps, lower learning rate, a mixed
  `thermo_frac` below 1.00) and re-run, treating this as a tuning failure. Note
  S3.3 found the useful region begins somewhere in (0.25, 0.50) for the toy
  model and never located it.
- **D — change the prior** against S3.2's two recorded sim-to-real risks. This
  edges toward tuning a generator against evaluation data and needs care.

## 10. Where everything is

| artifact | path |
|---|---|
| counted result | `reports/tables/s34_headline.csv` |
| per-cell contrast | `reports/tables/s34_arm_contrast.csv` |
| accuracy / calibration | `reports/tables/s34_accuracy.csv`, `s34_calibration.csv` |
| consistency | `reports/tables/s34_consistency.csv`, `s34_oscillation_pass_rate.csv` |
| guards | `s34_checkpoint_match.csv`, `s34_arm_pairing.csv`, `s34_prediction_spread.csv`, `s34_coverage_audit.csv` |
| which prior each checkpoint learned | `reports/tables/s34_provenance.csv` |
| the discarded first attempt | `reports/tables/s34_prior_discarded.csv` |
| frozen reference and its caveat | `s34_vs_s24.csv`, `s34_partition_match.csv` |
| cost | `reports/tables/s34_cost.csv` |
| figure | `reports/figures/s34_arm_contrast.png` |
| everything in one page | `reports/tables/s34.md` |

Pretraining loss fell on each arm's own prior (thermo 0.141 → 0.117, 0.135 →
0.109, 0.124 → 0.117). Those numbers live only in
`logs/slurm-s34-18861704_*.out` — TabICL's trainer writes no `history.json` —
and are marked as log-only wherever they are quoted.
