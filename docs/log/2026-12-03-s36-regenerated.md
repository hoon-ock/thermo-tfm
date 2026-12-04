# 2026-12-03 — the s36 tables regenerated, and what moved

The repair described in `2026-12-03-s36-run-pairing.md` is done. The four
stale variant passes were re-run on the cluster
(`sbatch --array=57,59,60,62 scripts/predict.sbatch`), `results/eval/` was
synced, and `report_learning_curves.py` ran for the first time since
2026-11-11.

`experiments/check_run_pairing.py` now reports **0 of 9 cells unpaired**, with
the eligibility floor agreeing across all three passes on every dataset.
`reports/tables/s36_provenance.csv` records the baseline, so from here a
report run refuses if the results move under it again.

## The numbers that changed, and why

Three causes, separable.

**1. Stochastic inference, re-drawn.** The 2026-11-22 re-run produced
different predictions for the three methods whose inference is not
deterministic. Same query rows, same systems:

| | max abs change in `pred_mean` |
|---|---|
| UNIFAC, XGBoost | 0 |
| TabICL | 1.1e-05 |
| Causilo | 0.012 |
| TabPFN | 0.097 |
| TabDPT | 0.119 |

Across `s36_shrinkage.csv` this moves 54 of 125 slopes, by at most **0.0096**.
`n_rows` is unchanged on every row, so the partition is identical — this is
re-drawn inference, not a different evaluation.

One published number rounds differently: **two measurements close 65–74% of
the distance to parity on D2**, where the figure and
`docs/PAPER_NARRATIVE.md` said 64–74%. TabDPT moved 0.6449 → 0.6455. The
narrative is updated; the claim is unchanged in substance.

**2. `constant` is back.** The bug fixed in the previous commit — the floor
was being dropped because the loader sniffed for `_base_` in a run name that
no longer contains it — means every cell now carries 10 methods at k = 0 and
11 above it, as the 2026-11-11 tables did and the interim ones did not.

**3. The k = 10 rung on D2 is retired, and that is the consequential one.**

`590c31b` records why, and it was a decision rather than an accident:

> **D2가 k=10에서 죽었다.** `min_rows: 10`은 `k: 10`을 넘지 못한다. […]
> **k 범위를 0,1,2,5로 통일한다**(사용자 결정).

The rung was crashing the run before anything was written, and the k range
was unified to 0, 1, 2, 5. The configs changed then; the tables did not,
because they were already three weeks old. They have now caught up.

### What that costs, in published counts

| claim | was | is |
|---|---|---|
| frozen TFMs beat practice (RQ5) | 10 of 12 cells, TabDPT 9 | **9 of 11**, all four alike |
| `tabicl_thermo` beats practice | 1 of 12 | **1 of 11** |
| `fb_three` beats practice | 0 of 12 | **0 of 11** |
| thermodynamic variant worst of three | 13 of 13 | **12 of 12** |
| control behind the released model | 12 of 13 | **11 of 12** |
| D2 `k_max_tested` | 10 | **5** |

**Nothing qualitative moves.** Every crossover the frozen models had they
still have — D1 at k = 0, D2 at k = 2, D3 at k = 1 — and TabDPT's D3
crossover improves from k = 5 to k = 1. The two proposals still fail
everywhere. What is gone is one rung of evidence on one dataset, and with it
the sentence "up to k = 10".

## What was not done here

`docs/log/2026-11-11-s36-practical-value.md` is left as written. It is a
dated record of what was found on that date from the runs of that date, and
this project's convention is to supersede a log rather than edit its numbers
— the same treatment §1 of the plan gives its own original claim. Readers
reach it through the pointers in `RESEARCH_PLAN.md`, which now carry a note
to here.

## Open

- ~~The ladder is shorter than the plan's.~~ **Settled (user, 2026-12-03):
  the plan's ladder is 0–5.** RQ5 and §8 now say so, with the reason
  attached; the S3.6 checklist entry keeps "0, 1, 2, 5, 10" because that is
  what the step ran, and carries a pointer here. Raising `min_rows` on D2
  to resurrect the rung was the alternative and was not taken — it is cheap
  (one grid cell, two satellites) but reopens what `590c31b` closed.
- S3.6's own log quotes `s36_*` numbers that have moved by the amounts
  above. Superseded, not corrected.

---

## Addendum — the `gibbs_duhem_*` family, same treatment

Regenerated on the same decision (user, 2026-12-03), for the same reason:
the tables predated the 2026-11-22 re-run and the figures promoted from
them — S1 and S2 — were the last two in the paper set still carrying the
old type size, and S1 the old lower-case compound names.

Published claims against regenerated, from
`reports/tables/gibbs_duhem/`:

| | published | regenerated |
|---|---|---|
| frozen models at k = 5, ln γ MAE ÷ consistent-fit floor | 0.87–0.99× | **0.85–0.98×** |
| below that floor | 52–54% | **52–54%** |
| area test rejected, learned methods | 89.0–98.3% | **89.0–97.4%** |
| thermodynamic variant at k = 5 ÷ floor | 1.85× | **1.84×** |
| the consistent-fit floor itself | — | **unchanged to the digit** |

The floor does not move because it is least-squares on the measurements and
nothing about it is stochastic. Everything that does move is a method whose
inference is, and the largest single-cell movement is 11% relative on an
area-test median — larger than `s36`'s third digit, and still not enough to
touch a claim. `docs/log/2026-11-18-s36d-coupling-and-vle.md` is superseded
in the same way S3.6's log is: left as the record of its date.
