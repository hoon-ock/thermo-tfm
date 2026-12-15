# F4: the fitted half of practice goes on the VLE ladder (2026-12-07)

**User's question:** where are the NRTL results in F4?

**Short answer:** filtered out by `report_vle.DRAWN`, not missing. They are
on the figure now. No committed number changed — the diff under
`reports/tables/` is 20 added rows and 0 removed.

## What was actually wrong

`docs/log/2026-12-03-paper-figures.md` recorded the absence as

> a data gap rather than a drawing choice — `pxy_vle_d1_k_ladder.csv` has no
> rows for it

and the skeleton's open item 1 repeated it. Both were wrong in the same way:
the *output* table had no rows, and that was read as nothing having been
computed. `reports/tables/s36c_bubble_point.csv` carries `nrtl_fit_target`
under `run_family = d1_spread_n1000` at k = 1, 2 and 5, scored on the same
40 / 40 / 36 systems and the same three seeds as the released models.
`DRAWN` dropped it on the way to the figure, and the ladder CSV is written
from the filtered frame, so the symptom erased the evidence of its own
cause.

The cheap check that would have caught it is the one the project's own rule
implies: before calling a number missing, look at the table the reporting
script *reads*, not the one it writes.

## What changed

* `nrtl_fit_target` added to `report_vle.DRAWN`. It therefore appears on the
  k ladder (F4's source), on the three-quantity figure and on the context
  sweep at k = 2 — everywhere that tuple is the method set.
* **k = 0 stays empty.** Two parameters fitted to zero points is not
  defined, so the series starts at k = 1 rather than being drawn flat.
* The decoupling figure's right panel now skips methods the consistency
  table never scored. That figure is one model's diagnostic beside the same
  model's cost, and `nrtl_fit_target` has no row in `s36b_ladder.csv`, so it
  would have appeared on one side only. `s36c_decoupling.png` is byte-identical
  after the change — `constant` and the two continued-pretrained checkpoints
  are in that table and stay on both sides.
* New artifact `reports/tables/pxy/pxy_vle_d1_k_vs_practice.csv`: each
  released model against each half of practice, per quantity and rung, with
  the ratio. **Written because the ratio is the claim and the claim was
  about to be typed** — the same failure mode as `pooled` in S1.7c and the
  S2.1 consistency table. Missing rungs are missing rows, not 1.0.

## What the figure now says

Levels from `pxy_vle_d1_k_ladder.csv`, ratios from
`pxy_vle_d1_k_vs_practice.csv`.

| k | NRTL fit, P MAPE % | best released | n systems |
|---|---|---|---|
| 0 | — (no fit) | 3.395 (TabPFN) | 40 |
| 1 | 1.263 | 1.401 (Causilo) | 40 |
| 2 | 2.569 | 0.811 (Causilo) | 40 |
| 5 | 0.743 | 0.515 (TabPFN) | 36 |

Ratio practice / model, so above 1.0 means the model wins:

| vs | quantity | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|
| NRTL fit | `P_mape_pct` | 0.70–0.90 | 2.19–3.17 | 1.11–1.44 |
| NRTL fit | `y1_aad` | 0.80–0.89 | 1.51–1.58 | 1.21–1.35 |
| NRTL fit | `ln_alpha_mae` | 0.76–0.86 | 1.47–1.70 | 1.00–1.19 |
| UNIFAC | `P_mape_pct` | — | — | 4.63–6.04 |
| UNIFAC | `y1_aad` | — | — | 4.14–4.62 |
| UNIFAC | `ln_alpha_mae` | — | — | 3.89–4.59 |

Three things follow, and the first two are not what F4 said before.

1. **At k = 1 the fitted half of practice beats every released model on all
   three quantities.** Ratios 0.70–0.90. Against UNIFAC alone, k = 1 read as
   a clean win.
2. **At k = 5 the margin is 1.00–1.44×, not ~6×.** The 6× is against UNIFAC,
   and it was the only baseline on the figure. On relative volatility TabDPT
   and the NRTL fit are level (1.00) and TabPFN is at 1.04.
3. **The k = 2 spike is real and belongs on the figure.** Two parameters on
   two points, zero degrees of freedom — the same pathology S3.6 measured in
   ln γ (0.2301, level with predicting a constant). S3.6 absorbs it by
   defining practice as `min(unifac, nrtl_fit_target)`; F4 draws the two
   halves separately, so it shows.

## What this does not change

The S3.6 ln γ ladder and its crossover counts are untouched: they already
carried both halves of practice, which is why F4 was the one property figure
that did not. The design half (R6–R8) already reported against both
baselines too.

What it does change is how R4 has to be stated. "The models beat practice on
the quantities a separation is specified in" is true at k = 5 and false at
k = 1, and the honest version names the rung and the baseline. The skeleton's
open item 1 is closed with that caveat written into it.

## Checks

* Full suite: 984 passed, 2 skipped. Four new guards in
  `tests/test_report_vle.py` — both halves of practice stay in `DRAWN`, the
  decoupling panel draws only what it can diagnose, a rung practice cannot
  score gets no ratio row, and the ratio table covers the four released
  models and not the controls.
* `git diff --stat -- reports/tables/pxy/` is 20 insertions, 0 deletions:
  every previously committed value is bit-identical and the change is
  additions only.
* `reports/figures/s36c_decoupling.png` unmodified, which is the check that
  the right-panel filter changed nothing but what it was aimed at.
