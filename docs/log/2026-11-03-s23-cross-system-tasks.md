# 2026-11-03 — S2.3: Framing B cross-system tasks

Reproduce with `python experiments/archive/s23_task_report.py --cost`.
Tables: `reports/tables/s23_coverage.csv`, `s23_cost.csv`, `s23.md`.

## What changed

Stage 1 tasks put context and query inside **one** system, which asks whether a
model can interpolate a curve it has partly seen. Stage 2 asks the question the
project is about: **can a model predict a mixture it has never seen, from
measurements on other mixtures.**

`CrossSystemTask` adds three hold-out axes — `pair`, `component`, `family` —
and a `k` that adds that many measurements on the target system to the context,
so RQ5 can be posed cross-system with `k = 0` as pure zero-shot.

**The runner is unchanged.** It calls `task.instances(df, rng)` with the whole
split frame, so a task that draws its context from other systems needs nothing
from it. `Task.split_indices` became the *within-system* extension point rather
than an abstract requirement, and the module docstring now says which shape
overrides which.

One unrelated fix this surfaced: `load_split` re-validated with
`allow_nan_targets=False`, so **D2 and D3 could not be loaded at all**. A frozen
split was already validated at build time under whatever strictness its own
data warrants; re-validating more strictly at load rejects correct data.

## The bug the tests caught

The first `component` implementation withheld every system containing **any**
chosen molecule. That leaves the *partner* molecule in the context: withhold
ethanol, hold out (ethanol, water), and (water, benzene) stays in training — so
water is in the context after all. Measured on D1 it left **103 molecules**
shared between context and query.

The axis now means what its name says: query systems have **both** components
withheld, the context keeps only systems where **neither** is, and the
one-sided middle is **dropped** — in the context it leaks, in the query set it
is not a both-components-unseen case. Molecule overlap is 0 on D2 and D1.

`test_component_holdout_shares_no_molecule_with_the_context` was checked
against the old logic: it leaks on 5 of 5 seeds, so the test is load-bearing.

A consequence worth stating: both-components-unseen is **quadratic**. Holding
out 10% of molecules yields ~1% of systems — 13 of 956 on D1, too few to
measure anything. `component` therefore defaults to a 30% fraction where `pair`
uses 10%, and the per-axis defaults are in `DEFAULT_HOLDOUT_FRAC` with the
reason beside them.

## Coverage, and a caveat k-shot results must carry

From `reports/tables/s23_coverage.csv`. `eligible_kN` is how many held-out
systems have more than N rows, so can still supply a query set after k points
move into the context:

| split | holdout | held out | k=0 | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|---|---|
| D2 | pair | 642 | 642 | 382 | 200 | 73 | **20** |
| D2 | component | 701 | 701 | 459 | 235 | 108 | 45 |
| D2 | family | 1,086 | 1,086 | 659 | 302 | 100 | **8** |
| D1 | pair | 96 | 96 | 96 | 96 | 96 | 86 |
| D1 | component | 76 | 76 | 76 | 76 | 76 | 69 |
| D1 | family | 285 | 285 | 285 | 285 | 285 | 276 |
| D3 | pair | 888 | 888 | 888 | 778 | 530 | **36** |
| D3 | family | 316 | 316 | 316 | 310 | 225 | **6** |

**D1 barely moves; D2 and D3 collapse.** Their systems are small — median 3 and
6 points — so a k = 10 result on D2 or D3 is measured on the **largest** 20 or
36 systems, not a random sample. Any report of it has to say so, and the task
records `n_systems_eligible_for_k` and `n_systems_held_out` in every
instance's metadata so the number is available rather than reconstructed.

This also fixed a silent waste: eligibility is now filtered **before** the
50-system cap. Sampling first and skipping later spent the whole cap on
unusable systems and yielded 2 instances on D2 at k = 5.

## Cost: S2.4 is feasible, but not with a GP

Measured, not estimated, at the default 1,000-row context
(`reports/tables/s23_cost.csv`). `grid_hours` sizes the S2.4 grid at 1,800
(system, task, seed, split) cells:

| method | s/system | grid hours |
|---|---|---|
| `constant` | 0.00 | 0.0 |
| `xgboost` | 0.37 | 0.2 |
| `tabdpt` | 3.26 | 1.6 |
| `causilo` | 3.55 | 1.8 |
| `tabicl` | 4.66 | 2.3 |
| `tabpfn` | 12.03 | 6.0 |
| **`gp`** | **114.21** | **57.1** |

The four TFMs plus the cheap baselines total about **12 hours** — an overnight
run. **The GP alone is 57**, and it is a *baseline*, not a TFM: an exact GP is
O(n³) in the context and refits its hyperparameters per system.

That is a property of the method rather than of this setup — a practitioner
with 1,000 context rows would not fit a full GP either — but S2.4 has to decide
explicitly between capping the GP's context and running it separately, and say
which. Timings move ~30% with machine load, so treat them as the right order of
magnitude rather than exact.

## Verified end-to-end

`configs/eval/_s23_smoke.yaml` ran all four hold-outs × four methods on D1
through the unchanged runner: **2,028 prediction rows**, and `dense_grid: null`
correctly produced **0 consistency rows** rather than reporting zeros as
passes. The consistency metrics need both activity coefficients on a dense
composition grid, which only D1 has.

13 task tests pass, covering: no molecule shared on `component`, the family
absent from the context on `family`, k points excluded from the query, swapped
orderings never in the context, one shared context pool per seed, and
reproducibility within a seed.

## Open for S2.4

* **Decide the GP's treatment** and record it.
* **Consistency runs only on D1**, within-system, via the dense-grid task. D2
  and D3 have no composition axis.
* `n_context = 1000` is a cap chosen because TabPFN warns above it on CPU, not
  an optimum. S2.4 should sweep it — the S2.1 and S2.2a results both turned on
  context size.
