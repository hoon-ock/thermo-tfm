# 2026-12-03 — the s36 passes stopped pairing, and the tables predate both runs

Found while trying to redraw F2 with XGBoost in it, which needs
`report_learning_curves.py` to run. It refuses:

> the base and the continued-pretraining run passes queried different
> systems, so the proposal's curve cannot be read against practice's.

The refusal is correct and the step stops here until the runs are repaired.
Evidence in `reports/tables/s36_run_pairing_verdict.csv`, written by
`experiments/check_run_pairing.py`, which calls no model.

## What is wrong

| dataset | base | thermo | general | floors (base / variants) |
|---|---|---|---|---|
| d2 s0 | 23 | **11** | **11** | 10 / 15 |
| d2 s1 | 19 | **13** | **13** | 10 / 15 |
| d2 s2 | 14 | **5** | **5** | 10 / 15 |
| d1 (all) | 50 | 50 | 50 | 15 / 15 |
| d3 s0 | 42 | **10** | **10** | 10 / 15 |
| d3 s1 | 37 | **14** | **14** | 10 / 15 |
| d3 s2 | 34 | **7** | **7** | 10 / 15 |

Six of nine cells are unpaired. The cause is one config field. `min_rows` is
the eligibility floor, and `d2_spread.yaml` / `d3_spread.yaml` carried **15**
until commit `4bf1dc6` restored them to the published **10** — the commit
says so in its own subject. The two variant passes ran at 06:44 and 06:49 on
2026-11-22, **before** that fix; the base grid cells ran at 14:36, after it.
D1 is unaffected because its floor never moved.

## The part that matters more

**The committed `s36_*` tables were written on 2026-11-11 and reproduce
neither run.** `s36_pairing.csv` records all 39 cells as `passes_identical`
with D2 s0 at `n_systems 23`, so at writing time the variants saw 23 systems
too — a third state, which is no longer on disk on either machine.

Re-running the report from today's results moves numbers for the three
methods whose inference is stochastic, and only those:

| method | max abs difference in `pred_mean`, same query rows |
|---|---|
| UNIFAC, XGBoost | **0** |
| TabICL | 1.1e-05 |
| Causilo | 0.012 |
| TabPFN | 0.097 |
| TabDPT | 0.119 |

On F2's own cells that is third-decimal movement in the parity slope —
TabPFN at k = 2, 0.9070 → 0.9093; TabDPT at k = 5, 0.8557 → 0.8543 — with
every `n_rows` identical and every deterministic method unchanged. Thirteen
of 32 cells move by more than the 5e-5 the figure test allows.

**This was not a local problem.** `results/eval/` here is now a byte-faithful
mirror of the cluster (`rsync -an --delete` reports nothing), and the two
disagree with the tables in exactly the same way.

## A bug fixed on the way

`load()` kept the `constant` floor only from runs whose **directory name**
contains `_base_`:

```python
keep = floor & joined["run"].str.contains("_base_")
```

The base pass is a grid cell now and is called `d2_spread_n1000`, so the test
matched nothing and `constant` was dropped from every cell — 9 methods where
the committed tables have 10. This is the same filename-sniffing trap the
pairing check immediately above it records climbing out of; the second
instance was left behind. It now reads the `pass` column, which the loader
already sets.

## What repairs it

Re-run the four stale variant passes under the current configs — the
checkpoints are on the cluster and the floors now agree:

```bash
sbatch --array=57,59,60,62 scripts/predict.sbatch
```

`57 / 59` are thermo on D2 / D3 and `60 / 62` general on D2 / D3; the index
layout is in the script's header. D1's two variants are already paired and
are left alone. Then the reports, which will write tables and figures from
one coherent set:

```bash
PYTHONPATH=src python experiments/check_run_pairing.py   # must say 0 unpaired
PYTHONPATH=src python experiments/report_learning_curves.py
python experiments/paper_figures.py
```

**Expect the committed `s36_*` numbers to move**, by the amounts above, and
expect that to propagate into `T1`–`T4` and into the logs that quote them.
That is the cost of the decision taken here (user, 2026-12-03): one source
of truth, with the tables and figures written together, in preference to a
figure that prints slopes its own committed table contradicts.

## Open

- The 2026-11-22 re-run is not recorded anywhere. Nothing in the repository
  says the s36 result set was regenerated, which is why the tables and the
  results could drift apart unnoticed for eleven days.
- `check_run_pairing.py` is a diagnostic, not a guard. The report scripts
  still refuse on *unpaired* passes but accept *stale* ones that happen to
  pair, and nothing checks a committed table against the results it names.
  A fingerprint column — row count and a digest of the prediction files a
  table was built from — would close that, and does not exist.
