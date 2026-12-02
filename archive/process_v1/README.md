# Process modelling, first pass (archived 2026-11-29)

Everything here was written for a question the step was later reframed away
from: **"does a TFM design beat current practice?"** — win counts, a
crossover `k`, and `practice = min(UNIFAC, NRTL-to-k-points)` as the line to
clear.

The reframed question (user, 2026-11-29) is **"can a column be built
effectively from a TFM prediction at all?"** It does not need to beat NRTL or
UNIFAC; it needs to show the approach is usable. That is an absolute standard
rather than a relative one, so the statistics change and the reporting was
rewritten rather than edited:

| archived | replaced by |
|---|---|
| `report_process_designs.py` (8 tables, 3 figures, win counts) | `experiments/report_process_viability.py` |
| `report_design_metrics.py` (M1–M4 prototype, one mixture) | the same |
| `report_mesh_chain.py`, `report_mesh_demo.py`, `report_process_demo.py` | the worked-example panel of the same |
| `report_design_sensitivity.py` | the shot-luck band, now a column of the headline |

**The compute pipeline was not archived and did not change.** Steps 1–5 —
`select_process_systems`, `check_design_agreement`, `build_reference_designs`,
`predict_process_curves`, `score_process_designs`, `verify_process_designs` —
stay in `experiments/`. What moved here is the layer that aggregates their
output into a claim.

## What this breaks, deliberately

`docs/log/2026-11-23-*` through `2026-11-28-process-step4-design-comparison.md`
cite `reports/figures/process/*.png` by path. Those figures are now under
`archive/process_v1/figures/process/`. The logs are records of what was
measured on the day they were written and are not rewritten; read a figure
path in a log dated on or before 2026-11-28 as pointing here.

**The tables were not moved.** `reports/tables/process/` still holds
`s4_headline_*`, `s4_by_cell_*`, `s4_crossover_*`, `s4_refit_vs_direct_*`,
`s4_azeotrope_*`, `s4_demo_*`, `design_metrics_*`, `design_sensitivity*`,
`mesh_demo_*` and `mesh_chain_*`, which only the scripts here regenerate.
They stay because CLAUDE.md requires every number quoted in `docs/log/` to
exist in a committed file under `reports/`, and moving them would break that
paper trail for seven committed logs.
