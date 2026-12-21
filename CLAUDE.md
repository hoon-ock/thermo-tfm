# thermo-tfm

Research project: further pretrain tabular foundation models (TFMs) on a thermodynamic synthetic prior so they can predict mixture properties (activity coefficients, VLE) in context. The claim is about TFMs as a class: evaluate several TFMs (TabPFN, TabICLv2, Causilo, Mitra, TabDPT) and pretrain those whose training code is available (our toy TFM, TabICLv2, Causilo if possible).

The full research plan, prior work, and experimental design are in the file below. Before starting any work, check the current stage, step, and completion criteria.

@docs/RESEARCH_PLAN.md

## Code scope (2026-12-21)

The code on `main` covers **the paper and nothing else**: D1–D3, the four
frozen TFMs, UNIFAC / k-point NRTL / XGBoost, k = 0, 1, 2, 5 with `spread`
placement, pair hold-out, context sizes 50 / 200 / 1000 / 2000, the D1 VLE
errors, the column-design chain (`tfm_direct` and `nrtl_k`), and the TabICL
further-pretraining control. Everything else the plan below describes — the toy
TFM, Stage 1, the GP and `constant` baselines, the consistency / Gibbs–Duhem
metrics, one-sided and random placement, the OOD steps, the refit path — was
removed from `main` and lives at the tag `pre-streamline-full-record`. The
plan and `docs/log/` are kept as the record; they cite scripts and tables that
now exist only at that tag.

- Saved results still contain out-of-scope rows. Scope is applied where
  results are read: `thermotfm.reports.grid.in_scope` and
  `thermotfm.process.scope.in_scope`. Read through them.
- File names the paper cites (`s36_*`, `s36c_*`, `s36n_*`, `process_s4`,
  `s34_*`) keep their step codes until submission.
- Random streams for D1 and D2 are keyed on their pre-renumbering names
  (`datasets.splits.STREAM_NAMES`), because the published runs were drawn
  under them. Never key a new stream on a raw split name; use `stream_name`.
- `docs/` and this file are `export-ignore`d: a public release is a
  `git archive` snapshot, not a push of this history.

## Working rules

- **Current stage: Stage 1 (Feasibility)** with one toy TFM and toy data (plan Section 9). Do not start Stage 2 work (other TFMs, D1–D3 benchmark) until I approve the Stage 1 go/no-go gate.
- Work on one step (S1.x, S2.x, ...) at a time. When a step is done, update its checkbox in `docs/RESEARCH_PLAN.md` and write a dated results summary in `docs/log/`.
- Do not make decisions that change the research direction (the Stage 1 go/no-go, the Stage 2 direction decision) on your own. Summarize the results and ask me.
- Build Stage 1 code so that Stages 2 and 3 only add model wrappers and dataset loaders (plan Section 9, "Design rule for the pipeline").
- **No data leakage**: never tune the synthetic generators on real evaluation data (test splits). Generators for the main results use random parameters only. Any generator that uses real UNIFAC parameters must always be kept separate under its own name (`*_distill`).
- Fix seeds for every experiment and save its settings as a config file. Report results as mean ± std over multiple seeds.
- Create data splits once, save them to files, and reuse them. Never regenerate splits per experiment.
- **Every number quoted in `docs/log/` must first exist in a committed file under `reports/`**, written by a script that reads only saved results. Never compute an aggregate at the terminal and type it into a log. If a step produces numbers, write the `reports/` artifact before writing the log. This rule is not bookkeeping: three separate errors came from breaking it — `pooled` in S1.7c (wrong statistic, inflated `nrtl_fit` k=1 from 0.264 to 0.476), the S2.1 consistency table (flat mean of the raw column instead of median-over-systems of the normalised one), and the first S2.2a smoke-test table (an inline snippet, since deleted). A number that cannot be regenerated cannot be checked.
- Do not guess external library APIs (`tabpfn`, `tabicl`, `causilo`, etc.). Check the installed package or its documentation.
- Keep every TFM behind one common wrapper interface (`fit(X_ctx, y_ctx)`, `predict_dist(X_qry)`) so all experiments run on all models without per-model code.
- Main results use only open datasets (D1–D3 in the plan). Licensed data (DDB, DECHEMA) may be used only in separately labeled experiments and must never be committed.

## Layout

```
data/splits/              # frozen splits (d1_thermoml, d2_brouwer, d3_ilthermo)
src/thermotfm/generators/ # NRTL, Wilson, UNIQUAC tables for the pretraining priors
src/thermotfm/datasets/   # real-data loaders to the shared schema
src/thermotfm/tasks/      # cross-system context/query, dense composition grid
src/thermotfm/models/     # common wrappers: frozen/ TFMs, baselines/
src/thermotfm/train/      # the two priors of the pretraining control
src/thermotfm/eval/       # runner, accuracy, calibration, VLE, guards
src/thermotfm/process/    # bubble points, McCabe-Thiele, MESH check, references
src/thermotfm/reports/    # results-grid loader, figure and table helpers
reports/                  # tables and figures regenerated from saved results
configs/                  # eval and prior configs
experiments/              # one script per step
scripts/                  # cluster jobs
docs/log/                 # per-step results (not released)
```

## Code style

- Python 3.10+, type hints, English comments and docstrings.
- Generators share the signature `generate_table(rng, config) -> pandas.DataFrame`, and their output column schema must match the real dataset.
- Use SI units throughout (K, Pa, mol/mol) and put units in column names (e.g., `T_K`, `P_Pa`).
