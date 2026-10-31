# thermo-tfm

Research project: further pretrain tabular foundation models (TFMs) on a thermodynamic synthetic prior so they can predict mixture properties (activity coefficients, VLE) in context. The claim is about TFMs as a class: evaluate several TFMs (TabPFN, TabICLv2, Causilo, Mitra, TabDPT) and pretrain those whose training code is available (our toy TFM, TabICLv2, Causilo if possible).

The full research plan, prior work, and experimental design are in the file below. Before starting any work, check the current stage, step, and completion criteria.

@docs/RESEARCH_PLAN.md

## Working rules

- **Current stage: Stage 1 (Feasibility)** with one toy TFM and toy data (plan Section 9). Do not start Stage 2 work (other TFMs, D1–D3 benchmark) until I approve the Stage 1 go/no-go gate.
- Work on one step (S1.x, S2.x, ...) at a time. When a step is done, update its checkbox in `docs/RESEARCH_PLAN.md` and write a dated results summary in `docs/log/`.
- Do not make decisions that change the research direction (the Stage 1 go/no-go, the Stage 2 direction decision) on your own. Summarize the results and ask me.
- Build Stage 1 code so that Stages 2 and 3 only add model wrappers and dataset loaders (plan Section 9, "Design rule for the pipeline").
- **No data leakage**: never tune the synthetic generators on real evaluation data (test splits). Generators for the main results use random parameters only. Any generator that uses real UNIFAC parameters must always be kept separate under its own name (`*_distill`).
- Fix seeds for every experiment and save its settings as a config file. Report results as mean ± std over multiple seeds.
- Create data splits once, save them to files, and reuse them. Never regenerate splits per experiment.
- Do not guess external library APIs (`tabpfn`, `tabicl`, `causilo`, etc.). Check the installed package or its documentation.
- Keep every TFM behind one common wrapper interface (`fit(X_ctx, y_ctx)`, `predict_dist(X_qry)`) so all experiments run on all models without per-model code.
- Main results use only open datasets (D1–D3 in the plan). Licensed data (DDB, DECHEMA) may be used only in separately labeled experiments and must never be committed.

## Suggested layout

```
data/raw/          # ThermoML originals (not in git)
data/processed/    # schema conversion + descriptors
data/splits/       # frozen splits
src/generators/    # synthetic generators (nrtl.py, wilson.py, uniquac.py; later pr.py, pcsaft.py)
src/datasets/      # real-data loaders to the shared schema (toy_real first; later D1–D5)
src/tasks/         # context/query splits: k-shot, extrapolation, family holdout
src/models/        # common TFM/baseline wrappers (toy TFM first)
src/train/         # pretraining loop for models we can pretrain
src/eval/          # accuracy, consistency, calibration metrics
reports/           # tables and figures regenerated from saved results
configs/           # experiment configs
experiments/       # experiment scripts
docs/log/          # per-step results
```

## Code style

- Python 3.10+, type hints, English comments and docstrings.
- Generators share the signature `generate_table(rng, config) -> pandas.DataFrame`, and their output column schema must match the real dataset.
- Use SI units throughout (K, Pa, mol/mol) and put units in column names (e.g., `T_K`, `P_Pa`).
