# thermo-tfm

Further pretraining tabular foundation models on a **thermodynamic synthetic
prior**, so they can predict mixture properties (activity coefficients, VLE)
in context from a handful of measurements.

The research plan, prior work and experimental design live in
[`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md). Per-step results are in
[`docs/log/`](docs/log).

**Current stage: Stage 1 (feasibility), steps S1.0-S1.4 implemented.**

## The Stage 1 question

Does a thermodynamic prior beat a general-purpose prior? The design is a
controlled comparison: **two copies of one small TFM, identical architecture,
identical step count, identical seeds and identical table shapes, differing
only in the data-generating process behind the pretraining tables.**

Three mechanisms keep that honest, and each is asserted rather than assumed:

| Mechanism | Where |
|---|---|
| The two pretraining configs inherit one base and may differ only in `run_name` and `prior_config` | `configs/pretrain/_base.yaml`; asserted in `experiments/s13_pretrain.py` and `tests/test_priors.py` |
| Both priors are built from one shared `TableSpec` and one shared batch-shape stream, so they see the same row counts and context sizes step for step | `src/thermotfm/train/priors.py` |
| UNIQUAC is excluded from the prior and used only as the model-form OOD split | `configs/prior/thermo_acm.yaml`, `tests/test_pipeline.py` |

## Setup

```bash
conda env create -f environment.yml
conda activate thermo-tfm
pip install -e ".[dev]"
pytest                       # 179 tests
```

Runs on CUDA, Apple MPS or CPU, chosen automatically (`device: auto`).

## Running Stage 1

```bash
# S1.1  inspect what the generators produce
python experiments/s11_generator_demo.py

# S1.3  pretrain both arms (5 seeds each)
python experiments/s13_pretrain.py --config configs/pretrain/toy_thermo.yaml
python experiments/s13_pretrain.py --config configs/pretrain/toy_general.yaml

# S1.4  frozen splits, then the result matrix, then the report
python experiments/s14_build_splits.py
python experiments/s14_eval.py   --config configs/eval/s14_toy_synth.yaml
python experiments/s17_report.py --run s14_toy_synth
```

Every run writes its **resolved** config next to its results, and
`s17_report.py` reads only saved files -- it never calls a model, so the report
is reproducible from `results/` alone.

## Layout

```
src/thermotfm/
  schema.py        shared table contract: the one set of column names
  generators/      NRTL, Wilson, UNIQUAC -> synthetic tables (+ exact parameters)
  datasets/        frozen evaluation splits; real-data loaders from S1.5
  tasks/           context/query construction + featurization
  models/          one TFMRegressor interface for every method
    nanotabpfn/    vendored upstream architecture, unmodified (see NOTICE)
    heads.py       Gaussian and Riemann ("bar") regression heads
    baselines/     NRTL fit, GP, constant; UNIFAC stub for S1.6
  train/           the two priors and the pretraining loop
  eval/            accuracy, thermodynamic consistency, calibration, runner
  reports/         tables and figures, from saved results only
configs/           prior / pretrain / eval configs (with inheritance)
experiments/       one script per plan step
data/splits/       frozen splits + manifests + exact generator parameters
```

## Design notes worth knowing before changing things

- **The toy TFM is a vendored nanoTabPFN with a new head, not a fork.**
  `NanoTabPFNModel`'s decoder emits `num_outputs` numbers and says nothing
  about their meaning, so regression needs no architecture change --
  only a loss, a predictive distribution, and target standardisation.
  `model.py` is byte-identical to upstream and `tests/test_vendored_nanotabpfn.py`
  enforces the checksum. The one behavioural fix we need (its feature
  normalisation returns NaN for a single-row context, which the k=1 task hits)
  lives in `models/safe_encoder.py` as a subclass, and is bit-identical to
  upstream everywhere else.

- **Targets are z-scored with context statistics.** Upstream's `TargetEncoder`
  embeds raw `y`, so an unscaled `ln gamma` would make the embedding depend on
  how non-ideal a system happens to be.

- **Component-order symmetry is measured indirectly in Framing A.** A model
  predicting only `ln gamma1` for one ordering has no pure relabeling to be
  invariant to, so the plan's symmetry metric is replaced by Gibbs-Duhem
  consistency between the two orderings plus an ordering error gap. The
  reasoning is in the module docstring of `eval/consistency.py`.

- **A flat prediction satisfies Gibbs-Duhem trivially.** The `constant`
  baseline therefore scores ~0 on the consistency columns; read them alongside
  accuracy and `pure_limit_max`.

- **No leakage.** Generator parameters are randomly sampled from physically
  plausible ranges only. Nothing is tuned on evaluation data, and any future
  variant using real UNIFAC or SPT parameters must live under a separate
  `*_distill` name.
