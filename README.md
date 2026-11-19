# thermo-tfm

Predicting mixture thermodynamics — activity coefficients and low-pressure
vapour–liquid equilibrium — with **tabular foundation models**, by placing a few
measurements of the target mixture in the model's context at prediction time
instead of fitting parameters to them.

The repository is one pipeline. Adding a property or a model means adding a
loader, a metric or a wrapper; it does not mean changing the pipeline.

## Setup

```bash
conda env create -f environment.yml
conda activate thermo-tfm
pip install -e ".[dev]"
pytest
```

Runs on CUDA, Apple MPS or CPU, chosen automatically (`device: auto`).

## The pipeline

Eight stages. Each reads what the previous one wrote; nothing recomputes
upstream work.

| | stage | what it does | entry point |
|---|---|---|---|
| 0 | **load** | raw data → the shared table schema → frozen splits, written once and reused | `experiments/build_d{1,2,3}.py` |
| 0.5 | **calibrate** | what a metric reads when the answer is already right: its floor on exact analytic curves, whether a flat prediction fools it, what a sparse grid costs | `eval/calibrate.py` |
| 1 | **null gate** | the zero-parameter physical answer (ideal mixing) against the data's own scatter. If the null wins, the target carries no signal and the inference is not worth paying for | `eval/null_gate.py` |
| 2 | **infer** | every model and baseline over a grid of context size × target measurements × seeds. Predictions go to disk | `experiments/run_inference.py --config …` |
| 3 | **guard** | four checks that refuse rather than warn: pairing, collapse, round trip, recompute-and-match | `eval/guards.py` |
| 4 | **primary** | accuracy (MAE, R², parity slope with R² beside it) and reliability (interval coverage *with* width and NLL) | `eval/accuracy.py`, `eval/calibration.py` |
| 5 | **secondary** | extrapolation beyond the context's range, and thermodynamic consistency | `tasks/condition_extrapolate.py`, `eval/consistency.py`, `eval/floors.py` |
| 6 | **decision** | the predicted coefficients turned into what an engineer reads: bubble-point pressure, vapour composition, relative volatility | `eval/vle.py` |
| 7 | **report** | tables and figures, regenerated from saved predictions only | `experiments/*_report.py` |

### Why stages 0.5, 1 and 3 exist

They are cheap and each one caught a real error:

- A consistency metric computed by finite differences has an **arithmetic floor**.
  Measure it on exact curves or a ratio against a structurally consistent
  reference reports the floor as a result.
- **Ideal mixing is a strong answer** for an excess property. Target the total
  rather than the excess quantity and every method scores well while the dataset
  measures nothing.
- A **collapsed prediction satisfies a differential constraint exactly**, a
  ladder whose rungs score different systems is not a curve, and a derived
  quantity whose defining identity does not close reports a wiring bug under a
  model's name.

## Running it

```bash
# frozen splits, once
python experiments/build_d2.py

# inference; the config fixes the dataset, methods, tasks, context size and seeds
python experiments/run_inference.py --config configs/eval/<config>.yaml

# tables and figures, from the saved predictions only
python experiments/<name>_report.py
```

Every run writes its **resolved** config beside its results, and every report
script reads only saved files — it never calls a model.

## Layout

```
src/thermotfm/
  schema.py        the one set of column names, shared by every generator and loader
  datasets/        real-data loaders and frozen splits; descriptors
  generators/      NRTL, Wilson, UNIQUAC tables with exact parameters
  tasks/           context/query construction and featurization
  models/          one TFMRegressor interface for every method
    frozen/        released tabular foundation models, used as published
    baselines/     UNIFAC, a k-point NRTL fit, GP, XGBoost, constant
    nanotabpfn/    vendored upstream architecture, unmodified (see NOTICE)
  train/           pretraining loop and synthetic priors (supplementary; not
                   used by the prediction pipeline)
  eval/            the stages above, plus the inference runner
  reports/         tables and figures, from saved results only
  archive/         the within-system setting, fenced: nothing in the pipeline
                   imports it. Kept so earlier published numbers regenerate
configs/           prior / pretrain / eval configs, with inheritance
experiments/       data builds, the inference driver, and report scripts
data/splits/       frozen splits, manifests and exact generator parameters
docs/data_cards/   provenance, coverage and known bias, per dataset
reports/           committed tables and figures
```

## Datasets

Three, all open, documented in [`docs/data_cards/`](docs/data_cards):

| | source | property |
|---|---|---|
| D1 | Brouwer et al. (2021), curated by Winter et al. (2022) | infinite-dilution activity coefficients over temperature |
| D2 | NIST ThermoML, own curation | binary low-pressure VLE → activity coefficients at finite composition |
| D3 | NIST ILThermo | ionic-liquid mixtures |

Raw archives are not redistributed; the loaders rebuild `data/splits/` from them.

## Rules that the code enforces

- **Splits are created once and reused.** Never regenerated per run, so a result
  table always refers to the same held-out systems.
- **Every number in a report comes from a committed file under `reports/`,**
  written by a script that reads only saved results.
- **Seeds are fixed per run and results are reported over several of them.**
- **No leakage.** Generator parameters are sampled from physically plausible
  ranges only; nothing is tuned on evaluation data. A variant using real UNIFAC
  or published fitted parameters must live under a separate `*_distill` name.
- **One wrapper interface for every model** (`fit`, `predict_dist`), so no
  experiment contains a per-model branch.

## Notes before changing things

- **The in-house model is a vendored nanoTabPFN with a new head, not a fork.**
  `model.py` is byte-identical to upstream and a checksum test enforces it. The
  one behavioural fix needed — its feature normalisation returns NaN for a
  single-row context — lives in `models/safe_encoder.py` as a subclass.
- **Targets are z-scored with context statistics,** because the upstream target
  encoder embeds raw `y`: unscaled, the embedding would depend on how non-ideal
  a mixture happens to be.
- **Interval coverage ranks nothing on its own.** A predictor that knows nothing
  sits inside the nominal band. Read coverage with width and NLL beside it, and
  only between methods whose uncertainty comes from their own formulation.
- **Smoothness is not consistency.** The smoothest curves measured here belong to
  methods that fail the couplings worst; the two must be reported together.
