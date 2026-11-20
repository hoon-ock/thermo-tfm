# thermo-tfm

Predicting mixture thermodynamics — activity coefficients and low-pressure
vapour–liquid equilibrium — with **tabular foundation models**: a few
measurements of the target mixture go into the model's context at prediction
time, instead of being fitted to parameters.

Three phases. Adding a property or a model means adding a loader, a metric or a
wrapper — not changing the pipeline.

## Setup

```bash
conda env create -f environment.yml
conda activate thermo-tfm
pip install -e ".[dev]"
pytest
```

Runs on CUDA, Apple MPS or CPU, chosen automatically (`device: auto`).

## 1. Build the data

Raw archives in, one shared table schema out. Splits are written **once** and
reused, so a result always refers to the same held-out systems.

```bash
python experiments/fetch_d3.py            # download the ionic-liquid records
python experiments/build_d1.py            # -> data/splits/d1_brouwer.parquet
python experiments/build_d2.py
python experiments/build_d3.py
python experiments/data_overview.py       # what the measurements look like
```

Each build writes a manifest beside its split and a card under
`docs/data_cards/`. Raw archives are not redistributed.

## 2. Infer

One driver, every method behind one wrapper. The config fixes the dataset, the
methods, the tasks, the context size and the seeds.

```bash
python experiments/run_inference.py --config configs/eval/<config>.yaml
```

Per run, `results/eval/<run>/` gets:

| file | contents |
|---|---|
| `predictions.parquet` | per query row: measured value, mean, standard deviation, 90% bounds, log-probability |
| `consistency.parquet` | per system: pure-component limits, Gibbs–Duhem, smoothness — scored here, because they need a dense composition grid that exists only while a model is loaded |
| `curves.parquet` | that grid, as predicted curves |
| `config.json` | the **resolved** config, so the run is self-describing |

Methods available: the released tabular foundation models (`models/frozen/`),
and UNIFAC, a k-point NRTL fit, a Gaussian process, gradient-boosted trees and
a constant predictor (`models/baselines/`).

## 3. Analyse

One script per figure family. Each reads only saved results — none of them calls
a model, so every table and figure regenerates without inference.

```bash
python experiments/report_learning_curves.py    # -> reports/{figures,tables}/parity/
python experiments/report_context_size.py       #    parity/
python experiments/report_balance.py            #    balance/
python experiments/report_consistency.py        #    demo/
python experiments/report_shot_placement.py     #    demo/
python experiments/report_vle.py                #    pxy/
python experiments/report_coupling.py           #    coupling/
```

| family | what it carries |
|---|---|
| `parity` | predicted against measured, along the measurement ladder and the context axis |
| `balance` | what more context buys: accuracy, interval width, coverage |
| `demo` | one mixture's predicted curve against its own measurements |
| `pxy` | bubble-point pressure, vapour composition, relative volatility |
| `coupling` | Gibbs–Duhem, the area test, and what a consistent fit cannot beat |
| `data` | the datasets themselves, before any model (phase 1) |

Each figure writes a sidecar table beside it under `reports/tables/<family>/`,
sharing its name and holding the values it plots plus how its systems were
chosen. (`data` is the exception: its three figures share one row apiece in
`data_overview.csv`.)

**Figures carry no title and no caption.** The text describing a figure belongs
next to it — in a paper, a slide, a message — not inside the image, where it
cannot be edited and is rendered at whatever size the figure happens to use.
What stays on the page is what identifies a panel: the dataset, the method, or
`k`, the number of measurements. Anything a caption would have said is in the
sidecar instead, so it can still be checked and quoted.

Type sizes come from `FONT_SIZES` in `src/thermotfm/reports/figures.py` — applied
to every figure, sized for a printed page. Change it there rather than per
script.

## Datasets

Three, all open, each with a card in [`docs/data_cards/`](docs/data_cards):

| | source | property |
|---|---|---|
| D1 | Brouwer et al. (2021), curated by Winter et al. (2022) | infinite-dilution activity coefficients over temperature |
| D2 | NIST ThermoML, own curation | binary low-pressure VLE → activity coefficients at finite composition |
| D3 | NIST ILThermo | ionic-liquid mixtures |

## Layout

```
src/thermotfm/
  schema.py        the one set of column names, shared by every loader and generator
  datasets/        loaders, descriptors, frozen splits
  generators/      NRTL, Wilson, UNIQUAC tables with exact parameters
  tasks/           context/query construction and featurization
  models/          one TFMRegressor interface (fit, predict_dist) for every method
    frozen/        released tabular foundation models, used as published
    baselines/     UNIFAC, k-point NRTL, Gaussian process, trees, constant
    nanotabpfn/    vendored upstream architecture, unmodified (see NOTICE)
  eval/
    runner.py        the inference driver's engine
    accuracy.py      error and parity
    calibration.py   coverage, width, log-probability
    consistency.py   the thermodynamic constraints
    vle.py           modified Raoult forward: pressure, vapour composition, volatility
    floors.py        what a thermodynamically consistent fit to the data can reach
    calibrate.py     what a metric reads when the answer is already exact
    null_gate.py     the ideal-mixing answer, against the data's own scatter
    guards.py        checks that refuse: pairing, collapse, round trip, recompute
  train/           pretraining loop and synthetic priors (not used for prediction)
  reports/         figure and table helpers
  archive/         earlier single-system work, fenced: the pipeline never imports it
configs/           prior / pretrain / eval configs, with inheritance
experiments/       the thirteen scripts above
experiments/archive/   retired scripts, kept so published results stay regenerable
data/splits/       frozen splits, manifests, exact generator parameters
reports/           committed figures and tables
```

## Rules the code enforces

- **Splits are built once and reused**, never regenerated per run.
- **Every number in a report comes from a committed file under `reports/`,**
  written by a script that reads only saved results.
- **Seeds are fixed per run**; results are reported over several of them.
- **No leakage.** Generator parameters are sampled from physically plausible
  ranges; nothing is tuned on evaluation data. A variant using published fitted
  parameters must live under a separate `*_distill` name.
- **One wrapper interface for every model**, so no experiment branches per model.

## Notes before changing things

- **Four guards refuse rather than warn** (`eval/guards.py`). Every ladder must
  score the same systems across its rungs; a prediction flat enough to satisfy a
  differential constraint by collapse is rejected; a derived quantity is not
  printed unless the identity that produced the targets closes on them; and
  recomputed columns must reproduce the ones already published.
- **Measure what a metric reads before trusting it** (`eval/calibrate.py`). A
  constraint checked by finite differences has an arithmetic floor, and a ratio
  against a structurally consistent reference can report that floor as a result.
- **Target the excess quantity, not the total** (`eval/null_gate.py`). Ideal
  mixing already explains most of a mixture density, so a pipeline aimed at the
  total measures almost nothing.
- **Interval coverage ranks nothing on its own.** A predictor that knows nothing
  sits inside the nominal band; read coverage with width beside it, and only
  between methods whose uncertainty comes from their own formulation.
- **Smoothness is not consistency.** The smoothest curves here belong to methods
  that fail the couplings worst, so the two are reported together.
- **The in-house model is a vendored nanoTabPFN with a new head, not a fork.**
  `model.py` is byte-identical to upstream and a checksum test enforces it; the
  one behavioural fix — its feature normalisation returns NaN for a single-row
  context — lives in `models/safe_encoder.py` as a subclass.
