# thermo-tfm

[![tests](https://github.com/hoon-ock/thermo-tfm/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/hoon-ock/thermo-tfm/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

Predicting mixture thermodynamics — activity coefficients and low-pressure
vapour–liquid equilibrium — with **tabular foundation models**: a few
measurements of the target mixture go into the model's context at prediction
time, instead of being fitted to parameters.

This repository holds the code, the frozen data splits and the committed
tables and figures behind the paper. Four phases: build the data, predict,
analyse, and carry the predictions through to a distillation-column design.

## Setup

```bash
conda env create -f environment.yml      # installs .[dev,frozen,pretrain]
conda activate thermo-tfm
pytest
```

Versions are pinned to the environment the published runs were made in:
the model packages and torch in `pyproject.toml`, the numerical stack in
`constraints.txt`. A released model's weights and preprocessing change
between versions, so an unpinned install is a different experiment.

`frozen` is the four released models and XGBoost; `pretrain` is what TabICL's
training loop needs. TabPFN additionally asks for a licence acceptance and a
`TABPFN_TOKEN` the first time its weights are fetched.

On macOS, XGBoost from pip finds no OpenMP runtime, and one installed beside
torch's own copy segfaults. Install it once and point torch at it:

```bash
conda install -c conda-forge llvm-openmp
L=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
mv "$L/libomp.dylib" "$L/libomp.dylib.orig" && ln -s "$CONDA_PREFIX/lib/libomp.dylib" "$L/libomp.dylib"
```

Linux needs neither step.

Runs on CUDA, Apple MPS or CPU, chosen automatically (`device: auto`).

## 1. The data

The three curated datasets are **in this repository**, under `data/splits/`,
and they are the reference: every result is computed from these files. Nothing
has to be downloaded or rebuilt to reproduce a number.

| | file | contents | curated from |
|---|---|---|---|
| D1 | `d1_thermoml.parquet` | binary low-pressure VLE as activity coefficients at finite composition; 52,186 rows | NIST ThermoML archive, release 2020-09-30 |
| D2 | `d2_brouwer.parquet` | infinite-dilution activity coefficients over temperature; 20,870 rows | Brouwer et al. (2021), as curated by Winter et al. (2022) and distributed with GH-GNN |
| D3 | `d3_ilthermo.parquet` | ionic-liquid mixtures; 52,595 rows | NIST ILThermo |

Each has a manifest beside it recording the curation's settings and what was
dropped. All three share one column schema (`src/thermotfm/schema.py`), SI
units, with 20 RDKit descriptors per component.

### Checking the curation

For a reader who wants to see that the tables follow from their sources:
fetch the raw files, rebuild, and compare. The raw files are not
redistributed here.

```bash
python experiments/fetch_d1.py            # 190 MB, 4 GB unpacked; SHA-256 checked
python experiments/fetch_d2.py            # one CSV; SHA-256 checked
python experiments/fetch_d3.py            # ~10,700 requests to ILThermo, resumable

python experiments/build_d1.py --check    # rebuilds, writes nothing, compares
python experiments/build_d2.py --check
python experiments/build_d3.py --check
```

`--check` ends with `the rebuild equals the tracked ...: every value identical`
or names the columns that differ. Without `--check` a build overwrites the
tracked file.

D1 and D2 come from fixed files, pinned by URL and SHA-256 in
`src/thermotfm/datasets/sources.py`; a build refuses a raw file that is not
the pinned one. **D3 cannot be pinned the same way**: ILThermo is a live
database with no versioned release, so a fetch made later may return entries
added, corrected or withdrawn since. What D3 was built from is recorded entry
by entry in `data/splits/d3_ilthermo.records.csv`, and

```bash
python experiments/fetch_d3.py --check
```

reports how a fresh fetch differs from it. If it differs, the rebuild may too
-- the tracked table stays the reference.

## 2. Predict

One step. It writes everything the analysis reads, so a figure or a metric can
change without a model being called again.

```bash
sbatch --array=0-17%4 scripts/predict.sbatch
python experiments/run_inference.py --config configs/eval/d1_spread.yaml   # one cell
```

One job, 18 tasks. `k` and the seed are columns of what a task writes, so one
directory carries the whole measurement ladder.

| indices | what |
|---|---|
| 0–11 | the grid: dataset × context size |
| 12–17 | TabICL further pretrained on a thermodynamic prior against its matched control. Needs the pretraining checkpoints (below); without them these tasks skip with a note |

| axis | values |
|---|---|
| dataset | D1, D2, D3 |
| context size | 50, 200, 1000, 2000 rows from other mixtures |
| k | 0, 1, 2, 5 measurements of the target mixture, spread across its own condition range |
| hold-out | unseen mixtures (pairs), three seeds |

Methods: four released tabular foundation models used as published — TabPFN,
TabICL, Causilo, TabDPT (`models/frozen/`) — and UNIFAC, an NRTL fit to the k
target measurements, and gradient-boosted trees (`models/baselines/`).
`--device cuda` moves every method that takes one; the saved config records
what ran.

### What a run writes

`results/eval/{dataset}_spread_n{n}/`

| file | contents |
|---|---|
| `predictions.parquet` | the model at conditions where a measurement exists: measured value, mean, standard deviation, 90% bounds, log-probability |
| `curves.parquet` | **D1 only.** Both activity coefficients of 40 held-out mixtures per seed on a 201-point composition grid, at every k — what the bubble-point pressure, vapour composition and relative volatility are read from |
| `unavailable.csv` | cells a method declined, with the reason (UNIFAC without a group assignment, a fit with nothing to fit at k = 0) |
| `config.json` | the **resolved** config, so a run says what produced it |

```python
from thermotfm.reports.grid import available, load_grid

available()          # which cells are on disk
load_grid()          # one frame: dataset, k, n_context, seed, method, ...
```

A missing cell stops the read rather than thinning a curve nobody measured.

### Dataset names and the random streams

The mixtures a seed holds out are drawn from a random stream keyed on the
dataset's name. Two datasets were renumbered after the published runs were
made, so that the numbering follows the order the paper argues in:

| now | split file | name its streams are keyed on |
|---|---|---|
| D1, binary VLE | `d1_thermoml` | `d2_thermoml` |
| D2, infinite dilution | `d2_brouwer` | `d1_brouwer` |
| D3, ionic liquids | `d3_ilthermo` | `d3_ilthermo` |

Every file, table and figure uses the names in the first two columns. The
third appears in exactly one place, `STREAM_NAMES` in
`src/thermotfm/datasets/splits.py`, and exists so that a rerun holds out the
same mixtures the paper reports on; keyed on the new names it would hold out
different ones and reproduce none of the published numbers. The mixtures
themselves are listed per seed in `reports/tables/held_out_systems.csv`, and
`tests/test_stream_names.py` fails if a rerun would draw any others.

### The pretraining control

The paper's discussion compares TabICL further pretrained on a thermodynamic
synthetic prior against the same model further pretrained on a general prior
for the same number of steps. Both priors are generated here
(`train/`, `generators/`, `configs/prior/`); TabICL's own training loop does
the rest.

```bash
python experiments/check_pretraining_access.py   # the installed tabicl can be trained
sbatch scripts/s34_prior.sbatch                  # write both priors to disk
sbatch scripts/s34_pretrain.sbatch               # GPU: continue from the released checkpoint
```

## 3. Analyse

Each script reads only saved predictions — none calls a model.

```bash
python experiments/report_learning_curves.py    # the k ladder, parity, the pretraining control
python experiments/report_context_size.py       # the context-size sweep
python experiments/report_balance.py            # accuracy, interval width, coverage
python experiments/report_vle.py                # pressure, vapour composition, volatility
```

Each figure writes a sidecar table beside it under `reports/tables/`, holding
the values it plots.

## 4. Column design

The D1 predictions carried through to a distillation column: a predicted
isobaric x–y curve, a McCabe–Thiele design from it, and that design simulated
in a rigorous MESH column (BioSTEAM), against the same chain run on a
model-free fit to the measurements.

```bash
bash scripts/run_process_steps.sh 1      # select the mixtures
bash scripts/run_process_steps.sh 2      # the design construction against BioSTEAM
bash scripts/run_process_steps.sh 3      # model-free reference designs
sbatch scripts/process_s4_predict.sbatch # predicted activity-coefficient grids
python experiments/score_process_designs.py --run process_s4
python experiments/verify_process_designs.py --methods --tier-a-only --tag process_tiera   # needs the design env
python experiments/report_process_viability.py --tag process_tiera
python experiments/report_process_chain.py --tag process_tiera
python experiments/report_property_to_design.py
```

`scripts/run_process_steps.sh` documents the second environment the MESH step
needs.

## Paper figures

```bash
python experiments/paper_figures.py      # -> reports/figures/paper/, with a manifest
```

It renders the figures that belong to no single report script and promotes
the rest unchanged from the step that drew them; the manifest records which
is which, with hashes.

After regenerating anything:

```bash
python experiments/check_reproduction.py   # what moved against git HEAD, per table
```

## Layout

```
src/thermotfm/
  schema.py        the one set of column names, shared by every loader and generator
  datasets/        loaders, descriptors, frozen splits
  generators/      NRTL, Wilson, UNIQUAC tables with randomly sampled parameters
  tasks/           context/query construction, the dense composition grid, featurization
  models/          one interface (fit, predict_dist) for every method
    frozen/        released tabular foundation models, used as published
    baselines/     UNIFAC, k-point NRTL fit, gradient-boosted trees
  eval/
    runner.py        the inference driver's engine
    accuracy.py      error and parity
    calibration.py   coverage, width, log-probability
    vle.py           modified Raoult forward: pressure, vapour composition, volatility
    guards.py        checks that refuse: pairing, round trip, recompute
  process/         bubble points, McCabe-Thiele, the MESH check, reference designs
  train/           the synthetic priors for the pretraining control
  reports/         figure and table helpers, the results-grid loader
configs/           eval and prior configs
experiments/       the scripts above
scripts/           cluster job scripts
data/splits/       frozen splits and manifests
reports/           committed figures and tables
```

## Rules the code enforces

- **Splits are built once and reused**, never regenerated per run.
- **Every reported number comes from a committed file under `reports/`,**
  written by a script that reads only saved results.
- **Seeds are fixed per run**; results are reported over several of them.
- **No leakage.** The synthetic prior's parameters are sampled from physically
  plausible ranges; nothing is tuned on evaluation data.
- **One wrapper interface for every model**, so no experiment branches per model.
- **Guards refuse rather than warn** (`eval/guards.py`): every ladder must
  score the same mixtures across its rungs, and a derived quantity is not
  printed unless the identity that produced the targets closes on them.

The full research record — earlier stages, analyses that did not make the
paper, and the code behind them — is at the tag `pre-streamline-full-record`.

## Licence

The code is released under the MIT licence (`LICENSE`). The curated tables in
`data/splits/` are derived from ThermoML, the Brouwer et al. collection and
ILThermo, and remain under the terms of those sources.
