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

Inference runs once and writes to disk. Everything below reads what was saved,
so a figure or a metric can change without a model being called again.

Two drivers, because they answer different questions.

**Predictions** — the model at compositions where a measurement exists.

```bash
sbatch --array=0-35%4 scripts/grid.sbatch        # cluster, GPU
python experiments/run_inference.py --config configs/eval/grid_d2_spread.yaml
```

Grid axes: **dataset** (D1–D3) × **shot rule** (`spread`, `random`,
`onesided`) × **context size** (50, 200, 1000, 2000) × **k** (0, 2, 5).
36 runs → `results/eval/grid_{dataset}_{rule}_n{n}/`.

**Curves** — the model at compositions where none exists: `x1` swept 0.005 to
0.995 at one temperature per mixture.

```bash
sbatch --array=0-12%4 scripts/curves.sbatch      # cluster, GPU
python experiments/run_curves.py --config configs/eval/curves_d2_spread.yaml
```

D2 only — a dense composition grid needs both coefficients on a composition
axis, which D1 and D3 do not have. `k` (0, 2, 5) and the seed are columns, so
a run is one directory per (variant, context size):

| run | count | covers |
|---|---|---|
| `curves_d2_spread_n{50,100,200,500,1000,2000}` | 6 | the k ladder and the context axis |
| `curves_d2_onesided_n1000` | 1 | what confining the shots to one half costs |
| `curves_d2_{thermo,general}_s{0,1,2}` | 6 | the two continued-pretrained checkpoints, one seed each because a checkpoint *is* the model trained with that seed |

### What a run gives you

| file | contents | written by |
|---|---|---|
| `predictions.parquet` | per query row: measured value, mean, standard deviation, 90% bounds, log-probability | predictions |
| `curves.parquet` | 201-point `ln γ₁`, `ln γ₂` against `x1`, per mixture and rung | curves |
| `consistency.parquet` | per mixture and rung: pure-component limits, Gibbs–Duhem, smoothness | curves |
| `config.json` | the **resolved** config, so a run says what produced it | both |

### Which analysis needs which

| family | needs | why |
|---|---|---|
| `parity`, `balance` | predictions | accuracy and interval width against the measurement |
| `gibbs_duhem`, `demo`, `pxy` | curves | a derivative (Gibbs–Duhem), an integral (the area test) and a bubble point cannot be read off scattered measurement points |

Methods: the released tabular foundation models (`models/frozen/`), and
UNIFAC, a k-point NRTL fit, a Gaussian process, gradient-boosted trees and a
constant predictor (`models/baselines/`). `--device cuda` moves every method
that takes one; the saved config records what ran.

### Reading it back

```python
from thermotfm.reports.grid import available, load_grid

available()          # which grid cells are on disk
load_grid()          # one frame: dataset, rule, k, n_context, seed, method, ...
```

A missing cell stops the read rather than thinning a curve nobody measured.
`k = 0` is run once, under `spread`, since no shot rule acts where there are
no shots; the loader attaches it to every rule with `rule_applies` False.

The analysis scripts below predate the grid and still open run directories by
name. Repointing them is in progress; the loader is where new analysis starts.

## 3. Analyse

One script per figure family. Each reads only saved predictions — none of them
calls a model, so every table and figure regenerates in seconds and a change of
statistic, metric or layout costs no compute.

```bash
python experiments/report_learning_curves.py    # -> reports/{figures,tables}/parity/
python experiments/report_context_size.py       #    parity/
python experiments/report_balance.py            #    balance/
python experiments/report_consistency.py        #    demo/
python experiments/report_shot_placement.py     #    demo/
python experiments/report_vle.py                #    pxy/
python experiments/report_gibbs_duhem.py        #    gibbs_duhem/
```

Where a figure exists per shot rule, the rule is an argument and appears in the
file name, so two rules never overwrite each other:

```bash
python experiments/report_balance.py --rule spread random
```

| family | what it carries |
|---|---|
| `parity` | predicted against measured, along the measurement ladder and the context axis |
| `balance` | what more context buys: accuracy, interval width, coverage |
| `demo` | one mixture's predicted curve against its own measurements |
| `pxy` | bubble-point pressure, vapour composition, relative volatility |
| `gibbs_duhem` | the coupling itself, the area test, and what a consistent fit cannot beat |
| `data` | the datasets themselves, before any model (phase 1) |

Each figure writes a sidecar table beside it under `reports/tables/<family>/`,
sharing its name and holding the values it plots plus how its systems were
chosen. (`data` is the exception: its three figures share one row apiece in
`data_overview.csv`.)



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
