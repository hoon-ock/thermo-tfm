# Running on HCC

Only the long sweeps go to the cluster. Everything else — every report script,
every figure, the whole test suite — runs locally in seconds to minutes.

## What is here

| file | what it does |
|---|---|
| `make_env.sh` | builds the conda env on `/work`, then verifies it imports |
| `_preamble.inc` | sourced by every job: env, repo root, thread caps, `$THERMO_RESULTS` |
| `s33_ablations.sbatch` | S3.3 prior ablations — 6 arms × 3 seeds, **CPU**, ~1.7 h each |

## First time

```bash
git clone <repo> thermo-tfm && cd thermo-tfm
module load anaconda
source scripts/make_env.sh        # LOGIN node; note `source`, not `bash`
bash scripts/check_env.sh         # confirms which python is actually active
```

**`source`, not `bash`.** A script run with `bash` is a subshell, so its
`conda activate` dies with it and the next command runs under the system
Python. That failure shows up as a wall of `No module named 'thermotfm'`
rather than anything about environments, so when in doubt run
`bash scripts/check_env.sh` — it names the interpreter in two lines.

The env is built beside the checkout (`../envs/thermo-tfm`) rather than at a
hardcoded path, because HCC lays out `/work/<group>/<user>` and a
`/work/$USER` guess does not exist here. Override with `THERMO_ENV`.

`data/splits/*.parquet` are tracked in git, so the clone brings the evaluation
data with it. `results/` is gitignored and does not need to come across.

Then confirm the cluster reproduces the dev machine before trusting anything:

```bash
conda activate /work/$USER/envs/thermo-tfm
python -m pytest tests/ -q
```

## After pulling changes

If `pyproject.toml` changed, re-run the installer — an editable install does
not pick up new *dependencies* on its own:

```bash
git pull && source scripts/make_env.sh
```

## Submitting

**One task before eighteen.** A full array against a broken env burns 18
allocations and leaves a partial result set, which looks like data rather than
like a failure.

```bash
sbatch --array=0 scripts/s33_ablations.sbatch
# read logs/slurm-s33-*_0.out for "controlled against 5 sibling arm(s)"
# and a closing "SUMMARY: ok", then:
sbatch scripts/s33_ablations.sbatch
```

## Why S3.3 asks for no GPU

Measured at the configured shape (batch 8, 200–400 rows, 42 features):
generation 0.12 s/batch, model step 1.39 s on CPU. The model dominates, but
the absolute cost is only ~1.7 h per arm, and 18 CPU tasks running together
finish in about the wall time one GPU task would spend queueing. A
368k-parameter model does not justify 18 accelerators.

S3.4 is different — that one continued-pretrains TabICLv2 and does need a GPU.

## Getting results back

Outputs land in the repo's own `results/`, which is gitignored. Keep the
checkout on `/work` and there is nothing further to arrange.

```bash
rsync -a --partial swan:/work/<group>/$USER/thermo-tfm/results/ results/
```

## TabPFN

`tabpfn` is installed for later reuse and needs a licence acceptance plus
`TABPFN_TOKEN` — but only when a TabPFN model is *constructed* and weights are
fetched, never to install. S3.3 never constructs one. Set the token before
S3.4 or a Stage 2 re-run.
