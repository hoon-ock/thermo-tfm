# Running on HCC

Only the long sweeps go to the cluster. Everything else — every report script,
every figure, the whole test suite — runs locally in seconds to minutes.

> **Unless the machine's `results/` is not the set the committed tables were
> built from** (found 2026-12-03). A report script rewrites its committed
> tables from whatever is in `results/`, and the partial-run guards refuse a
> *missing* cell, not a *different* one. Run locally,
> `report_learning_curves.py` and `report_vle.py` each came back with
> changed numbers — `T1_parity_by_dataset.csv` lost rows,
> `s36c_per_system.csv` gained 51,352 — because that checkout's `results/`
> had drifted from the cluster's.
>
> **So the check after any report run is one line:**
>
> ```bash
> git status --porcelain reports/tables/
> ```
>
> Nothing but the files you meant to change should appear. If committed
> tables show numeric churn, that machine's `results/` is not the record —
> `git checkout -- reports/tables/` and run the report where the results
> live.

## What is here

| file | what it does |
|---|---|
| `make_env.sh` | builds the conda env on `/work`, then verifies it imports |
| `check_env.sh` | names the interpreter that is actually active, and the thread limit |
| `_preamble.inc` | sourced by every job: env, repo root, thread caps, `$THERMO_RESULTS` |
| `predict.sbatch` | the prediction step — **GPU** array, 18 tasks: the dataset × context-size grid, then the two further-pretrained TabICL variants. Needs `TABPFN_TOKEN` |
| `s34_prior.sbatch` | pretraining control, stage 1 — CPU array, writes the prior directories |
| `s34_pretrain.sbatch` | pretraining control, stage 2 — **GPU** array, continued pretraining of TabICL, 2 variants × 3 seeds |
| `process_s4_predict.sbatch` | column design — CPU array, one task per method, the activity-coefficient grids the designs are built from |
| `run_process_steps.sh` | column design — the steps that run locally, in the two environments they need |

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
conda activate /work/ock/$USER/envs/thermo-tfm
OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  python -m pytest tests/ -q        # 0 failed is the check
```

**The caps are load-bearing in a shell, not decoration.** A login node caps
per-user threads at 240 (`ulimit -Su`); without the caps pyarrow and torch size
their pools from the machine, exceed it, and die as `Failed to launch worker
thread` or `Floating point exception (core dumped)`. It is load-dependent, so a
file passes on its own and the full run fails — which reads as broken code. Jobs
get the caps from `_preamble.inc`; an interactive shell does not.
`check_env.sh` prints the limit and the command.

## Redrawing the paper figures

`experiments/paper_figures.py` builds `reports/figures/paper/` and promotes
step figures into it. Several are copies of figures owned by the report
scripts, so a change to how those are drawn only reaches the paper set once
the owning script has run **somewhere whose `results/` matches the committed
tables**. No inference is involved.

```bash
module load anaconda
conda activate /work/ock/$USER/envs/thermo-tfm
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       MKL_NUM_THREADS=4 OMP_NUM_THREADS=4

cd /work/ock/$USER/thermo-tfm
python experiments/report_learning_curves.py    # the k ladder, parity, the pretraining control
python experiments/report_context_size.py
python experiments/report_balance.py
python experiments/report_vle.py                # the VLE ladder
python experiments/check_reproduction.py        # what moved against git HEAD
python experiments/paper_figures.py             # promote into reports/figures/paper/
python -m pytest tests/ -q
```

The reproduction check is not optional and goes **before** the collector: if
the report scripts rewrote committed tables, the figures they just drew
describe a different result set from the one the paper quotes.

## Getting new commits across

**`git pull` from the cluster does not work here** — the remote is not
reachable from these nodes. Ship a bundle instead, which carries the commits
themselves rather than a copy of the working tree, so the clone's history stays
a real history:

```bash
# local
git bundle create /tmp/thermo.bundle <last-commit-on-cluster>..main
scp /tmp/thermo.bundle swan:/work/ock/$USER/
# cluster
cd /work/ock/$USER/thermo-tfm
git pull /work/ock/$USER/thermo.bundle main
```

`git log --oneline -1` on the cluster names the range start. If
`pyproject.toml` changed, re-run the installer afterwards — an editable install
does not pick up new *dependencies* on its own:

```bash
source scripts/make_env.sh
```

## Submitting

**Do not launch a full array blind.** A sweep against a broken env burns every
allocation and leaves a partial result set, which looks like data rather than
like a failure.

**`sbatch --array=0` does not do this, and never did.** Every script here calls
`check_array_size`, which refuses an `--array` that does not match the sweep:

```
ERROR: this sweep is 9 tasks, but '#SBATCH --array' declares 1.
```

The guard is kept — it catches the bug of changing a sweep's size and forgetting
`--array`, which is worse than an unchecked first task. So throttle instead.
`%N` caps how many run at once, so the first failure is visible while at most
N allocations are in flight, and the whole array is already queued:

```bash
sbatch --array=0-17%4 scripts/predict.sbatch
# watch the first task's log while the rest wait:
grep -E 'threads:|GFLOP|SUMMARY' logs/slurm-predict-*_0.out
# if it is wrong:  scancel <jobid>
```

`squeue` names which limit is holding a task: `(Resources)` is the cluster,
`(JobArrayTaskLimit)` is your own `%N`.

## Getting results back

Outputs land in the repo's own `results/`, which is gitignored. Keep the
checkout on `/work` and there is nothing further to arrange.

```bash
rsync -a --partial swan:/work/<group>/$USER/thermo-tfm/results/ results/
```


## TabPFN

`tabpfn` needs a licence acceptance plus `TABPFN_TOKEN` — but only when a
TabPFN model is *constructed* and weights are fetched, never to install. Export
the token on the login node before submitting `predict.sbatch`; the job checks
for it and refuses to start without it, so a missing token costs seconds
rather than hours.

## The pretraining control, in order

Each stage gates the next; do not skip ahead.

```bash
export MAX_STEPS=2000                     # the published run; both stages read it
sbatch scripts/s34_prior.sbatch           # CPU array, ~5.25 GB per prior dir
# CONFIRM every directory is complete before spending a GPU:
for d in results/s34_prior/*/; do echo "$(ls $d/batch_*.pt | wc -l) $d"; done
sbatch --array=0-5%1 scripts/s34_pretrain.sbatch  # serialised, one GPU at a time
# watch task 0; scancel if it is wrong
sbatch --array=12-17 scripts/predict.sbatch       # score both variants on D1-D3
```

**Re-running one variant.** `S34_ARMS` overrides the variant list in both
stages, and `check_array_size` makes you adjust `--array` to match:

```bash
S34_ARMS=thermo sbatch --array=0-23 scripts/s34_prior.sbatch     # 3 seeds x 8 slices
S34_ARMS=thermo sbatch --array=0-2  scripts/s34_pretrain.sbatch
```

This is the common case, because correcting the thermodynamic prior does not
touch the control: its prior is `thermo_frac: 0.00`, and table shapes come from
a stream keyed on the file index alone, so the two variants stay paired.

**Delete the old directory, do not write over it.** Both `s34_prior/<variant>_s<n>/`
and `s34_ckpt/<variant>_s<n>/` are addressed by name, so a re-run lands on top of
the previous one. A slice that fails then leaves files from the *old* prior in
place and `s34_pretrain.sbatch` only counts files, so the mixture passes; and
`predict.sbatch` takes the highest-numbered `step-*.ckpt`, so a leftover
checkpoint is picked without a word. `rm -rf` the directories first.

**Prior generation is not uniformly cheap.** In the first run a thermodynamic slice of
250 files took 15:05 and a general slice took 0:32 — physics against a random
MLP. Budget the thermodynamic prior, not the average.

**Why the file-count check matters.** `LoadPriorDataset` indexes batch files
by position and *waits, then times out* on a missing one — it does not wrap.
A short prior directory therefore does not fail fast; it hangs partway
through a GPU allocation and looks like a stall. `pretrain_tabicl.py` refuses up
front for the same reason, but checking after stage 1 is cheaper still.

**`max_steps` is far below TabICL's own recipe**, which is batch 512 × 60k
steps and out of reach on one GPU here. The published control ran 2,000 steps
at batch 32, and the paper states that.

### What the two variants are for

Both start from the **same** released checkpoint and take the **same** number
of steps, differing only in which prior directory they read. Against the
released model alone, any difference could be the extra training rather than
the prior; against each other it cannot. The frozen TabICL numbers from the
grid then give a third reference for free.


## If a job hits its time limit

An early CPU array did. The diagnosis is worth keeping because the same shape
recurs.

**Check the thread diagnostic first.** Every job now prints
`threads: torch=N` and a 2048² matmul timing before it starts. If `torch=1`
or the GFLOP/s is far below what the node should manage, the job is
compute-throttled rather than genuinely slow — that was the original cause,
a `MKL_NUM_THREADS=1` carried over from a numpy job. It was invisible on the
dev machine, whose torch is built against Accelerate and ignores the
variable.

**Then read the real rate from the log**, rather than re-estimating:

```bash
for f in logs/slurm-*.out; do echo "$(basename $f): $(grep 'step ' $f | tail -1)"; done
```

Each line is `step N/TOTAL | Ts | ...`, so `T/N` is the true seconds per
step on that node. Size `--time` from that, not from a laptop.

**Check for oversubscription.** If most tasks produced no step line at all
while a couple finished normally, they were taking cores from each other,
not running slowly. `--array=0-17%4` caps how many run at once; the first
array had no cap, ran all 18, and 13 never reached their first
250-step log line in six hours. `sacct -j JOBID --format=JobID%18,State%12,Elapsed,NCPUS,NodeList%16`
distinguishes "never started" from "started and crawled".

**Resubmitting is safe.** `predict.sbatch` skips a cell whose output directory
already holds a run produced by the same resolved config, so after a partial
array the whole thing can be resubmitted and finished cells cost seconds.

## Bringing the pretraining checkpoints back

Analysis runs locally; the cluster keeps the prior batches, which are
deterministic and regenerable from a committed config and seed.

```bash
rsync -a --partial swan:/work/<group>/$USER/thermo-tfm/results/eval/ results/eval/
rsync -a --partial --include='*/' --include='_slice_*.json' --exclude='*' \
  swan:/work/<group>/$USER/thermo-tfm/results/s34_prior/ results/s34_prior/
rsync -a --partial --include='*/' --include='step-2000.ckpt' --exclude='*' \
  swan:/work/<group>/$USER/thermo-tfm/results/s34_ckpt/ results/s34_ckpt/
```

The `_slice_*.json` files are small and are the **only** record of which prior
each checkpoint learned. The final checkpoints are 343 MB each; `/work` is
purge-eligible, so they come home and the intermediate steps do not.
