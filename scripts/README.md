# Running on HCC

Only the long sweeps go to the cluster. Everything else — every report script,
every figure, the whole test suite — runs locally in seconds to minutes.

> **Unless the machine's `results/` is not the set the committed tables were
> built from** (found 2026-12-03). A report script rewrites its committed
> tables from whatever is in `results/`, and the partial-run guards refuse a
> *missing* cell, not a *different* one. Run locally,
> `report_learning_curves.py`, `report_vle.py` and `report_gibbs_duhem.py`
> each came back with changed numbers — `gibbs_duhem_accuracy.csv` moved in
> the fourth digit, `T1_parity_by_dataset.csv` lost rows,
> `s36c_per_system.csv` gained 51,352 — because this checkout's `results/`
> has drifted from the cluster's.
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
| `_preamble.inc` | sourced by every job: env, repo root, thread caps, `$THERMO_RESULTS` |
| `s33_ablations.sbatch` | S3.3 prior ablations — 6 arms × 3 seeds, **CPU** |
| `s26_gp.sbatch` | S2.6 GP baseline — 3 seeds on one D1 cell, **CPU**, needs `TABPFN_TOKEN` |
| `s34_bench.sbatch` | S3.4 stage 0 — **GPU**, measures s/step so `max_steps` is chosen, not guessed |
| `s34_prior.sbatch` | S3.4 stage 1 — CPU array, writes the 6 prior directories |
| `s34_pretrain.sbatch` | S3.4 stage 2 — **GPU** array, continued pretraining, 2 arms × 3 seeds |
| `s34_eval.sbatch` | S3.4 stage 3 — CPU array, the unchanged Stage 2 harness over the new checkpoints, 18 cells (2 arms × D1–D3 × 3 seeds) |
| `s35_screen.sbatch` | S3.5 Stage A — CPU, the cross-prior screen behind the model-form gate |
| `s35_pretrain.sbatch` | S3.5 Stage C2 — CPU array, the four model-form variants of the toy TFM |
| `s35_eval.sbatch` | S3.5 Stage C — CPU array, RQ4 scoring over those variants |
| `s35_rq3_frozen.sbatch` | S3.5 Stage C3 — CPU array, condition extrapolation for the frozen TFMs and baselines, needs `TABPFN_TOKEN` |
| `s35_rq3_tabicl.sbatch` | S3.5 Stage C3 — CPU array, the same for the two S3.4 checkpoints (separate, because `--model-path` is per config) |
| `s35_c5.sbatch` | S3.5 C5 — CPU, the S3.4 variants against an exact synthetic curve |
| `s36_kshot.sbatch` | S3.6 (RQ5) — CPU array, the k = 0–10 ladder, 27 cells (3 passes × D1–D3 × 3 seeds), needs `TABPFN_TOKEN` |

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
  python -m pytest tests/ -q        # ~580 tests, 5 skipped; 0 failed is the check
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
step figures into it. Four of the ten are copies of figures owned by the three
report scripts above, so a change to how those are drawn — type size, a method
added to a panel, a label — only reaches the paper set once the owning script
has run **somewhere whose `results/` matches the committed tables**.

No inference is involved. XGBoost, for instance, is already in
`configs/eval/s36_d{1,2,3}.yaml` and already has predictions on every cell the
parity grids draw; adding it to a figure is a change to
`PAPER_PARITY_METHODS`, not a new sweep.

```bash
module load anaconda
conda activate /work/ock/$USER/envs/thermo-tfm
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       MKL_NUM_THREADS=4 OMP_NUM_THREADS=4

cd /work/ock/$USER/thermo-tfm
python experiments/report_learning_curves.py    # parity family, S3's source
python experiments/report_vle.py                # the VLE ladder
python experiments/report_gibbs_duhem.py        # the two consistency figures
git status --porcelain reports/tables/          # must be empty
python experiments/paper_figures.py             # promote into reports/figures/paper/
python -m pytest tests/ -q
```

The `git status` line is not optional and goes **before** the collector: if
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
sbatch --array=0-17%4 scripts/s33_ablations.sbatch
# watch the first task's log while the rest wait:
grep -E 'threads:|GFLOP|SUMMARY' logs/slurm-s33-*_0.out
# if it is wrong:  scancel <jobid>
```

`squeue` names which limit is holding a task: `(Resources)` is the cluster,
`(JobArrayTaskLimit)` is your own `%N`.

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

## S2.6: the GP baseline

One D1 cell (`pair` hold-out, k = 0), three seeds, eight methods. CPU only.
**Export `TABPFN_TOKEN` before submitting** — this run constructs a TabPFN
model, the job refuses to start without it, and `sbatch` forwards the
submitting environment so exporting it on the login node is enough.

```bash
export TABPFN_TOKEN="<key>"
sbatch --array=0-2%1 scripts/s26_gp.sbatch   # serialised: ~7 h per seed
# check seed 0's log for "SUMMARY: ok"; scancel if it is wrong
```

**Why it is here rather than on the laptop.** Measured in a local smoke: the
dense consistency grid costs the GP **390 s/system**, not the 114 s
`s23_cost.csv` reports — every system is conditioned twice, base and swapped
component order, and each conditioning refits a 42-length-scale ARD kernel on
1,000 rows. That is 13 h for the consistency stage alone and ~20.5 h in total.

**Never pass `--max-systems` to this config.** It caps the dataset, which
collapses the cross-system context with it: the smoke ran at 17 context rows
against the configured 1,000 and scored one query system. `s26_report.py`
reads `max_systems` out of the saved `config.json` and refuses such a
directory, so a capped run cannot quietly become a result.

### Bringing S2.6 back

```bash
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/results/eval/s26_gp_s0/ results/eval/s26_gp_s0/
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/results/eval/s26_gp_s1/ results/eval/s26_gp_s1/
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/results/eval/s26_gp_s2/ results/eval/s26_gp_s2/
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/logs/ logs/
```

Then locally: `python experiments/archive/s26_report.py`. Analysis stays here for the
reason the S3.3 section gives — the cluster does what needs a cluster.

## TabPFN

`tabpfn` is installed for later reuse and needs a licence acceptance plus
`TABPFN_TOKEN` — but only when a TabPFN model is *constructed* and weights are
fetched, never to install. S3.3 never constructs one. Set the token before any
run that carries a `tabpfn` method: S2.6, S3.5's RQ3 frozen sweep, S3.6's base
pass, or a Stage 2 re-run. Those three scripts check for it and refuse to start
without it, so a missing token costs seconds rather than hours.


## S3.4 running order

Each stage gates the next; do not skip ahead.

```bash
sbatch scripts/s34_bench.sbatch           # read s/step from the log
# choose max_steps from a wall-clock budget, then export it for both stages:
export MAX_STEPS=2000
sbatch scripts/s34_prior.sbatch           # CPU array, ~5.25 GB per prior dir
# CONFIRM every directory is complete before spending a GPU:
for d in results/s34_prior/*/; do echo "$(ls $d/batch_*.pt | wc -l) $d"; done
sbatch --array=0-5%1 scripts/s34_pretrain.sbatch  # serialised, one GPU at a time
# watch task 0; scancel if it is wrong
sbatch scripts/s34_eval.sbatch                 # 18 cells: 2 arms x D1-D3 x 3 seeds
python experiments/archive/s34_report.py               # locally, after rsync
```

**Re-running one arm.** `S34_ARMS` overrides the arm list in all three stages,
and `check_array_size` makes you adjust `--array` to match:

```bash
S34_ARMS=thermo sbatch --array=0-23 scripts/s34_prior.sbatch     # 3 seeds x 8 slices
S34_ARMS=thermo sbatch --array=0-2  scripts/s34_pretrain.sbatch
S34_ARMS=thermo sbatch --array=0-8  scripts/s34_eval.sbatch      # 3 datasets x 3 seeds
```

This is the common case, because correcting the thermodynamic prior does not
touch the control: its prior is `thermo_frac: 0.00`, and table shapes come from
a stream keyed on the file index alone, so the two arms stay paired.

**Delete the old directory, do not write over it.** Both `s34_prior/<arm>_s<n>/`
and `s34_ckpt/<arm>_s<n>/` are addressed by name, so a re-run lands on top of
the previous one. A slice that fails then leaves files from the *old* prior in
place and `s34_pretrain.sbatch` only counts files, so the mixture passes; and
`s34_eval.sbatch` takes the highest-numbered `step-*.ckpt`, so a leftover
checkpoint is picked without a word. `rm -rf` the directories first.

**Prior generation is not uniformly cheap.** In the first run a thermo slice of
250 files took 15:05 and a general slice took 0:32 — physics against a random
MLP. Budget the thermo arm, not the average.

**Why the file-count check matters.** `LoadPriorDataset` indexes batch files
by position and *waits, then times out* on a missing one — it does not wrap.
A short prior directory therefore does not fail fast; it hangs partway
through a GPU allocation and looks like a stall. `s34_train.py` refuses up
front for the same reason, but checking after stage 1 is cheaper still.

**`max_steps` is deliberately not defaulted to something plausible.** TabICL's
own recipe is batch 512 × 60k steps, far out of reach on one GPU here, and a
guess dressed up as a default is how a run silently becomes meaningless.
Stage 0 exists to replace it with a measurement.

### What the two arms are for

Both start from the **same** released checkpoint and take the **same** number
of steps, differing only in which prior directory they read. Against the
released model alone, any difference could be the extra training rather than
the prior; against each other it cannot. Stage 2's frozen TabICL numbers then
give a third reference for free.


## S3.6 running order

The k = 0–10 ladder (RQ5). 27 cells: three passes × D1–D3 × three seeds, CPU
only — this is inference, not training. The passes exist because `--model-path`
rewrites *every* tabicl-typed method in a config, so the two S3.4
continued-pretrained variants cannot share a run with each other or with the
frozen `tabicl` row.

**Check three things before spending 27 allocations.** All of them live under
`results/`, which is gitignored and on purge-eligible `/work`, so a clone that
passes the test suite can still be missing what this run reads:

```bash
bash scripts/check_env.sh
OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  python -m pytest tests/ -q

# the 18 non-base cells resolve the highest-numbered checkpoint here
for d in results/s34_ckpt/*/; do echo "$(ls $d/step-*.ckpt 2>/dev/null | wc -l) $d"; done

# `toy_tfm` resolves fb_three's weights under the REPO root, not $THERMO_RESULTS
ls results/pretrain/fb_three_seed{0,1,2}/model.pt
```

Missing `s34_ckpt/` is not a blocker for the whole step — run the base pass
alone and add the others once the checkpoints are back.

```bash
export TABPFN_TOKEN="<key>"               # the base pass refuses to start without it
sbatch --array=0-26%4 scripts/s36_kshot.sbatch  # all 27, four at a time
# read logs/slurm-s36-*_0.out for the thread diagnostic and "SUMMARY: ok";
# scancel the array if task 0 is wrong -- at most four will have burned
```

Resubmitting is safe: `config.json` is written last, so finished cells are
skipped in seconds — so a `scancel` costs only the cells that were mid-flight.
Raise or lower the `%4` to taste; the time-limit section below shows what an
oversubscribed node looks like.

**What it actually cost**, from `sacct` (2026-11-11, partition `ock`, 8 CPUs
per task, all 27 `COMPLETED`):

| pass | D1 | D2 | D3 |
|---|---|---|---|
| `base` (9 methods) | **48:08–48:35** | 10:47–17:36 | 24:55–31:46 |
| `s34_thermo` / `s34_general` (2 methods) | 12:27–12:47 | 2:51–4:39 | 6:48–8:27 |

Wall clock for all 27 was **1 h 53 min** (first submit 11:28, last end 13:21),
with the two arrays in flight together at `%4` each — so up to eight tasks at
once, not four. D1 under the base pass is the cell to size `--time` from: it is
four to five times a D2 cell, because nine methods and 50 systems and five k
rungs multiply.

One pass only, with `--array` adjusted to match (`check_array_size` enforces
the pair):

```bash
S36_PASSES=base        sbatch --array=0-8 scripts/s36_kshot.sbatch
S36_PASSES=s34_thermo  sbatch --array=0-8 scripts/s36_kshot.sbatch   # no token needed
```

**Do not pass `--max-systems`.** `report_learning_curves.py` reads `max_systems` out of the
saved `config.json` and refuses the directory, for the reason the S2.6 section
gives: capping the dataset collapses the cross-system context with it.

### Bringing S3.6 back

```bash
rsync -a --partial swan:/work/ock/$USER/thermo-tfm/results/eval/ results/eval/
rsync -a --partial swan:/work/ock/$USER/thermo-tfm/logs/ logs/
python experiments/report_learning_curves.py
```

Seven tables land in `reports/tables/`. The script **refuses to write the
learning curve** if the k rungs at a given seed do not rest on the same
systems — an unpaired ladder measures the partition, which S2.6 measured at
0.045 MAE, the size of the k effect itself. If it refuses, look at `min_rows`
in `configs/eval/s36_*.yaml` rather than at the ladder.

## If a job hits its time limit

The first S3.3 array did. Two things were wrong and both are fixed, but the
diagnosis is worth keeping because the same shape recurs.

**Check the thread diagnostic first.** Every job now prints
`threads: torch=N` and a 2048² matmul timing before it starts. If `torch=1`
or the GFLOP/s is far below what the node should manage, the job is
compute-throttled rather than genuinely slow — that was the original cause,
a `MKL_NUM_THREADS=1` carried over from a numpy job. It was invisible on the
dev machine, whose torch is built against Accelerate and ignores the
variable.

**Then read the real rate from the log**, rather than re-estimating:

```bash
for f in logs/slurm-s33-*.out; do echo "$(basename $f): $(grep 'step ' $f | tail -1)"; done
```

Each line is `step N/TOTAL | Ts | ...`, so `T/N` is the true seconds per
step on that node. Size `--time` from that, not from a laptop.

**Check for oversubscription.** If most tasks produced no step line at all
while a couple finished normally, they were taking cores from each other,
not running slowly. `--array=0-17%4` caps how many run at once; the first
S3.3 array had no cap, ran all 18, and 13 never reached their first
250-step log line in six hours. `sacct -j JOBID --format=JobID%18,State%12,Elapsed,NCPUS,NodeList%16`
distinguishes "never started" from "started and crawled".

**Resubmitting is safe.** `s13_pretrain.py` writes a `COMPLETE` marker last,
after every artifact is on disk, and the job skips any (arm, seed) that has
one. `model.pt` on its own no longer proves completion — `checkpoint_at_eval`
rewrites it mid-run — which is why the marker exists. So after a partial
array, just resubmit the whole thing: finished runs are skipped in seconds.

**A timeout is no longer fatal.** `checkpoint_at_eval` rewrites `model.pt`
every 250 steps, inside the bracket where the schedule-free averaged iterate
is in the weights, via a temporary file and a rename so a kill mid-write
cannot truncate it. A cancelled task leaves a usable model at its last
evaluation instead of nothing.


## Bringing S3.4 back

Analysis runs locally; the cluster keeps the 13 GB of prior batches, which are
deterministic and regenerable from a committed config and seed.

```bash
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/results/eval/ results/eval/
rsync -a --partial --include='*/' --include='_slice_*.json' --exclude='*' \
  swan:/work/ock/hoon/thermo-tfm/results/s34_prior/ results/s34_prior/
rsync -a --partial --include='*/' --include='step-2000.ckpt' --exclude='*' \
  swan:/work/ock/hoon/thermo-tfm/results/s34_ckpt/ results/s34_ckpt/
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/logs/ logs/
```

Then `python experiments/archive/s34_report.py`.

The `_slice_*.json` files are small and are the **only** record of which prior
each checkpoint learned — `s34_report.py::provenance` reads them, and without
them a result cannot be attributed to a prior. The final checkpoints are 343 MB
each and cost ~40 min of L40S apiece; `/work` is purge-eligible, so the six
come home. The intermediate `step-1000` … `step-1750` do not.

## Bringing S3.3 back

Only the checkpoints come home; the analysis runs here.

```bash
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/results/pretrain/ results/pretrain/
rsync -a --partial swan:/work/ock/hoon/thermo-tfm/logs/ logs/
```

About 31 MB: `model.pt` is 1.5 MB per run and `history.json` 228 KB, across
18 runs. The logs come too, because the real seconds-per-step and the thread
diagnostic live in them and are the provenance for anything said about
cluster cost.

Then locally:

```bash
python -m pytest tests/ -q
python experiments/run_inference.py --config configs/eval/s33_ablation.yaml
```

The `toy_tfm` method resolves each arm's weights at
`results/pretrain/<run_name>_seed<N>/model.pt`, which is exactly where the
rsync puts them, so nothing needs rewiring.

**Why analysis is local.** The six hours on the cluster were *training*.
Scoring is inference with a 368k-parameter model, and every report and
figure tool already lives here. The same split the reference scripts make:
the cluster does what needs a cluster, and nothing else.
