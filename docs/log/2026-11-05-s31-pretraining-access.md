# S3.1 — Pretraining access · **gate passed, on one architecture of four**

**TabICLv2 can be continued-pretrained on our own prior, verified end to end.
The other three Tier 2 candidates cannot be, at all.** Stage 3 is possible, but
narrower than the plan assumed, and not on this hardware at scale.

Reproduce with `python experiments/archive/s31_pretraining_access.py` (~1 min, CPU).
Tables: `reports/tables/s31_pretraining_access.csv`,
`reports/tables/s31_tabicl_smoke.csv`.

---

## 1. The inventory

| package | version | verdict | why |
|---|---|---|---|
| **tabicl** | 2.2.0 | **A — continued pretraining runnable** | ships `train/` and `prior/`; `--prior_dir` reads pre-generated tables |
| tabpfn | 9.2.0 | C — fine-tuning only | **no prior module exists in the wheel**; `fit()` takes one labelled table, not a stream |
| causilo | 1.0.3 | D — no training code | inference only; no optimizer, loss or `backward()` anywhere |
| tabdpt | 1.3.1 | D — no training code | inference only; every estimator path is `@torch.inference_mode()` |

This closes two questions the plan had left open, both in the negative:

* Section 5's *"**TabPFN**: fine-tuning on real data is supported; check whether
  continued pretraining on custom priors is possible."* — **it is not.** There
  is no prior or synthetic-table generator in the package at all, so there is
  nothing to point a custom prior at.
* The S2.0 log's *"The *inference* side [of Causilo] is clearly available;
  whether the *pretraining* code is has not been checked."* — **it is not
  available.** Pursuing the Nums AI collaboration the plan contemplates is a
  user decision; this step records the finding and does not take it.

It also answers S3.4's *"and Causilo if possible"*: not possible from the wheel.

---

## 2. What was actually proved, not just read

Reading source is not evidence that something runs, so the gate ran it. Four
checks, each able to fail independently (`s31_tabicl_smoke.csv`).

**1 · The architecture round-trips.** The trainer rebuilds the model from CLI
args, *not* from `checkpoint["config"]`, and its argparse defaults are
v1-flavoured — so the v2 flag set had to be reproduced by hand. With it,
`load_state_dict` accepts all **347 tensors under `strict=True`**. The released
checkpoint is already a **999-quantile regressor** (`max_classes = 0`), so
continuous `ln γ` needs no head surgery, and its pinball objective is the same
quantile view `QuantileDist` was built around in S2.1.

**2 · A custom prior can be fed in.** TabICL's built-in generators are a closed
enum with **no hook for a generator object**, so the supported route is
`--prior_dir`. `src/thermotfm/train/tabicl_prior.py` writes that format, and
the test suite round-trips it back through **TabICL's own `LoadPriorDataset`**
rather than through our assumptions: 42 features, 256 rows, float targets
preserved exactly.

**3 · Continued pretraining steps.** `--checkpoint_path <released>
--only_load_model True --prior_dir <ours>` on CPU: the run logs *"Only loading
model weights"*, completes, and the pinball loss stays finite.

**4 · The loop closes.** The trainer's checkpoint carries
`config | curr_step | optimizer_state | scheduler_state | state_dict` with 347
tensors, and loads back into the Stage 2 wrapper
(`models/frozen/tabicl.py`) via `model_path=`, predicting finite means and
intervals. **Whatever S3.4 produces is therefore evaluable by the harness that
produced every Stage 2 number, unchanged.**

---

## 3. The cost, which is the real constraint

Measured on 8 CPU cores at batch 2 × 256 rows × 42 features: **0.89 s per step,
2.24 tables/second** (`median_train_time_s`, `tables_per_second`). `wall_clock_s`
divided by steps gives ~2.4 s, but that is dominated by interpreter start and
checkpoint load at this step count and is not a step cost.

TabICL's own trainer defaults are `--batch_size 512` and `--max_steps 60000`.
At the throughput above, that recipe is **four orders of magnitude** beyond
this machine. Even a short continued-pretraining run — a few thousand steps at
a modest batch — is tens of hours of CPU.

**So the honest gate outcome is: the code path works, the hardware does not.**
S3.4 needs a GPU. That is a scheduling question for the user, not something to
route around, and it is better known now than after S3.2 builds a prior for a
run that cannot be afforded.

---

## 4. Environment

`tabicl.train` imports **`wandb` and `transformers` at module top level and
declares neither**. Both were installed into `thermo-tfm-frozen` by user
decision (2026-11-05) and recorded in `pyproject.toml` under a new `pretrain`
extra.

That env produced every committed Stage 2 number, so the install was checked
rather than assumed: **`torch` stayed at 2.15.0** and the full suite still
passes. Added: `wandb` 0.31.0, `transformers` 5.22.1 and its dependencies
(`tokenizers` 0.23.3, `safetensors` 0.8.0, `huggingface-hub` 1.33.0).

Runs set `WANDB_MODE=disabled`. CPU rather than MPS is deliberate: tabicl's own
`_torch_devices.py` warns that virtualised Apple Silicon can silently corrupt
`F.linear` on 3D inputs.

---

## 5. What this narrows

**The plan's argument for the central claim is now thinner.** Section 5 says
*"Showing that the same thermodynamic prior helps at least two architectures
makes the claim about the prior rather than about one model."* With three of
four Tier 2 candidates closed, the two architectures available are
**TabICLv2 and the toy TFM** — and the toy TFM cannot consume 42 descriptor
columns until S3.2 builds a Framing B prior for it. That is the same gap S2.4b
recorded when it could not include a toy-TFM arm.

So the "across architectures" half of RQ2 now rests on a pair that is one
production model plus our own small one, unless Causilo's authors are
approached. That is worth stating plainly rather than discovering at writing
time.

**Not established here**: anything about whether the prior helps. S3.1 is a
feasibility gate and says only that the experiment can be run.

---

## 6. Where everything is

| what | where |
|---|---|
| Per-package verdicts | `reports/tables/s31_pretraining_access.csv` |
| The four checks, measured | `reports/tables/s31_tabicl_smoke.csv` |
| Prior-format writer | `src/thermotfm/train/tabicl_prior.py` |
| Format round-trip tests (9) | `tests/test_tabicl_prior.py` |
| Gate script | `experiments/archive/s31_pretraining_access.py` |
| The v2 flag set | `V2_FLAGS` in the gate script |
