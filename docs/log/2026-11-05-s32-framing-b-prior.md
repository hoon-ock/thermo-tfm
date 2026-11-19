# S3.2 — the Framing B prior · **built, and it caught three design errors**

The prior S3.4 will pretrain on now exists: 42 columns, many systems per table,
molecules that recur. It is thermodynamically consistent by construction
(Gibbs–Duhem residual **1.8e-05** median, 100% inside the analytic threshold)
and its descriptors carry real signal (**+0.50 R² lift** on held-out systems).

**Neither was true of the first version**, which ran fine and produced
plausible-looking tables that no model could have learned anything from. The
verification is the result of this step as much as the generator is.

Reproduce with `python experiments/archive/s32_prior_report.py` (~3 min, CPU, no GPU).
Tables: `reports/tables/s32_*.csv`. Figures:
`reports/figures/s32_design_corrections.png` (the three errors and their fixes)
and `s32_prior_vs_d2.png` (the two diagnostics against real data).

---

## 1. What had to be built

Framing A gives a model `(T_K, x1)` for one binary system. Framing B has to pose
the question Stage 2 evaluates — predict an unseen mixture from measurements on
*other* mixtures — which needs descriptors, a population of systems per table,
and molecules that appear in more than one mixture.

| gap | what was added |
|---|---|
| no descriptors for a fictitious molecule | `generators/synth_descriptors.py`: the four latents → the same 20 RDKit names |
| molecules never recurred | `generators/framing_b.py`: `ComponentPool`, pairs drawn from a cast |
| one system per table | `CrossSystemMixture.sample_table`, exact row count |
| `swap_components` ignored descriptors | fixed at the source in `generators/base.py` |
| no 42-feature prior loader | `CrossSystemThermoPrior`, `kind: thermo_b` in `build_prior` |

Everything thermodynamic is reused untouched: each model's `ln_gammas` and
`sample_params`, rejection accounting, `registry.analytic_ln_gammas`, every
consistency metric, `CrossSystemFeaturizer`, and S3.1's `--prior_dir` writer.

> **Corrected (2026-11-06, found while analysing S3.3).** "Rejection
> accounting" was **not** reused. `CrossSystemMixture.sample_table` reimplements
> the retry loop instead of delegating to `base.sample_valid_table`, and in
> doing so carried over only the reject half: it called `record_rejection` but
> never incremented `stats.accepted`. Since
> `rejection_rate = rejected / (accepted + rejected)`, the rate was
> structurally **1.0** whenever anything was rejected and 0.0 when nothing was
> — it measured nothing. Every S3.3 run wrote that value into its
> `prior_stats.json`, so the field is unusable in those 18 saved files and no
> S3.3 number is quoted from it. **Nothing else in this log changes**: no
> `reports/tables/s32_*.csv` has a rejection column, and
> `experiments/archive/s32_prior_report.py` never read these counters. The accept-side
> increment is now in `generators/framing_b.py` and pinned by
> `tests/test_cross_system_prior.py::test_rejection_rate_has_a_denominator`, the
> Framing B twin of a Framing A test that has asserted
> `0.0 <= rejection_rate < 1.0` since S1.1. A counter consumes no RNG draw, so
> no generated table and no checkpoint is affected. The per-*reason* counts
> were always sound, and S3.3 uses them.

### The swap trap, closed at the source

`base.swap_components` predated Framing B and swapped only schema columns, so
on a table carrying `c1_*`/`c2_*` it relabelled the components while leaving the
descriptors pointing at the old molecules. The D2 loader had worked around it
with a private wrapper whose docstring names the bug. Rather than copy that
wrapper into the generator, the behaviour moved into `swap_components` itself —
so no future caller can forget. `_swap_with_descriptors` now delegates.

---

## 2. Three design errors, all the same error

Each is a choice that is per-*system* in Framing A — where one table **is** one
system, so the distinction is invisible — carried unchanged into Framing B,
where one table is a population. Each produced a table that ran, validated, and
was unlearnable.

All three are now an ablation in `s32_design_diagnostics.csv`, each arm run
against the shipped one:

| # | what was per-system | why it breaks Framing B | replaced → shipped |
|---|---|---|---|
| 1 | the latents→parameters law (`ParamMap`) | every system follows its own random law, so the context says nothing about the query | held-out-system R² **−0.384 → +0.481** |
| 2 | the component pool | a 512-molecule cast fixed for the whole run means molecules essentially never recur, and `holdout="component"` is vacuous | **1.20 → 6.06** appearances per molecule |
| 3 | the thermodynamic model | the same molecule pair maps to a different curve on a coin flip the model cannot see — unlearnable noise, not diversity | oracle R² **−0.206 → +0.609** |

Error 3 is the sharpest, because an oracle isolates it: feeding a model the
**true latent properties** removes descriptor noise from the question and
leaves only "is the mapping well defined within a table at all".

| within-table setup | oracle R² |
|---|---|
| NRTL + Wilson mixed | **−0.206** |
| NRTL only | **+0.609** |
| NRTL only, α and a_ij also fixed | +0.539 |

> **Corrected (2026-11-05, when these became a committed artifact).** This
> section first quoted −0.08 / +0.59 / **+0.74**, R² = 0.011 for the
> per-system law, and 1.99 appearances. Those came from ad-hoc measurements
> taken while debugging and were written straight into the log — which the
> project's own rule forbids, and this is why. Re-run from
> `experiments/archive/s32_prior_report.py` the two headline numbers hold (**mixed is
> negative, one model is ≈ +0.6**) but the third arm does **not**: fixing α
> and a_ij gives **+0.539**, slightly *worse* than leaving them free, not the
> +0.74 improvement claimed. **So per-system variation in α and a_ij is not
> what limited learnability — the model mixture was**, and the earlier
> ordering was noise from a single ad-hoc run. The other two numbers differ
> only in their definition: 0.011 was a ridge on mean `GE/RT`, and 1.99 was
> measured over a run rather than within a table.

Plan Section 7 asks for a mixture of thermodynamic models so the prior carries
model-form uncertainty. That mixture belongs **across** tables, and a test now
pins both halves: one model within a table, both models across tables.

**The fix is one sentence: a table is one self-contained world** — one cast of
molecules, one parameter law, one physics — and diversity lives between tables.
α and the NRTL `a_ij` offsets stay per-system deliberately: real chemistry does
vary that way, and the ablation shows fixing them would not help anyway
(+0.539 against +0.609).

---

## 3. The four checks

### 3.1 Is the prior itself thermodynamically consistent? · **yes, decisively**

300 generated systems, analytic curves on a 201-point grid
(`s32_generated_consistency.csv`):

| | median | threshold | pass rate |
|---|---|---|---|
| `gd_residual_norm` | **1.8e-05** | 5e-03 | **1.00** |
| `pure_limit_max` | 1.8e-04 | 2e-03 | 0.98 |
| `slope_oscillation` | 1.00 (max **1.83**) | ≤ 2.66 | **1.00** |

This is the precondition for everything downstream. Stage 2's headline defect is
a Gibbs–Duhem violation of ~10⁴ relative to a parametric model; a prior that
violated GD itself could not teach the fix. It does not.

### 3.2 Do the descriptors carry signal? · **yes, +0.50 R²**

Posed as the task the model performs — predict `ln γ₁` at a given `(T_K, x1)`
for a **held-out system** of the same table, grouped 5-fold over systems
(`s32_descriptor_signal.csv`, 12 tables × 200 systems):

| features | R² |
|---|---|
| conditions only (2 columns) | 0.013 ± 0.370 |
| conditions + descriptors (42) | **0.516 ± 0.223** |
| **lift from descriptors** | **+0.504** |

Gradient boosting, not a linear probe: the latents→parameters map is
deliberately non-linear (tanh saturation, `|Δpolarity|`, `min()` cross terms),
and a ridge understates it — the first version of this diagnostic reported a
*negative* R² with ridge and would have condemned a prior that was fine.

### 3.3 Do molecules recur? · **6.08 appearances each**

Per table: 100 systems drawn from a cast of **32.9** molecules, **6.08**
appearances per molecule (min 6.06), 4.9 chemical families
(`s32_pool_recurrence.csv`). The cast is sized from the number of systems, not
fixed, so the ratio holds at any table size — and it is redrawn per table, so a
long run cannot memorise it.

### 3.4 Can generation keep a GPU fed? · **~260 systems/s per process**

`s32_throughput.csv`: 10.0 tables/s at 256 rows, 2.7 at 1000 rows,
**~260 systems/s** throughout — cost scales with systems, not rows. Against
S3.1's measured TabICL consumption this is ample on CPU; on a GPU, S3.4 will
need several producer processes or a pre-generated `--prior_dir` cache, and
this is the number that sizes `--cpus-per-task`.

---

## 4. Diagnostics against D2 — reported, not corrected

Under the leakage rule (user, 2026-11-05) the generator uses **physical ranges
only**, and comparisons with real data are never fed back. Two are recorded.

**Deviation mix** (`s32_deviation_coverage.csv`):

| | positive | near-ideal | negative |
|---|---|---|---|
| prior (nrtl 0.5 / wilson 0.5) | 0.546 | 0.116 | **0.338** |
| D2 real *(reference, not a target)* | 0.716 | 0.159 | 0.126 |

The prior carries **2.7× D2's share of negative-deviation systems** — which is
the band every frozen TFM failed on in Stage 2, so the target is abundantly
covered. The cause is isolated and already in the S1.1 log: Wilson alone is
0.37 / 0.16 / 0.47 because its `Λ_ij = (V_j/V_i)·exp(−λ_ij/RT)` volume
prefactor produces an athermal regime. **Down-weighting Wilson to match D2 is
exactly what the leakage rule forbids**, and S1.7a is the precedent — a
coverage gap measured and deliberately left, because tuning a prior against our
own simulator's scores optimises for the simulator.

**Descriptor distributions** (`s32_descriptor_distributions.csv`,
`s32_descriptor_correlations.csv`). The structural properties match:

* The **collinearity is right**, and it was not imposed — it falls out of
  descriptors sharing a latent driver. Top synthetic pairs are
  `LabuteASA~HeavyAtomCount` 0.99, `Chi0v~LabuteASA` 0.99, `LabuteASA~MolMR`
  0.99; D2's are `Chi0v~MolMR` 0.98, `Chi0v~LabuteASA` 0.98,
  `LabuteASA~HeavyAtomCount` 0.97. Same pairs, same order of magnitude.
* The **nine count descriptors are integral and non-negative**, asserted.
* **The size block runs about half D2's**: synthetic median `HeavyAtomCount` 3
  against 7, `MolWt` 47 against 101. This traces to Stage 1's latent
  molar-volume distribution — log-uniform over a physically correct
  [18, 250] cm³/mol, which medians near 54 while D2's molecules are mostly
  C5–C8. The one coefficient that is mine, volume per heavy atom, was fixed
  against ten real solvents (water through heptane, mean error 0.56 heavy
  atoms) rather than against D2. **Recentring the volume distribution on D2's
  molecules is the forbidden move, so the gap stands and is recorded here as a
  sim-to-real risk for S3.4.**

---

## 5. What is established, and what is not

**Established.** The prior is thermodynamically consistent to the analytic
threshold; its descriptors buy +0.50 R² on held-out systems; molecules recur
6× per table across ~5 families; generation runs at ~260 systems/s per core;
and a table is a coherent in-context problem — one cast, one law, one physics,
with model-form diversity across tables.

**Not established.** Whether pretraining on it helps anything. That is S3.4,
and S3.2 only shows the prior is worth the GPU time.

**Carried as risks.** The synthetic molecules are about half the size of D2's,
and the prior over-represents negative deviation by 2.7×; both follow from the
leakage rule and both are reasons transfer could disappoint. The matched
42-feature control arm exists and shares shapes, but `GeneralPrior` produces no
block-constant columns whereas 40 of 42 Framing B columns are constant within a
system — whether the control needs a matched quirk is open.

---

## 6. Where everything is

| what | where |
|---|---|
| Latents → 20 descriptors | `src/thermotfm/generators/synth_descriptors.py` |
| Component pool, multi-system tables | `src/thermotfm/generators/framing_b.py` |
| 42-feature prior loader, `kind: thermo_b` | `src/thermotfm/train/thermo_prior.py`, `train/build.py` |
| Descriptor-aware swap | `src/thermotfm/generators/base.py` |
| The design ablation | `reports/tables/s32_design_diagnostics.csv` |
| The other checks | `reports/tables/s32_*.csv` |
| Figures | `reports/figures/s32_design_corrections.png`, `s32_prior_vs_d2.png` |
| Report script | `experiments/archive/s32_prior_report.py` |
| Tests (13) | `tests/test_cross_system_prior.py` |
| The gate this follows | `docs/log/2026-11-05-s31-pretraining-access.md` |
