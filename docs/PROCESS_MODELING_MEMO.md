# Memo — connecting TFM predictions to process and unit modelling

Planning memo (user, 2026-11-20). **Not started; to be implemented later.**
Nothing here is a result, and it quotes no numbers. Once this runs, its
numbers go in `reports/` and a dated `docs/log/` entry, as CLAUDE.md requires. Just for check.

## 1. Goal

Show that TFM predictions **help process modelling**, not only property
prediction. The claim to test:

> Starting from the same k measurements of a new binary mixture, a column
> designed through the TFM lands closer to the true design than one designed
> through current practice.

Every result so far (ln γ, bubble-point P, y₁, α₁₂; S3.6–S3.6d) is at the
property level. This step adds the **design level**.

## 2. Ground truth

For a binary at fixed pressure, the design quantities (stage count, minimum
reflux, azeotrope) are set by the isobaric x–y curve and the separation spec.
So the true design can be computed **directly from measured data**, without a
simulator and without a thermodynamic model.

| Option | What | Role |
|---|---|---|
| **A. Measured isobaric VLE (D2)** | Smooth and interpolate the measured x–y points; run McCabe–Thiele and find x = y on that curve | **Main result.** Model-free, so no method is favoured |
| **B. Synthetic systems** | Random-parameter NRTL/UNIQUAC; draw k noisy points; exact design from the generating equation | **Control.** Exact truth answers "the reference itself is noisy" |
| C. Pilot or real column data | Measured column performance | **Rejected.** Tray efficiency and mass transfer are confounded with VLE, and the data is mostly not open |

How to make option A robust:
- Bootstrap the reference over measurement noise. Report a difference smaller
  than the reference's own uncertainty as indistinguishable.
- Cross-check the model-free reference against full-data fits of NRTL and a
  high-order Redlich–Kister, and keep the systems where all three agree.
- Set a minimum number of measured points, so the k context points are a small
  part of what defines the reference.

Systems:
- **Statistics:** every D2 system that passes the filter (isobaric, wide
  composition span, enough points). The count is not known yet, and it decides
  whether this is a main-text section or a handful of case studies.
- **Case studies:** classic data-rich systems such as ethanol–water,
  methanol–water, acetone–methanol, ethyl acetate–ethanol and benzene–toluene.
  State in the paper that Dortmund UNIFAC was regressed on data that includes
  these systems, so UNIFAC is not predicting blind on them (as recorded in S1.6).

## 3. Pipeline (per system, k = 0, 1, 2, 5; three seeds)

```
k measurements
 ├─ TFM path:  TFM(k in context) → dense γ(T, x) grid → refit NRTL
 ├─ practice:  NRTL fitted directly to the k points
 └─ practice:  UNIFAC
        ↓  same P, same Psat correlations, same separation spec
   isobaric x–y → azeotrope (exists? Δx₁) → McCabe–Thiele: N_stages, R_min
        ↓
   error against the reference from §2
```

- **Practice baseline:** per k, take `min(unifac, nrtl_fit)` as in S3.6. This
  keeps the k = 2 NRTL pathology (two parameters on two points, zero degrees of
  freedom) from flattering the TFM.
- **NRTL is the interface on purpose.** Simulators take parameters, not γ
  tables. The refit is consistent by construction, so the Gibbs–Duhem weakness
  does not carry into the design.
- **Ablation:** plug the TFM in directly as the γ function, with no refit. The
  gap between the direct and refit paths measures what inconsistency costs at
  the process level.
- **Azeotropic systems:** choose a spec on the reachable side of the azeotrope,
  or score only whether the azeotrope was detected and Δx₁. This also closes
  S3.6d's open item that the azeotrope is still a boolean.

## 4. Tools (all Python, one pipeline)

| Tool | Use |
|---|---|
| `thermo` / `chemicals` | NRTL with given parameters, Psat, bubble points and flash calculations. Already used for S3.6c/S3.6d: reuse `src/thermotfm/eval/vle.py` (`vle_from_gamma`, `ln_alpha_from_gamma`, `has_azeotrope`, `round_trip`), driven by `experiments/report_vle.py` |
| BioSTEAM (thermosteam) | Sequential-modular column units for every system, which lets the paper say "run in a process simulator" |
| IDAES (Pyomo) | A rigorous MESH tray column on a few representative systems, as a check. Too fragile to initialise across hundreds of systems |
| Aspen Plus or DWSIM | Demo only: enter the refit parameters for one or two systems by hand, as a supplementary figure showing they drop straight in. Aspen takes NRTL binaries in its `NRTL-1` form; check its exact terms and units against Aspen's documentation before entering them |

Per CLAUDE.md, check the installed BioSTEAM and IDAES APIs (custom activity
models, setting NRTL parameters directly) before writing against them.

## 5. Secondary idea — ionic-liquid solvent screening (D3)

- Rank ionic liquids by γ∞ selectivity S = γ∞(B) / γ∞(A), on systems where
  UNIFAC declines every system. This is a decision-level result: choosing a
  solvent for extractive distillation or absorption.
- No simulator is needed. Ionic liquids are mostly absent from Aspen's
  databanks, so an Aspen demo would need user-defined components and is not
  worth it.
- **First check:** count the D3 solute pairs that share an ionic liquid. A
  ranking needs those pairs.

## 6. Scope limit

The inconsistency does not hurt bubble points, flash calculations, K-values or
binary distillation. It does hurt LLE, phase-stability tests and h^E obtained
from γ(T). Claim only VLE-type operations unless the refit has restored
consistency.

## 6b. Revised plan (user feedback, 2026-11-23)

Supersedes §3 and §7 where they differ.

| Step | What | Where |
|---|---|---|
| 1. System selection **[done 2026-11-23]** | Fixed criteria, frozen to a file: isobaric, x₁ and y₁ present, wide span, enough points, a stable reference (small bootstrap spread), Psat available, full-data NRTL describes the data. **Never select on any method's score.** Selected systems are held out of the TFM's cross-system context (`pair` hold-out). Flag azeotropic and zeotropic systems | Mac |
| 2. Design **[done 2026-11-23]** | BioSTEAM `BinaryDistillation` (McCabe–Thiele): N, feed stage, R_min, R. Own code only where BioSTEAM gives no answer (azeotrope location Δx₁) | here + Mac |
| 3. Reference **[done 2026-11-23]** | Model-free design from the smoothed measured x–y, with bootstrap. Full-data NRTL as the reference thermodynamics for step 5 | Mac |
| 4. Method paths **[scripts built 2026-11-23, not run]** | k ∈ {0, 1, 2} × placement {spread, one-sided low-x₁, one-sided high-x₁} × 3 seeds × 5 shot draws. Methods: UNIFAC, NRTL to the k points, TFM → NRTL refit, TFM direct (ablation) | Mac / cluster |
| 5. Simulator check (main, not optional) **[done 2026-11-30: 25,592 method designs on all 33 Tier A mixtures]** | **Design, then verify**: each method's design (N, feed stage, R, boilup) run in BioSTEAM's rigorous MESH column (`MultiStageEquilibrium`) under the reference thermodynamics; score the purity actually reached against the spec | Mac |
| 6. Report **[done 2026-11-30]** | `reports/tables/process/`, then `docs/log/` | Mac |

Aspen and DWSIM are dropped (user, 2026-11-23).

**Step 1 done (2026-11-23).** 184 of 956 D2 mixtures selected, 59 azeotropic
and 125 zeotropic, frozen to `data/splits/process_d2.json`.
`docs/log/2026-11-23-process-step1-system-selection.md`,
`reports/tables/process/selection_*.csv`. Two things it found that bear on the
steps below: four of the five case studies named in §2 are excluded, two of
them because D2 pools every source DOI for a component pair into one series and
the laboratories disagree on `ln γ` by up to 1.47 at the same composition
(**decided (A), keep the pooled definition** — user, 2026-11-23); and the
distillate rule for azeotropic
systems excludes 11 mixtures whose azeotrope sits too close to the feed, which
is the rule in §6b operating as written.

**Step 2 done (2026-11-23).** The design layer, and the check that makes it
usable: our McCabe-Thiele construction and BioSTEAM's return the **same
integer stage count on every system** where both design (157 of 158 exactly;
the one exception is BioSTEAM clamping to its own 0.01 reflux floor), with
`R_min` agreeing to a median 3.7e-05 and the isobaric x-y curve agreeing with
thermosteam's own bubble point to 9.2e-11 over all 184 systems. That is what
lets step 3's model-free reference be designed by our construction while the
step 4 methods go through BioSTEAM -- a bare x-y curve cannot be handed to a
simulator, because it fixes only the ratio of the two activity coefficients.
`docs/log/2026-11-23-process-step2-design.md`,
`reports/tables/process/design_agreement*.csv`, `design_defects_found.csv`.
Run both steps with `bash scripts/run_process_steps.sh`.

**Step 3 done (2026-11-23).** 160 of the 165 evaluable systems have a feasible
model-free reference design, all 33 Tier A among them, frozen as
`data/splits/process_d2_reference.json`. The reference touches no thermodynamic
model and **no `Psat`** -- the curve is measured `(x1, y1)` and McCabe-Thiele
consumes only that -- so the truth the methods are scored against does not
depend on the correlations every one of them uses. Its own `R_min` bootstrap
spread is a median 1.5%, which is what makes a difference *indistinguishable*
rather than small. The cross-check §2 asks for is in place: full-data NRTL
agrees to a median 3.5% and a temperature-dependent Redlich-Kister to 1.7%, and
both agree with it on whether there is an azeotrope (156/156 and 149/156).
`docs/log/2026-11-23-process-step3-reference.md`,
`reports/tables/process/reference_*.csv`.

**Step 3 reversed one of step 1's recommendations and measured the cost.** The
reference uses **every** measured point, including the k a method is shown,
because a truth that changes with which points we happened to show a model is
not a truth. Removing them moves `R_min` by a median 0.27%, which is 0.18x the
reference's own bootstrap sd.

**Step 4's scripts are built and checked; no model has been called** (2026-11-23).
Two halves -- inference on the cluster (`scripts/process_s4_predict.sbatch`,
one array task per method), then refit/design/score on the Mac with no model
involved, so every table regenerates from disk. The query is new: a `(T, x1)`
**rectangle**, because at fixed pressure the bubble temperature moves with
composition and the design needs `gamma` at temperatures the solve has not
reached yet. Planned scale, from the dry run: 33 systems x 93 configurations =
3,069, of which 1,887 are distinct, x 7 methods x 2 orderings = **26,418
inference calls**. The build exposed four defects, each reproduced in
`reports/tables/process/s4_build_checks.csv`; the one worth naming is that the
light-key flip was missing, which made **every** design fail rather than some
look bad. `docs/log/2026-11-23-process-step4-scripts.md`.

**Step 5's scripts are built and the reference designs are verified**
(2026-11-24). 159 of 160 reference designs converge in
`MultiStageEquilibrium`, including **43 of 43 azeotropic** -- both cases the
API check above lists as untested. The constant-molar-overflow gap is **not a
systematic deficit**: the distillate misses its spec by a median +0.0037, by
0.0105 in absolute value, and **69 of 159 overshoot**. So it is per-system
scatter of about one mole per cent, which is the resolution limit of the purity
metric and is subtracted per system. Two Tier A designs are pathological and
flagged rather than dropped: cyclohexene + cyclohexane needs 199 stages and is
the only non-convergence, and 1-hexene + hexane returns a distillate at the
feed composition. 0.5 minutes for 160 columns, so simulating step 4's designs
is affordable. `docs/log/2026-11-24-process-step5-mesh.md`,
`reports/tables/process/mesh_*.csv`.

**Steps 5 and 6 done on the whole Tier A set (2026-11-30).** 25,592 method
designs simulated in `MultiStageEquilibrium`, 25,501 converged, twelve
minutes on eight shards. The reporting was **rewritten rather than extended**
(user, 2026-11-29): the first pass asked whether a TFM design beats current
practice and counted wins, and the question is now whether a column can be
built on a TFM prediction at all, against the reference design's own
resolution. The old reporting is in `archive/process_v1/` with its own
README; the compute steps 1-5 did not change.

**The answer, on the `spread` placement**: at k = 0 every TFM is worse than
UNIFAC on minimum reflux by a factor of two; at k = 1 every TFM is better by
1.7 to 2.6x, reaches the distillate spec within the reference's own
resolution on 88-90% of designs against UNIFAC's 69%, costs half the excess
reboiler duty, and fails to produce a column *less* often than UNIFAC. On
both one-sided placements the TFMs lose at every rung and the extra
measurement buys almost nothing. `docs/log/2026-11-30-process-viability-tier-a.md`,
`docs/log/2026-11-29-process-viability-pipeline.md`.

**Three defects the sweep exposed, all in the scoring rather than the
simulator.** `mesh_separated` passed a column that sent the whole feed out
one end -- it reports `x_D = 1.000` on a stream of no flow, which does
differ from the feed -- and 104 of 19,151 converged columns were in that
state; `mesh.PRODUCT_TOL` and `mesh_products` now catch them. The
closed-form duty check applied an absolute tolerance to a ratio that reaches
20. And `1-hexene + hexane` has no usable reference column at all, so its
purity floor of 0.4500 would have scored a successful design as a 0.45
shortfall.

**Two things step 2 found that §6b needs to decide or carry:** the fixed
distillate rule is undemanding for 19 systems, where the vapour leaving the
feed already meets the spec (16 of them azeotropic) -- **decided (A), exclude
them** (user, 2026-11-23), leaving **165 systems** to carry steps 3-5; and BioSTEAM's `R_min` is optimistic on 10 zeotropic
systems with a tangent pinch, which both constructions share and which is
flagged per system rather than silently corrected.

**Placement.** Spread puts the shots across the whole composition range
(k = 1 near x₁ = 0.5, k = 2 near 1/3 and 2/3, randomised among nearby measured
points). One-sided confines them to one end of the range and leaves the rest
as extrapolation, done separately for each end. At fixed pressure this is also
a temperature extrapolation. k = 0 is shared by both placements. This also
closes S3.6d's open "one-sided ladder" item.

**Why k ≤ 2 changes the baseline.** At k = 1 the NRTL fit has one symmetric
parameter, and at k = 2 it has zero degrees of freedom. So
`min(UNIFAC, nrtl_fit)` is in practice UNIFAC, and the headline becomes
"TFM vs UNIFAC". S3.6 put D2's crossover at k = 2, so losses at k = 0–1 are
possible and get reported as they come.

**API check (2026-11-23, BioSTEAM 2.55 / thermosteam 0.55, in a fresh venv).**
- **Install:** fails against the container's old system setuptools on
  Python 3.13; installs cleanly in a venv with current setuptools.
- **Custom NRTL works.** Subclass
  `thermosteam.equilibrium.ActivityCoefficients` with `__call__(xs, T, P)`
  plus class attributes `f` (a plain Python function `f(x, T, *args, P=...)`)
  and `args`. The dew-point solver calls `f` and `args` directly. Pass the
  class as `tmo.Thermo(chemicals, Gamma=...)`. Temperature-dependent
  τ = a + b/T is supported.
- **McCabe–Thiele design works** with `BinaryDistillation(LHK, y_top, x_bot,
  k=R/R_min)`. It reports integer theoretical stages, feed stage, R_min and R.
  The stage count is an integer, so R_min is the continuous design metric.
- **The rigorous MESH column works** with
  `MultiStageEquilibrium(stage_specifications={0: ('Reflux', R), -1:
  ('Boilup', V/B)})`, where stage 0 is a partial-condenser top stage and the
  feed stage is counted from the top. Simulated under its own NRTL, a
  McCabe–Thiele design lands close to its spec but not exactly on it (energy
  balance vs constant molar overflow). So purity errors are scored relative to
  the **reference design simulated the same way**, not against the bare spec.
  - `('Flow', B)` on the reboiler failed (division by zero) and is not used.
  - `MESHDistillation`'s own reflux/boilup inputs did not reproduce the design
    flows.
- **Not yet tested:**
  - azeotropic systems
  - convergence across hundreds of systems
  - using the project's own Psat (`psat_pa`) and UNIFAC inside thermosteam,
    which ships its own chemical data
- **IDAES 2.13.0** installs but was not tested. BioSTEAM covers both steps 2
  and 5, so IDAES is held in reserve.

**Separation spec (user, 2026-11-23).** These are fixed before any method is
run, and the same rule applies to every system.

| Quantity | Rule |
|---|---|
| Light key | The component with the higher Psat at the system pressure, evaluated at the reference bubble temperature of the equimolar mixture |
| Feed z_F | 0.5 (light key), saturated liquid |
| Bottoms x_B | 0.02 (light key) |
| Distillate x_D | Zeotropic: 0.95. Azeotropic: 0.9 × the reference azeotrope composition, measured on the light-key side the feed sits on. If that is not above z_F, the system is excluded and recorded as such |
| Reflux | R = 1.5 × R_min |

- **The spec comes from the reference data, and that is not leakage.** It
  defines the separation problem; it does not tune any method. Every method
  faces the same spec for a given system.
- **A design can fail, and failures are counted, not dropped.** A method whose
  thermodynamics puts the azeotrope below x_D, or gives no feasible R_min for
  the spec, is scored "design infeasible". Mispredicting an azeotrope is a real
  process failure, so the infeasible rate is a reported metric alongside the
  R_min error, the stage error and the step 5 purity error.

## 7. First steps when this starts

1. **Count the eligible D2 systems**: isobaric, wide x span, enough points.
   This needs `data/` on the Mac or the cluster.
2. Build the model-free reference (§2 A) and its bootstrap. Check it against
   option B, where the truth is exact.
3. Add the TFM→NRTL refit and the two practice paths. The TFM inference needs
   the `thermo-tfm-frozen` environment.
4. Add the BioSTEAM column, then IDAES on a few systems.
5. Count the D3 pairs for §5.

## 8. Open decisions (the user's)

- Main text (an R5) or supplement. This depends on the count in step 1.
- Whether to include the ionic-liquid screening.
- Whether the simulator demo uses Aspen or DWSIM, which depends on license
  access.
