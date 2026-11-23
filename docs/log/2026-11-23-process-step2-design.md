# Process modelling, step 2: the design layer, and whether it agrees with BioSTEAM

Date: 2026-11-23. Branch `process-modeling`. Step 2 of
`docs/PROCESS_MODELING_MEMO.md` §6b.

Artifacts:

- `reports/tables/process/design_agreement.csv` — one row per selected system,
  both designs side by side
- `reports/tables/process/design_agreement_summary.csv` — every number quoted
  below
- `reports/tables/process/design_defects_found.csv` — the four defects of §3,
  each reproduced on demand so its magnitude stays checkable

Code: `src/thermotfm/process/{bubble,mccabe,column}.py`, with
`spec.orient_to_light_key`; `experiments/check_design_agreement.py`;
`tests/test_process.py` (49 tests, 22 of them new here). Environment: a separate
`thermo-tfm-design` (Python 3.13, BioSTEAM 2.55 / thermosteam 0.55), declared
as the `design` extra in `pyproject.toml`.

## 1. What was built

Three pieces, and the split between them is the point.

| module | what | why it exists |
|---|---|---|
| `bubble.py` | isobaric bubble temperature and the x–y curve | every property-level result was **isothermal**; a column holds pressure and lets `T` follow, so modified Raoult must be *solved* for `T` rather than evaluated |
| `mccabe.py` | McCabe–Thiele on an x–y curve | the step-3 reference is **model-free**, and a simulator cannot be handed a bare curve |
| `column.py` | BioSTEAM `BinaryDistillation` under custom NRTL | the memo's design engine, and what step 5's MESH check will simulate |

**Why `mccabe.py` exists at all, since the memo gives the design to BioSTEAM.**
The reference design in step 3 comes from a smoothed fit to the measured
(x₁, y₁) points. A thermodynamic package cannot be built from that: the measured
curve fixes the *ratio* γ₁/γ₂ through the relative volatility and says nothing
about either coefficient alone. So the reference has to be designed from the
curve, and if the methods were designed in BioSTEAM while the reference was
designed here, the comparison in step 4 would be between two algorithms rather
than two thermodynamics.

The way out is to run both on identical thermodynamics and check they agree.
That is this step's real deliverable.

## 2. The two constructions agree

Both designed on the same full-data NRTL parameters, all 184 selected systems,
with 158 feasible in both:

| quantity | result |
|---|---|
| stage count, exact match | **157 of 158** |
| stage count, max abs difference excluding BioSTEAM's reflux clamp | **0** |
| `R_min`, median relative difference | **3.7e-05** |
| `R_min`, max relative difference | 6.7e-04 |
| feed stage, exact match | 99 of 158 (max difference 1) |
| x–y curve vs thermosteam's own bubble point, over all 184 | max \|Δy₁\| **9.2e-11**, median 2.4e-11 |
| `Psat`, this project vs thermosteam | relative difference **exactly 0** |
| bubble-temperature solve failures | **0** of 184 × 201 |

The one stage mismatch is BioSTEAM clamping `R_min` to its own 0.01 floor
(2-butanol + dimethyl sulfoxide, ours 0.0054). Excluding that clamp the two
constructions return the **same integer stage count on every system**.

`Psat` agreeing bit-for-bit is not a coincidence and is worth recording: both
are `thermo` 0.6.1, so the simulator in step 5 and every pressure this project
has published (S3.6c, S3.6d) rest on the same vapour-pressure correlations.

The feed stage is the weak column, exact on 99 of 158 and never off by more
than one. BioSTEAM locates it by scanning its own staircase for the rung that
straddles the feed-line intersection, which can land either side. Reported
rather than reconciled, and it argues for `R_min` as the continuous design
metric — which the memo already says.

## 3. Four defects found, and three of them only showed up off the first system

### 3.1 The simulator was silently reusing the first system's chemistry

`tmo.Chemical(ID, cache=True)` caches on the **id**. Naming every light key
`"LK"` meant the second and every later system got back the *first* system's
chemical object — benzene, for all 184 systems. thermosteam says so, in a
`RuntimeWarning` reading "cached chemical returned; additional parameters
disregarded", which is easy to scroll past among BioSTEAM's vessel-sizing
warnings.

What makes it worth writing down is the failure signature: **benzene–toluene,
the first system looked at and the one that populated the cache, agreed with
BioSTEAM to four digits.** Everything after it was wrong — 1-pentanol + amyl
acetate gave `R_min` 5.16 against BioSTEAM's 0.67 — while the one system a
person would check by hand looked perfect. Before the fix the median `R_min`
disagreement across 12 systems was 4.94; after it, 2.1e-05.

Ids are now derived from the CAS number, so the cache key is the component.
`tests/test_process.py::test_chemical_ids_are_distinct_per_component` is the
regression test, and `design_defects_found.csv` reproduces the collision: ask
for 1-pentanol under an id already used for benzene and CAS 71-43-2 comes
back.

### 3.2 `R_min` was computed over the wrong section

The first version scanned the whole span `[x_B, x_D]` for the steepest
rectifying line. Below the feed the *stripping* line governs, and `(y − x)`
there goes to zero at the bottoms spec, so the ratio diverges for reasons
unrelated to reflux: benzene–toluene came out at 38.1 against BioSTEAM's 1.13.
Restricted to `[z_F, x_D]`, with the q-line intersection as the primary value,
it reproduces BioSTEAM to five digits. BioSTEAM's own code (`distillation.py`,
`Rmin_intersection`) was read to settle which construction it uses rather than
inferring it from one number.

### 3.3 `BubblePoint` silently used the previous system's thermodynamics

`thermosteam.equilibrium.BubblePoint(chemicals)` resolves its thermodynamics
through `settings.get_default_thermo()` when none is passed — so in a loop over
systems it picks up whatever the *previous* system set globally. The curve
cross-check reported a 0.27 disagreement in `y₁` between this project's solver
and thermosteam's on parameters that in fact agree to 1e-11.

Reproduced in `design_defects_found.csv`: benzene–toluene's `y₁` at equimolar
comes out as **0.730** under ethanol–water's activity coefficients against the
correct **0.711**. Passing `thermo=` explicitly fixes it. This one was in the
*verification* code rather than a design path, so it would have discredited a
correct solver rather than hiding a broken one — but it is the same failure
mode as §3.1, global state keyed on something other than the system.

### 3.4 The bubble-point residual can cross zero more than once

With `τ = a + b/T`, activity coefficients grow as temperature falls, so the
total vapour pressure can come *back up* to `P` far below the physical bubble
point. A bracket wide enough to hold a minimum-boiling azeotrope — which boils
below both pure components, so the interval between them will not do — is also
wide enough to hold that spurious root, and `brentq` returns whichever its
bracket happens to straddle.

Two of the 184 systems, both azeotropic, produced curves differing from
thermosteam's by **0.35 and 0.42** in `y₁` while the other 182 agreed to 6e-11.
The solver now finds *every* crossing on a 400-point scan and takes the one
nearest the **ideal** bubble temperature — Raoult with no activity
coefficients, which is unique, monotone, and always between the two pure
boiling points. Afterwards the worst disagreement over all 184 is 9.2e-11, and
the two compositions that previously failed to converge now solve.

### 3.5 An azeotrope landing exactly on the scan grid was missed

`azeotropes()` tested `sign(gap[:-1]) * sign(gap[1:]) < 0`. A root sitting on a
grid point has `gap == 0` there, so neither neighbouring interval shows a
strict sign change and the root vanished — and x = 0.7 is a grid point of
`linspace(0, 1, 2001)`. Exact zeros are now collected directly and the
deduplication keeps a grid-point root from being counted twice. This fed the
`azeotrope_inside_spec` feasibility test, so it could have marked a blocked
separation as designable.

## 4. A one-stage convention, aligned in code rather than in the analysis

BioSTEAM steps its staircase from the bottom and seeds it with the reboiler
already on the diagonal at `x_B`, counting that seed in `Theoretical stages`.
This construction steps from the top and counts equilibrium stages. The two
differ by exactly one — verified as a **constant** offset, not a coincidence,
on 157 of 158 systems.

`mccabe.BIOSTEAM_STAGE_SEED` adds it here, inside the design code, because the
step-3 reference must use this construction while the methods go through
BioSTEAM. Left to the analysis, a one-stage convention difference would appear
as a systematic stage error in **every** method, in the same direction, on
every system — the kind of bias that is invisible precisely because it is
uniform. `n_equilibrium_steps` keeps the raw count visible beside it.

## 5. Two limits this step found in the design itself

### 5.1 BioSTEAM's `R_min` is optimistic on 10 systems

`minimum_reflux` also returns the **tangent pinch** — the steepest the
rectifying line may be anywhere in `[z_F, x_D]` without crossing the curve. For
10 of the 184 systems, all zeotropic, it exceeds the q-line value: 1-pentanol +
amyl acetate 6.37 against 5.16, hexane + 1,2-dimethoxyethane 3.60 against 2.53.
There the reported `R = 1.5 R_min` is below `1.5 ×` the true minimum and the
column pinches before reaching the spec, which is the signature of those
systems' stage counts (98, 121).

Both constructions share the flaw, because this one deliberately reproduces
BioSTEAM's, so step 4's comparison stays fair. But the absolute designs for
those 10 are optimistic, and `ours_tangent_pinched` flags them in the artifact
rather than substituting the stricter value — substituting it would quietly
stop reproducing BioSTEAM, which is the one property that makes the reference
and the methods commensurable.

### 5.2 The fixed spec is undemanding for 19 systems

For 19 systems the vapour leaving the feed already meets the distillate spec:
`y₁(z_F) > x_D`, by between 0.002 and 0.063 (median 0.030). Sixteen of the 19
are azeotropic, where `x_D = 0.9 x_az` and the azeotrope sits close enough to
the feed that almost nothing has to be separated. `R_min` is zero and a column
is degenerate.

BioSTEAM designs them anyway, using its 0.01 reflux floor; this construction
reports `feed_vapour_meets_distillate_spec` and declines. That is the whole of
the 19-system asymmetry in §2.

**This is a question about the memo's spec, not about either algorithm.**
**Decision: (A), exclude them** (user, 2026-11-23). The options as they were
put:

- **(A) exclude them**, as the code already does. *Chosen.* **165 systems**
  carry steps 3-5 -- 43 azeotropic, 122 zeotropic -- and every scored column is
  a real separation.
- **(B) follow BioSTEAM** and design at the reflux floor.  *(declined)* All 184 stay, but 19
  of them are columns every method solves trivially, which dilutes the result
  toward no difference.
- **(C) make the spec more demanding for azeotropic mixtures**  *(declined)* — a larger
  approach factor than 0.9, or a feed composition further from the azeotrope.
  This is the only option that fixes the cause rather than handling the
  symptom, and it is also the only one that **changes a rule fixed before any
  method was run**, so it needs stating in the paper if taken.

Also carried forward: 3 systems where stepping pinches, 3 that hit the
200-stage limit, and 6 infeasible in both constructions.

## 5a. What steps 3-5 will run on, after decision (A)

| | systems |
|---|---|
| selected in step 1 | 184 |
| less the degenerate spec, decision (A) | −19 (16 azeotropic, 3 zeotropic) |
| **evaluable** | **165** — 43 azeotropic, 122 zeotropic, 140 near atmospheric |
| of those, designed by both constructions | 158 |
| designed by ours only | 1 (BioSTEAM: "cannot meet specifications! stages > 100") |
| designed by neither | 6 (3 stepping pinched, 3 at the 200-stage limit) |

On the 158: stage counts run 6–99 (median 13) and `R_min` 0.005–10.75 (median
0.692), with 9 tangent-pinched.

**This is an upper bound on the step-4 sample, not the final count.** These
designs were built on the **full-data NRTL** parameters, because that is what
the two constructions had to be compared on. The step-3 reference is designed
on the **model-free smoothed measured curve**, which is a different curve, so
its feasible set can differ by a few systems either way. The number settles in
step 3.

## 6. Not done

- Step 3: the model-free reference design and its bootstrap.
- Step 5: the rigorous MESH column. The memo's API check verified
  `MultiStageEquilibrium` works; nothing here calls it yet.
- The decision in §5.2.
- Azeotropic systems were never tested in the memo's API check, and are not
  tested here either beyond the feasibility logic: of the 59 azeotropic
  selected systems, 16 fall into §5.2 and the rest design normally.
