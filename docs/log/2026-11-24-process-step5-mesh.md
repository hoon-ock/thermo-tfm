# Process modelling, step 5: the reference designs in a rigorous MESH column

Date: 2026-11-24. Branch `process-modeling`. Step 5 of
`docs/PROCESS_MODELING_MEMO.md` §6b, which the memo marks **main, not
optional**.

Artifacts: `reports/tables/process/mesh_reference.csv`, `mesh_profile.csv`.
Code: `src/thermotfm/process/mesh.py`,
`experiments/verify_process_designs.py`, 8 new tests.

**Step 4 has not run, so there are no method designs to verify yet.** What is
measured here is the **floor**: the reference designs, simulated rigorously, and
how far they miss the separation they were designed for. That floor is what each
method's design will be scored against, so it has to exist first — and it is
also the only way to find out whether the simulator survives the whole set,
which the memo's API check explicitly had not tested.

## 1. It survives the whole set, including the case the API check skipped

| | |
|---|---|
| reference designs simulated | 160 |
| converged | **159** |
| **azeotropic systems converged** | **43 of 43** |
| columns that separated nothing | 1 |
| designs needing more than 100 stages | 1 (the one non-convergence) |

The memo's API check listed "azeotropic systems" and "convergence across
hundreds of systems" as untested. Both now are: every one of the 43 azeotropic
reference designs converges, and the single failure is not an azeotrope.

Runtime is 0.5 minutes for 160 columns, which matters for step 4 — simulating
every method design is affordable rather than a second cluster job.

## 2. The constant-molar-overflow gap, and it is not what I assumed

A McCabe–Thiele design does not reach its own spec when simulated rigorously,
because constant molar overflow and a real energy balance give different
internal flows. I expected a systematic deficit. It is not one:

| | |
|---|---|
| distillate shortfall, median | **+0.0037** |
| the same, in absolute value | median **0.0105**, p90 0.032 |
| designs that **overshoot** their spec | **69 of 159** |
| zeotropic median / azeotropic median | +0.0053 / **−0.0004** |

So the gap is **scatter of about one mole per cent around roughly zero**, not a
bias — and on azeotropic systems it is centred on zero to within 0.0004. The
module docstring originally said "a design never reaches its own spec", drawn
from the single benzene–toluene probe where the miss happens to be +0.009 and
one-sided; the full set says otherwise and the docstring now says so.

This still has to be subtracted **per system** rather than as a constant, which
is what the memo prescribes and what `excess_shortfall` will compute once step 4
supplies method designs. A per-system offset with a 0.01 absolute median is the
resolution limit of the purity metric: a method whose design misses by less than
that is indistinguishable from the reference, in the same way the bootstrap sd
bounds `R_min`.

## 3. Two systems where the design itself is the problem

Both are Tier A, and both were already flagged upstream.

**cyclohexene + cyclohexane — the only non-convergence.** Its reference design
needs **199 stages**, one short of the construction's own limit, and the MESH
solver divides by zero on it. This is the close-boiling split that feeds the
nylon chain, which is precisely why industry does it by *extractive*
distillation with a solvent rather than by the ordinary column simulated here.
The non-convergence is downstream of a design that was already pathological, not
a simulator defect.

**1-hexene + hexane — the one column that separated nothing.** It reaches a
distillate at the feed composition, 0.500 against a 0.95 spec, from a 67-stage
design at `R_min` 9.04 — the largest minimum reflux in the whole set. Two
independent reasons to distrust the number: the design operates close to a pinch,
and this system's reference NRTL **sits on its parameter bound** (`nrtl_at_bound`,
from step 3 §4), so the reference thermodynamics the column was simulated under
is non-identifiable.

`x_D = z_F` is a failure that looks like a number, so `mesh_separated` now flags
it rather than letting it average into a shortfall distribution. Without the
flag it would have contributed a 0.45 shortfall and been read as "the design was
45% off" instead of "this column did nothing".

Nothing was removed for either system. Both stay in the table with their flags.

## 4. Decisions taken in building it

- **Every design is simulated under the same reference thermodynamics** — step
  1's full-data NRTL. The question is whether a method's *design* works, so the
  column it is checked in must use the truth; otherwise a bad curve would be
  punished twice.
- **Reflux and boilup are both specified, which over-determines the column.**
  The product split then comes *out* of the energy balance instead of being
  imposed, and that drift is the discrepancy this step exists to measure.
  Specifying a product flow instead was tried in the memo's API check and
  BioSTEAM's `('Flow', B)` reboiler specification fails with a division by zero.
- **The stage count is passed straight through.** Stage 0 is the partial
  condenser and stage −1 the reboiler, so the design's own `n_stages` is the
  total equilibrium count. The probe in §2 confirms there is no stage count that
  hits the spec — purity approaches an asymptote below it — so adding stages to
  close the gap would be tuning the simulator to the answer.
- **Three mechanical defects, fixed:** unnamed outlet streams become
  `MissingStream` and fail on a read-only `phase`; BioSTEAM registers every unit
  by id, so a clean flowsheet per call is needed before tens of thousands of
  columns; and the cheap input guards now run **before** the BioSTEAM import, so
  a malformed design is rejected identically in either environment and the tests
  covering it need no simulator.

## 5. Not done

- **The method designs.** `--methods` reads `s4_designs.csv` and scores each
  design's `excess_shortfall` against its system's floor; it raises a pointed
  error until step 4 has run.
- The report script that turns these tables into a headline.
- Tray efficiency, column diameter, cost — BioSTEAM computes them and none is
  used. They are equipment, not thermodynamics, and the comparison is about the
  design that the thermodynamics implied.
