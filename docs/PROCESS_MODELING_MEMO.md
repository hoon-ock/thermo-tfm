# Memo — connecting TFM predictions to process and unit modelling

Planning memo (user, 2026-11-20). **Not started; to be implemented later.**
Nothing here is a result, and it quotes no numbers. Once this runs, its
numbers go in `reports/` and a dated `docs/log/` entry, as CLAUDE.md requires.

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
