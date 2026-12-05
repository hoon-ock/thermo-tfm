# Dataset scope — built, and candidates for expansion

**What this is.** One table of every dataset in the project plus the three
expansion candidates chosen on 2026-11-19, each with the baseline a TFM
prediction is compared against. **Not a commitment**: the user revisits this
table to expand scope *after* the analysis pipeline is set up.

**Provenance of the numbers.** D1–D3 come from their data cards
(`docs/data_cards/d{1,2,3}.md`). The candidate rows are **ThermoML data-block
counts from a scratch archive scan, not a committed `reports/` artifact** — they
are scoping estimates and must be re-counted by a loader before any of them is
quoted in `docs/log/`.

| | dataset | what the data is | size (as curated) | target | k = 0 baseline | k-point baseline | null / floor |
|---|---|---|---|---|---|---|---|
| **D1** | NIST ThermoML, own curation | low-pressure binary VLE converted to activity coefficients by inverting modified Raoult | **956 mixtures / 26,093 rows** (52,186 both orderings), 95–543 K, median 21 pts | ln γ₁, ln γ₂ at (T, x₁) | **UNIFAC** | **NRTL fitted to k target points** | `constant`, XGBoost, GP |
| **D2** | Brouwer 2021, curated by Winter 2022 | infinite-dilution activity coefficients; solute at x→0 in a solvent, over temperature | **20,870 rows**, 6,416 ordered pairs, 250–556 K; 3,227 pairs with ≥3 T | ln γ∞(T) | **UNIFAC** | — (no composition curve to fit) | `constant`, XGBoost |
| **D3** | NIST ILThermo | ionic-liquid mixtures — chemistry outside UNIFAC's group set | **8,881 systems / 52,595 rows**, 288–458 K | ln γ | **none — UNIFAC declines all of them** | NRTL where composition spans (57 systems only) | `constant`, XGBoost |
| **C1** | **h^E** — ThermoML | heat of mixing; the temperature derivative of the γ curve by Gibbs–Helmholtz | 1,542 binary blocks (+161 ternary) | h^E, kJ/mol | **mod. UNIFAC (Dortmund)** — `thermo.UNIFAC.HE()`, analytic | Redlich–Kister on h^E; NRTL with T-dependent τ | **h^E = 0** (ideal mixing) |
| **C2** | **density / v^E** — ThermoML | volumetric non-ideality; mixture density converted to excess molar volume | 8,207 binary density + 469 v^E blocks | **v^E, not ρ** | **COSTALD / Rackett mixture** (`chemicals`) | Redlich–Kister on v^E | **Amagat, Σxᵢvᵢ — a strong null** |
| **C3** | **ternary VLE** — ThermoML | three-component low-pressure VLE; the interior of the composition simplex | 1,250 ternary gas-phase + 422 vapour-pressure blocks | γ₁, γ₂, γ₃ (or P, y₁, y₂) | UNIFAC, **and binary-fitted NRTL extrapolated to the interior — the real workflow** | NRTL fitted to k interior points | Raoult |

## Reading it across the rows

- **The baseline structure is the same in every row**: a structure-only
  predictive method at k = 0, a 1–3 parameter correlation fitted to k points,
  and a zero-parameter physical null. `practice = min(the first two)` at each
  k, unchanged from S3.6.
- **D3 is the only row where practice has no entry at all.** None of the
  candidates reproduces that, so it stays the cleanest argument in the set.
- **The nulls get stronger going down.** D1–D3 have no meaningful null (hence
  `constant`), but ideal mixing is genuinely good for v^E and h^E. **Target the
  excess quantity, never the total** — ideal mixing gets ~99% of a mixture
  density right, so predicting ρ would win trivially and mean nothing.
- **Verification survives in all six.** Modified Raoult generalises
  component-wise, so C3 keeps S3.6c's round-trip gate; C1 and C2 are direct
  measurements needing no inversion.
- **Pure-component data is still required** as baseline *input* (vᵢ, Psat,
  ΔH_fus, parachors) even though pure properties were dropped as targets.
- **Sequencing**: C1 and C2 are single-phase, one evaluation each. C3 needs the
  schema generalisation (`x1` → composition vector, γ pair → per-component
  targets) and is the long pole.

## Why these three, in one line each

- **C1 h^E** — measured ground truth for the *temperature derivative* of the γ
  curve, which `PAPER_SKELETON.md` §6 concedes the project cannot claim. Also a
  second coupling law (Gibbs–Helmholtz) independent of Gibbs–Duhem.
- **C2 v^E** — the volumetric analogue, where the coupling law transfers
  verbatim (x₁ dv̄₁ + x₂ dv̄₂ = 0), so the consistency instrument runs unchanged
  on a different property.
- **C3 ternary** — practice predicts the interior from *binary-fitted*
  parameters via its own composition dependence; a TFM has no model form, so
  context is its only route there. The headline experiment is context = the
  three binary edges, query = the interior.

## Open before any of the three starts

1. **Blocks → usable systems.** D1's precedent is 7,395 + 2,216 binary blocks
   → 1,912 systems, so expect 5–10× attrition; a few hundred systems per
   candidate, not thousands.
2. **Cross-property overlap** — how many mixtures carry two or more of γ, h^E
   and v^E. This is the sample size for cross-property transfer, which is the
   whole case for breadth over a leaderboard. Unmeasured; a join on component
   pairs.
3. **C1's derivative test needs temperature span.** The dense-grid work used an
   8 K window, likely too narrow to differentiate γ(T); count D1 systems with
   enough spread first.
4. **C3's interior coverage.** Ternary sets are often measured along
   fixed-ratio lines rather than over the simplex, so usable interior points
   may be far below the block count.

## Considered and not taken (2026-11-19)

- **Pure-component properties** (density, viscosity, Psat, Cp as *targets*) —
  dropped by the user. A smooth interpolation of a tabulated compound property
  is won trivially and says nothing.
- **SLE/solubility, LLE, Henry's law, azeotrope composition, osmotic
  coefficient** — all present in the archive with usable counts (2,428 / 854 /
  644 / 396 / 234 binary blocks) and all equilibrium-solve properties. Kept on
  the list for the revisit, behind C1–C3.
- **High-pressure EOS (D4, PR / PC-SAFT)** — stays deferred. `thermo` ships
  `PRMIX`/`FlashVL` but PC-SAFT has no installed dependency, and above a
  component's critical temperature modified Raoult does not exist, so the
  round-trip gate that guards every pressure number here cannot be built.
- **More equations in the pretraining prior** — S3.5 retracted the model-form
  distance effect by its own control, and `PAPER_SKELETON.md` demotes the prior
  to a supplementary experiment. Low expected value.
