# Data card — `toy_real`

Binary vapour–liquid equilibrium from the **NIST ThermoML Archive**, converted
to activity coefficients. Built by `experiments/archive/s15_build_toy_real.py`; frozen
at `data/splits/toy_real.parquet`.

## Source

| | |
|---|---|
| Archive | `ThermoML.v2020-09-30.tgz` (189 MB) |
| URL | `https://data.nist.gov/od/ds/mds2-2422/ThermoML.v2020-09-30.tgz` |
| SHA-256 | `231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2` (verified) |
| DOI | 10.18434/mds2-2422 |
| Coverage | publications through calendar year 2019 |
| Files | 11,923 XML (97 unparseable, counted not skipped) |
| Licence | US Government work, NIST — public domain, not redistributed in this repo |

The archive is **not committed**: `data/raw/` is gitignored. The frozen split
derived from it is committed, as the synthetic splits are.

## Contents

**1,308 points across 12 binary systems**, each stored in both component
orderings (24 system ids, 2,616 rows), assembled from 64 joined VLE datasets.

| system | family | points | pubs | x1 range | T / K | P / kPa | mean GE/RT |
|---|---|---|---|---|---|---|---|
| `2-methylbutan-2-ol-2-methyl-1-propanol` | weak negative deviation | 76 | 1 | 0.00–0.97 | 297–379 | 2–95 | -0.015 |
| `tetrahydrofuran-1-chloropropane` | weak negative deviation | 59 | 2 | 0.04–0.96 | 296–338 | 22–101 | -0.022 |
| `methanol-2-ethoxyethan-1-ol` | weak negative deviation | 52 | 1 | 0.02–0.99 | 328–400 | 67–93 | -0.018 |
| `cyclohexane-cyclohexene` | near-ideal | 81 | 2 | 0.00–1.00 | 318–356 | 30–101 | +0.006 |
| `hex-1-ene-hexane` | near-ideal | 63 | 1 | 0.01–0.97 | 303–342 | 30–101 | +0.007 |
| `benzene-toluene` | near-ideal | 62 | 5 | 0.04–0.96 | 354–382 | 101–101 | -0.004 |
| `ethanol-water` | moderate positive, azeotrope | 260 | 14 | 0.00–0.98 | 307–373 | 8–159 | +0.169 |
| `acetone-methanol` | moderate positive, azeotrope | 169 | 8 | 0.01–0.97 | 313–337 | 100–101 | +0.155 |
| `ethyl acetate-ethanol` | moderate positive, azeotrope | 118 | 6 | 0.01–0.98 | 323–351 | 30–113 | +0.134 |
| `propan-2-ol-water` | strong positive, azeotrope | 184 | 12 | 0.00–0.99 | 353–371 | 100–101 | +0.226 |
| `ethanol-2,2,4-trimethylpentane` | strong positive, azeotrope | 81 | 4 | 0.02–1.00 | 344–363 | 101–101 | +0.349 |
| `cyclohexane-ethanol` | strong positive, azeotrope | 103 | 4 | 0.00–0.99 | 315–355 | 36–150 | +0.277 |

Families are assigned by **measured** mean `GE/RT`, not by reputation.

## How the systems were chosen

The nine classic systems named in `docs/RESEARCH_PLAN.md` could not be used:
only four have usable data in this archive.

| plan system | outcome |
|---|---|
| `benzene–toluene` | **kept** (62 points) |
| `ethanol–water` | **kept** (260 points) |
| `acetone–methanol` | **kept** (169 points) |
| `ethyl acetate–ethanol` | **kept** (118 points) |
| `hexane–heptane` | **dropped** — zero blocks report vapour composition (density, viscosity, critical properties only) |
| `acetone–chloroform` | **dropped** — zero blocks report vapour composition |
| `ethanol–hexane` | **dropped** — 19 usable points |
| `methanol–benzene` | **dropped** — 17 usable points |
| `1-butanol–water` | **dropped** — 17 usable points; the bulk of its data is liquid–liquid equilibrium, not VLE |

These are textbook systems measured in the 1950s–70s, before ThermoML began in
2003, and NIST did not backfill them.

Replacements were selected from all **1,495** binary VLE systems in the archive
by an explicit rule: composition span ≥ 0.80, ≥ 50 points surviving the
conversion filter, then grouped by measured mean `GE/RT` and balanced three per
band. 80 systems met the coverage bar.

### Known bias: almost no negative deviation

Across all 80 well-covered systems the most negative mean `GE/RT` is **−0.022**.
The archive's low-pressure binary VLE is strongly skewed toward positive
deviation, so the "negative deviation" family the plan wanted (acetone–chloroform,
`GE/RT` well below zero) **has no representative at any strength**. All three
weakly negative systems the archive offers are included rather than choosing
among them.

Consequence for S1.6: results on this split speak mainly to positive-deviation
behaviour. A model that handled negative deviation badly would not be caught here.

## Conversion to ln γ

Modified Raoult's law, `gamma_i = y_i · P / (x_i · Psat_i(T))`, with saturation
pressures from `thermo.VaporPressure`.

This treats the vapour as an ideal gas and drops the Poynting correction and the
fugacity-coefficient ratio — sound at low pressure, degrading as pressure rises.

### Exclusions (every one counted, none silent)

| reason | points |
|---|---|
| `x1_at_pure_limit` (within 1e-3 of pure) | 98 |
| `pressure_above_200kPa` | 24 |

### Saturation-pressure uncertainty

`Psat` enters `ln γ` logarithmically, so disagreement between correlations is a
direct systematic error. Correlations are restricted to those **valid over the
temperature range used**, via each one's own `T_limits`.

| | relative `Psat` spread | implied `ln γ` error |
|---|---|---|
| median component | 0.50% | 0.005 |
| worst component | 6.90% | 0.069 |

Honouring `T_limits` is not a detail: water at 351.5 K lies outside
`ANTOINE_WEBBOOK`'s stated 379–573 K band, where it extrapolates to 23 kPa
against a true 44 kPa. Including that extrapolation reports a 48% spread and
makes sound data look unusable.

## Validation

- **Near-ideal systems** stay small: max `|ln γ|` is 0.10 (benzene–toluene),
  0.15 (cyclohexane–cyclohexene), 0.16 (hex-1-ene–hexane).
- **Pure-component limit**: all 12 systems give `|ln γ1| < 0.03` at the highest
  measured `x1`.
- **Ethanol–water azeotrope** lands at `x = 0.881` against a literature 0.894.
- Asserted in `tests/test_thermoml.py`.

## A caution for S1.6: consistency metrics on measured data

The S1.2 thermodynamic-consistency metrics score **real measurements far worse
than analytic curves**, on 41 isothermal groups of ≥ 8 points:

| metric | analytic curves | measured data (median) |
|---|---|---|
| `pure_limit_max` | 0.0002 | 0.100 |
| `gd_residual_norm` | 0.0000 | 3.59 |
| `roughness_norm` | 2.01 | 856 |
| `slope_oscillation` | 1.000 | 2.23 |

The metrics use finite differences, which amplify scatter; the points are
irregularly spaced, pooled across publications with differing systematic
offsets, and within an isobaric series the temperature moves with composition,
breaking the constant-`T` premise of Gibbs–Duhem.

**So these numbers are not a target a model should be compared against.** A
model predicting on a smooth dense grid will score better than the measurements
it was conditioned on, and that is not evidence of anything. S1.6 must compare
*model against model* on the dense grid, exactly as S1.4 did, and treat the
measured-curve scores as a noise floor rather than a ground truth.

Isothermal grouping is itself thin: only 41 groups of ≥ 8 points exist across
all 12 systems, and three systems (`benzene–toluene`, `hex-1-ene–hexane`,
`methanol–2-ethoxyethan-1-ol`) yield none, because isobaric data moves `T` with
`x` by construction.

## Leakage check

Required by `CLAUDE.md`. **No evaluation data informed the generators.**

The synthetic prior draws every parameter randomly from physically plausible
ranges (`src/thermotfm/generators/`). No real UNIFAC, SPT-PC-SAFT or other
fitted parameter set enters it, and no quantity in this split was consulted
while designing or tuning it. The Wilson coverage gap found in S1.4 was
deliberately left unfixed precisely to avoid tuning the prior against
evaluation scores.

The only real-data dependency in this pipeline is `thermo.VaporPressure`, used
for pure-component saturation pressures. That is a property of single
components, not of the mixtures being predicted, and is required by the
definition of an activity coefficient.

## Schema

Shared schema (`src/thermotfm/schema.py`), with two differences from the
synthetic splits:

- `P_Pa` is populated (the synthetic Framing A tables leave it NaN).
- `y1`, the vapour-phase mole fraction, is carried through as an optional column.
- `noise_sigma` is `0.0`: the scatter here is experimental, not injected, so the
  column keeps its meaning of "noise this pipeline added".
