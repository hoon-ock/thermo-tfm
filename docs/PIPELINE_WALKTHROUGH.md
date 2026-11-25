# From a flask to a number of trays: the process-modelling pipeline

An explanatory walkthrough of `docs/PROCESS_MODELING_MEMO.md` §6b, written for
someone meeting it for the first time. Worked end to end on **benzene +
toluene at 101.3 kPa**, one of the 33 industrially named mixtures
(`reports/tables/process/tier_a_systems.csv`), which carries 62 measurements on
its isobar.

**Not a results document.** Every number is either raw data from a frozen
split or an aggregate already committed under `reports/`; the sources are named
inline. Figures are referenced but not committed — they live in the gitignored
`results/explain/` and regenerate with

```bash
PYTHONPATH=src <design-env>/bin/python results/explain/storyboard.py   # the six-step figure
PYTHONPATH=src <design-env>/bin/python results/explain/walkthrough.py  # the three technical figures
```

A rendered version with the figures inline is at
<https://claude.ai/code/artifact/3666cae4-182e-4945-bf3f-6496b2acab23>.

---

## Start — what we actually have

Everything begins with the NIST ThermoML archive. One row is one experiment and
it is **four numbers**: temperature, pressure, the light component's fraction in
the liquid (`x1`), and its fraction in the vapour (`y1`).

| T / K | P / kPa | x₁ (liquid) | y₁ (vapour) |
|---|---|---|---|
| 380.67 | 101.33 | 0.0710 | 0.1480 |
| 374.56 | 101.33 | 0.2219 | 0.4062 |
| **369.41** | **101.30** | **0.3763** | **0.5959** |
| 361.41 | 101.30 | 0.6390 | 0.8170 |
| 355.80 | 101.30 | 0.9010 | 0.9570 |

Five of this mixture's 62 rows, from `data/splits/d2_thermoml.parquet`. Read the
bold one: *boil a liquid that is 37.63 % benzene at 1 atm; it boils at 369.41 K
and gives off a vapour that is 59.59 % benzene.*

That is all a flask, a thermometer and a composition analyser produce. Across
the archive: **52,186 rows, 1,912 mixtures, 302 molecules**
(`data/splits/d2_thermoml.manifest.json`).

## Step 1 — four numbers become two activity coefficients

γ is **not measured**. It is computed from the row, and it says how far the
mixture strays from the simplest possible behaviour: if the two components
ignored each other, each would contribute vapour in proportion to how much is in
the liquid and how eagerly it boils alone. **γ = 1 means exactly that.**

Worked on the bold row, exactly as
`src/thermotfm/datasets/thermoml/vle_to_gamma.py` does it:

```
measured     T  = 369.41 K      P  = 101.3 kPa
             x₁ = 0.3763        y₁ = 0.5959

looked up    Psat of pure benzene at 369.41 K = 162.61 kPa
             Psat of pure toluene at 369.41 K =  66.20 kPa

benzene      actually in the vapour    y₁ · P          = 60.36 kPa
             expected if well-behaved  x₁ · Psat₁      = 61.19 kPa
             γ₁ = 60.36 / 61.19 = 0.9865        (1.4 % shy of expected)

toluene      actually in the vapour    (1−y₁) · P      = 40.94 kPa
             expected if well-behaved  (1−x₁) · Psat₂  = 41.29 kPa
             γ₂ = 40.94 / 41.29 = 0.9915
```

Done to all 52,186 rows, this adds the `ln_gamma1` and `ln_gamma2` columns.
**Those columns are the model's subject.**

Both γ here sit within a few per cent of 1 — benzene and toluene are close
relatives and barely notice each other. The separation is still easy, but that
ease comes from the **boiling points** (162.61 against 66.20 kPa), not from γ.
Other mixtures are the opposite: in dimethyl carbonate + methanol γ reaches 2.9,
and there it is γ that creates the azeotrope the column cannot cross.

## Step 2 — putting it in a form a model can read

The model knows no chemistry, so each molecule becomes **20 numbers** describing
its structure (molecular weight, ring count, hydrogen-bonding sites, polar
surface area and sixteen more, from RDKit). One row then reads:

```
inputs (42)   20 structure numbers for component 1
              20 structure numbers for component 2
               1 temperature       T_K      (column 40)
               1 liquid fraction   x1       (column 41)

output  (1)   ln gamma_1
```

Only one coefficient comes out per call, so γ₂ is obtained by **asking again
with the components swapped** — the mixture's component 2 becomes the question's
component 1. See `src/thermotfm/tasks/featurize.py`.

## Step 3 — asking the model

Measuring a full γ curve is weeks of laboratory work, and far more mixtures
exist than anyone has measured. So one mixture is hidden completely and the
model is handed:

- **1,000 rows from *other* mixtures** — structure numbers, conditions and known γ
- **2 rows from *this* mixture** — its only anchor

and asked for **ln γ at 561 points**: 51 compositions × 11 temperatures
(`configs/eval/process_s4.yaml`). The model never learns a formula for this
mixture; it reads the others as worked examples and fills in the new one.

**Why a rectangle and not a line.** The next step has to find the temperature at
which the mixture boils, and that search needs γ at temperatures nobody knows in
advance. So the model is asked for a surface, and the solver walks one line
through it. Predicting on a grid rather than calling the model inside the
root-find is also what keeps one saved artifact per configuration, so a design
regenerates from disk without a model.

**Where the two measurements sit is a variable, not a detail.** Step 4 runs
three placements — `spread`, `onesided_low`, `onesided_high`. Realised shot
compositions, from `reports/tables/process/s4_plan_process_s4.csv`:

| placement | shot x₁ (median range) | configurations |
|---|---|---|
| `onesided_low` | 0.138 – 0.195 | 631 |
| `onesided_high` | 0.804 – 0.860 | 610 |
| `spread` | 0.380 – 0.633 | 547 |

A one-sided placement leaves two thirds of the range as extrapolation — and at
fixed pressure that is a **temperature** extrapolation too, since the isobar's
temperature falls as the light key rises.

## Step 4 — from γ back to a vapour composition

Step 1 run backwards, with one complication: the temperature is no longer given.

Each component pushes on the vapour with a force of `x · γ · Psat(T)`. Guess a
temperature, add the two pushes, compare to the column pressure. **The
temperature at which they add to exactly 1 atm is the boiling temperature.**

```
at a liquid of 35 % benzene

search       the temperature where the pushes total 101.3 kPa
             T = 370.1 K

benzene      0.35 · 0.988 · 166.0 kPa  =  57.2 kPa
toluene      0.65 · 1.003 ·  67.6 kPa  =  44.1 kPa
                                          ─────────
                                          101.3 kPa   ✓

vapour       each component's share of the total
             y = 57.2 / 101.3 = 0.565          (measured here: 0.568)
```

Steps 1 and 4 are the same relation in opposite directions — measurement into γ,
then γ into prediction. **The model occupies exactly one position in the chain**;
everything else is physics and lookup tables. Implemented in
`src/thermotfm/process/bubble.py`.

## Step 5 — points become the design curve

Repeat step 4 across every composition and the engineer's working drawing
appears: liquid composition along the bottom, vapour composition up the side.
One rule governs it — **the further the curve sits above the diagonal, the
easier the separation.** The diagonal is "boiling changes nothing", so the
vertical gap at any point is what a single boil buys.

> Figure: `results/explain/pipeline_1_thermodynamics.png`

## Step 6 — the curve becomes a column

The target is fixed in advance and applied to every mixture identically
(`src/thermotfm/process/spec.py`): feed 50 % light key, 95 % out of the top,
2 % left in the bottom. For an azeotropic mixture the distillate target becomes
0.9 × the azeotrope instead, because the azeotrope is a wall.

**Reflux, and the floor beneath it.** Vapour leaving the top is condensed and
*part of it is poured back down*. That returning liquid is what the rising
vapour meets on each tray; without it the trays have nothing to work against.
The reflux ratio `R` is how much goes back per unit sold. Send more back and you
need fewer trays but more energy; send less and the reverse. Keep reducing and
you reach a floor — **`R_min`** — below which no number of trays reaches the
spec. The column is then operated at the customary 50 % margin,
`R = 1.5 × R_min`.

**Counting the trays.** Start at the purity you want, top right. Step *up* to
the curve — one boil. Step *across* to the operating line — mixing with liquid
falling from the tray above. Repeat to the bottoms composition. Each step is one
tray.

```
benzene + toluene at 1 atm,  feed 50 %  →  top 95 %,  bottom 2 %

    R_min = 1.133        R = 1.70
    16 trays, feed on the 6th from the top
```

From `data/splits/process_d2_reference.json`. Figure:
`results/explain/pipeline_2_design.png`.

## Check — does the design actually work?

The staircase is a hand method from 1925 and it assumes the same amount of
liquid flows down every tray. In reality it changes, because boiling benzene and
boiling toluene take different amounts of heat. So the finished design is handed
to a simulator that solves the material, equilibrium and energy balances on
every tray (`src/thermotfm/process/mesh.py`).

Benzene + toluene reaches **0.941** against its 0.950 target — slightly short.
Dimethyl carbonate + methanol reaches **0.773** against 0.765 — slightly over.
Across all reference designs (`reports/tables/process/mesh_profile.csv`):

| | |
|---|---|
| converged | **159 of 160** |
| azeotropic converged | **43 of 43** |
| typical miss, absolute | **0.0105** in mole fraction |
| designs that **overshoot** | **69 of 159** |

So the hand method is not systematically optimistic — it is scatter of about one
per cent around zero. Each mixture's own offset is measured and subtracted, so a
method is judged on how much further it falls, not on the hand method's share.

> Figure: `results/explain/pipeline_3_verify.png`

## The whole chain

| | how it is obtained |
|---|---|
| `T, P, x, y` | four numbers from a flask — what we start with |
| `γ₁, γ₂` | divide by what a well-behaved mixture would do, using Psat tables |
| **predicted γ** | **the model's only output** — 561 points from 1,000 other rows and 2 of this mixture's |
| x–y curve | search for the boiling temperature, then take each component's share |
| `R_min`, trays | read the minimum reflux off the curve, then step off the staircase |
| purity reached | run the finished design in a rigorous tray-by-tray simulator |

## How accurate does the curve have to be?

Bending each reference curve by a known amount and redesigning answers this.
From `reports/tables/process/design_sensitivity_summary.csv`, over all 160
systems with a feasible reference design:

| | |
|---|---|
| 1 % curve error → relative `R_min` error | **2.05 %** median (p90 5.1 %) |
| the reference's own uncertainty | **1.51 %** of `R_min`, median |
| **tolerance — where a design becomes distinguishable** | **0.64 %** median (p10 0.25 %, p90 2.18 %) |
| systems needing better than 1 % | **109 of 160** |
| median tolerance, Tier A / azeotropic / zeotropic | 1.10 % / 1.16 % / 0.52 % |

**The design amplifies the curve's error rather than absorbing it**, and the
truth itself is uncertain because the measurements scatter. Their ratio is the
resolution limit: for two thirds of systems the curve must be better than 1 %
before the column it produces can be told apart from the column the truth
produces.

The probe has a stated limitation, asserted in
`tests/test_process.py::test_bending_a_curve_leaves_the_azeotrope_where_it_was`:
scaling `ln α` cannot move its zero crossing, so it changes **how hard** the
separation is and not **where the wall is**. A real prediction moves both, and
that failure is scored separately as an azeotrope verdict (matched / missed /
invented) and an infeasible rate.

## What is actually being tested

Not whether a curve can be reconstructed — any γ produces one. The question is
whether the column built on it matches the column built on the truth, and
whether it beats **UNIFAC**, which produces a curve from no measurements at all.

Two further questions only the design level can answer:

- **`tfm_refit` against `tfm_direct`.** NRTL is thermodynamically consistent at
  any parameters, so refitting a predicted grid to NRTL projects out whatever
  Gibbs–Duhem violation the prediction carried; the direct path keeps it. The
  gap between them is what inconsistency costs at the design level — a price
  S3.6b and S3.6d measured the violation of but could not put a number on.
  It is also the realistic path: a simulator takes parameters, not a γ table.
- **Failures that are not small errors.** A misplaced, missed or invented
  azeotrope, a bubble point that will not solve, a staircase that pinches. These
  are counted, not dropped.

The bar is roughly one per cent, from two measurements — and in the one-sided
case both measurements sit at one end of the composition range while the product
specification sits at the other.
