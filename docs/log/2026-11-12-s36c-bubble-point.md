# S3.6c — the Gibbs–Duhem violation costs almost nothing in pressure, and five measurements beat UNIFAC six-fold

**This repository had never computed a pressure.** `bubble|flash|rachford|dew`
returned nothing; the schema's targets were `ln_gamma1` and `ln_gamma2`, `P_Pa`
was a condition column and `y1` was marked as something downstream code must
not require. "A foundation model as a thermodynamic engine" was a claim about a
quantity nobody here had evaluated. This step evaluates it.

**The diagnostic metric and the engineering quantity are nearly decoupled.**
Stage 2 put the frozen TFMs' Gibbs–Duhem residual at **12,122×** the parametric
reference and marked it `failed`. Translated into bubble-point pressure on the
same curves, at k = 0, frozen TabICL gives **3.528%** against UNIFAC's
**3.287%** — a quarter of a percentage point. P is a mole-fraction-weighted sum
of two terms, so where one component dominates the other's γ error barely
reaches the result, and four orders of magnitude on the coupling become a tie.

**With five measurements of the mixture the frozen TFMs are six times better
than current practice**, on the same held-out rows:

| method | k=0 | k=2 | k=5 |
|---|---|---|---|
| Causilo | 3.670 | 0.809 | **0.518 ± 0.098** |
| TabPFN | 3.348 | 1.160 | **0.520 ± 0.084** |
| TabICL | 3.528 | 0.950 | **0.555 ± 0.172** |
| TabDPT | 3.581 | 1.163 | 0.655 ± 0.142 |
| `tabicl_general` | 3.675 | 1.445 | 0.987 |
| `tabicl_thermo` | 4.145 | 2.168 | 1.858 |
| **UNIFAC** | **3.287** | **3.297** | **3.109 ± 1.613** |
| XGBoost | 7.552 | 6.764 | 5.775 |
| `constant` | 17.040 | 16.258 | 15.804 |

Median over systems, mean ± std over three seeds, D2, 40 systems (36 at k = 5).
UNIFAC is the control: it cannot use a measurement, and it does not move.

**The thermodynamic prior is the worst TFM at every rung** — 4.145 / 2.168 /
1.858, which at k = 5 is 3.3× frozen TabICL and worse than its own matched
control (0.987). Everything else this project has measured about that prior
says the same thing; this says it in the units a process engineer uses.

Reproduce: `python experiments/s36c_bubble_point.py`. Tables
`reports/tables/s36c_{bubble_point,per_system,round_trip,run_overlap}.csv`;
figure `reports/figures/s36c_decoupling.png`.

---

## 1. Why this is a closed loop and not a new approximation

D2's `ln gamma` were **derived** from measured (T, P, x, y) by inverting
modified Raoult, with Psat from `thermo.VaporPressure`
(`src/thermotfm/datasets/thermoml/vle_to_gamma.py`). Running the same relation
forward on a predicted γ therefore compares like with like:

    P  = x₁·γ₁·Psat₁(T) + x₂·γ₂·Psat₂(T)
    y₁ = x₁·γ₁·Psat₁(T) / P

Feeding the dataset's **own** γ back through it must return the measured
pressure, and it does: across **all 108** systems the worst reconstruction
error is **8.84e-15 %**. The script runs that identity every time and refuses to print a
single pressure if it does not close, because a broken Psat path would
otherwise be reported as model error. Everything under a method's name is that
method's γ error; the vapour-phase assumption and the Psat correlation cancel
on both sides.

`y₁` and the azeotrope call are the first vapour-phase quantities this project
has produced.

## 2. The correction that mattered: the model was being graded on its own input

The k shots are drawn from the rows around the grid temperature, and the bubble
point is scored on the rows around the grid temperature. They overlap by
construction. Measured on the k = 5 ladder: **195 of 571 scored rows — 34.2% —
were rows the model had been handed**, a median of 5 of 11 per system.

S3.6's accuracy ladder avoids this by removing the shots from the query set.
The dense-grid path has no such device because its query is a synthetic grid;
the hole opened the moment pressure was computed at measured rows instead.

The shots are now reconstructed — soundly, because the selection is
deterministic: `select_rows` picks the window and `_spread_positions` picks k
positions in it, and neither draws a random number — and excluded. 80 rows at
k = 2, 180 at k = 5. Systems that lose every window row are dropped and counted,
which is why k = 5 scores 36 systems rather than 40.

**The contamination was moderate and the conclusion survives it**: TabICL at
k = 5 moves 0.477 → 0.555, a sixth worse, the same order. Both figures are in
the table — `P_mape_pct` and `P_mape_pct_with_shots` — because hiding the
second would leave the next reader to rediscover the trap.

*(The first attempt at this fix read k off the curves frame, which the runner
never writes, so the exclusion ran at k = 0 everywhere and changed nothing —
the same shape of failure as the knob it was correcting for. `k` is now an
explicit argument and a test asserts that rows are actually removed.)*

## 2b. A component lookup that read water as atomic oxygen

`chemicals.CAS_from_any` resolves single- and two-atom SMILES to the
**element**, not the molecule. On D2 that is four ordinary VLE components:

| SMILES | resolved to | should be | Psat at 330 K |
|---|---|---|---|
| `O` | 17778-80-2, atomic oxygen | water, 7732-18-5 | **NaN** |
| `N` | 17778-88-0, atomic nitrogen | ammonia, 7664-41-7 | **NaN** |
| `C` | 7440-44-0, carbon | methane, 74-82-8 | **NaN** |
| `CO` | 630-08-0, carbon monoxide | methanol, 67-56-1 | **8.2e11 Pa** |

The first three fail quietly: a NaN pressure propagated to a NaN error, and
the round-trip gate took `max()` over the column, **which steps over NaN**. Two
of this step's forty systems — propan-1-ol/water and a fluoroolefin/ammonia —
were dropped without a word, and the gate reported success over the 106 that
remained while claiming 108.

`CO` is the one that would have done real damage: methanol is 74 kPa at 330 K
and carbon monoxide's correlation returns 8.2e11, a finite number no NaN check
sees, so a seven-order error would have been filed under a model's name. No
`CO` system is in these forty, so the committed figures were never corrupted
by it — but **81 of D2's 956 systems carry a one- or two-character SMILES
component**, so it would have fired on any wider run.

The fix is a validation rather than a list: the resolved CAS is asked for its
own structure and the canonical SMILES compared to the input. That round trip
rejects all four and passes every correct component, so it generalises.
`CAS_OVERRIDES` then *rescues* the four by name, because water and methanol are
not components a VLE paper can quietly drop. Anything else failing validation
is refused and counted, which is the safe direction — a missing system shows up
in `n_systems`, a wrong Psat does not. The gate now counts NaN and refuses.

**Effect on the numbers**: the two systems return, every figure in this log
moved in the third digit, and no conclusion changed. The round trip now closes
on **108 of 108**.

## 3. How to read the control now

Excluding shots changes the scored rows per rung, so UNIFAC is no longer
exactly flat: 3.287 → 3.297 → 3.109. **That 0.18 pp is the measurement of the
row-set effect**, and the TFMs move 3.0 pp over the same rungs — 17× larger.
The control stopped being a perfect null and became a yardstick, which is more
useful.

The same caveat kills one comparison outright. **Worst-system errors cannot be
read across k.** UNIFAC's worst system falls 205.12% → 28.71% between k = 0 and
k = 5 purely because the catastrophic rows were removed as shots, not because
anything improved. Within a rung the comparison is fair and still wide: at
k = 5, TabICL's worst system is **4.64%** — and TabPFN's **3.17%** — against
UNIFAC's **28.71%**.

## 4. Azeotropes

A predicted curve implies an azeotrope wherever y₁ − x₁ changes sign; the
measurement's own answer comes from the measured y₁ where its rows bracket the
crossing. Agreement at k = 5, on the systems where the measurement can decide:
TabDPT 0.925, TabPFN 0.859, Causilo 0.848, TabICL 0.815, against UNIFAC's
0.876 and `constant`'s 0.747. All are close and the scoring population is
small, so **no ordering is claimed here** — the useful content is that the
TFMs are in the same band as UNIFAC rather than producing qualitatively wrong
diagrams, which S2.5's negative-deviation finding (sign of ln γ wrong on
39–58% of rows) made a live possibility.

## 5. Read against S3.6b, which is the point

The two steps ran on the same ladder, the same systems, the same curves.

| k = 0 → k = 5 | change |
|---|---|
| Gibbs–Duhem residual (TabICL) | 0.1539 → 0.1377, **−10%**, still ~8,200× UNIFAC |
| Bubble-point error (TabICL) | 3.528% → 0.555%, **−84%**, 5.6× better than UNIFAC |

`reports/figures/s36c_decoupling.png` puts the two panels on one k axis,
because the claim *is* the contrast and two tables make the reader hold one
column in their head while reading the other. Left: the residual flat, four
decades above UNIFAC. Right: the pressure computed from those very curves,
falling past it.

**Measurements do not make the curve obey thermodynamics; they put it in the
right place.** The coupling violation stays four orders of magnitude from a
parametric model while the engineering output becomes good enough to use. Any
account of these models that stops at the consistency metric will mis-predict
their usefulness by a factor of six, in the optimistic direction for UNIFAC.

That cuts both ways, and the second direction is the warning. A model can be
accurate in pressure while its two activity coefficients disagree with each
other — so a workflow that consumes γ₁ and γ₂ separately, or that
differentiates the curve, is not covered by the pressure result. TabDPT is the
existence proof: its curves fall apart as k rises (inside the oscillation
ceiling 0.634 → 0.059, S3.6b) while its bubble point improves to 0.655%.

## 6. What this does **not** show

- **Not a flash calculation.** A bubble point at a known composition and
  temperature is one evaluation of the relation, not an equilibrium solve. No
  iteration, no phase split, no dew point, no LLE.
- **Not a verdict beyond low-pressure VLE.** Modified Raoult with an ideal
  vapour is assumed throughout, which is also how the data was built, so the
  loop is closed but narrow.
- **Not noise-free.** The Psat correlation disagreement that S2.5 priced at
  0.02 in ln γ is the floor under every number here.
- **40 systems, 36 at k = 5**, from S2.4b's cluster sample. Method ordering
  within a rung is not claimed beyond the frozen-versus-proposed gap, which is
  large.
- **Not poolable across runs.** 850 (method, k, seed, system) cells are scored
  by two run families; the context pool alone moves a system's error by a mean
  of 0.78 pp and up to 21.17 pp, which is why the run family stays in the key.
- **Not a calibration result.** Pressure intervals were not propagated.

## 7. Where everything is

| content | file |
|---|---|
| the ladder | `reports/tables/s36c_bubble_point.csv` |
| per (method, k, seed, system) | `s36c_per_system.csv` |
| the identity gate | `s36c_round_trip.csv` |
| two run families on the same cell | `s36c_run_overlap.csv` |
| the diagnostic and its cost, one k axis | `reports/figures/s36c_decoupling.png` |
| the script | `experiments/s36c_bubble_point.py` |
| its guards | `tests/test_s36c_bubble_point.py` |
| the consistency half | `docs/log/2026-11-12-s36b-consistency-vs-k.md` |
