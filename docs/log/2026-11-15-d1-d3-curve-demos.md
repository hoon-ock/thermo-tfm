# D1 and D3 curve demonstrations — the model reaches the points it is handed; whether the rest of the curve follows depends on the axis

**Until now every drawn curve in this project was a D2 curve.** `demo_d2_*`
plots `ln gamma1` and `ln gamma2` against x1 and reads the pair as a
Gibbs–Duhem check. D1 and D3 can carry neither half of that, which is why
they had no demonstration at all — and "no figure" had quietly become "no
answer" for two of the three datasets the paper's main results run on.

Three figures now exist, on the axis each dataset actually has:
`reports/figures/demo/demo_d1_spread_temperature.png`,
`demo_d3_spread_temperature.png`, `demo_d3_spread_composition.png`.

**The headline is that the two axes do not answer the same way.** Two
measurements of the target system move TabICL onto those measurements in all
three demonstrations. Whether the rest of the curve comes with them does
not:

| | at the conditions it was given | over every drawn row |
|---|---|---|
| D3, temperature (n=17) | 0.3378 → 0.0386 (**8.74×**) | 0.2878 → 0.0657 (**4.38×**) |
| D1, temperature (n=14) | 0.1274 → 0.0259 (**4.91×**) | 0.1552 → 0.0936 (1.66×) |
| D3, composition (n=11) | 0.1952 → 0.0585 (**3.34×**) | 0.2044 → 0.1349 (1.51×) |

Median over the systems drawn from, TabICL, k = 0 → k = 2. On D3's
temperature axis the whole curve follows. On its composition axis the curve
reaches the two points and leaves the rest where it was.

Reproduce: `python experiments/report_shot_placement.py`. Tables
`reports/tables/demo/demo_response_summary.csv` and
`demo_{d1,d3}_spread_{temperature,composition}_{curves,systems,response}.csv`.
Runs: `scripts/s36t_demo.sbatch` (job 18970960),
`scripts/s36tx_demo.sbatch` (job 18971024); configs
`configs/eval/s36t_{d1,d3}.yaml`, `s36tx_d3.yaml`; runner
`experiments/archive/s36t_curve_demo.py`.

---

## 1. What D1 and D3 can carry, and what they cannot

Measured, not assumed — `reports/tables/data/data_overview.csv`. The three
per-dataset figures this once pointed at were replaced on 2026-11-21 by one
overlaid figure, `reports/figures/data/data_statistics.png`; every number in
the table below is unchanged, and the `distinct x₁` and `systems moving in
x₁` columns are its fourth panel:

| | rows | systems | median pts/system | rows with finite ln γ₂ | distinct x₁ | systems moving in x₁ |
|---|---|---|---|---|---|---|
| D1 | 20,870 | 6,416 | 3 | **0** | **1** | **0** |
| D2 | 52,186 | 1,912 | 21 | 52,186 | 11,770 | 1,912 |
| D3 | 52,595 | 8,881 | 6 | **0** | 667 | **70** |

Three consequences, and they are the reason the D2 figures look the way they
do rather than a limitation of this step:

- **No Gibbs–Duhem pair exists outside D2.** Not one row of D1 or D3 carries
  a finite `ln gamma2`. Every consistency metric in this project needs both
  coefficients on one grid, so S2.4b, S2.6, S3.4 and S3.6b are D2 results by
  necessity, not by choice.
- **D1 has no composition axis at all.** `x1` takes a single value in all
  20,870 rows. A composition curve there is undefined, not merely
  unavailable, and no run will change that.
- **D3 has one, barely.** 70 of its 8,881 systems move in composition. They
  are also its best-covered systems, which is a trap: ranking candidates on
  point count selects exactly those 70, and a temperature curve drawn
  through a system measured at fifteen compositions reads as noise. The
  runner now requires a fixed composition on the temperature axis and a
  populated isotherm on the composition axis.

## 2. Two defects in the task, found by drawing

Both were in `DenseGridTask.build`, both from one cause: a rule that is
correct on the composition axis was carried onto the temperature axis, where
it means the opposite thing.

**The k shots came from one isotherm.** On a composition curve that is
required — every shot has to lie on the isotherm being drawn. On a
temperature curve the sweep *is* the curve, so confining the shots to one
temperature level put both shots of a k = 2 run within **0.0–10.0 K** of each
other on curves spanning **70–257 K**, and at the *identical* temperature for
**29 of the 36** systems the demonstrations draw
(`reports/tables/demo/demo_shot_pool_defect.csv`, recomputed from the splits
so the defect stays checkable after the runs that exhibited it were
discarded). k = 2 was behaving as k = 1 at
the curve's midpoint. Had the figure shipped, "two measurements barely move
the curve" would have been read as a result; it was an artefact of the task.
The pool is now every row at the composition the grid holds fixed. After the
fix the two shots are the ends of the drawn range in every panel, which the
sidecars assert (`shot_span == drawn_span`).

**The isotherm guard rejected the systems a temperature curve wants.** With
a supplied context on the temperature axis, `at_T` is used for nothing — yet
two rows near one level were still required, so systems whose measurements
are spread out were skipped. Six systems per seed were requested and 2–3
drawn. Relaxed on that path only.

**The composition axis is bit-identical through both changes**, asserted in
`tests/test_tasks.py`. Every committed dense-grid result (S2.4b, S2.6, S3.4,
S3.6b, S3.6c) is a composition-axis result.

## 3. Where UNIFAC is absent, and why that is the result

**UNIFAC declines every system in D3.** The dashed parametric reference that
every other curve figure in this project carries is simply not on the D3
panels. It is kept in the method list of both D3 configs deliberately: a
method dropped from a config cannot be told apart from a method that
declined, and the distinction is the point. S3.6 reported this as a column
of a table — practice has no k = 0 answer on D3 at all. Here it is the empty
space in a figure.

On D1 UNIFAC is present and does not move between the columns (0.1509 at
both rungs), because it cannot read a context. That is what makes the
left-right difference in those panels attributable to the two measurements
and nothing else.

## 4. What the panels show, panel by panel

`panel_mae` for TabICL on the rows each panel draws, k = 0 → k = 2
(`*_systems.csv`):

| | near-ideal | moderate | strongly non-ideal |
|---|---|---|---|
| D3, temperature | 0.2096 → 0.0825 | 0.1356 → 0.0582 | 0.4902 → **0.0606** |
| D3, composition | 0.1078 → 0.0276 | 0.2044 → 0.1349 | 1.3284 → **1.0052** |
| D1, temperature | 0.0718 → 0.0580 | 0.1560 → 0.1294 | 0.3026 → **0.4148** |

The two bold failures are the content of this step.

**D3's composition panel spans 2.72 in ln γ** — water with an imidazolium
phosphate — and two measurements take 1.33 to 1.01. It misses even the points
it was given: the ring at x₁ = 0.0999 is measured at **−2.918** and the drawn
curve passes through **−1.777**. **D1's strongly non-ideal panel gets worse**
with the measurements, 0.303 → 0.415.

Neither is a wiring failure. The error *at the given conditions* falls for
every learned method on every demonstration, and for the four frozen TFMs it
falls by **3.3× to 29.7×**, while `constant` — which cannot read a context —
moves by a factor of **1.002** in all three.

So the conditioning reaches the model. What it does not do is propagate
along a steep curve.

**The only learned method that moves the wrong way** is `fb_three`, the toy
TFM carrying this project's thermodynamic prior: on D3's composition axis its
error over the drawn rows *rises* with two measurements, 0.3779 → 0.4591
(ratio 0.82). It is the sole sub-1.0 entry among the three demonstrations in
`demo_response_summary.csv`.
That is consistent with S3.6's finding that `fb_three` beats current practice
in 0 of 12 cells, and adds the shape of the failure to the count.

## 5. Guards

- **Rings are the rows the model received**, reconstructed through the task's
  own selector by position. Matching on condition *value* ringed three points
  for a k = 2 run, because D3 replicates 3.7% of its conditions across
  literature sources with a 90th-percentile spread of 0.458 in ln γ.
  Asserted: rings = k on every panel.
- **Paired.** Only systems drawn at both rungs appear; the eligibility filter
  is k-dependent, so the rungs do not draw identical sets on their own.
- **Ranked, not picked.** Panels are the two ends and the middle of measured
  non-ideality over the rows drawn — a property of the data and of no model.
  Each figure prints where its panels land in the fit distribution of the
  pool they came from; D1's are 4, 11 and **14 of 14**, so the bottom panel
  is the worst-fitting system available, not a flattering one.
- **The task is rebuilt from each run's own config**, because the composition
  demonstration sets `temperature_rule: best_covered`. Reconstructing the
  isotherm with the default rule would ring rows from a different one.

## 6. One-sided: the measurements buy the half they came from

`demo_{d1,d3}_onesided_{temperature,composition}.png`. The shots are
confined to the lower half of each system's own range on the axis being
swept, so everything the curve draws above the upper ring is extrapolation
rather than fill-in between two shots. Without this, "two measurements fix
the curve" is a statement about interpolation whether or not it says so.

**The window had to change form to come here.** `shot_x_range` is an
absolute composition window and works because every system shares [0, 1]. A
temperature window cannot be absolute: one D1 system spans 273–373 K and
another 293–556 K, so "T ≤ 350 K" is the whole curve for the first and a
third of the second. `shot_fraction` takes the lower fraction of each
system's *own* swept range, which means the same thing on both axes. The
composition path is unchanged and asserted bit-identical.

TabICL, median over the systems the two rules share
(`reports/tables/demo/demo_half_contrast.csv`):

| | n | | shown half | unseen half |
|---|---|---|---|---|
| D1, temperature | 14 | no measurement | 0.1673 | 0.1344 |
| | | spread | 0.1100 | **0.0585** |
| | | one-sided | **0.0435** | **0.2201** |
| D3, temperature | 14 | no measurement | 0.2933 | 0.2173 |
| | | spread | 0.0645 | **0.0537** |
| | | one-sided | **0.0578** | 0.2002 |
| D3, composition | 11 | no measurement | 0.1488 | 0.2465 |
| | | spread | 0.1665 | **0.0560** |
| | | one-sided | **0.0570** | 0.1185 |

**The half the shots came from improves in all three**, by 3.8×, 5.1× and
2.6× against no measurement. **The half they did not come from does not
follow.** Against the spread rule the unseen half is worse in all three —
0.2201 against 0.0585, 0.2002 against 0.0537, 0.1185 against 0.0560 — and on
D1 it is worse than having **no measurement at all**, 0.1344 → 0.2201. Two
measurements of the cool end of a system make the hot end worse than the
model's own prior over other mixtures. On D3's temperature axis they barely
move it (0.2173 → 0.2002, 8%). Only on D3's composition axis do they carry,
0.2465 → 0.1185.

**This reverses the aggregate, which is why the halves are separated.**
Scored over every drawn row together, `demo_response_summary.csv` makes
one-sided look *better* than spread on D3's composition axis — 2.62× against
1.51×. It is not: D3's measurements concentrate in the half the shots came
from, so a model that sits there scores well on a pooled average. The split
at the window cut shows the opposite and is the honest number.

**Paired before reported.** The windowed eligibility filter draws 14 systems
on D3's temperature axis where the spread run draws 17, so both rules are
restricted to the systems they share before either is quoted. Two medians
over different mixtures are not a comparison.

## 7. Not done

- **A composition demonstration for D1.** Not deferred — undefined. See §1.
- **Both coefficients, anywhere outside D2.** Not possible from these splits.
- **The composition demonstration's pool is 11 systems**, 0.3% of D3 and
  nearly all water or alcohol with an ionic liquid. It speaks for that
  corner, which the figure says on its face.
