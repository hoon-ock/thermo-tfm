# Process modelling: the viability pipeline on all 33 Tier A mixtures

Date: 2026-11-30. Branch `process-modeling`. The full sweep behind
`docs/log/2026-11-29-process-viability-pipeline.md`, which built the
pipeline and checked it on five mixtures.

Artifacts: `reports/tables/process/process_metrics_process_tiera.csv`,
`process_viability_process_tiera.csv`,
`process_viability_checks_process_tiera.csv`,
`process_by_system_process_tiera.csv`, `mesh_methods_process_tiera.csv`,
`mesh_reference_process_tiera.csv`, `mesh_profile_process_tiera.csv`.
Figures: `reports/figures/process/process_viability_process_tiera.png`
— **a pass-rate ladder since 2026-12-01**, see §5 — and
`process_systems_process_tiera_*.png` (7). A plain mean ± s.d. version was
drawn and then removed (user, 2026-12-01); its columns stay in the table.
Config: `configs/eval/process_tiera.yaml`.

**25,592 designs simulated in a rigorous MESH column**, 33 mixtures, eight
shards, about twelve minutes of wall clock. 25,501 converged.

## 1. The gates, before any result

| gate | measured |
|---|---|
| shard references vs the committed 160-system run | **0.00e+00** over 33 systems × 15 columns, 0 flags changed |
| closed-form duty vs the simulator | median gap **1.41e-03**; 15 of 18,762 two-product designs (0.08%) outside the affine form |
| reflux band vs step 4's own `d_r_min_in_boot_sd` | **0** disagreements of 19,559 |

Two exclusions, both reported by the script rather than assumed:

- **138 of 19,151 converged columns delivered one product only**, and **104
  of those pass the older `mesh_separated` flag** — the defect the five-system
  check found, at 33-system scale. They are counted in `frac_no_products`
  and kept out of the purity and duty medians.
- **`1-hexene + hexane` has no usable reference column.** Its reference
  design returns the feed composition, 0.500 against a 0.95 spec, so the
  purity floor subtracted on that mixture would be 0.4500 and a method that
  *reached* the spec would score a 0.45 shortfall. Purity and duty are
  undefined there; the reflux error is not, and is kept.

## 2. The answer, on the placement the measurements are spread across

`spread`, `tfm_direct`, from `process_viability_process_tiera.csv`. Four
frozen TFMs against UNIFAC, which reads no measurement.

| k | | reflux error | purity within band | duty excess | duty within band | no column |
|---|---|---|---|---|---|---|
| 0 | TFMs | 0.188 – 0.231 | 0.526 – 0.642 | 0.078 – 0.102 | 0.064 – 0.125 | 0.091 – 0.131 |
| 0 | UNIFAC | **0.092** | **0.690** | **0.045** | 0.103 | 0.091 |
| 1 | TFMs | **0.035 – 0.055** | **0.877 – 0.898** | **0.018 – 0.026** | **0.307 – 0.335** | **0.028 – 0.065** |
| 1 | UNIFAC | 0.092 | 0.690 | 0.045 | 0.103 | 0.091 |
| 2 | TFMs | **0.041 – 0.059** | **0.865 – 0.912** | **0.021 – 0.031** | **0.214 – 0.352** | **0.000 – 0.020** |
| 2 | UNIFAC | 0.092 | 0.690 | 0.045 | 0.103 | 0.091 |

**One measurement changes the answer, and it changes all four columns at
once.** At k = 0 every TFM is worse than UNIFAC on reflux by a factor of two
to two and a half. At k = 1 every TFM is *better* by a factor of 1.7 to 2.6,
reaches the spec within the reference's own resolution on 88–90% of designs
against UNIFAC's 69%, costs half the excess duty, and fails to produce a
column less often than UNIFAC does. At k = 2 TabPFN and Causilo produce a
column on **every** configuration.

**The question this step was set was whether a column can be built on a TFM
prediction at all.** On this placement, with one measurement, the answer is
yes by every metric the pipeline has, and the comparison with practice —
which the framing said was not required — goes the same way.

## 3. What that does not say

**Placement is still the whole story, and it was in the first pass too.** On
both one-sided placements the TFMs lose to UNIFAC on reflux at every rung —
0.120–0.184 against 0.092 — and the extra measurement buys little: at
`onesided_low` the medians go 0.123–0.182 at k = 1 and 0.120–0.178 at
k = 2, which is no change. At
fixed pressure a composition window is also a temperature window, so a
one-sided placement extrapolates in both at once. The purity gate is the
exception: at `onesided_high` the best TFM reaches 0.780 against UNIFAC's 0.690,
though the worst is 0.640.

**The pass rates pool mixtures whose references have very different
precision.** The per-system resolution band runs from 0.0066 to 0.4963 of
`R_min` — a factor of 75. On `dimethyl carbonate + isopropanol` the
reference cannot distinguish a 50% reflux error from none, so almost
anything passes there; on `styrene + p-xylene` the band is 0.0085. The
per-mixture figures draw each row's own band, which is where that has to be
read.

**The reflux and duty pass rates are the same test**, because the duty band
is the reflux band carried through the affine relation. They agree to within
a few percent in every cell. The three metrics are two independent axes —
does it reach the spec, and what does it cost — and the duty supplies scale
rather than evidence.

**33 of 160 mixtures**, the industrially named subset, chosen by a recorded
decision before any method was run
(`docs/log/2026-11-23-process-tier-a-industrial-subset.md`). The ladder
stops at k = 2.

## 5. The headline figure, and why it is a pass rate

The first version plotted each metric's median on a log axis with two tiers
of whisker per method. With six methods on three rungs the whiskers
overlapped into a smear and **no ordering could be read out of it** (user,
2026-12-01). The question this step asks is not "how large is the error"
but "how often is a design indistinguishable from one built on the right
answer", and that is one number between 0 and 1.

**Four panels, not three** (user, 2026-12-02). A single pass rate merges
two failures that have different fixes — "a design came out and missed the
band" and "no design came out" — and cannot be read back into them. The
leftmost panel is the fraction of attempts that produced a column at all;
the three to its right are the fraction that also landed inside the band.
On `spread` it reads: the learned methods go 0.87–0.91 at k = 0 to
0.94–1.00 at k = 2, UNIFAC sits at 0.909 at every rung because it reads no
measurement, and the k-point NRTL fit goes **0.000 → 1.000**, which is the
panel's sharpest statement — with no measurements there is nothing to fit,
and with one there always is.

**The denominator changed with it.** `<metric>_pass` divides by the designs
that produced something to score, which rewards declining the hard
configurations: a method whose curve puts an azeotrope inside the required
span contributes no design and so cannot fail. The figure plots
`<metric>_pass_all`, whose denominator is **every design the cell asked
for**, so no column counts as a failure. Both columns are in the table; the
gap between them is `frac_no_column` (UNIFAC 0.167 → 0.152, TabPFN at
`spread`, k = 1 0.326 → 0.317).

**No error bar, on purpose.** The proportion is over ~500 designs per cell,
but fifteen of them share a mixture, so they are not independent and a
binomial band would be far too narrow. The spread that *is* honest — across
mixtures — is what the per-mixture companion draws.

Read off the figure: on `spread` the TFMs cross UNIFAC between k = 0 and
k = 1 on all three metrics, and the one-sided rows are flat — every method
within a few points of every other, at a pass rate of 0.03–0.15 on reflux.
The k-point NRTL fit sits at exactly **0 at k = 0** on every panel, which is
not a score but the absence of one: with no measurements there is nothing
to fit.

## 6. Four worked examples, two that work and two that do not

`process_chain_process_tiera_*_spread_k{1,2}.png`, eight figures.
**Chosen after the fact by the TFMs' own score**, which is legitimate for an
illustration and would not be for a system selection — they are the extremes
of the 33, not typical ones. Ranked by the median reflux error of the four
TFMs at `spread`, k = 1; the two "works" picks are additionally required to
produce a column on every attempt, which excludes `hexyl acetate +
1-hexanol` (second by error, but 1 attempt in 6 yields no column).

| | mixture | `R_min` | azeotropic | reference band | TFM reflux error, k = 1 |
|---|---|---|---|---|---|
| works | styrene + ethylbenzene | 3.715 | no | 1.9% | **0.001–0.010** |
| works | styrene + p-xylene | 4.750 | no | 0.9% | **0.007–0.015** |
| fails | methyl acetate + methanol | 0.172 | yes | 10.0% | **1.63–2.27** |
| fails | dimethyl carbonate + isopropanol | 0.089 | yes | 49.6% | **1.36–2.11** |

**The split is not subtle and it is not random.** Both working mixtures are
near-ideal hydrocarbon pairs with a large `R_min`; both failing ones are
azeotropic with the two smallest `R_min` in the set. A reflux error is
*relative*, so a mixture that barely needs a column has almost no
denominator: getting `R_min` wrong by 0.19 is a 211% error at `R_min` 0.089
and a 5% error at 3.715.

**What the failures cost is much less than what they look like.** On
`dimethyl carbonate + isopropanol` at k = 1 TabPFN's reflux error is +211%
and its duty is **1.24×** the reference; its distillate lands at 0.5937
against the reference column's 0.5907, well inside the ±0.0105 band. The
same decoupling S3.6c found between the Gibbs–Duhem residual and the bubble
point, at the design level.

**And on that mixture UNIFAC does not appear in panels 3–5 at all.** The
separation needs the light key taken from 0.02 up to 0.5808, and the
measured azeotrope sits at 0.6454 — above the span, so it never has to be
crossed. UNIFAC puts it at **0.3175, inside the span**, which no reflux can
cross: `azeotrope_inside_spec` on all 24 of its designs at every rung.
TabPFN puts it at 0.6773, outside, and designs a column.

**Chasing that down exposed a defect in the figure** (2026-12-02). The
azeotrope is recorded twice in different bases — `x_azeotrope_comp1` in
component-1 terms in the selection, `ref_x_azeotrope` in light-key terms in
the reference design — and the chain script passed the second where the
first belongs. `separation_spec` converts, so it converted twice: the
distillate spec it built for this mixture was 0.3192 instead of 0.5808, and
panel 1 drew the azeotrope line at 0.355 while the measured curve in the
same panel crossed zero at 0.645. **Seven of the 33 Tier A mixtures** are
azeotropic with component 2 as the light key and were drawn this way; the
rest were unaffected, because the two bases agree when the light key is
component 1.

It survived because every panel that *reads* the spec from a table was
right and only the one that *rebuilt* it was wrong. The script now refuses
to write a figure whose constructed spec differs from the one step 5
simulated. No table or committed number was affected — the pipeline uses
`x_azeotrope_comp1` throughout.

**Both failures recover at k = 2**: methyl acetate + methanol goes
1.63–2.27 to 0.15–0.77, and dimethyl carbonate + isopropanol 1.36–2.11 to
0.39–1.28.

## 7. Typeset for a page, not a browser (2026-12-02)

A publication pass over everything in `reports/figures/process/`, on the
user's instruction. Two changes, and the first is the one that matters:

**The explanatory text is out of the images.** The notes under each panel
and the sentences in the suptitles are gone; what they said belongs in the
caption of whatever document the figure lands in, where the person writing
the caption can edit it and where it does not cost the space the data
needs. What stays inside is identification — the mixture, the condition,
the rung — and the axis and panel labels.

**The type is set for print.** These scripts had been overriding the
repository default *downward*, to 8–12 pt: readable in a browser at full
width and not in a two-column paper. They now use 15–17 pt for axes and
titles, 13 pt for ticks, 11–12 pt for in-panel notes, with the figures
widened to match. Three knock-on fixes the larger type exposed: the metric
titles were split onto two lines (name, then formula) because they
collided; the chain figure's legend was compacted, since at 15 pt a
six-entry legend fills a quarter of a panel whose every corner carries
curve; and the per-mixture panels switched to powers of ten on the x axis,
because over three decades `0.00001` collides with its neighbour.

No number or table changed.

## 8. The McCabe–Thiele construction, drawn (2026-12-02)

Panel 2 of the worked examples now shows **how** `R_min` is obtained rather
than only what it came to. The q-line is labelled (vertical at `z_F`, the
feed being a saturated liquid), the pinch point where it meets the
equilibrium curve is marked, and the rectifying operating line is extended
back to the `y` axis so the intercept it is read from is on the page:

> `y = [R/(R+1)] x + x_D/(R+1)`, so with `b` the intercept, **`R_min = x_D/b − 1`**.

**This corrected a false statement in the figure.** The box used to read
"`R_min` = slope of the dotted line". The slope is `R/(R+1)`: on
styrene + ethylbenzene it is 0.79 against an `R_min` of 3.715.

Two consequences of drawing it. The box lost its table of per-method
`R_min` — panel 6 already lists them, and four lines of monospace covered
a third of a panel whose subject is the shape of a curve. And the box's
position is now **measured**, not chosen: no corner is free on every
mixture, since a zeotropic pair leaves the lower right clear while an
azeotropic one crosses the diagonal and runs straight through it, so the
script counts the drawn points under a box at each corner and takes the
emptiest.

**Every operating line is checked against the number it illustrates.** The
`R_min` recovered from each drawn intercept is compared with that method's
scored value, and a disagreement beyond 2% is reported with the mixture, the
method and whether the reference is tangent-pinched — the one case where
the two legitimately differ, because the binding contact is then not at the
feed composition. All four worked examples pass at both rungs.

## 4. Open

1. The full 160-mixture set, which needs step 4 inference rerun — only Tier A
   is in `s4_designs_process_s4.csv`.
2. The ladder beyond k = 2, where the first-pass log already noted that the
   k-point NRTL fit begins to get stronger exactly where the ladder ends.
3. Whether to report the pass rate restricted to mixtures whose reference is
   well resolved, beside the pooled one. The per-mixture figures make the
   problem visible; no table splits on it yet.
