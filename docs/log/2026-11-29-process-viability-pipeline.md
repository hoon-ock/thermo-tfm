# Process modelling, step 6: one pipeline, three metrics, and a five-system check

Date: 2026-11-29. Branch `process-modeling`.

Artifacts: `reports/tables/process/process_metrics_process_quick5.csv`,
`process_viability_process_quick5.csv`,
`process_viability_checks_process_quick5.csv`,
`mesh_methods_process_quick5.csv`, `mesh_reference_process_quick5.csv`,
`mesh_profile_process_quick5.csv`.
Figures: **deleted 2026-12-01.** This step's figures were the five-system
check; the Tier A sweep that followed
(`docs/log/2026-11-30-process-viability-tier-a.md`) replaced them with
`process_*_process_tiera.png`, and keeping two sets of the same plots invited
reading the smaller one as a result. The tables stay, so every number quoted
below is still checkable. To redraw any of them:

    python experiments/report_process_viability.py --tag process_quick5
    python experiments/report_process_chain.py --tag process_quick5 \
        --placement spread --k 2
Code: `experiments/report_process_viability.py`,
`experiments/report_process_chain.py`, `src/thermotfm/process/aggregate.py`,
`src/thermotfm/process/curves.py`, `src/thermotfm/process/mesh.py`,
`experiments/verify_process_designs.py`, 18 new tests.
Config: `configs/eval/process_quick5.yaml`.
Archived: `archive/process_v1/` with its own README.

**The question changed and the reporting was rewritten rather than edited**
(user, 2026-11-29). The first pass asked whether a TFM design beats current
practice and counted wins. This asks whether a column can be built from a TFM
prediction *at all*. It does not have to beat NRTL or UNIFAC; both are still
computed and drawn, as the scale a reader already knows.

This is a **five-system check of the pipeline**, not a result about the
method. Its purpose was to run the whole chain end to end and find what breaks
before spending the full set on it. It found two defects, and they are the
most durable thing in this log.

## 1. What the pipeline now is

| step | script | unchanged? |
|---|---|---|
| 1 selection | `select_process_systems.py` | yes |
| 2 design check | `check_design_agreement.py` | yes |
| 3 reference | `build_reference_designs.py` | yes |
| 4a inference | `predict_process_curves.py` | yes |
| 4b design + score | `score_process_designs.py` | yes |
| 5 MESH | `verify_process_designs.py` | `--shard` / `--merge-shards` added |
| 6 report | `report_process_viability.py` | **new, replaces five scripts** |
| 6 worked examples | `report_process_chain.py` | **new**, from the archived chain figure |

The compute layer did not change. What moved to `archive/process_v1/` is the
layer that turns its output into a claim: `report_process_designs.py` and its
eight tables, `report_design_metrics.py`, `report_mesh_chain.py`,
`report_mesh_demo.py`, `report_process_demo.py`,
`report_design_sensitivity.py`, and the two tests that drive them. The
archived tables stay in `reports/tables/process/`, because seven committed
logs quote them and CLAUDE.md requires a quoted number to exist in a
committed file.

**The join is the point.** Before this, the reflux error lived in
`s4_designs_<run>.csv` and purity and duty in `mesh_methods_<tag>.csv`, and no
table carried both — so the diagnostic error and its engineering consequence
could not be read on one line. `process_metrics_<tag>.csv` is one row per
design with all three.

## 2. The absolute standard, and where it comes from

An absolute question needs an absolute standard, and all three come from
something already measured rather than chosen here — the **reference design's
own resolution**:

| metric | band | source |
|---|---|---|
| `\|ΔR_min\|/R_min` | `boot_r_min_sd / ref_r_min`, per system | the reference design's bootstrap over its own measurements |
| purity | 0.0105 | `mesh_profile.csv`, the reference designs' own median absolute shortfall when simulated |
| duty | the same bootstrap spread through the affine duty relation | — |

A design inside its band is *indistinguishable from one built on the right
answer*, which is the strongest statement this data supports about any method.

**Uncertainty comes in two tiers, kept separate** — and getting here took
three corrections, each of which the figure exposed rather than the code.

| tier | what it is | the question |
|---|---|---|
| shot luck (thick bar) | p10–p90 over one system's (seed, draw) replicates, median over systems | *which k points did I happen to measure?* |
| between mixtures (thin bar) | p10–p90 of the per-system values | *my mixture is not the median mixture* |

1. **Shot luck alone was the first specification** (user, 2026-11-29), and the
   zero-length bar it put on UNIFAC — which reads no measurement — looked
   wrong beside a method whose error spans a factor of **30** across the five
   mixtures (0.0063 to 0.1907). Both tiers are drawn (user, 2026-11-30).
   Pooling across mixtures is legitimate because every metric is already
   measured against its own mixture's reference, so the numbers share a
   scale by construction.

   Two things the thin tier cannot carry, which is why §6c exists beside it:
   the between-mixture spread is largely **common mode** — every method faces
   the same mixtures, and pairing roughly halves it (TabICL 0.177 → 0.105,
   TabPFN 0.145 → 0.077) — so overlapping thin bars do not mean two methods
   are indistinguishable; and a band cannot summarise a **sign change**, of
   which there is one: on `spread`, k = 2, UNIFAC beats TabICL six-fold on
   methyl acetate + methanol (0.043 against 0.252) and loses to it two-fold
   on water + 2-methoxyethanol (0.191 against 0.106).
2. **The band must be on the same quantity as the median.** The first version
   paired a median of magnitudes with a band of signed values, which put error
   bars below zero on an axis of absolute error. The signed median is carried
   separately, because the direction is worth reading.
3. **The bar's endpoints must be quantiles of something.** The second version
   drew centre ± half a width, where the centre is a median of medians and the
   half-width half a median of ranges — two different reductions, so the
   endpoints were not statistics. They are now the median over systems of the
   within-system p10 and p90, which bracket the centre by construction, and
   the upward lean is the real skew of a quantity bounded below by zero.

## 3. Two defects, both found by running the chain

### `mesh_separated` passed a stream of no flow

A column whose split collapses sends the whole feed out one end and reports
`x_D = 1.000` — a pure composition on a stream of essentially zero flow. That
*differs from the feed*, so it passed `mesh_separated`, whose test is exactly
that. The existing guard in `simulate_design` rejects a flow of only
**exactly** zero.

`mesh.PRODUCT_TOL` and a new `mesh_products` column now ask whether there
**is** a distillate. Of 4,947 converged columns, **12 delivered one product
only, and 8 of those pass the older flag**
(`process_viability_checks_process_quick5.csv`). They are excluded from the
purity and duty medians and counted in `frac_no_products`: including them
scores a total failure as having cleared the purity spec. The existing column
is untouched, so no committed number moved.

### The duty check applied an absolute tolerance to a ratio

The closed-form duty — `(R+1)/(R_ref+1)`, from the spec fixing the distillate
flow — is carried as an independent route to the simulated duty. Its gate was
absolute, so it called a 7.6% agreement at a duty ratio of 19.8 a failure.

It is now `atol + rtol·|closed form|`, restricted to designs that **delivered
the specified split** (3 did not, and stay in the metric), and the gate is on
the population rather than on each row. Over 4,932 two-product designs the
median gap is **9.68e-04** and **2 designs, 0.04%, sit outside the affine
form** — both columns with roughly three times the reference's stage count,
where boilup is specified from the design's own internals and the affine form
does not apply. They are printed by name rather than tolerated by adding one
more condition until the check passes.

Two further guards pass: the reflux band this script builds agrees with step
4's own `d_r_min_in_boot_sd` on all 5,118 scored designs, and the five shards'
reference designs reproduce the committed whole-set run with **worst
difference 0.00e+00** over 15 columns.

## 4. The five systems, and why these five

Frozen to `configs/eval/process_quick5.yaml`, **chosen on system properties
only** — the memo's rule against selecting on any method's score applies to
every subset taken afterwards.

| system | azeotropic | `ref_r_min` | why |
|---|---|---|---|
| methyl acetate + methanol | yes | 0.172 | the anchor: step 5 had already run on it alone |
| methanol + acetonitrile | yes | 0.607 | strongly non-ideal polar, densest measurement (51 points) |
| water + 2-methoxyethanol | yes | 0.635 | aqueous and hydrogen-bonding, the hardest chemistry in Tier A |
| benzene + toluene | no | 1.133 | near-ideal, best measured (62 points); a failure here is a pipeline defect |
| styrene + ethylbenzene | no | 3.715 | the high-reflux end, where a relative reflux error costs the most energy |

Excluded and recorded: `1-hexene + hexane`, whose reference column separates
nothing, and `1,2-butanediol + 1,2-propanediol`, whose reference bootstrap sd
of 0.44 makes it non-identifiable.

## 5. What the five systems say, with the caveat that five is five

All numbers from `process_viability_process_quick5.csv`, `tfm_direct` path.

**Two methods were dropped from the reporting** (user, 2026-11-29): `fb_three`,
this project's toy TFM carrying the thermodynamic prior, and `constant`, the
flat-prediction floor. Both were controls on a comparison that no longer runs.
They are filtered at the report, not at the source, so their designs remain in
`s4_designs_*.csv` and `mesh_methods_*.csv`.

**A column gets built, and at k ≥ 1 it gets built every time.** On `spread`,
`frac_no_column` is 0.0000 for all four frozen TFMs at k = 1 and k = 2,
against 0.0667 at k = 0. Practice has no k = 0 answer at all
(`frac_no_column` 1.0000) — there is nothing to fit.

**By the purity gate it works, and more often than UNIFAC.** At `spread`,
k = 1, the share of designs reaching the spec within the reference's own
resolution: TabDPT 0.960, TabPFN 0.947, TabICL 0.933, Causilo 0.933, against
UNIFAC 0.800 and practice 0.800.

**The purity gate is permissive, and the report should not be read without
that.** Before it was dropped, the flat-prediction floor passed it on 0.8667
of designs at k = 0 while its reflux error was 0.0852. Purity reachability
alone would call a constant predictor usable. It is a gate, not a score, and
what separates the methods is the duty.

**The reflux and duty pass rates are the same test.** At `spread`, k = 1, both
read 0.3600 for TabICL, 0.3867 for TabPFN, 0.4000 for UNIFAC. They must: the
duty band is the reflux band carried through the affine relation. This is the
empirical form of the point the report's docstring makes — the three metrics
are two independent axes, *does it reach the spec* and *what does it cost*,
and the duty adds scale rather than evidence.

**What the measurement buys, and what it costs.** TabICL at `spread` goes
0.5117 → 0.0218 → 0.0666 in reflux error over k = 0, 1, 2, and its duty error
at k = 1 is 0.0129 against UNIFAC's unmoving 0.0130. But its shot-luck band is
0.0863 in reflux and 0.0450 in duty, where UNIFAC's is **exactly zero** — it
reads no measurement and so cannot be unlucky. The median is better and the
risk is not.

**Placement dominates, as it did in the first pass.** At `onesided_low`,
k = 1, the purity pass rate falls to 0.549–0.720 for the frozen TFMs, below
UNIFAC's 0.800, and the reflux error roughly doubles.

## 6. What this does not say

- **Five systems.** Every number above is a median over five mixtures, three
  of them azeotropic. Nothing here is a result about the method; it is a
  check that the pipeline produces readable numbers.
- The ladder still stops at k = 2, which the first-pass log already recorded
  as ending exactly where practice begins to improve.
- `tfm_refit` was run and is in the tables but is not discussed above; the
  headline path is `tfm_direct` (user, 2026-11-29).

## 6b2. The plain version of the headline figure

`process_viability_simple_<tag>.png` (user, 2026-11-30). One bar per method:
**mean ± one standard deviation over every mixture, seed and draw.** The
two-tier figure above is more faithful and harder to read; this is what most
readers expect an error bar to be, and both are kept.

Three things it gives up, so the two are not read as contradicting:

* **the mean is not the median.** These distributions have a heavy right
  tail, so the mean sits well above the central value the main figure plots
  — 1.33 against 0.51 for TabICL at `spread`, k = 0.
* **the two sources are merged.** UNIFAC's bar here is entirely between
  mixtures, because it reads no measurement; a TFM's mixes both and the
  figure cannot say in what proportion.
* **a standard deviation assumes a symmetric spread**, which a quantity
  bounded below by zero does not have, so the lower whisker is the half that
  is least trustworthy, and where it would cross zero it is clipped.

The pooling weights each mixture by how many designs it produced. On this run
that is harmless at k ≥ 1, where every mixture contributes exactly 15 and the
pooled and equal-weight means agree to the digit; it bites only at k = 0,
where one mixture contributes 2 (TabICL 1.33 pooled against 1.75 equal
weight).

## 6c. The companion: one row per mixture

`process_by_system_<tag>.csv` and `process_systems_<tag>_<placement>_k<k>.png`
(7 figures). The headline is the pooled ladder above; this is what it
cannot show. One row per mixture, three columns of metric, every method on
the row, nothing pooled. The shaded band on each row is **that mixture's
own** reference resolution, and the rows have very different bands — which
is itself why a pooled pass rate needs reading with care.

Rows are ordered by the reference design's `R_min`, a property of the
mixture, never by any method's score.

Inside one mixture the quantiles are a clean statement, because the only
thing varying is which measurements were drawn. So the whisker here is the
p10–p90 over that mixture's own replicates rather than a median of anything.

## 6b. The worked examples, and the defect one of them exposed

`report_process_chain.py` draws the chain for one mixture at one condition in
six panels — the predicted curve against the measurement with the k shots
ringed, the `R_min` construction off that curve, the reflux every repeat
specifies, the purity the simulated column reaches, its duty, and the reading.
Thirty figures: five systems x three placements x k = 1, 2. The repeat whose
curves are drawn is the one whose TabPFN error is closest to its own median,
and the rest stay visible as points, so the singled-out case can be seen
inside the distribution it came from.

**Both standards are now on the page.** Panel 4 shades the band the reference
design is resolvable to; panel 5 shades the same bootstrap spread carried into
duty, which the archived version did not have — it showed a scatter with no
scale to read it on.

**It exposed a false sentence in the archived figure.** The summary panel
ended "purity spans X, inside the +/-0.0105 the reference resolves to"
*whatever X was*. True on the mixture it was written for; on
`water + 2-methoxyethanol` at `onesided_low`, k = 2 the span is 0.0376, which
is 1.8x the band. The duty half of the same paragraph was computed; this half
was asserted. It is computed now. The archived figure carries the claim as
published.

## 7. Next

The full 33-system Tier A sweep, which is the same two commands with
`--only` dropped: roughly 25,592 columns, measured at about 0.5 s each, so
under an hour on six shards.
