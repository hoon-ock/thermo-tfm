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

## 4. Open

1. The full 160-mixture set, which needs step 4 inference rerun — only Tier A
   is in `s4_designs_process_s4.csv`.
2. The ladder beyond k = 2, where the first-pass log already noted that the
   k-point NRTL fit begins to get stronger exactly where the ladder ends.
3. Whether to report the pass rate restricted to mixtures whose reference is
   well resolved, beside the pooled one. The per-mixture figures make the
   problem visible; no table splits on it yet.
