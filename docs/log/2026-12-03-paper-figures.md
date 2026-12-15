# 2026-12-03 — the paper figure set, rebuilt to the skeleton

Not a numbered step. `docs/PAPER_SKELETON.md` grew a design half on 2026-12-02
and its figure plan went from seven figures to eight, in two halves; main
message (b) then moved to the supplement the next day, which made it seven
main-text figures and one supplementary. The tree under
`reports/figures/paper/` still held the old seven, which were a different set
under the same names — `F1` was the Gibbs–Duhem mechanism panel and is now the
schematic, `F6` was accuracy against interval width and is now the design
ladder. A reader assembling the manuscript from that directory would have
collected the wrong pictures under the right numbers, which is the one failure
mode a numbered tree creates.

## What is in the set

Ten figures, built by `experiments/paper_figures.py`, listed with their
section, claim, owning script and SHA-256 in
`reports/tables/paper/figure_manifest.csv`. **Six are main text and four are
the supplement's.** F1–F4 are the property half, F5–F7 the design half, and
the manifest carries both splits as columns so a figure cannot sit in the set
without saying where it goes and which argument it serves.

| | file | built |
|---|---|---|
| F1 | `F1_context_schematic.png` | drawn here: schematic strip + three panels on one mixture |
| F2 | `F2_shrinkage_parity.png` | promoted from `parity/parity_d1_spread.png` |
| F3 | `F3_practice_and_context.png` | drawn here from `s36_unavailable.csv`, `s36_learning_curve.csv`, `balance/balance_trajectory_*` |
| F4 | `F4_vle_k_ladder.png` | promoted from `pxy/pxy_vle_d1_k.png` |
| F5 | `F5_process_chain.png` | drawn by `report_process_chain.py` |
| F6 | `F6_design_ladder.png` | drawn by `report_process_viability.py` |
| S1 | `S1_gibbs_duhem_demo.png` | promoted from `gibbs_duhem/gibbs_duhem_demo_d1_spread.png` |
| S2 | `S2_area_test_floor.png` | promoted from `gibbs_duhem/gibbs_duhem_fit_d1_spread.png` |
| S3 | `S3_pretraining_control.png` | promoted from `s36_variant_contrast.png` |
| S4 | `S4_design_by_system.png` | promoted from `process/process_systems_spread_k1.png` |

### Why there is a supplement at all

**Main message (b) is argued there, not in the main text** (user,
2026-12-03). The claim stays in the message — sufficiency is what every other
result rests on, since none of them used a domain prior — but the controlled
comparison behind it moves: one architecture and one recipe cannot carry a
main-text result, and a matched pretraining control is a methods argument
rather than a chemical-engineering one. So the skeleton's R4 became **S-A**
and its figure **S1**, which settles the skeleton's open item 5.

More followed, for different reasons, all on 2026-12-03 and all the user's:

- **The context trajectory displaced the area test**, which went to the
  supplement under a new **S-B**. R4 itself stays in the main text — it is
  the conceded trade in the main message and it has numbers of its own in
  `gibbs_duhem_*` — and only the picture moved. The trajectory is the
  successor to the retired `s24_accuracy_vs_coverage.png`: the same claim,
  that coverage ranks nothing and width is what separates the methods, with
  the context axis the old figure did not have.
- **The trajectory then merged into F3**, so one figure answers the three
  questions asked of a method that reads data at prediction time: can it
  answer at all, what do target measurements buy, what does more context
  buy. Its lower row draws only methods whose interval is their own —
  UNIFAC's is a hand-set sigma and the k-point fit's a residual plug-in,
  and Stage 1's correction (plan §1, 2026-11-06) is that comparing an
  intrinsic interval with an attached one measures the attachment. The
  filter is the data's own `uncertainty_source` column.
- **The supplement gained the Gibbs–Duhem demonstration as S2**, before the
  area test, which became S3. Shown first, counted second.
- **F5 stopped being a montage.** It was two copies of the per-mixture chain
  figure stacked — ten panels, two legends, a page and a half of height,
  with the works/fails comparison running down the long axis. It is now six
  panels read left to right, and the three outcome strips are one axis in
  units of the reference design's own resolution, which is what let four
  panels go. `report_process_chain.py` grew a `collect()` so the paper
  figure reads the same inputs by the same route as the per-mixture ones.
- **F1 gained the demonstration it was missing.** The schematic is now a
  strip over three panels on one mixture: what is measured, what the model
  predicts from a handful of it, and the x–y curve a column is stepped off.
  The ln γ and P–x–y demonstration families rank different mixtures and
  share none, so the P–x–y family carries all three panels — it is the only
  one with a pressure and a vapour composition, and without those the
  process panel cannot be drawn at all.
- **The per-mixture design ladder went to the supplement as S4**, so the
  design half's main text is the chain and the aggregate ladder, and the
  distribution behind the ladder is S-C.
- **The supplement is ordered by the body, not by the main message.** The
  pretraining control was S1 while the Main message block counted as its
  first mention; R5 reaches the coupling before anything reaches the
  control, so the order is demonstration, count, control, per-mixture.
- **Dataset names in figures are the datasets.** `D2`/`D1`/`D3` stay in the
  prose, the tables and the file names; a panel is headed *Ionic liquids*.
  The names live once, in `thermotfm.reports.figures.dataset_label`, and
  `report_learning_curves.py` and `report_balance.py` read them from there.
  `s36_variant_contrast.png` was re-rendered from its committed tables to
  pick them up.

Taking a figure out of the middle of a sequence means the four after it move
down one, and a main text numbered F1, F2, F4 is not a thing a journal
accepts. The renumber is therefore part of the same decision, and
`test_the_main_text_is_numbered_without_a_gap` is what stops the hole from
coming back. Half II's result sections renumbered with it: R5–R8 are now
R4–R7.

**The order is first mention, not topic** (user, 2026-12-03). R2 reaches the
VLE ladder and R3 the parity grid, so the ladder is F2 and the grid F3 even
though the grid is the earlier result — a reader meeting the figures in order
meets them in the order the argument needs them. The supplement is not
reordered with them, because S1 is first named where main message (b) hands
its argument to the supplement, ahead of R4's reference to S2.

**Six of the ten are copies.** The picture a step already drew is the
picture the paper wants, and re-rendering it here would mean a second
implementation of the same plot that can disagree with the first. The manifest
records both hashes and `tests/test_paper_figures.py` fails if they part.

### F3, the one figure that leaves D1

Every other main-text figure is `d1_thermoml`, and half II's 33 mixtures are
a D1 subset, so without F3 the whole main text would be one dataset and
message (a)'s *"on chemistries where practice returns nothing"* would have no
picture at all. The counts it draws were in a committed table and in nothing
else (`s36_unavailable.csv`):

| | UNIFAC serves / declines | k-point NRTL fit at k = 0 |
|---|---|---|
| D2 | 45 / 6 | serves 0 of 51 |
| D1 | 132 / 8 | serves 0 of 140 |
| **D3** | **0 / 104, at every rung** | serves 0 of 104 |

The denominators are **distinct systems over the three seeds**, which is what
`refusals_table` counts with `nunique`; the ladder's own `n_systems` is the
per-seed mean and is the smaller number (about 38 on D3). The two answer
different questions — how many systems exist to be answered, and how many
each run scored — and the panel's title says which it is.

Two existing figures already put D1–D3 on one axis
(`s36_learning_curves.png` and
`balance/balance_practice_d123_kcontext_spread.png`), and both show the D3
result as a **line that is not drawn**. A reader takes that for an omission.
Counting it is the difference between a gap and a result.

**Four are rendered rather than promoted, and each needed a reason.**

- **F3** reads two committed tables rather than the prediction sweep, so it
  builds from a bare checkout. Its bars carry their own names instead of a
  legend: three series over three datasets is nine bars, every one of which
  reaches either 1.00 or zero, so a legend has nowhere to sit that is not
  over the data or over the dataset ticks.
- **F1** is a schematic and the only figure in the set with no data behind it.
  Everything it asserts is a statement about how a method works — UNIFAC reads
  a structure and not a measurement, a two-parameter correlation needs more
  points than it has parameters, a frozen model reads a table — and none of it
  is a number.
- **F5** is `works_styrene_ethylbenzene_spread_k1.png` above
  `fails_dimethyl-carbonate_isopropanol_spread_k1.png`, both at k = 1, which is
  the rung R6's claim is made on. The `fails` panel is the skeleton's named
  case: +211% on minimum reflux with the duty and the distillate still landing
  where the reference's do. Composed rather than redrawn because
  `report_process_chain.py` reads prediction files and MESH profiles that are
  not committed. Each panel keeps its own hash in the manifest, and a new test
  fails if one is re-rendered without re-composing — otherwise the composite
  would be the one member of the set that could go stale unnoticed.
- **F6** is the spread row of `process_viability.png` and nothing else. The
  step's own figure carries all three shot placements because the step's
  question is whether placement decides the result; R6 makes one claim about
  one placement and states the other two beside it. Redrawing is where a value
  can be invented, so the figure writes
  `reports/tables/paper/F6_design_ladder_data.csv` and a test checks every
  plotted point back against `process_viability_process_tiera.csv`.

## Two figures left the set rather than being deleted

Neither is in the skeleton's plan, and both were being written into the paper
tree by their owning scripts, where they would have collided with the new
numbering.

- the Gibbs–Duhem mechanism panel → `reports/figures/s36b_gibbs_duhem_mechanism.png`,
  with its three sidecars renamed `reports/tables/s36b_mechanism_*.csv`
- accuracy against interval width → `reports/figures/s24_accuracy_vs_coverage.png`,
  sidecar `reports/tables/s24_accuracy_vs_coverage.csv`

`report_consistency.py` and `experiments/archive/s24_report.py` now write to
those paths, so re-running either does not put an unnumbered file back into the
paper tree. Their guards in `tests/test_paper_figures.py` are unchanged and
still run; only the paths they read moved.

## Type size and compound names (user, 2026-12-03)

**Type raised by about a quarter everywhere.** A figure in a two-column
journal prints at roughly half the width it is drawn at, so type that is
comfortable on a screen is marginal on the page. `figures.FONT_SIZES` is the
one place the default lives; the three scripts that override it upward for
their own figures (`report_process_viability`, `report_process_chain`, and
`figures.DEMO_TYPE`) were raised by the same factor. The ceiling is set by
the busiest panel rather than the roomiest: past this the six-entry legends
wrap and the method labels on a category axis collide. Several labels had to
be shortened rather than shrunk — F3's upper row carries one x label on its
middle panel instead of three, its zero bars say "NRTL fit, k = 0" instead of
"NRTL fit (k points)", and F5's mixture titles took a second line.

**Compound names are capitalised the way a journal sets them**, by
`figures.compound_label` / `mixture_label`: `Styrene + Ethylbenzene`, and
`m-Xylene`, `tert-Butyl methyl ether`, `1,2-Propanediol` — the locant keeps
its case and the parent takes the capital, which is the convention and the
only version that survives being read aloud. Applied in
`report_process_chain`, `report_process_viability`, `report_vle`,
`report_consistency`, `report_gibbs_duhem` and the paper collector.

### What could not be re-rendered here, and why it matters

**`report_learning_curves.py`, `report_vle.py` and `report_gibbs_duhem.py`
were run locally and their committed tables came back different**, so the run
was reverted. `gibbs_duhem_accuracy.csv` moved in the fourth digit
(Causilo's area test at k = 0, 31.9185 → 31.9215), `T1_parity_by_dataset.csv`
lost rows, and `s36c_per_system.csv` gained 51,352. The local
`results/eval` and `results/process` are **not the set the committed tables
were built from**, and the scripts' partial-run guards do not catch that —
they refuse a missing cell, not a different one. This is the failure the
repository has been bitten by before, and it is worth a guard of its own.

The consequence for this step: **F2 and S1 still carry the old type**, and
S1 the old lower-case names. Both need a cluster run of their owning script
— the code change is in, so the next run picks it up. Everything else was
re-rendered either by `paper_figures.py` or from committed tables alone
(`variant_contrast_figure`, `fit_figure`, `systems_figure` all take frames),
and `git status` on `reports/tables/` is the check that nothing else moved.

## One method set across the property half (user's question, 2026-12-03)

F4 drew XGBoost and F2/F3 did not. Fixed by adding it to both rather than
dropping it from F4, because **XGBoost is the control that makes the claim
mean something**: it is the only method in the comparison that reads exactly
the same table as the TFMs and is not pretrained. Without it the main
message can be answered with "of course — you gave it the data"; with it,
two models get the same rows and the gap is the pretraining. It costs F3's
lower-left panel some room, because XGBoost's intervals are wide enough to
compress the TFM paths into the corner.

F3's availability bar is now "Any learned method" rather than "Any TFM" —
XGBoost declines nothing either.

**The mirror-image gap is still open**: F4 has no `nrtl_fit_target`. That is
a data gap rather than a drawing choice — `pxy_vle_d1_k_ladder.csv` has no
rows for it — so putting current practice's fitted half on the VLE ladder
needs `report_vle.py` to compute it. It is listed in the skeleton's open
items as the NRTL-fit pressure/y₁/α baseline, which is the same thing.

> **Wrong, and corrected on 2026-12-07.** It was a drawing choice. The rows
> exist in `s36c_bubble_point.csv` under `d1_spread_n1000`, computed on the
> same 40/40/36 systems and three seeds as everything else on the ladder;
> `report_vle.DRAWN` dropped them before `pxy_vle_d1_k_ladder.csv` was
> written, so the absence of rows *there* was the symptom and not the
> cause. "No rows in the output table" was read as "nothing was computed"
> without checking the input. Nothing had to be recomputed —
> `nrtl_fit_target` went into `DRAWN` and the figure redrew.
> `docs/log/2026-12-07-f4-nrtl-baseline.md`

## Checks

- No committed table changed: the only modification under `reports/tables/`
  is `paper/figure_manifest.csv`, which this script owns.
- `experiments/paper_figures.py` deletes anything in the paper tree that is not
  in the planned set before it writes, so the directory cannot accumulate a
  second generation of figures under stale names again.
- Full suite: 972 passed, 2 skipped. The new guards are — the two-halves
  split, the gapless main-text numbering, the supplement holding (b)'s
  control and nothing in the main text duplicating it, the composed-panel
  hashes, `drawn_by` naming a script that exists, the two on F6's sidecar,
  the consistency grid existing exactly once and in the supplement, and F4
  being the trajectory with a sidecar behind it, the first-mention order of
  the figures that moved, F3's bars and ladder points against the two tables
  they come from, and the D3 availability claim itself — if UNIFAC ever
  serves an ionic liquid, F3 is making a point the data no longer supports
  and the suite says so.

## Open

Item 5 of the skeleton's §Open-before-drafting list is now settled and item 8
is addressed by F3; the rest are untouched. The results sections renumbered
twice with the figures and are now R1–R5 (property) and R6–R8 (design); the
property half was reordered so the figures are met in the order the argument
needs them. One thing the open list does not yet carry: **the figure set has no table of the property half's
headline numbers.** T1–T4 exist, but R2's crossover per dataset is quoted from
`balance_crossover_*.csv` and is not in `reports/tables/paper/`.
