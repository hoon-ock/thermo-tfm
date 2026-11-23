# Which of the 158 systems a practising engineer would recognise

Date: 2026-11-23. Branch `process-modeling`. Added in answer to the user's
question (2026-11-23) of whether all 158 designable systems need evaluating.

Artifacts: `reports/tables/process/tier_a_systems.csv`, `tier_a_coverage.csv`.
Code: `src/thermotfm/process/importance.py`, `experiments/select_tier_a.py`,
four tests in `tests/test_process.py`.

## 1. What this is

A **second axis, orthogonal to step 1's**. Step 1 selected on data quality —
isobaric, wide span, stable reference, NRTL describes it — which is what keeps
it honest but says nothing about whether anyone separates these mixtures. This
asks the other question, from the separations literature rather than from this
project's data, and the answer is a catalogue of **33 of the 158** (20.9%),
every entry carrying a citation for *why* it matters.

It is fixed in code before step 4 runs, the same discipline as step 1's
thresholds, and it reads no method's score. All 33 are designable by both
constructions.

| category | systems | azeotropic | stages |
|---|---|---|---|
| azeotropes forcing a non-standard process | 9 | 9 | 8–26 |
| extractive distillation, mixture + solvent | 6 | 2 | 12–22 |
| reaction-coupled (esterification, carbonates) | 5 | 3 | 10–40 |
| glycols and glycol ethers | 4 | 0 | 10–35 |
| close-boiling, energy-intensive | 3 | 0 | 32–44 |
| benchmark / control | 2 | 0 | 16–19 |
| fuel oxygenates | 2 | 0 | 9 |
| olefin–paraffin | 1 | 0 | 63 |
| aqueous | 1 | 1 | 12 |

## 2. The ones worth naming

- **styrene + ethylbenzene** (32 stages at 5 kPa). The canonical
  energy-intensive distillation: relative volatility 1.3–1.4, and this one
  column is **75–80% of the energy in styrene production**.
  Two more styrene/mixed-xylene pairs sit beside it, both at 5 kPa and both
  harder (37 and 44 stages).
- **1-hexene + hexane** (63 stages, `R_min` 10.75). Olefin–paraffin separation,
  named by the US DOE as an energy-reduction priority, and this is the exact
  pair the extractive-distillation literature uses as its representative
  olefin/paraffin. It is also the hardest column in the whole set.
- **dimethyl carbonate + methanol** (azeotropic). DMC is a battery-electrolyte
  solvent and forms a minimum-boiling azeotrope with the methanol it is made
  from; industry separates it by pressure-swing or extractive distillation.
- **methyl acetate + methanol** (azeotropic). The separation that made reactive
  distillation an industrial technology.
- **cyclohexene + morpholine** *and* **cyclohexane + morpholine**. The
  cyclohexene/cyclohexane split feeds the nylon chain and is done by extractive
  distillation with an amide solvent — and D2 happens to carry **both halves
  against the same solvent**, which is what a solvent screening actually
  consumes.
- **thiophene + toluene** and **1-propanethiol + toluene**. Fuel
  desulfurisation: the two sulfur classes that survive hydrotreating, in the
  aromatic matrix they sit in.
- **m-xylene + 2-methyl-1-butanol** and **2-methyl-1-butanol + p-xylene**.
  Xylene isomers cannot be separated by ordinary distillation; extractive
  distillation with an alcohol is the route, and these are the two
  isomer-plus-alcohol pairs.
- **the three glycol pairs** at 10 kPa (MEG/1,3-BDO, MPG/MEG, 1,2-BDO/MPG).
  The mixed-diol stream from sugar and syngas routes; there is a patent family
  on it precisely because fractional distillation struggles.
- **water + 2-methoxyethanol** — the **only** water-containing mixture in the
  designable set. Water is the component every correlation handles worst, and
  D2's other aqueous systems were lost at selection (ethanol–water to the
  azeotrope-stability criterion, methanol–water to the NRTL criterion), so this
  single system carries the entire aqueous case.
- **benzene + toluene** and **acetone + ethanol** as controls: well-measured,
  no azeotrope in range, nothing exotic.

## 3. The bias, stated rather than buried

**This is a curated list, so it is not a random sample, and the bias runs one
way.** Separations get written about *because* they are hard — close boiling,
azeotropic, energy-intensive. A method comparison restricted to these 33 will
therefore show **larger** differences between methods than one on a random
sample of D2, because the easy columns are exactly the ones nobody publishes.

The stage counts show it: the 33 span 8–63 stages against the full set's 6–99,
but 15 of 33 are azeotropic (45%) against 43 of 165 in the evaluable set (26%).

So any aggregate claim has to name the set it was measured on. The safe
construction is to keep the headline statistics on the full evaluable set and
use these 33 for the case studies and the figures, which is the recommendation
in §4.

## 4. Recommendation on what step 4 runs

The memo's step 4 ladder is k ∈ {0, 1, 2} × 3 placements × 3 seeds × 5 shot
draws × 4 method paths, which is roughly 90 configurations per system per
learner. On 158 systems with the Tier 1 learners that is a large run; on 33 it
is about a fifth of it.

- **Recommended — tiered.** Full ladder plus the step-5 MESH check on the 33;
  a reduced ladder (k ∈ {0, 2}, spread placement only) on the remaining 125.
  The aggregate claim still rests on all 158, with no selection bias, while the
  expensive part runs only where the paper needs a named system. Roughly a
  third of the full cost.
- **Cheapest — Tier A only.** About a fifth of the full cost, but the aggregate
  claim narrows to "33 industrially named separations" and inherits the bias in
  §3. Defensible if stated; it is not the same claim.
- **Full.** Everything on 158. Only worth it if the per-system spread turns out
  to matter more than expected.

**This is the user's decision** and it is not made here.

## 5. Not done

- The decision in §4.
- No method has been run on any of these systems; the catalogue is a selection,
  not a result.
- Four entries are cited to patents rather than papers, because for those the
  separation is industrial practice rather than a research topic and that is
  where the practice is written down.
