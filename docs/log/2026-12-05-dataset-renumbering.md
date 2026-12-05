# Dataset renumbering: D1 is binary VLE, D2 is infinite dilution

**Decision (user, 2026-12-05): full renumbering, every layer.** The dataset
numbers now run in the order the paper argues in, rather than the order the
loaders were written in.

| from | to | dataset | split name now |
|---|---|---|---|
| D2 | **D1** | NIST ThermoML, low-pressure binary VLE | `d1_thermoml` |
| D1 | **D2** | Brouwer 2021 / Winter 2022, infinite dilution | `d2_brouwer` |
| D3 | D3 | NIST ILThermo, ionic liquids | `d3_ilthermo` (untouched) |

**Read every dated log before this one with that table in hand.** The swap was
applied *in place* across `docs/log/`, so a 2026-11-04 entry that says "D1"
now means binary VLE even though it meant infinite dilution on the day it was
written. Nothing was re-measured and no number moved; only the names did. The
alternative — leaving the historical logs on the old numbering — would have
left `reports/` and `docs/` disagreeing about what `D1` is, which is the
failure this project's provenance rules exist to prevent.

**Order inside a document is not part of the swap.** A table in a dated log
whose columns run `D2 | D1 | D3` is the order it was written in, and it is
left that way: reordering it means moving every cell, and the record is the
record. Forward-looking documents — the plan, the data cards, the paper
sections, the README — were reordered to ascending, and every generated table
comes back ascending the next time its script runs.

## What moved

All of it, in one pass, so no layer is left pointing at the old numbering.
Each count below is a repository count with the command that reproduces it,
not a result.

- **Code and configs**: `src/thermotfm/datasets/d1_thermoml.py`,
  `d2_brouwer.py`, every `configs/eval/d{1,2}_*.yaml`, every `s*_d{1,2}*.yaml`,
  the sbatch dataset arrays, the tests.
- **Frozen splits**: `data/splits/d1_thermoml.parquet`,
  `data/splits/d2_brouwer.parquet` and their manifests; the process splits
  `process_d1.json` and `process_d1_reference.json`.
- **Saved results**: 206 run directories under `results/eval/` renamed, and
  the `split` column rewritten inside 332 parquet files
  (`ls results/eval | grep -cE 'd[12]'`). The rewrite changed nothing else:
  `s36_provenance.csv` records the same `n_bytes` and `n_rows` as before for
  every run, and only the SHA-256 moved.
- **Committed artifacts**: 70 renames over 480 tracked files
  (`git diff --name-status HEAD | grep -c '^R'`).

## Regeneration, and a correction to how it was first measured

**The first pass at this was wrong and the method is why.** Families were
compared row-by-row against their committed versions, which is meaningless
once the renumbering reorders the rows: `s34_accuracy.csv` appeared to move
`rmse_mean` by 2.06 when matched positionally and moves it by **2.8e-17** when
matched on `(split, task, method)`. Every "this family drifts" claim below is
now keyed.

Keyed, the picture is:

| family | script | reproduces? |
|---|---|---|
| `s36_*`, `parity/` | `report_learning_curves.py` | yes — row order only |
| `gibbs_duhem/` | `report_gibbs_duhem.py` | yes — byte-identical |
| `data/` | `data_overview.py` | yes — row order only |
| `s24*`, `s25*` | `archive/s24_report.py`, `s25_report.py` | yes — column order only |
| `s34_*` | `archive/s34_report.py` | yes — to 1e-16 |
| `balance/` | `report_balance.py` | no, and the committed table was the stale party |
| `demo/` | `report_consistency.py`, `report_shot_placement.py` | not re-run |
| `s36b_*` | `report_consistency.py` | not re-run |
| `s36c_*`, `pxy/` | `report_vle.py` | re-run, with two bugs fixed — see below |

**`balance/` moved, and towards the record rather than away from it.** Only
the `d2` and `d3` files changed; every `d1` file reproduced. The regenerated
`balance_pairing_{d2,d3}_spread.csv` give 14 / 19 / 23 systems per seed on D2
and 34 / 37 / 42 on D3, and `balance_crossover_d2_spread.csv` puts the k = 0
crossover at 100 context rows — which is exactly what
`docs/log/2026-11-15-s36n-context-size.md` has always said. The *committed*
tables said 5 / 11 / 13, 7 / 10 / 14 and 50 rows. So the figures and tables
under `balance/` had fallen behind the log that quotes them, and regenerating
them closed the gap.

**Two real bugs in `report_vle.py`, both uncovered by the renumbering only in
the sense that it made us re-run.**

1. **The rung was read back off the directory name.** `detail["k"] =
   detail["run"].map(run_k)` overwrote the rung each row was actually
   computed at, three lines after a comment saying the rung now comes from
   the curves themselves. While every multi-rung run was also
   one-directory-per-rung (`s36b_base_d1_k2_s0`) the two agreed. Once
   `d1_spread_n1000/curves.parquet` carried k = 0, 1, 2 and 5 in one
   directory, every rung of that run was relabelled k = 0 — which polluted
   the k = 0 pool the P-x-y demo ranks over, changed which mixtures it drew,
   and left its k = 2 and k = 5 cells with nothing to look up. **F1 printed
   "nan% in P".** With the rung carried from the curves, the demo returns to
   the published ranking and values: 1.590440 against a committed 1.590428,
   4.571138 against 4.571118.
2. **Two figures assumed one rung per family.** The context sweep refused
   outright once it saw four rungs; it now names the rung it holds fixed
   (`CONTEXT_K = 2`, the rung its published sidecar was drawn at and the one
   `report_balance.PRACTICE_K` holds). The decoupling figure's right panel
   plotted rungs its shared x axis had no position for; it now filters to the
   intersection, as its left panel already did.

Both were latent in the committed code. Neither is a consequence of the
renumbering, and neither would have been found without re-running.

## Figure revisions (user, 2026-12-05)

Requested after the renumbering and done in the same pass. Panel letters are
now one spelling everywhere, `(a)`, `(b)`, ..., from `figures.panel_tag`.

- **F1**: the three explanatory sentences and the two lane headers removed —
  they belong in the caption; the top lane tightened to take up the space
  they left.
- **F3**: the availability bar's name shortened to `ML` so the count fits
  inside the bar; letters `(a)`-`(g)`.
- **F4**: letters `(a)`-`(c)`.
- **F5**: **k = 1 only**, with a letter per row. The rungs above it moved to
  a new **S5**, which also picks up k = 5 the moment the process sweep is run
  at that rung — `configs/eval/process_s4.yaml` stops at k = 2, so k = 5 is
  not available and the figure draws k = 2 alone for now.
- **F6**: y label capitalised; panel height 3.9 -> 4.7 in.
- **S1**: a letter per row. **S2, S3**: letters per panel.
- **S4**: the `Spread placement, k = 1` title removed from the image and
  carried in the file name instead — `S4_design_by_system_spread_k1.png`.
- **x axis**: every k ladder now reads `Number of measurements, k`.

`paper/sections/06_supplement.tex` gained the S5 figure block and points at
S4's new file name. Three tests were updated for the F5/S5 split; the suite
is 984 passing.

**One thing to know about re-running the process figures**:
`report_process_viability.py` defaults to `--tag process_quick5`, a five-
mixture smoke subset. S4 and F6 are the Tier A set and need
`--tag process_tiera`; run bare, S4 silently comes back with 5 rows instead
of 33.

## Figure redesign, second round (user, 2026-12-05)

- **F1 is two bands, not three.** The table marks its blocks -- `Context`
  down the rows that are given, `New system / predict` on the row that is
  asked for -- and the three data panels and the five-box strip below them
  became **one pipeline**: the model's predicted `ln gamma` pair, the
  isobaric x-y curve those coefficients imply, the McCabe-Thiele
  construction, the column, the three outcomes. The first two stages are
  the real prediction for the median-ranked demonstration mixture at
  k = 5; the rest is the construction, drawn without numbers.
  `report_vle.py` now carries `ln_gamma1`/`ln_gamma2` in the P-x-y demo
  sidecar so that first stage is data rather than a sketch.
- **F5 and F6 are one figure.** The chain rows and the design ladder made
  one argument across two figures; F5 is now `(a, b)` the two chains at
  k = 1 and `(c)-(f)` the ladder. The main text is F1-F5. `fig:f6` is
  repointed, the two figure environments are merged, and the ladder's
  sidecar is `F5_design_ladder_data.csv`.
- **One type scale.** `figures.TYPE` is the single table every hand-set
  size names; the four module tables derive from it. Panel letters are
  `(a)`, `(b)`, ... everywhere, in the title's own weight -- F3 had some
  bold and some not.
- Shorter axis labels where they ran long: F3's `Fraction answered` and
  `Median MAE of ln gamma`, S2's `MAE of ln gamma, held out`,
  `Area test D [% of own area]` and `Residual MAE of ln gamma`, and the
  ladder's `Reflux error` / `Purity shortfall` / `Duty excess`. No em-dash
  in an axis label.

## Two things worth knowing for next time

- **`s22a` is now the D2 log and `s22b` the D1 log.** Step letters are
  chronological and were not renumbered: S2.2a built Brouwer first, and
  Brouwer is D2 now. The files are
  `docs/log/2026-11-03-s22a-d2.md` and `-s22b-d1.md`.
- **Two labels were nearly missed and are worth a note for any future
  renaming**: a D-token written straight after an escape, as `"\nD1 and D3
  are …"` in `archive/s24_report.py` and `"parity slope,\nD2 pair k=0"` in
  `archive/s25_report.py`, is preceded by the letter `n` as far as a
  word-boundary rule can see. Both were found by searching for `\\[ntr]D[12]`
  specifically and fixed. The same rule correctly left `D2O` (deuterium
  oxide), `[OD2]` (a SMARTS pattern), `d2PSdT2` (a second derivative),
  `10.1039/d2dd00142j` (a DOI) and `d123` (the all-three token) alone.

A pre-existing `NameError` in `archive/s24_report.py` — a `PAPER_TABLE_DIR`
that is never imported and never written to — was blocking
`s24_accuracy_vs_coverage.png` from redrawing at all. The vestigial line was
removed; nothing else in that function touches that directory.
