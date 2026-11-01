# S1.5 — toy-real split from ThermoML

**1308 points across 12 binary systems**, assembled from 64 joined VLE datasets out of 11,923 archive files (97 unparseable).

Regenerate with `python experiments/s15_build_toy_real.py --report-only`.

## Per-system coverage


| system                                 | family                       |   n_points |   n_publications | x1        | T_K     | P_kPa   |   GE_RT |   largest_isothermal_group | SNR   |
|:---------------------------------------|:-----------------------------|-----------:|-----------------:|:----------|:--------|:--------|--------:|---------------------------:|:------|
| 2-methylbutan-2-ol-2-methyl-1-propanol | weak negative deviation      |         76 |                1 | 0.00–0.97 | 297–379 | 2–95    |  -0.015 |                          8 | 59    |
| acetone-methanol                       | moderate positive, azeotrope |        169 |                8 | 0.01–0.97 | 313–337 | 100–101 |   0.155 |                         59 | 78    |
| benzene-toluene                        | near-ideal                   |         62 |                5 | 0.04–0.96 | 354–382 | 101–101 |  -0.004 |                          5 | 9     |
| cyclohexane-cyclohexene                | near-ideal                   |         81 |                2 | 0.00–1.00 | 318–356 | 30–101  |   0.006 |                         17 | 8     |
| cyclohexane-ethanol                    | strong positive, azeotrope   |        103 |                4 | 0.00–0.99 | 315–355 | 36–150  |   0.277 |                         13 | 11    |
| ethanol-2,2,4-trimethylpentane         | strong positive, azeotrope   |         81 |                4 | 0.02–1.00 | 344–363 | 101–101 |   0.349 |                         32 | 105   |
| ethanol-water                          | moderate positive, azeotrope |        260 |               14 | 0.00–0.98 | 307–373 | 8–159   |   0.169 |                         30 | 33    |
| ethyl acetate-ethanol                  | moderate positive, azeotrope |        118 |                6 | 0.01–0.98 | 323–351 | 30–113  |   0.134 |                         27 | 42    |
| hex-1-ene-hexane                       | near-ideal                   |         63 |                1 | 0.01–0.97 | 303–342 | 30–101  |   0.007 |                          5 | —     |
| methanol-2-ethoxyethan-1-ol            | weak negative deviation      |         52 |                1 | 0.02–0.99 | 328–400 | 67–93   |  -0.018 |                          3 | —     |
| propan-2-ol-water                      | strong positive, azeotrope   |        184 |               12 | 0.00–0.99 | 353–371 | 100–101 |   0.226 |                         64 | 40    |
| tetrahydrofuran-1-chloropropane        | weak negative deviation      |         59 |                2 | 0.04–0.96 | 296–338 | 22–101  |  -0.022 |                         14 | —     |

`SNR` is the span of `ln γ1` over the measurement scatter, estimated from near-duplicate compositions **within a temperature group**. Conditioning on temperature matters: pooling across isotherms reports acetone–methanol's scatter as 0.176 against a true 0.017.

**3 systems have SNR below 15** (`benzene-toluene`, `cyclohexane-cyclohexene`, `cyclohexane-ethanol`). Their S1.6 errors will be dominated by measurement scatter rather than model quality, so a model that looks worse there may simply be declining to fit noise.

- `benzene-toluene`, `cyclohexane-cyclohexene`: low SNR because the **signal is small** — these are near-ideal systems where `ln γ` is close to zero by definition. Unavoidable.
- `cyclohexane-ethanol`: low SNR because the **scatter is large** (0.36 in `ln γ`), not because the signal is weak — `cyclohexane-ethanol` has the widest `ln γ1` span in the split (4.0). The scatter concentrates near infinite dilution, where `ln γ` is largest and hardest to measure.

3 systems have too few same-temperature neighbouring pairs to estimate scatter at all (`hex-1-ene-hexane`, `methanol-2-ethoxyethan-1-ol`, `tetrahydrofuran-1-chloropropane`).

## Consistency of the measured curves — a noise floor, not a target

Computed on the 41 isothermal groups of at least 8 points.

| metric | analytic curves (S1.2) | measured, median | measured, p90 |
|---|---|---|---|
| `pure_limit_max` | 0.0002 | 0.100 | 1.372 |
| `gd_residual_norm` | 0.0000 | 3.587 | 34.167 |
| `gd_integral_mismatch_norm` | 0.0000 | 0.388 | 2.028 |
| `roughness_norm` | 2.01 | 856.098 | 22296.962 |
| `slope_oscillation` | 1.000 | 2.226 | 4.230 |

Finite differences amplify experimental scatter; the points are irregularly spaced and pooled across publications with differing systematic offsets; and an isobaric series moves `T` with composition, breaking the constant-`T` premise of Gibbs–Duhem. **A model predicting on a smooth dense grid will beat the measurements it was conditioned on, which proves nothing.** S1.6 compares model against model on the dense grid, exactly as S1.4 did.

Only 41 such groups exist across all 12 systems, and 3 systems yield none, because isobaric data moves `T` with `x` by construction.

## Figures

- `s15_toy_real_curves.png` — measured `ln γ` per system, coloured by temperature.
- `s15_toy_real_coverage.png` — composition coverage, non-ideality spread, and isothermal grouping.

See `docs/data_cards/toy_real.md` for provenance, exclusions and the leakage check.
