# S1.7b — Is a parametric GE model simply correct for these systems?

Fits each excess-Gibbs-energy model to every system's **entire** dataset,
jointly on `ln γ1` and `ln γ2`, and compares the residual against the
measurement scatter estimated in S1.5.

`ratio = rmse_full / sigma_noise`. **≈1 means the residual *is* the measurement
noise — the model is correct and nothing can do better.**

## The answer

Of the 9 systems with a usable scatter estimate, **5 are described by a 4-parameter NRTL to within 1.5× the measurement scatter** (median ratio 1.43).

## Per system

| system | GE/RT | σ_noise | NRTL-4 rmse | **ratio** | NRTL-2 ratio | k=3 thermo | k=3 nrtl_fit |
|---|---|---|---|---|---|---|---|
| `2-methylbutan-2-ol-2-methyl-1-propanol` | -0.015 | 0.0057 | 0.0194 | **3.41** | 4.89 | 0.0237 | 0.0208 |
| `acetone-methanol` | +0.155 | 0.0172 | 0.1373 | **7.99** | 10.54 | 0.0743 | 0.0959 |
| `benzene-toluene` ⚠️ | -0.004 | 0.0118 | 0.0205 | **1.74** | 2.13 | 0.0104 | 0.0099 |
| `cyclohexane-cyclohexene` ⚠️ | +0.006 | 0.0124 | 0.0122 | **0.98** | 0.98 | 0.0064 | 0.0064 |
| `cyclohexane-ethanol` ⚠️ | +0.277 | 0.3593 | 0.1632 | **0.45** | 0.49 | 0.1721 | 0.1123 |
| `ethanol-2,2,4-trimethylpentane` | +0.349 | 0.0212 | 0.1234 | **5.82** | 6.36 | 0.0781 | 0.0402 |
| `ethanol-water` | +0.169 | 0.0694 | 0.0989 | **1.43** | 1.46 | 0.1003 | 0.0631 |
| `ethyl acetate-ethanol` | +0.134 | 0.0261 | 0.0246 | **0.94** | 1.34 | 0.0350 | 0.0305 |
| `hex-1-ene-hexane` | +0.007 | — | 0.0171 | **—** | — | 0.0091 | 0.0100 |
| `methanol-2-ethoxyethan-1-ol` | -0.018 | — | 0.0439 | **—** | — | 0.0263 | 0.0244 |
| `propan-2-ol-water` | +0.226 | 0.0729 | 0.0592 | **0.81** | 0.89 | 0.1572 | 0.0618 |
| `tetrahydrofuran-1-chloropropane` | -0.022 | — | 0.0468 | **—** | — | 0.0729 | 0.0536 |

⚠️ marks systems with SNR < 15, where scatter is comparable to signal and the ratio is weak evidence either way.

## By model

| model | params | median ratio | systems within 1.5× scatter |
|---|---|---|---|
| `nrtl_2param` | 2 | 1.46 | 5/9 |
| `nrtl_4param` | 4 | 1.43 | 5/9 |
| `uniquac_2param` | 2 | 1.64 | 4/9 |
| `wilson_2param` | 2 | 1.64 | 4/9 |

**`nrtl_2param` versus `nrtl_4param`** separates two questions. The 4-parameter form answers *is NRTL the right model class*; the 2-parameter constant-τ form answers *is what three points can determine adequate*. The gap between them is the part of the k=3 error that is missing temperature dependence rather than a wrong functional form.

**One identity worth knowing**: with `r = q = 1` UNIQUAC's residual term is exactly Wilson with swapped parameters. UNIQUAC is a distinct model here only because these are real molecules with real sizes; `sizes_resolved` records it.

