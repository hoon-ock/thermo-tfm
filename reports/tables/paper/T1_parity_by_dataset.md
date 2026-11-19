# Parity slope and R-squared by dataset

Predicted ln gamma regressed on measured ln gamma, per (dataset, method, k). Cells are `slope / R2`.
Slope is how far the prediction moves when the truth moves; R-squared is how tightly it tracks. A slope
below 1 can mean narrow predictions or noisy ones, so the two are only meaningful together.

The clearest case is `nrtl_fit_target` on D2 at k = 2: slope 0.79 reads as a respectable fit, and R2 0.18 says the panel is almost all scatter.
Two parameters on two points. Slope alone would have passed it.

`--` is UNIFAC on D3, which declines every ionic liquid. `nrtl_fit_target` has no k = 0 row at all, because a fit to the target's own
points does not exist before there are any. Regenerate with `python experiments/report_learning_curves.py`.

## k = 0 (no measurement)

| method | what it is | D1 | D2 | D3 |
|---|---|---|---|---|
| `tabpfn` | released TFM | 0.98 / 0.97 | 0.69 / 0.71 | 0.95 / 0.95 |
| `tabicl` | released TFM | 0.97 / 0.94 | 0.70 / 0.71 | 0.95 / 0.94 |
| `causilo` | released TFM | 0.99 / 0.97 | 0.66 / 0.70 | 0.96 / 0.94 |
| `tabdpt` | released TFM | 0.97 / 0.97 | 0.71 / 0.72 | 0.92 / 0.93 |
| `tabicl_thermo` | ours: thermodynamic prior | 0.89 / 0.93 | 0.62 / 0.72 | 0.85 / 0.93 |
| `tabicl_general` | ours: matched control | 0.90 / 0.97 | 0.62 / 0.70 | 0.88 / 0.94 |
| `fb_three` | ours: toy TFM | 0.65 / 0.60 | 0.33 / 0.38 | 0.58 / 0.49 |
| `unifac` | practice | 0.62 / 0.59 | 0.93 / 0.85 | -- |
| `xgboost` | baseline | 0.65 / 0.83 | 0.28 / 0.46 | 0.71 / 0.84 |
| `constant` | baseline | 0.01 / 0.04 | 0.00 / 0.00 | -0.00 / 0.00 |

## k = 2 measurements of the target mixture

| method | what it is | D1 | D2 | D3 |
|---|---|---|---|---|
| `tabpfn` | released TFM | 0.98 / 0.99 | 0.91 / 0.91 | 0.99 / 0.98 |
| `tabicl` | released TFM | 0.97 / 0.99 | 0.90 / 0.92 | 0.98 / 0.98 |
| `causilo` | released TFM | 0.97 / 0.99 | 0.91 / 0.92 | 0.99 / 0.98 |
| `tabdpt` | released TFM | 0.97 / 0.99 | 0.90 / 0.90 | 0.98 / 0.97 |
| `tabicl_thermo` | ours: thermodynamic prior | 0.91 / 0.99 | 0.81 / 0.91 | 0.91 / 0.97 |
| `tabicl_general` | ours: matched control | 0.92 / 0.99 | 0.83 / 0.93 | 0.92 / 0.97 |
| `fb_three` | ours: toy TFM | 0.74 / 0.71 | 0.46 / 0.58 | 0.62 / 0.59 |
| `unifac` | practice | 0.61 / 0.59 | 0.93 / 0.87 | -- |
| `nrtl_fit_target` | practice | 0.96 / 0.98 | 0.79 / 0.18 | 0.97 / 0.98 |
| `xgboost` | baseline | 0.66 / 0.89 | 0.33 / 0.58 | 0.74 / 0.88 |
| `constant` | baseline | 0.01 / 0.07 | 0.00 / 0.00 | 0.00 / 0.00 |

## k = 5 measurements of the target mixture

| method | what it is | D1 | D2 | D3 |
|---|---|---|---|---|
| `tabpfn` | released TFM | 0.99 / 0.99 | 0.83 / 0.78 | 0.99 / 0.99 |
| `tabicl` | released TFM | 0.99 / 0.99 | 0.95 / 0.96 | 0.98 / 0.98 |
| `causilo` | released TFM | 0.99 / 0.99 | 0.98 / 0.96 | 0.98 / 0.98 |
| `tabdpt` | released TFM | 1.00 / 0.99 | 0.86 / 0.81 | 0.97 / 0.98 |
| `tabicl_thermo` | ours: thermodynamic prior | 0.93 / 0.99 | 0.92 / 0.96 | 0.91 / 0.98 |
| `tabicl_general` | ours: matched control | 0.95 / 0.99 | 0.88 / 0.95 | 0.92 / 0.98 |
| `fb_three` | ours: toy TFM | 0.78 / 0.77 | 0.51 / 0.66 | 0.64 / 0.67 |
| `unifac` | practice | 0.61 / 0.58 | 0.94 / 0.88 | -- |
| `nrtl_fit_target` | practice | 0.98 / 0.98 | 0.93 / 0.90 | 0.98 / 0.98 |
| `xgboost` | baseline | 0.70 / 0.92 | 0.36 / 0.66 | 0.75 / 0.90 |
| `constant` | baseline | 0.01 / 0.14 | 0.00 / 0.01 | 0.00 / 0.01 |
