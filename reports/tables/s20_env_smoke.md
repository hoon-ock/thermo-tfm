# S2.0 — Tier 1 TFM environment smoke test

`macOS-26.6.2-arm64-arm-64bit` · Python 3.11.18

**Environment check, not a result.** The `mae` column only shows the model
ran; nothing here belongs in a results table.

## Does each model give a predictive distribution?

| model | version | call that returns quantiles | shape |
|---|---|---|---|
| `causilo` | 1.0.3 | `predict(X, output_type="quantiles", quantiles=[...])` | (60, 3) |
| `tabdpt` | 1.3.1 | `predict(X, output_type="full") -> distribution_quantiles(pred, [...])` | (60, 3) |
| `tabicl` | 2.2.0 | `predict(X, output_type="quantiles", alphas=[...])` | (60, 3) |
| `tabpfn` | 9.2.0 | `predict(X, output_type="quantiles", quantiles=[...])` | (60, 3) |

## Per cell

| model | device | probe | rows (ctx/qry) × feat | fit s | predict s | peak RSS MB | 90% cov | status |
|---|---|---|---|---|---|---|---|---|
| `tabpfn` | cpu | framing_a | 140/60 × 2 | 1.44 | 2.5 | 2400 | 0.933 | ok |
| `tabpfn` | cpu | framing_b | 714/306 × 30 | 0.16 | 18.04 | 4128 | 0.922 | ok |
| `tabpfn` | mps | framing_a | 140/60 × 2 | 0.38 | 2.88 | 2108 | 0.933 | ok |
| `tabpfn` | mps | framing_b | 714/306 × 30 | 0.43 | 7.21 | 2108 | 0.922 | ok |
| `tabicl` | cpu | framing_a | 140/60 × 2 | 0.16 | 0.36 | 605 | 0.883 | ok |
| `tabicl` | cpu | framing_b | 714/306 × 30 | 0.23 | 7.36 | 1795 | 0.931 | ok |
| `tabicl` | mps | framing_a | 140/60 × 2 | 0.26 | 0.51 | 733 | 0.883 | ok |
| `tabicl` | mps | framing_b | 714/306 × 30 | 0.31 | 5.2 | 725 | 0.931 | ok |
| `causilo` | cpu | framing_a | 140/60 × 2 | 0.07 | 0.97 | 705 | 0.917 | ok |
| `causilo` | cpu | framing_b | 714/306 × 30 | 0.12 | 6.08 | 1937 | 0.918 | ok |
| `causilo` | mps | framing_a | 140/60 × 2 | 0.19 | 0.79 | 520 | 0.917 | ok |
| `causilo` | mps | framing_b | 714/306 × 30 | 0.28 | 2.43 | 573 | 0.918 | ok |
| `tabdpt` | cpu | framing_a | 140/60 × 2 | 0.0 | 0.59 | 851 | 0.833 | ok |
| `tabdpt` | cpu | framing_b | 714/306 × 30 | 0.0 | 2.41 | 850 | 0.788 | ok |
| `tabdpt` | mps | framing_a | 140/60 × 2 | 0.0 | 0.58 | 856 | 0.833 | ok |
| `tabdpt` | mps | framing_b | 714/306 × 30 | 0.0 | 1.3 | 856 | 0.788 | ok |
