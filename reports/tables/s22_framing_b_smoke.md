# S2.2a — Framing B smoke test on D2

**Not a benchmark.** One dataset, one split type (unseen pair), a 2000-row context, 3 seeds, no consistency metrics (undefined on D2). It shows the interface works end-to-end, nothing more.

Regenerate: `python experiments/s22_framing_b_smoke.py` — see `experiments/s22_framing_b_smoke.py`.

| method | MAE | 90% coverage | mean log density | finite |
|---|---|---|---|---|
| `causilo` | 0.203 ± 0.038 | 0.898 ± 0.042 | 0.359 | yes |
| `tabpfn` | 0.208 ± 0.045 | 0.907 ± 0.053 | 0.318 | yes |
| `tabicl` | 0.223 ± 0.032 | 0.916 ± 0.036 | 0.219 | yes |
| `tabdpt` | 0.227 ± 0.033 | 0.900 ± 0.058 | 0.225 | yes |
| `gp` | 0.304 ± 0.052 | 0.891 ± 0.053 | -0.551 | yes |
| `xgboost` | 0.760 ± 0.135 | 0.958 ± 0.045 | -1.152 | yes |
| `constant` | 1.239 ± 0.224 | 0.973 ± 0.030 | -1.957 | yes |

The direction worth noting is that it **reverses Framing A**: given a real context the frozen TFMs beat the GP, where on `toy_real` with 1–10 context rows they lost to it. That is the context-size story from the S2.1 log appearing again, and it is the reason S2.4 has to sweep context size rather than fix it.

