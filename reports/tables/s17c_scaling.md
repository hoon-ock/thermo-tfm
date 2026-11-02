# S1.7c — does model scale move the small-k crossover?

Gate G3's third criterion fails at the 368k-parameter toy scale. The research
plan prescribes *"increase toy size if needed"*, and judges Stage 1 on
**relative** gain rather than absolute accuracy. Both are tracked here.

All scales evaluated on `toy_real` with identical systems, tasks and task seeds;
only the architecture differs.

## Small-k summary (mean over k = 1, 2, 3)

| scale | params | thermo/nrtl_fit pooled | per system | general/thermo pooled | per system |
|---|---|---|---|---|---|
| 1x | 368,032 | 1.574 | 2.103 | 1.263 | 1.097 |

`thermo/nrtl_fit` **below 1** means the gate criterion is met. `general/thermo` **above 1** means the prior helps.

## Crossover k by scale

| scale | smallest k where thermo beats nrtl_fit |
|---|---|
| 1x | 10 |

## Per task

| scale   |   params | task             |   pooled_thermo |   pooled_general |   pooled_nrtl |   pooled_thermo_over_nrtl |   pooled_general_over_thermo |   persystem_thermo_over_nrtl |   persystem_general_over_thermo |   n_systems |
|:--------|---------:|:-----------------|----------------:|-----------------:|--------------:|--------------------------:|-----------------------------:|-----------------------------:|--------------------------------:|------------:|
| 1x      |   368032 | extrap_T         |          0.0916 |           0.1745 |        0.1101 |                    0.8318 |                       1.905  |                       0.7493 |                          1.4875 |          12 |
| 1x      |   368032 | extrap_x_50      |          0.0875 |           0.1067 |        0.0256 |                    3.422  |                       1.2191 |                       2.3246 |                          1.0587 |          12 |
| 1x      |   368032 | interpolation_50 |          0.0334 |           0.03   |        0.0368 |                    0.9083 |                       0.8968 |                       0.9215 |                          0.9724 |          12 |
| 1x      |   368032 | kshot_10_spread  |          0.0445 |           0.0625 |        0.0636 |                    0.7004 |                       1.4033 |                       0.7378 |                          1.4376 |          12 |
| 1x      |   368032 | kshot_1_spread   |          0.3921 |           0.4389 |        0.2639 |                    1.4859 |                       1.1193 |                       3.6925 |                          1.0116 |          12 |
| 1x      |   368032 | kshot_2_spread   |          0.2116 |           0.2214 |        0.1117 |                    1.895  |                       1.0462 |                       1.4724 |                          0.9965 |          12 |
| 1x      |   368032 | kshot_3_spread   |          0.0774 |           0.1255 |        0.0577 |                    1.3401 |                       1.6224 |                       1.1432 |                          1.2829 |          12 |
| 1x      |   368032 | kshot_5_spread   |          0.0567 |           0.0878 |        0.0491 |                    1.1552 |                       1.5472 |                       1.0366 |                          1.2919 |          12 |

