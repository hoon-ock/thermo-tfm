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
| 2x | 728,072 | 1.508 | 2.218 | 1.321 | 1.180 |
| 4x | 1,436,416 | 1.546 | 2.027 | 1.302 | 1.206 |

`thermo/nrtl_fit` **below 1** means the gate criterion is met. `general/thermo` **above 1** means the prior helps.

## Crossover k by scale

| scale | smallest k where thermo beats nrtl_fit |
|---|---|
| 1x | 10 |
| 2x | 10 |
| 4x | 10 |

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
| 2x      |   728072 | extrap_T         |          0.0802 |           0.1916 |        0.1101 |                    0.728  |                       2.3899 |                       0.7149 |                          1.5609 |          12 |
| 2x      |   728072 | extrap_x_50      |          0.0782 |           0.1165 |        0.0256 |                    3.0583 |                       1.4888 |                       2.13   |                          0.9992 |          12 |
| 2x      |   728072 | interpolation_50 |          0.0329 |           0.0296 |        0.0362 |                    0.9107 |                       0.897  |                       0.9002 |                          0.9493 |          12 |
| 2x      |   728072 | kshot_10_spread  |          0.0449 |           0.062  |        0.0682 |                    0.6579 |                       1.3803 |                       0.7465 |                          1.2966 |          12 |
| 2x      |   728072 | kshot_1_spread   |          0.3894 |           0.4476 |        0.325  |                    1.1981 |                       1.1495 |                       4.0163 |                          1.1119 |          12 |
| 2x      |   728072 | kshot_2_spread   |          0.2034 |           0.2147 |        0.1069 |                    1.9031 |                       1.0554 |                       1.5801 |                          1.0032 |          12 |
| 2x      |   728072 | kshot_3_spread   |          0.0716 |           0.1258 |        0.0503 |                    1.4219 |                       1.757  |                       1.0589 |                          1.4251 |          12 |
| 2x      |   728072 | kshot_5_spread   |          0.0534 |           0.0885 |        0.0487 |                    1.0968 |                       1.6587 |                       0.9731 |                          1.2086 |          12 |
| 4x      |  1436416 | extrap_T         |          0.1119 |           0.1711 |        0.1101 |                    1.0161 |                       1.5294 |                       0.8517 |                          1.4541 |          12 |
| 4x      |  1436416 | extrap_x_50      |          0.0974 |           0.1692 |        0.0256 |                    3.8059 |                       1.7381 |                       2.7236 |                          1.2184 |          12 |
| 4x      |  1436416 | interpolation_50 |          0.0354 |           0.03   |        0.0362 |                    0.9776 |                       0.8478 |                       0.9131 |                          0.9335 |          12 |
| 4x      |  1436416 | kshot_10_spread  |          0.0465 |           0.0635 |        0.0682 |                    0.6816 |                       1.3662 |                       0.751  |                          1.3022 |          12 |
| 4x      |  1436416 | kshot_1_spread   |          0.4083 |           0.4547 |        0.325  |                    1.2563 |                       1.1136 |                       3.4931 |                          1.1965 |          12 |
| 4x      |  1436416 | kshot_2_spread   |          0.2035 |           0.2202 |        0.1069 |                    1.9039 |                       1.0824 |                       1.5216 |                          1.0244 |          12 |
| 4x      |  1436416 | kshot_3_spread   |          0.0744 |           0.1274 |        0.0503 |                    1.4788 |                       1.7108 |                       1.0674 |                          1.3976 |          12 |
| 4x      |  1436416 | kshot_5_spread   |          0.0581 |           0.0866 |        0.0487 |                    1.193  |                       1.4919 |                       1.0918 |                          1.1281 |          12 |

