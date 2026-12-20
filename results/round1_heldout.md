
### grid-0.3 (7s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| ranked | 0.291 | 0.013 | 0.51 | 0.296 | 19 | 108 | 248 |
| counted | 0.360 | 0.010 | 0.57 | 0.365 | 8 | 46 | 330 |

### grid-0.5 (10s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| ranked | 0.206 | 0.015 | 0.40 | 0.215 | 43 | 123 | 159 |
| counted | 0.335 | 0.012 | 0.53 | 0.336 | 10 | 49 | 297 |

### grid-0.8 (13s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| ranked | 0.148 | 0.015 | 0.31 | 0.156 | 63 | 133 | 66 |
| counted | 0.299 | 0.014 | 0.51 | 0.313 | 15 | 53 | 320 |

### robot-0.5 (238s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| ranked | 0.509 | 0.030 | 0.57 | 0.496 | 0 | 31 | 0 |
| counted | 0.694 | 0.022 | 0.85 | 0.719 | 9 | 12 | 0 |

### paired gain over `ranked` (exp. discounted success)

| agent | grid-0.3 | grid-0.5 | grid-0.8 | robot-0.5 | mean | verdict |
|---|---|---|---|---|---|---|
| ranked | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | reference |
| counted | +0.069 ± 0.009 | +0.129 ± 0.014 | +0.150 ± 0.016 | +0.185 ± 0.031 | +0.133 ± 0.010 | improvement |

| agent | score (mean exp. disc. success) |
|---|---|
| ranked | 0.289 |
| counted | 0.422 |
