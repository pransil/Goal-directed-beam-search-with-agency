
### grid-0.3 (5s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted | 0.360 | 0.010 | 0.57 | 0.365 | 5 | 46 | 261 |
| counted+backup | 0.367 | 0.009 | 0.56 | 0.368 | 4 | 47 | 227 |

### grid-0.5 (6s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted | 0.335 | 0.012 | 0.53 | 0.336 | 7 | 50 | 227 |
| counted+backup | 0.361 | 0.010 | 0.54 | 0.347 | 3 | 50 | 209 |

### grid-0.8 (7s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted | 0.299 | 0.014 | 0.51 | 0.313 | 11 | 53 | 213 |
| counted+backup | 0.351 | 0.010 | 0.56 | 0.357 | 4 | 55 | 226 |

### robot-0.5 (70s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted | 0.694 | 0.022 | 0.85 | 0.719 | 9 | 12 | 0 |
| counted+backup | 0.752 | 0.012 | 0.88 | 0.758 | 0 | 13 | 0 |

### paired gain over `counted` (exp. discounted success)

| agent | grid-0.3 | grid-0.5 | grid-0.8 | robot-0.5 | mean | verdict |
|---|---|---|---|---|---|---|
| counted | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | reference |
| counted+backup | +0.006 ± 0.002 | +0.026 ± 0.006 | +0.053 ± 0.010 | +0.058 ± 0.015 | +0.036 ± 0.005 | improvement |

| agent | score (mean exp. disc. success) |
|---|---|
| counted | 0.422 |
| counted+backup | 0.458 |
