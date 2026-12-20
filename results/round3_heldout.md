
### grid-0.3 (186s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted+backup | 0.367 | 0.009 | 0.56 | 0.368 | 5 | 47 | 258 |
| backup-select | 0.374 | 0.010 | 0.59 | 0.385 | 5 | 126 | 0 |

### grid-0.5 (210s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted+backup | 0.361 | 0.010 | 0.54 | 0.347 | 6 | 49 | 289 |
| backup-select | 0.370 | 0.010 | 0.57 | 0.373 | 5 | 127 | 0 |

### grid-0.8 (246s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted+backup | 0.351 | 0.010 | 0.56 | 0.357 | 5 | 54 | 256 |
| backup-select | 0.362 | 0.010 | 0.55 | 0.354 | 5 | 127 | 0 |

### robot-0.5 (35s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| counted+backup | 0.752 | 0.012 | 0.88 | 0.758 | 0 | 13 | 0 |
| backup-select | 0.753 | 0.012 | 0.89 | 0.764 | 0 | 31 | 0 |

### paired gain over `counted+backup` (exp. discounted success)

| agent | grid-0.3 | grid-0.5 | grid-0.8 | robot-0.5 | mean | verdict |
|---|---|---|---|---|---|---|
| counted+backup | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | reference |
| backup-select | +0.007 ± 0.002 | +0.010 ± 0.002 | +0.011 ± 0.004 | +0.001 ± 0.000 | +0.007 ± 0.001 | improvement |

| agent | score (mean exp. disc. success) |
|---|---|
| counted+backup | 0.458 |
| backup-select | 0.465 |
