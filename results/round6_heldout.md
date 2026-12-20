
### grid-0.3 (125s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| graph | 0.374 | 0.010 | 0.59 | 0.385 | 5 | 126 | 0 |
| flip | 0.374 | 0.010 | 0.57 | 0.375 | 5 | 125 | 0 |

### grid-0.5 (134s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| graph | 0.370 | 0.010 | 0.57 | 0.373 | 5 | 127 | 0 |
| flip | 0.373 | 0.010 | 0.57 | 0.372 | 5 | 123 | 0 |

### grid-0.8 (142s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| graph | 0.362 | 0.010 | 0.55 | 0.354 | 5 | 127 | 0 |
| flip | 0.366 | 0.010 | 0.55 | 0.357 | 5 | 121 | 0 |

### robot-0.5 (6s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| graph | 0.753 | 0.012 | 0.89 | 0.764 | 0 | 31 | 0 |
| flip | 0.753 | 0.012 | 0.89 | 0.764 | 0 | 31 | 0 |

### paired gain over `graph` (exp. discounted success)

| agent | grid-0.3 | grid-0.5 | grid-0.8 | robot-0.5 | mean | verdict |
|---|---|---|---|---|---|---|
| graph | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | reference |
| flip | +0.001 ± 0.002 | +0.002 ± 0.002 | +0.004 ± 0.003 | +0.000 ± 0.000 | +0.002 ± 0.001 | no clear change |

| agent | score (mean exp. disc. success) |
|---|---|
| graph | 0.465 |
| flip | 0.467 |
