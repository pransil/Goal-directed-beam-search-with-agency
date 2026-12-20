
### grid-0.3 (15s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.105 | 0.015 | 0.25 | 0.116 | 63 | 3 | 0 |
| beam | 0.262 | 0.014 | 0.50 | 0.294 | 38 | 110 | 296 |
| ranked | 0.306 | 0.012 | 0.57 | 0.342 | 20 | 106 | 312 |
| ranked+reassess | 0.305 | 0.012 | 0.56 | 0.321 | 16 | 115 | 313 |

### grid-0.5 (22s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.054 | 0.016 | 0.09 | 0.044 | 75 | 3 | 0 |
| beam | 0.181 | 0.015 | 0.39 | 0.201 | 61 | 125 | 172 |
| ranked | 0.221 | 0.015 | 0.42 | 0.231 | 47 | 120 | 238 |
| ranked+reassess | 0.224 | 0.015 | 0.46 | 0.250 | 42 | 124 | 291 |

### grid-0.8 (28s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.022 | 0.017 | 0.03 | 0.018 | 82 | 3 | 0 |
| beam | 0.100 | 0.014 | 0.26 | 0.129 | 91 | 136 | 76 |
| ranked | 0.148 | 0.016 | 0.32 | 0.170 | 66 | 131 | 182 |
| ranked+reassess | 0.146 | 0.016 | 0.30 | 0.165 | 71 | 134 | 174 |

### robot-0.5 (7s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.718 | 0.017 | 0.81 | 0.697 | 0 | 0 | 0 |
| greedy | 0.471 | 0.034 | 0.57 | 0.463 | 37 | 3 | 0 |
| beam | 0.511 | 0.032 | 0.56 | 0.484 | 11 | 46 | 0 |
| ranked | 0.535 | 0.030 | 0.58 | 0.509 | 4 | 39 | 0 |
| ranked+reassess | 0.525 | 0.031 | 0.57 | 0.494 | 5 | 48 | 0 |

### paired gain over `ranked` (exp. discounted success)

| agent | grid-0.3 | grid-0.5 | grid-0.8 | robot-0.5 | mean | verdict |
|---|---|---|---|---|---|---|
| oracle | +0.080 ± 0.009 | +0.166 ± 0.013 | +0.238 ± 0.015 | +0.183 ± 0.025 | +0.167 ± 0.008 | improvement |
| greedy | -0.201 ± 0.017 | -0.167 ± 0.020 | -0.126 ± 0.022 | -0.064 ± 0.030 | -0.140 ± 0.011 | worse |
| beam | -0.045 ± 0.011 | -0.040 ± 0.016 | -0.048 ± 0.016 | -0.024 ± 0.010 | -0.039 ± 0.007 | worse |
| ranked | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | reference |
| ranked+reassess | -0.002 ± 0.009 | +0.004 ± 0.014 | -0.002 ± 0.017 | -0.010 ± 0.006 | -0.003 ± 0.006 | no clear change |

| agent | score (mean exp. disc. success) |
|---|---|
| oracle | 0.469 |
| greedy | 0.163 |
| beam | 0.263 |
| ranked | 0.303 |
| ranked+reassess | 0.300 |
