
### noise 0.3 (150 worlds, 150 calls/decision, 15s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.105 | 0.015 | 0.25 | 0.116 | 63 | 3 | 0 |
| beam | 0.262 | 0.014 | 0.50 | 0.294 | 35 | 110 | 264 |
| ranked | 0.306 | 0.012 | 0.57 | 0.342 | 16 | 106 | 201 |
| ranked+reassess | 0.305 | 0.012 | 0.56 | 0.321 | 13 | 116 | 225 |

ranked - beam: +0.045 ± 0.011

ranked+reassess - ranked: -0.002 ± 0.009

### noise 0.5 (150 worlds, 150 calls/decision, 22s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.054 | 0.016 | 0.09 | 0.044 | 75 | 3 | 0 |
| beam | 0.181 | 0.015 | 0.39 | 0.201 | 59 | 126 | 112 |
| ranked | 0.221 | 0.015 | 0.42 | 0.231 | 43 | 121 | 156 |
| ranked+reassess | 0.224 | 0.015 | 0.46 | 0.250 | 38 | 124 | 209 |

ranked - beam: +0.040 ± 0.016

ranked+reassess - ranked: +0.004 ± 0.014

### noise 0.8 (150 worlds, 150 calls/decision, 28s)

| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |
|---|---|---|---|---|---|---|---|
| oracle | 0.386 | 0.010 | 0.61 | 0.407 | 2 | 0 | 0 |
| greedy | 0.022 | 0.017 | 0.03 | 0.018 | 82 | 3 | 0 |
| beam | 0.100 | 0.014 | 0.26 | 0.129 | 90 | 136 | 42 |
| ranked | 0.148 | 0.016 | 0.32 | 0.170 | 64 | 132 | 99 |
| ranked+reassess | 0.146 | 0.016 | 0.30 | 0.165 | 69 | 135 | 111 |

ranked - beam: +0.048 ± 0.016

ranked+reassess - ranked: -0.002 ± 0.017
