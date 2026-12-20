# Realistic evaluator errors in the robot room

`python -m bench.real_errors` (`bench/real_errors.py`). Each evaluator is the
exact value function of a *believed* room: the same room rebuilt from 150
physics rollouts per situation with one thing wrong. The agent is GraphSearch
with the true transition model, so only the evaluator is wrong. 40 held-out
worlds (seeds 1000-1039) x 3 episodes, paired against the exact evaluator.

Error levels:

| error | levels | meaning |
|---|---|---|
| crate | ±0.5, ±1 | crate mass and friction ×e^level (−1: believes it ~2.7× lighter and slicker) |
| pits | 0.25, 0.5, 0.8 | every pit is that many metres off on the map (pits are 0.7 m wide) |
| drive | ±0.5, ±1 | believed heading noise ×e^level (−1: believes it drives 2.7× straighter than it does) |
| hidden | ±1, ±2 | prior that the hidden object is the blocking square, shifted in log-odds (−2: e.g. 89% → 52%) |
| trials | 5, 15, 40 | evaluator learnt from that many rollouts per situation instead of 150 |
| calib | ±0.7 | log-odds ×e^level (+0.7: overconfident, 0.8 → 0.94) |
| optimism | ±1 | log-odds +level (+1: 0.5 → 0.73, 0.8 → 0.92) |
| control | 0 | true room re-learnt from 150 different rollouts (sampling floor) |

Score is expected discounted success; "vs exact" is the paired difference from
the exact evaluator (which matches the oracle, 0.753, at every budget).


### 6 value calls per decision (28s)

| evaluator | score | real success | vs exact evaluator | gap to oracle |
|---|---|---|---|---|
| oracle | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| exact | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| control+0 | 0.753 | 0.89 | -0.000 ± 0.000 | 0.000 |
| crate-1 | 0.736 | 0.87 | -0.017 ± 0.009 | 0.017 |
| crate-0.5 | 0.723 | 0.86 | -0.031 ± 0.013 | 0.031 |
| crate+0.5 | 0.742 | 0.88 | -0.011 ± 0.007 | 0.011 |
| crate+1 | 0.752 | 0.90 | -0.001 ± 0.000 | 0.001 |
| pits+0.25 | 0.679 | 0.82 | -0.074 ± 0.018 | 0.074 |
| pits+0.5 | 0.626 | 0.74 | -0.128 ± 0.022 | 0.128 |
| pits+0.8 | 0.577 | 0.69 | -0.176 ± 0.028 | 0.176 |
| drive-1 | 0.568 | 0.65 | -0.186 ± 0.029 | 0.186 |
| drive-0.5 | 0.605 | 0.69 | -0.149 ± 0.027 | 0.149 |
| drive+0.5 | 0.748 | 0.88 | -0.006 ± 0.003 | 0.006 |
| drive+1 | 0.743 | 0.85 | -0.010 ± 0.003 | 0.010 |
| hidden-2 | 0.533 | 0.63 | -0.220 ± 0.030 | 0.220 |
| hidden-1 | 0.676 | 0.82 | -0.078 ± 0.019 | 0.078 |
| hidden+1 | 0.751 | 0.90 | -0.003 ± 0.001 | 0.003 |
| hidden+2 | 0.747 | 0.90 | -0.006 ± 0.002 | 0.006 |
| trials+5 | 0.566 | 0.64 | -0.187 ± 0.028 | 0.187 |
| trials+15 | 0.658 | 0.79 | -0.095 ± 0.022 | 0.095 |
| trials+40 | 0.708 | 0.86 | -0.046 ± 0.017 | 0.046 |
| calib-0.7 | 0.740 | 0.88 | -0.013 ± 0.005 | 0.013 |
| calib+0.7 | 0.197 | 0.23 | -0.556 ± 0.035 | 0.556 |
| optimism-1 | 0.752 | 0.88 | -0.001 ± 0.000 | 0.001 |
| optimism+1 | 0.301 | 0.34 | -0.452 ± 0.035 | 0.452 |

### 10 value calls per decision (25s)

| evaluator | score | real success | vs exact evaluator | gap to oracle |
|---|---|---|---|---|
| oracle | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| exact | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| control+0 | 0.753 | 0.89 | -0.000 ± 0.000 | 0.000 |
| crate-1 | 0.752 | 0.90 | -0.001 ± 0.001 | 0.001 |
| crate-0.5 | 0.753 | 0.91 | -0.001 ± 0.000 | 0.001 |
| crate+0.5 | 0.753 | 0.90 | -0.001 ± 0.000 | 0.001 |
| crate+1 | 0.753 | 0.90 | -0.001 ± 0.000 | 0.001 |
| pits+0.25 | 0.729 | 0.90 | -0.025 ± 0.010 | 0.025 |
| pits+0.5 | 0.707 | 0.88 | -0.046 ± 0.013 | 0.046 |
| pits+0.8 | 0.707 | 0.87 | -0.046 ± 0.012 | 0.046 |
| drive-1 | 0.701 | 0.84 | -0.053 ± 0.016 | 0.053 |
| drive-0.5 | 0.723 | 0.86 | -0.030 ± 0.011 | 0.030 |
| drive+0.5 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| drive+1 | 0.750 | 0.89 | -0.004 ± 0.001 | 0.004 |
| hidden-2 | 0.697 | 0.83 | -0.057 ± 0.016 | 0.057 |
| hidden-1 | 0.733 | 0.88 | -0.020 ± 0.008 | 0.020 |
| hidden+1 | 0.753 | 0.90 | -0.001 ± 0.000 | 0.001 |
| hidden+2 | 0.747 | 0.91 | -0.006 ± 0.002 | 0.006 |
| trials+5 | 0.681 | 0.81 | -0.072 ± 0.018 | 0.072 |
| trials+15 | 0.711 | 0.86 | -0.042 ± 0.015 | 0.042 |
| trials+40 | 0.752 | 0.90 | -0.001 ± 0.001 | 0.001 |
| calib-0.7 | 0.746 | 0.89 | -0.007 ± 0.004 | 0.007 |
| calib+0.7 | 0.550 | 0.66 | -0.204 ± 0.030 | 0.204 |
| optimism-1 | 0.753 | 0.88 | -0.000 ± 0.000 | 0.000 |
| optimism+1 | 0.530 | 0.68 | -0.223 ± 0.030 | 0.223 |

### 20 value calls per decision (31s)

| evaluator | score | real success | vs exact evaluator | gap to oracle |
|---|---|---|---|---|
| oracle | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| exact | 0.753 | 0.89 | +0.000 ± 0.000 | 0.000 |
| control+0 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| crate-1 | 0.752 | 0.90 | -0.001 ± 0.000 | 0.001 |
| crate-0.5 | 0.752 | 0.90 | -0.001 ± 0.000 | 0.001 |
| crate+0.5 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| crate+1 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| pits+0.25 | 0.743 | 0.92 | -0.011 ± 0.004 | 0.011 |
| pits+0.5 | 0.735 | 0.91 | -0.018 ± 0.005 | 0.018 |
| pits+0.8 | 0.724 | 0.89 | -0.029 ± 0.010 | 0.029 |
| drive-1 | 0.750 | 0.90 | -0.003 ± 0.001 | 0.003 |
| drive-0.5 | 0.751 | 0.89 | -0.002 ± 0.001 | 0.002 |
| drive+0.5 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| drive+1 | 0.750 | 0.89 | -0.004 ± 0.001 | 0.004 |
| hidden-2 | 0.753 | 0.89 | -0.000 ± 0.000 | 0.000 |
| hidden-1 | 0.752 | 0.90 | -0.001 ± 0.000 | 0.001 |
| hidden+1 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| hidden+2 | 0.753 | 0.90 | -0.000 ± 0.000 | 0.000 |
| trials+5 | 0.744 | 0.88 | -0.010 ± 0.003 | 0.010 |
| trials+15 | 0.751 | 0.89 | -0.002 ± 0.001 | 0.002 |
| trials+40 | 0.753 | 0.89 | -0.001 ± 0.000 | 0.001 |
| calib-0.7 | 0.752 | 0.89 | -0.001 ± 0.000 | 0.001 |
| calib+0.7 | 0.748 | 0.88 | -0.005 ± 0.001 | 0.005 |
| optimism-1 | 0.753 | 0.88 | -0.000 ± 0.000 | 0.000 |
| optimism+1 | 0.742 | 0.86 | -0.012 ± 0.005 | 0.012 |

## Failure mode

At 6 calls per decision, failures are mostly timeouts, not falls into pits
(oracle: 107 successes, 0 timeouts, 13 lost of 120; optimism +1: 41 / 68 / 11;
overconfident calib +0.7: 28 / 80 / 12; pits 0.5 m: 89 / 23 / 8; drive −1:
78 / 28 / 14; hidden −2: 76 / 34 / 10; 5 trials: 77 / 30 / 13). Traces of the
timed-out episodes show the robot going back and forth between two nodes
(e.g. 5 → 2 → 5 → 2 ...) until the 30-step limit.
