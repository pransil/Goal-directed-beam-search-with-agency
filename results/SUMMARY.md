# Overnight results: benchmark, sim-world and six improvement rounds

## What was built

- **Benchmark harness** (`bench/`). Agents act closed-loop. At every real step
  they plan from the current state with a budget of **150 value-estimate calls**,
  take one action in the real world, observe the result and plan again.
  - Values come from `NoisyValue`: the exact value plus a per-state bias, which
    shrinks near the robot, plus sample noise, which repeated calls average out.
  - The score is expected discounted success: V\*(start) minus the oracle's
    decision regrets, discounted along the episode. This is unbiased and has
    much lower variance than counting real successes. Real success is reported
    too, and the two agree.
  - All agents are paired on the same worlds and the same random numbers.
- **Grid worlds** (`bench/gridworld.py`). Random 8x8 grids with hazards, doors
  whose state is unknown, and a `look` action. An exact belief-MDP oracle gives
  the Bayes-optimal benchmark.
- **pymunk mobile-robot world** (`bench/robotworld.py`). A 12x8 m room with:
  - a pushable crate that can jam in the north gap;
  - a hidden square (blocks the gap) or circle (gets pushed through) in the
    south gap, which the robot learns about by looking or by bumping into it;
  - pits beside some routes;
  - a force-limited drive with heading noise.

  The planning model comes from physics rollouts. Every real step is a new
  rollout.
- **Combined score** (`bench/evaluate.py`). The mean over grid noise 0.3, 0.5
  and 0.8 and robot noise 0.5. A change counts as an improvement when its
  paired gain is more than 2 SE and no benchmark gets worse by more than 2 SE.
  Each winner was then re-checked on held-out worlds (seeds 1000 and up).

## Score progression (held-out worlds, mean expected discounted success)

| Round | Change adopted | Score | Gain (paired) |
|---|---|---|---|
| 0 | `ranked`, the PR 1 search (beam 0.263, greedy 0.163) | 0.289 | – |
| 1 | Cache one estimate per state, prune transpositions, stop when a goal path is on top | 0.422 | +0.133 ± 0.010 |
| 2 | Choose the action by expectimax backup over the explored graph | 0.458 | +0.036 ± 0.005 |
| 3 | Use the backup to choose what to expand (open tips of the backed-up plan) | 0.465 | +0.007 ± 0.001 |
| 4 | none (pessimism, targeted re-estimation, soft backup) | – | ≈ 0 |
| 5 | none in score; rewrote the winner as `graph_search.py` (same decisions, ~3x less CPU) | 0.465 | 0 |
| 6 | none (value-of-information tip choice +0.002, n.s.; MCTS, MaxUCT and RTDP tie or lose) | – | ≈ 0 |

The oracle scores about 0.47 on these benchmarks, so the final design is within
about 0.01 of optimal at this budget. Rounds 4–6 gave no improvement, so the
run stopped there. Details of every proposal are in `results/rounds_log.md`.

## The design that won: `GraphSearch` (`graph_search.py`)

1. Keep a graph keyed by state, with one cached estimate per state. The goal is
   worth 1 and a dead state 0, both exactly.
2. Run expectimax value iteration over the expanded states, using the model's
   exact probabilities. Trust the estimator **only at the frontier**.
3. Expand the open tip of the greedy backed-up plan that has the largest
   reach × value. When that plan is closed, widen to the other root actions'
   plans, then to the whole graph.
4. Act on argmax Q at the root.

## Lessons

- **Trust the evaluator only at the leaves and back up through the model.**
  Blending interior estimates back in cost −0.13 (30% weight) to −0.23.
  Monte-Carlo mean backups (UCT) cost −0.07.
- **Re-estimating does not help when the estimator's error is a bias.**
  Averaging removes only sample noise. With exact leaf values on the same
  explored graph the regret would be zero; with infinite resampling it would
  not improve. The remaining error is per-state bias in the estimates.
- **Reassessment as designed in PR 1 gave no gain here.** Its useful parts
  survived in another form: the backup re-scores every explored state each
  time something new is learned.
- **Values carried between decisions must be pessimistic.** A raw backed-up
  maximum is optimistic and pulls the robot back to where it was, which
  increases dithering.
- **Selection rules matter far less than the backup rule.** Three different
  selection families end up at the same score.
- **Exact bounds** (open tips counted as 0 and as 1) save 15–45% of value
  calls at the same score. That matters if each call is an LLM evaluator call.

## What this means for the planner/evaluator agents

- The evaluator's errors on particular situations (bias) are what limit
  results, not its randomness.
- Effort is better spent on a less biased evaluator than on calling it more
  often. Examples: several independent views of a situation, or calibration
  against outcomes.
- Use the evaluator at the frontier and back up through the model's
  probabilities.

## Caveats

- These are toy worlds with a synthetic estimator. The robot world's
  decisions turned out to be easy: the budget rarely binds there.
- Gains from round 3 onward are small, about 1–2% of success.
