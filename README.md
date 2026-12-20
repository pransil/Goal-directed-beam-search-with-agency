# Goal-directed beam search with agency

A prototype search loop for planning under uncertainty. It keeps every candidate
path on one list ranked by **probability of success (PoS)**, continues only the
strongest few each round, and reassesses all of them periodically. Paths that
fall out of the top few stay on the list and can rise again when the paths ahead
of them lose ground.

> **Status:** early prototype. The ranked search, its toy world and the tests are
> in this repository. The planner and evaluator agents described below are
> planned work.
>
> **Benchmark results:** a closed-loop benchmark (grid worlds plus a pymunk
> mobile-robot world, with a noisy value estimator) and six rounds of design
> changes are summarised in [`results/SUMMARY.md`](results/SUMMARY.md). The best
> design found is `graph_search.py`: one cached estimate per state, expectimax
> backup over the explored graph, and expansion of the open tips of the
> backed-up plan. It scores 0.465 against 0.289 for `ranked_search.py` (the
> oracle scores about 0.47).

## Files

| File | Contents |
|---|---|
| `ranked_search.py` | The current prototype: the ranked-list search loop |
| `world.py` | The toy world it is tested on |
| `test_ranked_search.py` | Tests for the ranked search |
| `barrier.py` | Example world: an item hidden behind a visual barrier |
| `test_barrier.py` | Tests for the barrier example |
| `pruned_search.py` | The earlier prototype, superseded by `ranked_search.py` |
| `test_pruned_search.py` | Tests for the earlier prototype |
| `graph_search.py` | The best design found by the benchmark rounds (`GraphSearch`) |
| `counted_search.py`, `backup_search.py`, `select_search.py` | The round 1–3 steps that led to it, built on `ranked_search.py` |
| `bench/` | Benchmark: grid worlds, pymunk robot world, noisy estimator, agents, harness, `evaluate.py` |
| `experiments/` | Round 6 ideas not adopted: decision-flip tip choice, exact-bounds stopping |
| `results/` | `SUMMARY.md`, `rounds_log.md` and the evaluation tables of each round |
| `test_*.py` | Tests for all of the above (`pytest`) |

## The idea

The goal is a system that is goal-directed and runs something like a pruned tree
search: several potential paths are chosen by probability of success, followed,
and reassessed periodically. In the literature this is closest to best-first
beam search over agent actions with a value estimate per node. What sets this
design apart from a standard tree search is that live and dormant paths are
**re-scored** periodically, not just scored once when they are created.

## How the prototype works

- **One ranked list.** Every candidate path sits on one list sorted by
  `PoS = weight × value`. Each round, only the top `top_k` paths are expanded.
  The rest stay on the list as dormant paths and can be promoted later.
- **Value from the current state.** `value` estimates the probability that the
  goal is still reachable from the path's current state. It is deliberately
  *not* the product of probabilities along the whole path, which would penalise
  steps already taken whenever conditions change. (This was the flaw in the
  first prototype.)
- **Scenario weighting.** An action with uncertain outcomes creates one child
  path per outcome. Its `weight` is the probability of that branch history, so
  unlikely scenarios sink down the list instead of being followed.
- **Random outcomes are scored by the whole action.** Ranking outcome by outcome
  would under-rank an action whose result is spread over many outcomes. For
  example, an action that lands in one of 10 places, each followed by 95%
  success, would give every child PoS 0.1 × 0.95 = 0.095 and lose to a 40%
  alternative. So when an action has several random outcomes (outcomes with no
  unknown attached), the search:
  1. follows the **likeliest** outcome, scored by the action's expected PoS,
     Σ P(outcome) × value(outcome). It carries the whole action's probability
     and a factor E[value] / value(chosen), which is below 1 when the outcomes
     not followed are worse;
  2. keeps the other outcomes on the list as ordinary dormant paths, which can
     rise if the chosen one loses ground;
  3. records the choice in `search.collapses` with the outcomes' PoS spread
     (probability-weighted standard deviation), and rechecks it with current
     values at a later reassessment: after `recheck_low_spread` reassessments if
     the spread is below `spread_threshold` (the randomness hardly affects PoS),
     or after `recheck_high_spread` if not. A recheck updates the factor for
     every path that relies on the choice.
- **Periodic reassessment.** Every `reassess_every` rounds, all stored values are
  refreshed with current evidence and the list is re-sorted.
- **Physics filter.** Every candidate action passes a `feasible(state, action)`
  check before it joins the list, so every path on the list is physically
  possible. Rejected actions are counted.
- **Unknown information.** When a path's next step depends on something unknown,
  the system looks for an action that would reveal it (`info_actions`). Such an
  action is proposed as a candidate path only if it is worth its cost: the
  path's expected PoS after taking it (each thing it might learn, times the PoS
  of the best plan once that is known, less `info_cost`) must beat the best way
  to continue without it, a guess included, by at least `min_info_gain`. Each
  assessment is logged in `search.info_assessments`. If no such action exists,
  or none is worth it, the system does not ask the user; it continues as best
  it can:
  - If the likeliest value of the unknown is at least `guess_threshold`
    probable, it makes a **guess**: a new path continues from the same state with
    the unknown assumed to have that value (an `("assume", unknown, value)`
    step). Its PoS is multiplied by `guess_penalty(confidence)`, which by default
    is the confidence itself, so a 95% guess costs 5% of PoS and a 60% guess
    costs 40%.
  - Chance branches that the world tags with a value of the unknown
    (`(unknown, value)` in place of the unknown's name) are tracked the same
    way, so they can be revised later too.
  - If no value is likely enough, there is no guess and the chance branches
    carry on.
- **Tracked guesses.** Each guess is recorded once per unknown and value in
  `search.guesses`, shared by every path that relies on it, with its confidence
  history. At every reassessment its confidence is re-read from `belief`, and the
  PoS of every path relying on it is recomputed. A guess whose confidence
  reaches 1 is confirmed and carries no penalty; one that falls to 0 is refuted,
  and the paths relying on it drop off the list. The returned path lists the
  guesses its plan rests on in `path.guesses`.
- **Stopping.** A path that reaches the goal is returned once it ranks first on
  the list, so a better plan that is still being worked on is not cut short by
  a worse one that happens to finish first.
- **Bounded store.** The list is capped at `store_max`; the lowest-PoS paths are
  dropped, as are paths below `min_pos`.

### Interface

`RankedSearch` takes the world as plain callables:

| Argument | Signature | Meaning |
|---|---|---|
| `outcomes` | `state -> iter[(action, prob, next_state, unknown_or_None)]` | Possible results of each action. The last field may be `(unknown, value)` for a branch that assumes that value. |
| `info_actions` | `(state, unknown) -> iter[(action, prob, next_state, None)]` | Actions that reveal an unknown |
| `is_goal` | `state -> bool` | Goal test |
| `value` | `state -> float` | Estimated success probability from `state` |
| `feasible` | `(state, action) -> bool` | Physics check |
| `info_cost` (optional) | `(state, action) -> float` | Fraction of PoS lost by taking an information action (time, risk); 0 by default |
| `belief` (optional) | `unknown -> {value: prob}` | Current evidence about an unknown; enables guesses |
| `assume` (optional) | `(state, unknown, value) -> state` | The state with the unknown taken to have that value |

Tuning parameters: `top_k` (3), `store_max` (40), `reassess_every` (3),
`budget` (60 rounds), `min_pos` (1e-6), `guess_threshold` (0.8),
`guess_penalty` (`confidence -> confidence`), `spread_threshold` (0.05),
`recheck_low_spread` (3 reassessments), `recheck_high_spread` (1),
`min_info_gain` (0).

### Example

```python
from ranked_search import RankedSearch
from world import make_world

search = RankedSearch(**make_world(inspect_available=False, bridge_prior_ok=0.9),
                      top_k=3, reassess_every=3)
best = search.run()
print(best.steps, best.pos, best.guesses)  # guesses the plan relies on
for (unknown, value), g in search.guesses.items():
    print(unknown, value, g.status, g.history)  # confidence at each reassessment
```

### Example: an item behind a visual barrier

Unknown information is often just something that cannot be seen yet. In
`barrier.py`, the agent must pick up an item and deliver it, but the item is
behind a barrier. It is a square (95%) or a circle (5%), and picking it up
needs the matching grip, which works 90% of the time.

- **If the agent knows how to get around the barrier**, walking around to look
  is proposed only if what it reveals is worth more than the walk costs.
  Looking and then using the right grip gives 90% × (1 − cost). Guessing
  "square" without looking gives 95% × 90% = 85.5%. At a 2% cost, looking gives
  88.2% and is chosen. At a 10% cost it gives 81%, so the agent skips it and
  guesses "square".
- **If it does not know how to get around the barrier**, it guesses the likelier
  shape, square, and plans on it. The plan's PoS carries a 5% penalty, the
  chance the guess is wrong. The guess is tracked and reassessed like any
  other, so if `belief` later reported a circle, every path that relied on
  "square" would drop off the list. (In this example `belief` does not change.)
- If the shape were a coin flip (50/50), a blind grip would succeed only 45% of
  the time, so looking is worth it even at a 10% cost (81%).

```python
from ranked_search import RankedSearch
from barrier import make_barrier_world

for kw in (dict(look_cost=0.02), dict(look_cost=0.10), dict(can_look=False)):
    search = RankedSearch(**make_barrier_world(p_square=0.95, **kw))
    best = search.run()
    print(kw, best.steps, round(best.pos, 3), best.guesses)
# {'look_cost': 0.02} ('look_around', 'grip_square', 'deliver') 0.882 ()
# {'look_cost': 0.1} ('grip_square', 'deliver') 0.855 (('shape', 'square'),)
# {'can_look': False} ('grip_square', 'deliver') 0.855 (('shape', 'square'),)
```

The search itself needs only the Python standard library. The benchmark's robot
world needs `pymunk` (`pip install pymunk`). To run the benchmark:
`python -m bench.evaluate` (about 10 minutes; robot models are cached in `.cache/`).
To run the tests:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

### Toy world

`world.py` is a small test world: walk from 0 to 20 with steps of +1, +2 or +3,
each with its own success probability.

- The +1 action degrades partway through the run (a "shock").
- A bridge at position 10 has an unknown state (prior `bridge_prior_ok`, 50/50
  by default). Crossing a bridge that is out is impossible.
- `belief` reports the prior until round `reveal_at` (if set), then the true
  state `bridge_truth` with certainty. This lets the tests confirm or refute a
  guess partway through a run.
- An `inspect` action from positions 7–9 reveals the bridge state. Its gain is
  0, because knowing the bridge state changes nothing the agent could do (an
  out bridge cannot be crossed in any case). It is still proposed, since
  `min_info_gain` is 0 and it costs nothing.
- A +3 jump from position 8 is forbidden by the physics stub.
- `value` is exact dynamic programming over the world's known probabilities.

## Tests

`test_ranked_search.py`:

| Test | Checks |
|---|---|
| `test_reaches_goal` | The search reaches the goal. |
| `test_only_top_k_expanded_each_round` | No more than `top_k` paths are expanded per round. |
| `test_dormant_paths_can_reenter` | A dormant path is later promoted into the top list. |
| `test_physics_blocks_forbidden_action` | The physically impossible action is never taken. |
| `test_unknown_uses_info_action_when_available` | An information-gathering action is considered when one exists. |
| `test_guesses_instead_of_asking_when_no_info_action` | With no way to reveal the unknown, a likely guess is made and tracked; the user is not asked. |
| `test_no_guess_when_unknown_is_not_likely_enough` | Below `guess_threshold` there is no guess, and the search still continues. |
| `test_guess_penalty_is_small_when_guess_is_likely` | A guessed path's PoS is weight × confidence × value. |
| `test_reassessment_confirms_guess` | Reassessment raises a guess's confidence to 1 when evidence confirms it, removing the penalty. |
| `test_refuted_guess_removes_paths_that_rely_on_it` | When evidence refutes a guess, paths that relied on it leave the list. |
| `test_outcome_fanout_does_not_hide_the_better_action` | The 10-outcome, 95% action beats the 40% action, and the other outcomes stay dormant. |
| `test_collapse_scores_chosen_outcome_by_whole_action` | The likeliest outcome is followed with the action's expected PoS; a high spread means an early recheck. |
| `test_low_spread_choice_is_rechecked_later` | Outcomes with equal PoS give no penalty and a late recheck. |
| `test_recheck_revises_choice_when_outcomes_change` | When an outcome not followed turns bad, the recheck lowers the PoS and brings the next recheck forward. |

`test_barrier.py`:

| Test | Checks |
|---|---|
| `test_looks_when_gain_outweighs_cost` | At a 2% cost the agent walks around the barrier, and its plan rests on no guess. |
| `test_guesses_square_when_looking_costs_too_much` | At a 10% cost it skips looking and guesses "square", with a 5% penalty. |
| `test_guesses_square_when_there_is_no_way_to_look` | With no way around the barrier, it guesses "square" and tracks the guess. |
| `test_looks_even_at_high_cost_when_shape_is_a_coin_flip` | At 50/50, looking is worth a 10% cost. |

`test_pruned_search.py` has four more tests for the earlier prototype: it finds
the goal with and without reassessment, prunes paths, and respects its budget.

These tests check the mechanics. Because the toy world's values are exact,
reassessment does not change the chosen route, so they do not show that
reassessment improves results.

## Known issues

- A low-spread choice of outcome is not rechecked until `recheck_low_spread`
  reassessments later, so a change in an outcome not being followed can go
  unnoticed until then.
- The chosen outcome carries the action's whole probability while the other
  outcomes stay on the list with their own, so the list as a whole counts that
  probability more than once. This affects ranking only, not the PoS reported
  for the chosen path.
- Guesses are only reassessed at reassessment rounds, so a path can be expanded
  on a guess that has already been refuted until the next one.
- Values are exact in the toy world. A noisy or learned estimator is needed to
  test whether reassessment helps.
- Between reassessments, stored values go stale by design. Triggering a
  reassessment on new evidence would reduce this.

## Planned: planner and evaluator agents

At each reassessment, every probable path gets an agent that proposes an action
plan expected to significantly raise (or lower) that path's PoS:

1. For each path in the top few, a **planner** receives the path's state,
   history and current PoS, and proposes a plan with a predicted change in PoS.
2. An independent **evaluator** scores each proposal. Only the evaluator's score
   decides whether a plan runs, because planners tend to overrate their own
   plans.
3. Plans whose evaluated change clears a significance threshold are dry-run in
   the simulator, then executed.
4. The path is reassessed with fresh evidence to check whether the predicted
   change happened. A path whose PoS drops may fall out of the top few, and may
   return later if other paths decline.

Design points to handle:

- **Conflicting plans.** Paths can share state, so plans are checked against
  each other or run in a fixed order.
- **Cost.** One planner per path per reassessment multiplies calls; a beam limit
  on planners and a per-reassessment budget keep it bounded.
- **Calibration.** If predicted gains keep missing observed changes, the planner
  and evaluator need recalibrating. Estimator quality matters more than the
  search algorithm, because pruning a good branch on a biased estimate is
  effectively permanent.
- **Environment.** Plans run in simulation for now, with the physics engine
  guaranteeing that every path on the list is physically possible.

## Related work

- [Tree search for language model agents](https://arxiv.org/abs/2407.01476) (2024):
  best-first search over agent states guided by a value function.
- [Budget-aware value trees](https://arxiv.org/abs/2603.12634) (2026): moves
  from broad exploration to deep exploitation as the budget runs down.
- [ToolTree](https://arxiv.org/abs/2603.12740) (2026): MCTS-inspired tool
  planning that prunes before and after expansion.
- [PAC-MCTS](https://arxiv.org/abs/2604.14345) (2026): bias-aware pruning with
  adaptive confidence bounds.
