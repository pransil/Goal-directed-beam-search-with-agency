# Goal-directed beam search with agency

A prototype search loop for planning under uncertainty. It keeps every candidate
path on one list ranked by **probability of success (PoS)**, continues only the
strongest few each round, and reassesses all of them periodically. Paths that
fall out of the top few stay on the list and can rise again when the paths ahead
of them lose ground.

> **Status:** early prototype. The ranked search, its toy world and the tests are
> in this repository. The planner and evaluator agents described below are
> planned work.

## Files

| File | Contents |
|---|---|
| `ranked_search.py` | The current prototype: the ranked-list search loop |
| `world.py` | The toy world it is tested on |
| `test_ranked_search.py` | Tests for the ranked search |
| `pruned_search.py` | The earlier prototype, superseded by `ranked_search.py` |
| `test_pruned_search.py` | Tests for the earlier prototype |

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
- **Periodic reassessment.** Every `reassess_every` rounds, all stored values are
  refreshed with current evidence and the list is re-sorted.
- **Physics filter.** Every candidate action passes a `feasible(state, action)`
  check before it joins the list, so every path on the list is physically
  possible. Rejected actions are counted.
- **Unknown information.** When a path's next step depends on something unknown,
  the system looks for an action that would reveal it (`info_actions`). If one
  exists, it becomes a candidate path. If none exists, the system records a
  question for the user.
- **Bounded store.** The list is capped at `store_max`; the lowest-PoS paths are
  dropped, as are paths below `min_pos`.

### Interface

`RankedSearch` takes the world as plain callables:

| Argument | Signature | Meaning |
|---|---|---|
| `outcomes` | `state -> iter[(action, prob, next_state, unknown_or_None)]` | Possible results of each action |
| `info_actions` | `(state, unknown) -> iter[(action, prob, next_state, None)]` | Actions that reveal an unknown |
| `is_goal` | `state -> bool` | Goal test |
| `value` | `state -> float` | Estimated success probability from `state` |
| `feasible` | `(state, action) -> bool` | Physics check |

Tuning parameters: `top_k` (3), `store_max` (40), `reassess_every` (3),
`budget` (60 rounds), `min_pos` (1e-6).

### Example

```python
from ranked_search import RankedSearch
from world import make_world

search = RankedSearch(**make_world(inspect_available=True), top_k=3, reassess_every=3)
best = search.run()
print(best.steps, best.pos)
print(search.questions)  # questions raised about unknowns that can't be revealed
```

The search itself needs only the Python standard library. To run the tests:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

### Toy world

`world.py` is a small test world: walk from 0 to 20 with steps of +1, +2 or +3,
each with its own success probability.

- The +1 action degrades partway through the run (a "shock").
- A bridge at position 10 has an unknown state (50/50 prior). Crossing a bridge
  that is out is impossible.
- An `inspect` action from positions 7–9 reveals the bridge state.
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
| `test_asks_user_when_no_info_action` | A question is raised when the unknown cannot be revealed. |

`test_pruned_search.py` has four more tests for the earlier prototype: it finds
the goal with and without reassessment, prunes paths, and respects its budget.

These tests check the mechanics. Because the toy world's values are exact,
reassessment does not change the chosen route, so they do not show that
reassessment improves results.

## Known issues

- The question about an unknown is recorded once per state where it matters, so
  it repeats (for example, once each for positions 7, 8 and 9). It should be
  asked once per unknown.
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
