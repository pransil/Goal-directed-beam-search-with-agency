"""Toy world for ranked_search.

Walk from 0 to GOAL with steps of +1, +2, +3.
- Step success probabilities; the +1 action degrades at round SHOCK_AT.
- A bridge at BRIDGE has an unknown state (prior 50/50). Crossing it when the
  state is unknown is a chance branch. Crossing a bridge that is out is physically
  impossible.
- Physics stub: a +3 jump from position 8 is physically impossible.
- Optional inspect action (from positions 7..9) reveals the bridge state.
"""
from functools import partial

GOAL = 20
BRIDGE = 10
SHOCK_AT = 10
FORBIDDEN = {(8, 3)}


def make_world(inspect_available: bool = True):
    clock = {"round": 0}

    def step_p(a):
        if a == 1:
            return 0.9 if clock["round"] < SHOCK_AT else 0.2
        return {2: 0.6, 3: 0.3}[a]

    def outcomes(state):
        x, b = state
        if x >= GOAL:
            return
        for a in (1, 2, 3):
            p = step_p(a)
            crosses = x < BRIDGE <= x + a
            if crosses and b is None:
                yield a, p * 0.5, (x + a, "ok"), "bridge"
                yield a, p * 0.5, (x, "out"), "bridge"   # found out, stays put
            elif crosses and b == "out":
                continue                                  # physically impossible
            else:
                yield a, p, (x + a, b), None

    def info_actions(state, unknown):
        x, b = state
        if unknown == "bridge" and inspect_available and b is None and 7 <= x <= 9:
            yield "inspect", 0.5, (x, "ok"), None
            yield "inspect", 0.5, (x, "out"), None

    def feasible(state, action):
        return (state[0], action) not in FORBIDDEN

    def is_goal(state):
        return state[0] >= GOAL

    def value(state):
        # Best-plan probability from state under current step probabilities.
        memo = {}

        def V(s):
            if s in memo:
                return memo[s]
            if s[0] >= GOAL:
                r = 1.0
            else:
                best = 0.0
                for a in (1, 2, 3):
                    if not feasible(s, a):
                        continue
                    tot = sum(p * V(nx) for aa, p, nx, _ in outcomes(s) if aa == a)
                    best = max(best, tot)
                r = best
            memo[s] = r
            return r

        return V(state)

    def on_round(rnd):
        clock["round"] = rnd

    return dict(
        start=(0, None),
        outcomes=outcomes,
        info_actions=info_actions,
        is_goal=is_goal,
        value=value,
        feasible=feasible,
        on_round=on_round,
    )
