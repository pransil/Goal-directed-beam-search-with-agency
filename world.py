"""Toy world for ranked_search.

Walk from 0 to GOAL with steps of +1, +2, +3.
- Step success probabilities; the +1 action degrades at round SHOCK_AT.
- A bridge at BRIDGE has an unknown state (prior P(ok) = bridge_prior_ok, 50/50
  by default). Crossing it when the state is unknown is a chance branch, one
  child per bridge state, each tagged with the state it assumes. Crossing a
  bridge that is out is physically impossible.
- Physics stub: a +3 jump from position 8 is physically impossible.
- Optional inspect action (from positions 7..9) reveals the bridge state.
- belief("bridge") gives the current evidence about the bridge: the prior
  (P(ok) = bridge_prior_ok) until round reveal_at, then the true state
  (bridge_truth) with certainty. Once revealed, paths that have not assumed a
  bridge state see the true one.
- assume(state, "bridge", v) gives the state with the bridge taken to be v.
"""
from functools import partial

GOAL = 20
BRIDGE = 10
SHOCK_AT = 10
FORBIDDEN = {(8, 3)}


def make_world(inspect_available: bool = True, bridge_prior_ok: float = 0.5,
               bridge_truth: str = "ok", reveal_at=None):
    clock = {"round": 0}

    def revealed():
        return reveal_at is not None and clock["round"] >= reveal_at

    def belief(unknown):
        if unknown != "bridge":
            return {}
        if revealed():
            return {"ok": 1.0 if bridge_truth == "ok" else 0.0,
                    "out": 1.0 if bridge_truth == "out" else 0.0}
        return {"ok": bridge_prior_ok, "out": 1.0 - bridge_prior_ok}

    def assume(state, unknown, v):
        return (state[0], v) if unknown == "bridge" else state

    def step_p(a):
        if a == 1:
            return 0.9 if clock["round"] < SHOCK_AT else 0.2
        return {2: 0.6, 3: 0.3}[a]

    def outcomes(state):
        x, b = state
        if b is None and revealed():
            b = bridge_truth
        if x >= GOAL:
            return
        for a in (1, 2, 3):
            p = step_p(a)
            crosses = x < BRIDGE <= x + a
            if crosses and b is None:
                bel = belief("bridge")
                yield a, p * bel["ok"], (x + a, "ok"), ("bridge", "ok")
                yield a, p * bel["out"], (x, "out"), ("bridge", "out")  # found out, stays put
            elif crosses and b == "out":
                continue                                  # physically impossible
            else:
                yield a, p, (x + a, b), None

    def info_actions(state, unknown):
        x, b = state
        if unknown == "bridge" and inspect_available and b is None and 7 <= x <= 9:
            bel = belief("bridge")
            yield "inspect", bel["ok"], (x, "ok"), None
            yield "inspect", bel["out"], (x, "out"), None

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
        belief=belief,
        assume=assume,
    )
