"""Closed-loop benchmark: run agents on many random worlds and score them.

Per episode the agent acts in the real world until it reaches the goal, is lost,
or runs out of steps. Scores:

- success: whether the real episode succeeded (noisy: one random outcome).
- disc_success: GAMMA ** steps if it succeeded, else 0 (the objective).
- exp_success: V*(s0) minus the discounted sum of the oracle's decision regrets
  GAMMA ** t * (V*(s_t) - Q*(s_t, a_t)) along the episode. By the
  performance-difference identity this is an unbiased, much lower-variance
  estimate of the policy's expected discounted success, so it is the main score.
- regret: mean regret per decision.
- calls: value-estimate calls per decision.

Agents see the same worlds and the same real random numbers (paired runs).
"""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from typing import Dict, List

from bench.estimator import NoisyValue
from bench.gridworld import GAMMA, Grid, make_grid, real_step


class GridProblem:
    """Adapter giving agents the model of one grid world plus a noisy estimator."""

    def __init__(self, g: Grid, seed: int, **noise):
        self.g = g
        self.est = NoisyValue(g.V, lambda s: s[0], seed, **noise)
        self.real = (g.start, g.blank())
        self.est.robot = g.start

    # model
    def transitions(self, state):
        return self.g.transitions(state)

    def is_goal(self, state):
        return state[0] == self.g.goal

    def estimate(self, state):
        return self.est(state)

    def belief(self, unknown):
        i = int(unknown[4:])
        known = self.real[1][i]
        if known is not None:
            return {known: 1.0}
        po = self.g.prior_open[i]
        return {True: po, False: 1 - po}

    def assume(self, state, unknown, value):
        i = int(unknown[4:])
        pos, doors = state
        return (pos, doors[:i] + (value,) + doors[i + 1:])

    # oracle
    def V(self, state):
        return self.g.V(state)

    def Q(self, state):
        return self.g.Q(state)

    # real world
    def step(self, action, rng):
        self.real, alive = real_step(self.g, self.real, action, rng)
        self.est.robot = self.real[0]
        return alive


def run_episode(agent, g: Grid, world_seed: int, ep_seed: int, noise: Dict,
                max_steps: int) -> Dict:
    prob = GridProblem(g, ep_seed, **noise)
    agent.reset(prob)
    rng = random.Random(ep_seed)
    v0 = g.V(prob.real)
    regrets: List[float] = []
    calls0 = prob.est.calls
    success = False
    alive = True
    t0 = time.time()
    steps = 0
    for t in range(max_steps):
        s = prob.real
        a = agent.act(s)
        q = g.Q(s)
        regrets.append(GAMMA ** t * (max(q.values()) - q.get(a, 0.0)))
        steps = t + 1
        alive = prob.step(a, rng)
        if not alive:
            break
        if prob.is_goal(prob.real):
            success = True
            break
    else:
        # ran out of steps: the remaining value is lost too
        regrets.append(GAMMA ** max_steps * g.V(prob.real))
    n = max(1, len(regrets))
    return dict(
        world=world_seed, success=success, disc_success=GAMMA ** steps if success else 0.0,
        timeout=not success and alive and steps >= max_steps, exp_success=v0 - sum(regrets), v0=v0,
        regret=sum(regrets) / n, decisions=len(regrets),
        calls=(prob.est.calls - calls0) / n, fallbacks=agent.fallbacks,
        secs=time.time() - t0,
    )


def mean_se(xs):
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def benchmark(agents, worlds: int = 60, noise: Dict = None, grid_kw: Dict = None,
              seed0: int = 0, verbose: bool = False) -> Dict:
    noise = noise or {}
    grid_kw = grid_kw or {}
    rows: Dict[str, List[Dict]] = {a.name: [] for a in agents}
    for w in range(seed0, seed0 + worlds):
        g = make_grid(w, **grid_kw)
        for a in agents:
            rows[a.name].append(run_episode(a, g, w, 10_000 + w, noise, max_steps=6 * g.n))
        if verbose and (w - seed0) % 10 == 9:
            print(f"  {w - seed0 + 1}/{worlds} worlds", flush=True)
    return summarize(rows)


def summarize(rows: Dict[str, List[Dict]]) -> Dict:
    out = {}
    names = list(rows)
    ref = names[0]
    for name, rs in rows.items():
        es, es_se = mean_se([r["exp_success"] for r in rs])
        out[name] = dict(
            exp_success=es, exp_success_se=es_se,
            success=statistics.fmean(r["success"] for r in rs),
            disc_success=statistics.fmean(r["disc_success"] for r in rs),
            timeouts=sum(r["timeout"] for r in rs),
            regret=statistics.fmean(r["regret"] for r in rs),
            calls=statistics.fmean(r["calls"] for r in rs),
            fallbacks=sum(r["fallbacks"] for r in rs),
            secs=sum(r["secs"] for r in rs),
            n=len(rs),
        )
    out["_rows"] = rows
    return out


def paired_diff(summary: Dict, a: str, b: str):
    """Mean and standard error of exp_success(a) - exp_success(b), paired by world."""
    ra, rb = summary["_rows"][a], summary["_rows"][b]
    return mean_se([x["exp_success"] - y["exp_success"] for x, y in zip(ra, rb)])


def table(summary: Dict) -> str:
    lines = ["| agent | exp. disc. success | ± se | real success | real disc. success | timeouts | calls/decision | fallbacks |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        if name.startswith("_"):
            continue
        lines.append(f"| {name} | {s['exp_success']:.3f} | {s['exp_success_se']:.3f} | "
                     f"{s['success']:.2f} | {s['disc_success']:.3f} | {s['timeouts']} | {s['calls']:.0f} | {s['fallbacks']} |")
    return "\n".join(lines)


def save(summary: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(summary, f, indent=1, default=str)
