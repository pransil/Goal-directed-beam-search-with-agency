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


class Problem:
    """What an agent sees of one world: the model, the current real state's
    knowledge (for beliefs) and a noisy value estimator. Also steps the real
    world. A world provides start_state, transitions, V, Q, is_goal, pos_of,
    belief(unknown, real_state), assume, real_step and max_steps()."""

    def __init__(self, world, seed: int, **noise):
        self.w = world
        self.real = world.start_state
        self.est = NoisyValue(world.V, world.pos_of, seed, **noise)
        self.est.robot = world.pos_of(self.real)

    # model
    def transitions(self, state):
        return self.w.transitions(state)

    def is_goal(self, state):
        return self.w.is_goal(state)

    def estimate(self, state):
        return self.est(state)

    def belief(self, unknown):
        return self.w.belief(unknown, self.real)

    def assume(self, state, unknown, value):
        return self.w.assume(state, unknown, value)

    # oracle
    def V(self, state):
        return self.w.V(state)

    def Q(self, state):
        return self.w.Q(state)

    # real world
    def step(self, action, rng):
        self.real, alive = self.w.real_step(self.real, action, rng)
        self.est.robot = self.w.pos_of(self.real)
        return alive


GridProblem = Problem


def run_episode(agent, world, world_seed: int, ep_seed: int, noise: Dict,
                max_steps: int = None, gamma: float = GAMMA) -> Dict:
    prob = Problem(world, ep_seed, **noise)
    agent.reset(prob)
    rng = random.Random(ep_seed)
    max_steps = max_steps or world.max_steps()
    v0 = world.V(prob.real)
    regrets: List[float] = []
    calls0 = prob.est.calls
    success = False
    alive = True
    t0 = time.time()
    steps = 0
    for t in range(max_steps):
        s = prob.real
        a = agent.act(s)
        q = world.Q(s)
        regrets.append(gamma ** t * (max(q.values()) - q.get(a, 0.0)))
        steps = t + 1
        alive = prob.step(a, rng)
        if not alive:
            break
        if prob.is_goal(prob.real):
            success = True
            break
    else:
        # ran out of steps: the remaining value is lost too
        regrets.append(gamma ** max_steps * world.V(prob.real))
    n = max(1, len(regrets))
    return dict(
        world=world_seed, success=success, disc_success=gamma ** steps if success else 0.0,
        timeout=not success and alive and steps >= max_steps,
        exp_success=v0 - sum(regrets), v0=v0,
        regret=sum(regrets) / n, decisions=len(regrets),
        calls=(prob.est.calls - calls0) / n, fallbacks=agent.fallbacks,
        secs=time.time() - t0,
    )


def mean_se(xs):
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def benchmark(agents, worlds: int = 60, noise: Dict = None, grid_kw: Dict = None,
              seed0: int = 0, verbose: bool = False, make_world=None, episodes: int = 1) -> Dict:
    """Run every agent on worlds seed0 .. seed0 + worlds - 1 (paired), with
    `episodes` real episodes per world. make_world(seed) defaults to grids."""
    noise = noise or {}
    grid_kw = grid_kw or {}
    make_world = make_world or (lambda seed: make_grid(seed, **grid_kw))
    rows: Dict[str, List[Dict]] = {a.name: [] for a in agents}
    for w in range(seed0, seed0 + worlds):
        g = make_world(w)
        for e in range(episodes):
            for a in agents:
                rows[a.name].append(run_episode(a, g, w, 10_000 + w + 100_003 * e, noise))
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
