"""Evaluators with the kinds of error a real robot's evaluator would have.

The synthetic `NoisyValue` estimator adds random bias and noise to the exact
value. A real robot's evaluator is wrong in more structured ways: it judges a
situation from its own model of the physical world, and that model is off.
Here an evaluator is the exact value function of a *believed* world: the same
room, rebuilt from physics rollouts with one or more parameters wrong. Each
error source is one way the belief differs from the real room:

- crate:     the crate's mass and friction are misjudged, so the chance that
             pushing it jams the north gap is wrong;
- pits:      the pits are misplaced on the robot's map;
- drive:     the drive's heading noise is misjudged (overconfident if it
             believes it drives straighter than it does);
- hidden:    the prior that the hidden object is the heavy square is wrong
             (a perception or object-recognition error);
- trials:    the evaluator learnt from too few practice rollouts;
- calib:     values are over- or under-confident (stretched or squeezed in
             log-odds), as a learned or LLM evaluator often is;
- optimism:  values are shifted toward success (or failure) in log-odds.

Only the evaluator is wrong. The agent's transition model and the real world
are the true ones, so the score isolates the effect of evaluator error. The
agent is GraphSearch with a small budget of value calls, because with the
standard 150 calls it expands the whole room (about 50 states) and never needs
the evaluator's judgement of an unexplored state.

    python -m bench.real_errors            # full sweep, writes results/real_errors.*
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from typing import Callable, Dict, List, Optional, Tuple

from bench.agents import Agent, Oracle
from bench.estimator import _logit, _sigmoid
from bench.harness import benchmark, mean_se
from bench.robotworld import (RobotWorld, _Model, estimate_model, make_layout,
                              make_robot_world)

CACHE = ".cache/robot"
ROLLOUTS = 150


# ---------------- believed layouts ----------------
def believed_layout(seed: int, source: str, level: float):
    """The true layout of world `seed` with one parameter misjudged.

    level is the error's size; its sign gives the direction where that makes
    sense (e.g. drive < 0: believes it drives straighter than it does)."""
    lay = make_layout(seed)
    rng = random.Random(seed * 7907 + sum(map(ord, source)))
    if source == "crate":
        # mass and friction scaled by e^level: level > 0 believes the crate is
        # heavier and grippier than it is
        f = math.exp(level)
        return replace(lay, crate_mass=lay.crate_mass * f,
                       crate_friction=min(1.5, lay.crate_friction * f))
    if source == "pits":
        # each pit shifted by `level` metres in a random direction
        pits = []
        for x0, y0, x1, y1 in lay.pits:
            a = rng.uniform(0, 2 * math.pi)
            dx, dy = level * math.cos(a), level * math.sin(a)
            pits.append((x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        return replace(lay, pits=pits)
    if source == "drive":
        return replace(lay, heading_sigma=lay.heading_sigma * math.exp(level))
    if source == "hidden":
        p = _sigmoid(_logit(lay.p_square) + level)
        return replace(lay, p_square=round(p, 4))
    raise ValueError(source)


def _believed_model(args) -> Tuple[str, dict]:
    seed, source, level, rollouts, mseed = args
    path = os.path.join(CACHE, f"belief_{seed}_{source}_{level}_{rollouts}_{mseed}.json")
    if os.path.exists(path):
        with open(path) as f:
            return path, json.load(f)
    lay = make_layout(seed) if source in ("trials", "control") else believed_layout(seed, source, level)
    model = estimate_model(lay, rollouts, mseed)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump(model, f)
    return path, model


def model_spec(seed: int, source: str, level: float) -> Tuple:
    """(seed, source, level, rollouts, rollout_seed) of the believed model.

    Believed models use different rollout random numbers from the true model
    (seed + 50_000), as a real robot's experience would; `control` is the true
    layout re-estimated that way, the floor that sampling alone gives."""
    if source == "trials":
        return (seed, source, level, int(level), seed + 50_000)
    return (seed, source, level, ROLLOUTS, seed + 50_000)


def believed_world(seed: int, source: str, level: float, model: dict) -> RobotWorld:
    true = make_robot_world(seed, ROLLOUTS, cache_dir=CACHE)
    lay = true.lay
    if source in ("crate", "pits", "drive", "hidden"):
        lay = believed_layout(seed, source, level)
    return RobotWorld(seed, lay, true.truth, _Model(model))


def build_models(seeds, specs, procs: int = 4) -> None:
    jobs = [model_spec(s, src, lvl) for s in seeds for src, lvl in specs
            if src in ("crate", "pits", "drive", "hidden", "trials", "control")]
    todo = [j for j in jobs if not os.path.exists(
        os.path.join(CACHE, "belief_{}_{}_{}_{}_{}.json".format(*j)))]
    if todo:
        with Pool(procs) as pool:
            for i, _ in enumerate(pool.imap_unordered(_believed_model, todo)):
                if i % 20 == 19:
                    print(f"  models {i + 1}/{len(todo)}", flush=True)


# ---------------- evaluators and agent ----------------
def make_evaluator(world: RobotWorld, source: str, level: float) -> Callable:
    """state -> believed value, for one world."""
    if source == "exact":
        return world.V
    if source in ("calib", "optimism"):
        def f(s, V=world.V):
            v = V(s)
            if v <= 0.0 or v >= 1.0:
                return v
            z = _logit(v)
            z = z * math.exp(level) if source == "calib" else z + level
            return _sigmoid(z)
        return f
    _, model = _believed_model(model_spec(world.seed, source, level))
    return believed_world(world.seed, source, level, model).V


class ErrorAgent(Agent):
    """GraphSearch with the true transition model and a believed evaluator."""

    def __init__(self, name: str, source: str, level: float, calls: int):
        self.name, self.source, self.level, self.calls = name, source, level, calls

    def reset(self, problem) -> None:
        super().reset(problem)
        self.ev = make_evaluator(problem.w, self.source, self.level)

    def act(self, state):
        from graph_search import GraphSearch
        p = self.p
        s = GraphSearch(state, p.transitions, p.is_goal, self.ev, max_value_calls=self.calls)
        s.run()
        a = s.best_action()
        return a if a is not None else self._fallback(state)


# ---------------- sweep ----------------
LEVELS = {
    "control": [0],
    "crate": [-1.0, -0.5, 0.5, 1.0],
    "pits": [0.25, 0.5, 0.8],
    "drive": [-1.0, -0.5, 0.5, 1.0],
    "hidden": [-2.0, -1.0, 1.0, 2.0],
    "trials": [5, 15, 40],
    "calib": [-0.7, 0.7],
    "optimism": [-1.0, 1.0],
}


def robot_world(seed):
    return make_robot_world(seed, ROLLOUTS, cache_dir=CACHE)


def sweep(seeds=range(1000, 1040), episodes: int = 3, budgets=(6, 10, 20), out: Optional[str] = None):
    specs = [(src, lvl) for src, lvls in LEVELS.items() for lvl in lvls]
    t = time.time()
    build_models(seeds, specs)
    print(f"believed models ready ({time.time() - t:.0f}s)", flush=True)
    results = {}
    for calls in budgets:
        agents = [Oracle(), ErrorAgent("exact", "exact", 0, calls)]
        agents += [ErrorAgent(f"{src}{lvl:+g}", src, lvl, calls) for src, lvl in specs]
        t = time.time()
        r = benchmark(agents, seed0=seeds[0], worlds=len(seeds), episodes=episodes,
                      make_world=robot_world)
        rows = r["_rows"]
        table = {}
        for a in agents:
            diff = [x["exp_success"] - y["exp_success"] for x, y in zip(rows[a.name], rows["exact"])]
            m, se = mean_se(diff)
            gap = [y["exp_success"] - x["exp_success"] for x, y in zip(rows[a.name], rows["oracle"])]
            table[a.name] = dict(score=r[a.name]["exp_success"], success=r[a.name]["success"],
                                 vs_exact=m, se=se, gap=statistics.fmean(gap))
        results[calls] = table
        print(f"\n### {calls} value calls per decision ({time.time() - t:.0f}s)\n")
        print("| evaluator | score | real success | vs exact evaluator | gap to oracle |")
        print("|---|---|---|---|---|")
        for n, v in table.items():
            print(f"| {n} | {v['score']:.3f} | {v['success']:.2f} | {v['vs_exact']:+.3f} ± {v['se']:.3f} | {v['gap']:.3f} |")
    if out:
        with open(out, "w") as f:
            json.dump({str(k): v for k, v in results.items()}, f, indent=1)
    return results


if __name__ == "__main__":
    sweep(out=sys.argv[1] if len(sys.argv) > 1 else "results/real_errors.json")
