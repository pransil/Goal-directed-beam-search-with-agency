"""Sensitivity of performance to physical errors in the robot's evaluator.

The real robot here has sensor errors (bench/robotworld.py Layout):

- heading:      per-move heading error, from gyro drift, unequal wheel
                diameters, uneven floor or one-sided wheel slip (heading_sigma,
                0.10-0.25 rad depending on the world);
- odometry:     distance error, from wheel slip or encoder scale error: the
                robot stops where it believes the node is, (1 + e) times the
                true distance, e ~ N(0, 0.06);
- localisation: error in where the robot believes it starts each move, from
                SLAM / map-matching drift (0.12 m);
- look_fail:    vision fails to identify the hidden object 15% of the time
                (occlusion, lighting, an unsure classifier);

and the room has physical properties the robot judges by sensing:

- hidden_prior: how likely the hidden object is the heavy, blocking square
                (object recognition, or a memory of the room);
- crate:        the crate's mass and the floor's friction (weight guessed from
                appearance; carpet against tile);
- pits:         where the drop-offs are on the map (depth sensing of edges,
                mapping drift).

Each evaluator is the exact value function of a *believed* room: the real room
with one of these misjudged, its physics rebuilt from 150 rollouts per
situation. Multiplicative errors are swept from believed = real / e to real × e
(level -1 .. +1 in log units); pits are shifted 0.1 to 0.8 m. The search
(GraphSearch), its transition model and the real room stay exact, so the loss
is what that one evaluator error costs.

    python -m bench.sensitivity            # writes results/sensitivity.{json,md}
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
from typing import Callable, Dict, List, Tuple

from bench.agents import Agent, Oracle
from bench.estimator import _logit, _sigmoid
from bench.harness import benchmark, mean_se
from bench.robotworld import RobotWorld, _Model, estimate_model, make_layout

CACHE = ".cache/robot"
ROLLOUTS = 150
REAL = dict(odo_sigma=0.06, look_fail=0.15)          # pose_sigma 0.12 is the default

LEVELS = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
PIT_SHIFTS = [0.1, 0.25, 0.5, 0.8]
SOURCES = ["heading", "odometry", "localisation", "look_fail", "hidden_prior", "crate", "pits"]
# Sources whose belief changes the physics, so the believed model needs rollouts.
PHYSICAL = {"heading", "odometry", "localisation", "crate", "pits", "control"}


def real_layout(seed: int):
    return replace(make_layout(seed), **REAL)


def _odds(p: float, level: float) -> float:
    return _sigmoid(_logit(p) + level)


def believed_layout(seed: int, source: str, level: float):
    lay = real_layout(seed)
    f = math.exp(level)
    if source == "control":
        return lay
    if source == "heading":
        return replace(lay, heading_sigma=lay.heading_sigma * f)
    if source == "odometry":
        return replace(lay, odo_sigma=lay.odo_sigma * f)
    if source == "localisation":
        return replace(lay, pose_sigma=lay.pose_sigma * f)
    if source == "look_fail":
        return replace(lay, look_fail=round(_odds(lay.look_fail, level), 6))
    if source == "hidden_prior":
        return replace(lay, p_square=round(_odds(lay.p_square, level), 6))
    if source == "crate":
        return replace(lay, crate_mass=lay.crate_mass * f,
                       crate_friction=min(1.5, lay.crate_friction * f))
    if source == "pits":
        rng = random.Random(seed * 7907 + 112)
        pits = []
        for x0, y0, x1, y1 in lay.pits:
            a = rng.uniform(0, 2 * math.pi)
            dx, dy = level * math.cos(a), level * math.sin(a)
            pits.append((x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        return replace(lay, pits=pits)
    raise ValueError(source)


def _model_path(seed, source, level):
    return os.path.join(CACHE, f"sens_{seed}_{source}_{level}_{ROLLOUTS}.json")


def _real_path(seed):
    return os.path.join(CACHE, f"real_{seed}_{ROLLOUTS}.json")


def _load_or_build(path, lay, mseed):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    model = estimate_model(lay, ROLLOUTS, mseed)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump(model, f)
    return model


def _job(args):
    seed, source, level = args
    if source == "real":
        return _load_or_build(_real_path(seed), real_layout(seed), seed) and None
    # believed models use other rollout random numbers than the real model
    _load_or_build(_model_path(seed, source, level), believed_layout(seed, source, level),
                   seed + 50_000)
    return None


_worlds: Dict[int, RobotWorld] = {}


def real_world(seed: int) -> RobotWorld:
    """The real room with sensor errors. Its planning model (and the oracle) is
    estimated from 150 rollouts per situation, like the original benchmark."""
    if seed not in _worlds:
        lay = real_layout(seed)
        model = _load_or_build(_real_path(seed), lay, seed)
        truth = "square" if random.Random(seed * 31 + 7).random() < lay.p_square else "circle"
        _worlds[seed] = RobotWorld(seed, lay, truth, _Model(model))
    return _worlds[seed]


def believed_world(seed: int, source: str, level: float) -> RobotWorld:
    real = real_world(seed)
    lay = believed_layout(seed, source, level)
    if source in PHYSICAL:
        model = _Model(_load_or_build(_model_path(seed, source, level), lay, seed + 50_000))
    else:
        model = real.model                  # same physics, different probabilities
    return RobotWorld(seed, lay, real.truth, model)


class BelievedAgent(Agent):
    """GraphSearch with the true transition model and a believed evaluator."""

    def __init__(self, name: str, source: str, level: float, calls: int):
        self.name, self.source, self.level, self.calls = name, source, level, calls

    def reset(self, problem) -> None:
        super().reset(problem)
        w = problem.w
        self.ev = w.V if self.source == "exact" else believed_world(w.seed, self.source, self.level).V

    def act(self, state):
        from graph_search import GraphSearch
        p = self.p
        s = GraphSearch(state, p.transitions, p.is_goal, self.ev, max_value_calls=self.calls)
        s.run()
        a = s.best_action()
        return a if a is not None else self._fallback(state)


def specs() -> List[Tuple[str, float]]:
    out = [("control", 0.0)]
    for s in SOURCES:
        out += [(s, l) for l in (PIT_SHIFTS if s == "pits" else LEVELS)]
    return out


def build(seeds, procs: int = 4) -> None:
    jobs = [(s, "real", 0) for s in seeds if not os.path.exists(_real_path(s))]
    jobs += [(s, src, l) for s in seeds for src, l in specs()
             if src in PHYSICAL and not os.path.exists(_model_path(s, src, l))]
    if not jobs:
        return
    with Pool(procs) as pool:
        for i, _ in enumerate(pool.imap_unordered(_job, jobs)):
            if i % 40 == 39:
                print(f"  models {i + 1}/{len(jobs)}", flush=True)


def run(seeds=range(1000, 1040), episodes: int = 3, budgets=(6, 10, 20), out="results/sensitivity"):
    t = time.time()
    build(seeds)
    print(f"models ready ({time.time() - t:.0f}s)", flush=True)
    res = {}
    for calls in budgets:
        agents = [Oracle(), BelievedAgent("exact", "exact", 0, calls)]
        agents += [BelievedAgent(f"{s}{l:+g}", s, l, calls) for s, l in specs()]
        t = time.time()
        r = benchmark(agents, seed0=seeds[0], worlds=len(seeds), episodes=episodes,
                      make_world=real_world)
        rows = r["_rows"]
        tab = {}
        for a in agents:
            d = [x["exp_success"] - y["exp_success"] for x, y in zip(rows[a.name], rows["exact"])]
            m, se = mean_se(d)
            rr = rows[a.name]
            tab[a.name] = dict(source=getattr(a, "source", "oracle"), level=getattr(a, "level", 0),
                               score=r[a.name]["exp_success"], loss=-m, se=se,
                               success=sum(x["success"] for x in rr), timeouts=sum(x["timeout"] for x in rr),
                               n=len(rr))
        res[calls] = tab
        print(f"{calls} calls done ({time.time() - t:.0f}s); exact {tab['exact']['score']:.3f}, "
              f"oracle {tab['oracle']['score']:.3f}", flush=True)
    with open(out + ".json", "w") as f:
        json.dump({str(k): v for k, v in res.items()}, f, indent=1)
    with open(out + ".md", "w") as f:
        f.write("# Sensitivity of performance to physical evaluator errors\n\n"
                "`python -m bench.sensitivity`. Loss = exact evaluator's expected discounted "
                "success minus this evaluator's, paired over 40 held-out worlds x 3 episodes. "
                "Level: believed = real x e^level (odds for look_fail and hidden_prior); pits: "
                "metres off.\n")
        for calls, tab in res.items():
            f.write(f"\n## {calls} value calls per decision\n\n"
                    "| evaluator | score | loss | ± se | successes | timeouts |\n|---|---|---|---|---|---|\n")
            for n, v in tab.items():
                f.write(f"| {n} | {v['score']:.3f} | {v['loss']:+.3f} | {v['se']:.3f} | "
                        f"{v['success']}/{v['n']} | {v['timeouts']} |\n")
    return res


if __name__ == "__main__":
    run()
