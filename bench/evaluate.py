"""Combined score used to decide whether a design change is an improvement.

Four benchmarks, every agent paired on the same worlds and random numbers:

- grid worlds at noise 0.3, 0.5 and 0.8 (150 worlds each)
- the pymunk robot world at noise 0.5 (40 worlds x 3 episodes)

all at 150 value calls per decision. The score of an agent is the mean of its
expected discounted success over the four. A change is an improvement when its
paired gain over the reference agent, averaged over the four benchmarks, is
more than 2 standard errors, and no single benchmark gets worse by more than
2 standard errors.

    python -m bench.evaluate                 # standard agents
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from typing import Callable, Dict, List

from bench.agents import standard_agents
from bench.harness import benchmark, mean_se, table
from bench.robotworld import make_robot_world

_robot_cache: Dict[int, object] = {}


def robot(seed: int):
    if seed not in _robot_cache:
        _robot_cache[seed] = make_robot_world(seed, rollouts=150, cache_dir=".cache/robot")
    return _robot_cache[seed]


BENCHMARKS = [
    ("grid-0.3", dict(worlds=150, noise=dict(sigma_bias=0.3, sigma_noise=0.3))),
    ("grid-0.5", dict(worlds=150, noise=dict(sigma_bias=0.5, sigma_noise=0.5))),
    ("grid-0.8", dict(worlds=150, noise=dict(sigma_bias=0.8, sigma_noise=0.8))),
    ("robot-0.5", dict(worlds=40, episodes=3, make_world=robot,
                       noise=dict(sigma_bias=0.5, sigma_noise=0.5))),
]


def evaluate(agents: List, reference: str = "ranked", out: str = None, seed0: int = 0,
             quick: bool = False) -> Dict:
    results = {}
    for name, kw in BENCHMARKS:
        kw = dict(kw)
        if quick:
            kw["worlds"] = max(10, kw["worlds"] // 3)
        t = time.time()
        results[name] = benchmark(agents, seed0=seed0, **kw)
        print(f"\n### {name} ({time.time() - t:.0f}s)\n\n{table(results[name])}", flush=True)
    report = {}
    names = [a.name for a in agents]
    print(f"\n### paired gain over `{reference}` (exp. discounted success)\n")
    print("| agent | " + " | ".join(n for n, _ in BENCHMARKS) + " | mean | verdict |")
    print("|---|" + "---|" * (len(BENCHMARKS) + 2))
    for n in names:
        per, ses = [], []
        cells = []
        for b, _ in BENCHMARKS:
            ra, rb = results[b]["_rows"][n], results[b]["_rows"][reference]
            m, se = mean_se([x["exp_success"] - y["exp_success"] for x, y in zip(ra, rb)])
            per.append(m)
            ses.append(se)
            cells.append(f"{m:+.3f} ± {se:.3f}")
        mean = statistics.fmean(per)
        mean_se_ = math.sqrt(sum(s * s for s in ses)) / len(ses)
        worse = any(m < -2 * s for m, s in zip(per, ses))
        verdict = "improvement" if mean > 2 * mean_se_ and not worse else (
            "worse" if mean < -2 * mean_se_ else "no clear change")
        if n == reference:
            verdict = "reference"
        report[n] = dict(per=per, se=ses, mean=mean, mean_se=mean_se_, verdict=verdict,
                         score=statistics.fmean(results[b][n]["exp_success"] for b, _ in BENCHMARKS))
        print(f"| {n} | " + " | ".join(cells) + f" | {mean:+.3f} ± {mean_se_:.3f} | {verdict} |")
    print("\n| agent | score (mean exp. disc. success) |\n|---|---|")
    for n in names:
        print(f"| {n} | {report[n]['score']:.3f} |")
    if out:
        with open(out, "w") as f:
            json.dump({"report": report,
                       "tables": {b: {k: v for k, v in r.items() if not k.startswith('_')}
                                  for b, r in results.items()}}, f, indent=1)
    return report


if __name__ == "__main__":
    evaluate(standard_agents(150), out=sys.argv[1] if len(sys.argv) > 1 else None)
