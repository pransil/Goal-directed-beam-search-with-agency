"""Run the grid-world benchmark and print a markdown table.

    python -m bench.run_bench --worlds 120 --calls 150 --noise 0.5 --out results/x.json
"""
from __future__ import annotations

import argparse
import time

from bench.agents import standard_agents
from bench.harness import benchmark, paired_diff, save, table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=120)
    ap.add_argument("--calls", type=int, default=150, help="value calls per decision")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.3, 0.5, 0.8],
                    help="sigma_bias = sigma_noise levels (log-odds)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    results = {}
    for sigma in a.noise:
        t = time.time()
        s = benchmark(standard_agents(a.calls), worlds=a.worlds, seed0=a.seed0,
                      noise=dict(sigma_bias=sigma, sigma_noise=sigma))
        print(f"\n### noise {sigma} ({a.worlds} worlds, {a.calls} calls/decision, {time.time() - t:.0f}s)\n")
        print(table(s))
        for x, y in [("ranked", "beam"), ("ranked+reassess", "ranked")]:
            m, se = paired_diff(s, x, y)
            print(f"\n{x} - {y}: {m:+.3f} ± {se:.3f}")
        results[sigma] = s
    if a.out:
        save(results, a.out)


if __name__ == "__main__":
    main()
