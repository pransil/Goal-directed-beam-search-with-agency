"""A noisy value estimator built on an exact oracle.

It stands in for a learned or LLM value estimate. Each call returns a sample

    sigmoid(logit(V*(s)) + bias(s) * nearness + noise)

and the estimator answers with the running mean of the samples it has drawn for
that state, so asking again (reassessment) gives a better answer. bias(s) is a
fixed per-state error (a systematic misjudgement) that shrinks as the robot's
real position gets close to s: evidence improves estimates near the robot.
Values of exactly 0 or 1 (dead ends and the goal) are returned exactly.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Callable, Dict, Tuple


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class NoisyValue:
    def __init__(self, oracle: Callable, pos_of: Callable, seed: int,
                 sigma_bias: float = 0.8, sigma_noise: float = 0.8,
                 evidence_radius: float = 3.0):
        """oracle(state) -> V*; pos_of(state) -> (x, y) used for nearness.
        Noise is in log-odds units: 0.8 roughly turns 0.5 into 0.31..0.69."""
        self.oracle = oracle
        self.pos_of = pos_of
        self.seed = seed
        self.sigma_bias = sigma_bias
        self.sigma_noise = sigma_noise
        self.radius = evidence_radius
        self.rng = random.Random(seed * 7919 + 1)
        self.robot = None                        # real robot position, set by the agent
        self.samples: Dict[object, Tuple[float, int]] = {}
        self.calls = 0

    def bias(self, state) -> float:
        key = hashlib.sha256(repr((self.seed, state)).encode()).digest()
        return random.Random(key).gauss(0.0, self.sigma_bias)

    def nearness(self, state) -> float:
        if self.robot is None:
            return 1.0
        (x, y), (rx, ry) = self.pos_of(state), self.robot
        return min(1.0, (abs(x - rx) + abs(y - ry)) / self.radius)

    def sample(self, state) -> float:
        v = self.oracle(state)
        if v <= 0.0 or v >= 1.0:
            return v
        z = _logit(v) + self.bias(state) * self.nearness(state) + self.rng.gauss(0.0, self.sigma_noise)
        return _sigmoid(z)

    def __call__(self, state) -> float:
        self.calls += 1
        s = self.sample(state)
        total, n = self.samples.get(state, (0.0, 0))
        total, n = total + s, n + 1
        self.samples[state] = (total, n)
        return total / n
