"""Random grid worlds for benchmarking the ranked search.

A world is an N x N grid with walls, hazardous cells and doors.

- Moving into a cell succeeds with probability 1 - hazard(cell). Otherwise the
  robot is lost (the episode fails). This is how probability of success is
  spent along a route.
- Doors have an unknown state, open or closed, with a known prior. Moving into
  a door whose state is unknown is a chance branch: if open, the move happens
  (and the door becomes known open); if closed, the robot stays put and now
  knows it is closed. A known closed door is a wall.
- `look` reveals every door within LOOK_RADIUS (Manhattan) of the robot. It is
  the information-gathering action for a door.

A planning state is (pos, doors), where doors is a tuple with one entry per
door: None (unknown), True (open) or False (closed). The oracle value V*(state)
is the exact maximum probability of reaching the goal from that state over the
belief MDP (computed by value iteration), so it is the Bayes-optimal benchmark.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MOVES = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
LOOK = "look"
LOOK_RADIUS = 3
# Per-step discount: the objective is discounted success, GAMMA ** steps if the
# goal is reached. Without it, shuffling between safe cells costs nothing, so
# the slightest estimation noise makes the robot wander, and optimal policies
# can loop. With 0.97 a 20-step route is worth 0.54 of an instant success.
GAMMA = 0.97

Pos = Tuple[int, int]
State = Tuple[Pos, Tuple[Optional[bool], ...]]


@dataclass
class Grid:
    n: int
    walls: frozenset
    hazard: Dict[Pos, float]
    doors: List[Pos]
    prior_open: List[float]
    truth: List[bool]                      # real door states (hidden from the agent)
    start: Pos
    goal: Pos
    _v: Dict[State, float] = field(default_factory=dict, repr=False)

    # ---- model (what the agent knows) ----
    def door_index(self, pos: Pos) -> Optional[int]:
        try:
            return self.doors.index(pos)
        except ValueError:
            return None

    def inside(self, p: Pos) -> bool:
        return 0 <= p[0] < self.n and 0 <= p[1] < self.n and p not in self.walls

    def lookable(self, state: State) -> List[int]:
        (x, y), doors = state
        return [i for i, d in enumerate(self.doors)
                if doors[i] is None and abs(d[0] - x) + abs(d[1] - y) <= LOOK_RADIUS]

    def transitions(self, state: State):
        """Model transitions: (action, prob, next_state, tag). Probabilities of
        one action sum to at most 1; the rest is the chance of being lost.
        tag is None, or (unknown, value) for a branch that depends on a door."""
        (x, y), doors = state
        if (x, y) == self.goal:
            return
        for a, (dx, dy) in MOVES.items():
            q = (x + dx, y + dy)
            if not self.inside(q):
                continue
            safe = GAMMA * (1.0 - self.hazard.get(q, 0.0))
            i = self.door_index(q)
            if i is None or doors[i] is True:
                yield a, safe, (q, doors), None
            elif doors[i] is None:
                po = self.prior_open[i]
                opened = doors[:i] + (True,) + doors[i + 1:]
                closed = doors[:i] + (False,) + doors[i + 1:]
                yield a, po * safe, (q, opened), (f"door{i}", True)
                yield a, GAMMA * (1 - po), ((x, y), closed), (f"door{i}", False)
            # known closed: blocked, no transition
        look = self.lookable(state)
        if look:
            yield from self._look_outcomes(state, look)

    def _look_outcomes(self, state: State, idx: List[int]):
        """`look` reveals the doors in idx: one outcome per combination."""
        pos, doors = state
        combos = [(1.0, doors)]
        for i in idx:
            new = []
            for p, d in combos:
                po = self.prior_open[i]
                new.append((p * po, d[:i] + (True,) + d[i + 1:]))
                new.append((p * (1 - po), d[:i] + (False,) + d[i + 1:]))
            combos = new
        for p, d in combos:
            yield LOOK, GAMMA * p, (pos, d), None

    def blank(self) -> Tuple[Optional[bool], ...]:
        return tuple(None for _ in self.doors)

    # ---- interface used by the harness ----
    @property
    def start_state(self) -> State:
        return (self.start, self.blank())

    def pos_of(self, state: State) -> Pos:
        return state[0]

    def is_goal(self, state: State) -> bool:
        return state[0] == self.goal

    def max_steps(self) -> int:
        return 6 * self.n

    def belief(self, unknown: str, real: State):
        i = int(unknown[4:])
        known = real[1][i]
        if known is not None:
            return {known: 1.0}
        po = self.prior_open[i]
        return {True: po, False: 1 - po}

    def assume(self, state: State, unknown: str, value) -> State:
        i = int(unknown[4:])
        pos, doors = state
        return (pos, doors[:i] + (value,) + doors[i + 1:])

    def real_step(self, state: State, action: str, rng: random.Random):
        return real_step(self, state, action, rng)

    # ---- oracle ----
    def V(self, state: State) -> float:
        if not self._v:
            self._solve()
        return self._v[state]

    def Q(self, state: State) -> Dict[str, float]:
        q: Dict[str, float] = {}
        for a, p, nxt, _ in self.transitions(state):
            q[a] = q.get(a, 0.0) + p * self.V(nxt)
        return q

    def _solve(self, tol: float = 1e-10) -> None:
        from itertools import product
        cells = [(x, y) for x in range(self.n) for y in range(self.n) if self.inside((x, y))]
        knows = list(product((None, True, False), repeat=len(self.doors)))
        states = [(c, k) for c in cells for k in knows
                  # a robot standing on a door cell knows it is open
                  if not (self.door_index(c) is not None and k[self.door_index(c)] is not True)]
        trans = {s: list(self.transitions(s)) for s in states}
        v = {s: (1.0 if s[0] == self.goal else 0.0) for s in states}
        while True:
            delta = 0.0
            for s in states:
                if s[0] == self.goal:
                    continue
                best = 0.0
                acc: Dict[str, float] = {}
                for a, p, nxt, _ in trans[s]:
                    acc[a] = acc.get(a, 0.0) + p * v[nxt]
                if acc:
                    best = max(acc.values())
                delta = max(delta, abs(best - v[s]))
                v[s] = best
            if delta < tol:
                break
        self._v = v


def make_grid(seed: int, n: int = 8, n_doors: int = 2, wall_frac: float = 0.15,
              hazard_frac: float = 0.35, max_hazard: float = 0.25) -> Grid:
    """A random solvable grid. Doors sit on chokepoints in a wall line so that
    their state matters; hazards make the safest route differ from the shortest."""
    rng = random.Random(seed)
    while True:
        start, goal = (0, rng.randrange(n)), (n - 1, rng.randrange(n))
        walls = set()
        # a vertical wall line with gaps; doors go in some gaps
        wx = rng.randrange(2, n - 2)
        gaps = rng.sample(range(n), n_doors + 1)
        for y in range(n):
            if y not in gaps:
                walls.add((wx, y))
        doors = [(wx, y) for y in gaps[:n_doors]]
        for x in range(n):
            for y in range(n):
                if (x, y) in (start, goal) or x == wx:
                    continue
                if rng.random() < wall_frac:
                    walls.add((x, y))
        hazard = {}
        for x in range(n):
            for y in range(n):
                if (x, y) not in walls and (x, y) != start and rng.random() < hazard_frac:
                    hazard[(x, y)] = round(rng.uniform(0.02, max_hazard), 3)
        # the open gap (non-door) is made risky so doors are worth considering
        open_gap = (wx, gaps[n_doors])
        hazard[open_gap] = round(rng.uniform(0.2, 0.5), 3)
        prior = [round(rng.uniform(0.3, 0.8), 2) for _ in doors]
        truth = [rng.random() < p for p in prior]
        g = Grid(n, frozenset(walls), hazard, doors, prior, truth, start, goal)
        if g.V((start, g.blank())) > 0.05:
            return g


# ---- the real world (hidden truth) ----
def real_step(g: Grid, state: State, action: str, rng: random.Random) -> Tuple[State, bool]:
    """Apply `action` in the real world. Returns (new state, alive)."""
    (x, y), doors = state
    if action == LOOK:
        d = list(doors)
        for i in g.lookable(state):
            d[i] = g.truth[i]
        return ((x, y), tuple(d)), True
    dx, dy = MOVES[action]
    q = (x + dx, y + dy)
    i = g.door_index(q)
    if i is not None and not g.truth[i]:
        d = list(doors)
        d[i] = False
        return ((x, y), tuple(d)), True
    if i is not None:
        doors = doors[:i] + (True,) + doors[i + 1:]
    if rng.random() < g.hazard.get(q, 0.0):
        return (q, doors), False
    return (q, doors), True
