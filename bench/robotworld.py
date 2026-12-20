"""A pymunk mobile-robot sim-world for the benchmark.

A 12 m x 8 m top-down room split by a wall at x = 6 with two gaps:

- The north gap holds a pushable crate. Driving through pushes it out; with an
  unlucky push it rotates and jams, closing that gap for good.
- The south gap holds a hidden object: a heavy square (prior `p_square`, which
  blocks the gap) or a light circle (which the robot pushes out of the way).
  The robot learns which by bumping into it, or with `look` from a node within
  sensor range and line of sight of it.
- Pits sit beside some routes. A robot whose centre enters a pit is lost.

The robot drives between nodes of a waypoint graph with heading noise; every
move is a pymunk rollout. A planning state is (node, crate, hidden) with
crate in {GAP, CLEARED, JAMMED} and hidden in {None, "square", "circle"}.

The planning model (transition probabilities) is estimated once per world from
`rollouts` physics rollouts per distinct situation, and the oracle V* is exact
value iteration over that model. The real world is a fresh physics rollout for
every step, with the true hidden object.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pymunk

GAMMA = 0.97
GAP, CLEARED, JAMMED = 0, 1, 2
LOOK = "look"
SENSOR_RANGE = 1.6
DT = 1 / 30
SPEED = 1.0
MAX_FORCE = 40.0      # N; the robot's drive can stall against a wedged crate

NODES = {
    0: (1.0, 4.0),    # start
    1: (3.0, 6.2),
    2: (5.0, 6.2),    # west of north gap
    3: (3.0, 1.8),
    4: (5.0, 1.8),    # west of south gap
    5: (3.5, 4.0),
    6: (7.2, 6.2),    # east of north gap
    7: (7.2, 1.8),    # east of south gap
    8: (11.0, 4.0),   # goal
    9: (9.2, 6.2),
    10: (9.2, 1.8),
}
EDGES = [(0, 1), (0, 3), (0, 5), (5, 1), (5, 3), (1, 2), (3, 4), (5, 2), (5, 4),
         (2, 6), (4, 7), (6, 9), (7, 10), (9, 8), (10, 8), (6, 8), (7, 8)]
NORTH_EDGE, SOUTH_EDGE = (2, 6), (4, 7)
START, GOAL = 0, 8
HIDDEN_POS = (6.0, 1.8)


def _neighbors():
    nb: Dict[int, List[int]] = {k: [] for k in NODES}
    for a, b in EDGES:
        nb[a].append(b)
        nb[b].append(a)
    return {k: sorted(v) for k, v in nb.items()}


NEIGHBORS = _neighbors()


@dataclass
class Layout:
    north_gap: Tuple[float, float]       # (y_low, y_high)
    south_gap: Tuple[float, float]
    pits: List[Tuple[float, float, float, float]]   # x0, y0, x1, y1
    crate_mass: float
    crate_friction: float
    heading_sigma: float
    p_square: float
    # Sensor errors (defaults reproduce the original benchmark exactly):
    pose_sigma: float = 0.12     # localisation error at the start of a move (m)
    odo_sigma: float = 0.0       # odometry scale error per move: travels (1 + e) x the planned distance
    look_fail: float = 0.0       # chance that `look` fails to identify the hidden object


def make_layout(seed: int) -> Layout:
    rng = random.Random(seed)
    nw = rng.uniform(0.98, 1.15)
    sw = 1.3
    pits = []
    # a pit beside a random subset of edges, at a random lateral offset
    for a, b in EDGES:
        if (a, b) in (NORTH_EDGE, SOUTH_EDGE) or rng.random() > 0.45:
            continue
        (x0, y0), (x1, y1) = NODES[a], NODES[b]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        L = math.hypot(x1 - x0, y1 - y0)
        nx, ny = -(y1 - y0) / L, (x1 - x0) / L
        off = rng.uniform(0.55, 1.1) * rng.choice((-1, 1))
        cx, cy = mx + nx * off, my + ny * off
        h = 0.35
        pits.append((cx - h, cy - h, cx + h, cy + h))
    return Layout(
        north_gap=(6.2 - nw / 2, 6.2 + nw / 2),
        south_gap=(1.8 - sw / 2, 1.8 + sw / 2),
        pits=pits,
        crate_mass=rng.uniform(2.0, 8.0),
        crate_friction=rng.uniform(0.3, 1.0),
        heading_sigma=rng.uniform(0.10, 0.25),
        p_square=round(rng.uniform(0.3, 0.95), 2),
    )


# ---------------- physics ----------------
def build_space(lay: Layout, crate: int, hidden: str):
    s = pymunk.Space()
    s.gravity = (0, 0)
    s.damping = 0.15        # floor friction for sliding objects
    sb = s.static_body
    W, H, X = 12.0, 8.0, 6.0
    segs = [((0, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (0, H)), ((0, H), (0, 0))]
    ys = sorted([0.0, lay.south_gap[0], lay.south_gap[1], lay.north_gap[0], lay.north_gap[1], H])
    segs += [((X, ys[0]), (X, ys[1])), ((X, ys[2]), (X, ys[3])), ((X, ys[4]), (X, ys[5]))]
    for a, b in segs:
        seg = pymunk.Segment(sb, a, b, 0.05)
        seg.friction = 0.8
        s.add(seg)
    crate_body = None
    if crate != CLEARED:
        size = 0.85
        crate_body = pymunk.Body(lay.crate_mass, pymunk.moment_for_box(lay.crate_mass, (size, size)))
        crate_body.position = (6.0, 6.2)
        if crate == JAMMED:
            crate_body.angle = math.radians(40)
            crate_body.body_type = pymunk.Body.STATIC
        shp = pymunk.Poly.create_box(crate_body, (size, size))
        shp.friction = lay.crate_friction
        s.add(crate_body, shp)
    if hidden == "square":
        b = pymunk.Body(body_type=pymunk.Body.STATIC)
        b.position = HIDDEN_POS
        shp = pymunk.Poly.create_box(b, (0.9, 0.9))
    else:
        b = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, 0.4))
        b.position = HIDDEN_POS
        shp = pymunk.Circle(b, 0.4)
    shp.friction = 0.5
    s.add(b, shp)
    return s, crate_body


def in_pit(lay: Layout, p) -> bool:
    return any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for x0, y0, x1, y1 in lay.pits)


def rollout(lay: Layout, frm: int, to: int, crate: int, hidden: str, rng: random.Random):
    """Drive from node `frm` to node `to`. Returns (outcome, crate_after) with
    outcome in {"arrived", "blocked", "lost"}."""
    s, crate_body = build_space(lay, crate, hidden)
    robot = pymunk.Body(5.0, pymunk.moment_for_circle(5.0, 0, 0.3))
    x, y = NODES[frm]
    robot.position = (x + rng.gauss(0.0, lay.pose_sigma), y + rng.gauss(0.0, lay.pose_sigma))   # pose uncertainty
    if crate_body is not None and crate == GAP:
        crate_body.angle = rng.gauss(0.0, 0.25)
    rs = pymunk.Circle(robot, 0.3)
    rs.friction = 0.5
    s.add(robot, rs)
    target = pymunk.Vec2d(*NODES[to])
    if lay.odo_sigma > 0:
        # odometry misreads distance: the robot stops where it believes the node
        # is, (1 + e) times the true distance along the leg
        start = pymunk.Vec2d(*NODES[frm])
        target = start + (target - start) * (1.0 + rng.gauss(0.0, lay.odo_sigma))
    bias = rng.gauss(0.0, lay.heading_sigma)
    dist = (target - robot.position).length
    steps = int((dist / SPEED + 3.0) / DT)
    outcome = "blocked"
    for _ in range(steps):
        d = target - robot.position
        if d.length < 0.15:
            outcome = "arrived"
            break
        ang = math.atan2(d.y, d.x) + bias + rng.gauss(0.0, 0.05)
        v = min(SPEED, d.length / 0.5)
        want = pymunk.Vec2d(v * math.cos(ang), v * math.sin(ang))
        force = (want - robot.velocity) * (robot.mass * 8.0)
        if force.length > MAX_FORCE:
            force = force.scale_to_length(MAX_FORCE)
        robot.apply_force_at_local_point(force.rotated(-robot.angle))
        robot.angular_velocity = 0
        s.step(DT)
        if in_pit(lay, robot.position):
            return "lost", crate
    crate_after = crate
    if crate == GAP and crate_body is not None:
        moved = crate_body.position.x > 6.6 or abs(crate_body.position.y - 6.2) > 0.9
        if moved:
            crate_after = CLEARED
        elif (crate_body.position - (6.0, 6.2)).length > 0.05 or abs(crate_body.angle) > 0.05:
            crate_after = JAMMED if outcome != "arrived" else CLEARED
    return outcome, crate_after


def line_of_sight(lay: Layout, p) -> bool:
    if math.dist(p, HIDDEN_POS) > SENSOR_RANGE:
        return False
    s, _ = build_space(lay, CLEARED, "circle")
    q = s.segment_query_first(p, HIDDEN_POS, 0.0, pymunk.ShapeFilter())
    # the first thing hit must be the hidden object itself, not a wall
    return q is not None and q.shape.body.body_type == pymunk.Body.DYNAMIC


# ---------------- planning model ----------------
State = Tuple[int, int, Optional[str]]


@dataclass
class RobotWorld:
    seed: int
    lay: Layout
    truth: str                               # "square" or "circle"
    model: Dict[str, Dict[str, float]]       # situation key -> outcome distribution
    n: int = 12
    _v: Dict[State, float] = field(default_factory=dict, repr=False)

    # interface used by the harness
    @property
    def start_state(self) -> State:
        return (START, GAP, None)

    def pos_of(self, state: State):
        return NODES[state[0]]

    def is_goal(self, state: State) -> bool:
        return state[0] == GOAL

    def max_steps(self) -> int:
        return 30

    def can_look(self, state: State) -> bool:
        return state[2] is None and self.model["look"].get(str(state[0]), 0) > 0

    def _dist(self, frm, to, crate, hidden):
        return self.model[_key(frm, to, crate, hidden)]

    def transitions(self, state: State):
        node, crate, hidden = state
        if node == GOAL:
            return
        for to in NEIGHBORS[node]:
            a = f"go{to}"
            if {node, to} == set(SOUTH_EDGE) and hidden is None:
                for h, ph in (("square", self.lay.p_square), ("circle", 1 - self.lay.p_square)):
                    for res, crate2, p in self._outcomes(node, to, crate, h):
                        yield a, GAMMA * ph * p, (res, crate2, h), ("hidden", h)
                continue
            for res, crate2, p in self._outcomes(node, to, crate, hidden):
                yield a, GAMMA * p, (res, crate2, hidden), None
        if self.can_look(state):
            f = self.lay.look_fail
            if f > 0:
                yield LOOK, GAMMA * f, state, None          # look fails: nothing learnt
            yield LOOK, GAMMA * (1 - f) * self.lay.p_square, (node, crate, "square"), None
            yield LOOK, GAMMA * (1 - f) * (1 - self.lay.p_square), (node, crate, "circle"), None

    def _outcomes(self, node, to, crate, hidden):
        dist = self._dist(node, to, crate, hidden or "square")
        merged: Dict[Tuple[int, int], float] = {}
        for k, p in dist.items():
            if p <= 0:
                continue
            outcome, crate2 = k.split(":")
            if outcome == "lost":
                continue
            res = to if outcome == "arrived" else node
            merged[(res, int(crate2))] = merged.get((res, int(crate2)), 0.0) + p
        for (res, crate2), p in sorted(merged.items()):
            yield res, crate2, p

    def V(self, state: State) -> float:
        if not self._v:
            self._solve()
        return self._v[state]

    def Q(self, state: State) -> Dict[str, float]:
        q: Dict[str, float] = {}
        for a, p, nxt, _ in self.transitions(state):
            q[a] = q.get(a, 0.0) + p * self.V(nxt)
        return q

    def _solve(self, tol=1e-10):
        states = [(n, c, h) for n in NODES for c in (GAP, CLEARED, JAMMED)
                  for h in (None, "square", "circle")]
        trans = {s: list(self.transitions(s)) for s in states}
        v = {s: (1.0 if s[0] == GOAL else 0.0) for s in states}
        while True:
            delta = 0.0
            for s in states:
                if s[0] == GOAL:
                    continue
                acc: Dict[str, float] = {}
                for a, p, nxt, _ in trans[s]:
                    acc[a] = acc.get(a, 0.0) + p * v[nxt]
                best = max(acc.values()) if acc else 0.0
                delta = max(delta, abs(best - v[s]))
                v[s] = best
            if delta < tol:
                break
        self._v = v

    def belief(self, unknown: str, real: State) -> Dict:
        if real[2] is not None:
            return {real[2]: 1.0}
        return {"square": self.lay.p_square, "circle": 1 - self.lay.p_square}

    def assume(self, state: State, unknown: str, value) -> State:
        return (state[0], state[1], value)

    def real_step(self, state: State, action: str, rng: random.Random):
        node, crate, hidden = state
        if action == LOOK:
            if self.lay.look_fail > 0 and rng.random() < self.lay.look_fail:
                return state, True
            return (node, crate, self.truth), True
        to = int(action[2:])
        outcome, crate2 = rollout(self.lay, node, to, crate, self.truth, rng)
        if {node, to} == set(SOUTH_EDGE):
            hidden = self.truth      # contact (or passing through) reveals it
        if outcome == "lost":
            return (node, crate2, hidden), False
        return ((to if outcome == "arrived" else node), crate2, hidden), True


def _key(frm, to, crate, hidden):
    return f"{frm}>{to}|{crate}|{hidden}"


def estimate_model(lay: Layout, rollouts: int, seed: int) -> Dict[str, Dict[str, float]]:
    rng = random.Random(seed)
    model: Dict[str, Dict[str, float]] = {}
    for frm in NODES:
        for to in NEIGHBORS[frm]:
            edge = {frm, to}
            crates = (GAP, CLEARED, JAMMED) if edge == set(NORTH_EDGE) else (None,)
            hiddens = ("square", "circle") if edge == set(SOUTH_EDGE) else (None,)
            for c in crates:
                for h in hiddens:
                    counts: Dict[str, int] = {}
                    for _ in range(rollouts):
                        o, c2 = rollout(lay, frm, to, GAP if c is None else c,
                                        h or "square", rng)
                        k = f"{o}:{'*' if c is None else c2}"
                        counts[k] = counts.get(k, 0) + 1
                    model[_key(frm, to, c, h)] = {k: n / rollouts for k, n in counts.items()}
    model["look"] = {str(n): 1.0 for n, p in NODES.items() if line_of_sight(lay, p)}
    return model


class _Model(dict):
    """Model lookup that resolves situations that don't depend on crate/hidden,
    and substitutes the state's crate status for the '*' wildcard."""

    def __getitem__(self, key):
        if "|" not in key:
            return dict.__getitem__(self, key)
        frm_to, crate, hidden = key.split("|")
        frm, to = (int(x) for x in frm_to.split(">"))
        edge = {frm, to}
        c = crate if edge == set(NORTH_EDGE) else "None"
        h = hidden if edge == set(SOUTH_EDGE) else "None"
        dist = dict.__getitem__(self, f"{frm_to}|{c}|{h}")
        return {k.replace("*", crate): p for k, p in dist.items()}


def make_robot_world(seed: int, rollouts: int = 150, cache_dir: Optional[str] = None) -> RobotWorld:
    lay = make_layout(seed)
    model = None
    path = os.path.join(cache_dir, f"robot_{seed}_{rollouts}.json") if cache_dir else None
    if path and os.path.exists(path):
        with open(path) as f:
            model = json.load(f)
    if model is None:
        model = estimate_model(lay, rollouts, seed)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump(model, f)
    truth = "square" if random.Random(seed * 31 + 7).random() < lay.p_square else "circle"
    return RobotWorld(seed, lay, truth, _Model(model))
