import math
import random

import pytest

from bench.robotworld import (GOAL, LOOK, NODES, RobotWorld, _Model, estimate_model,
                              make_layout, rollout)
from bench.sensitivity import REAL, believed_layout, real_layout
from dataclasses import replace


def test_default_sensor_errors_reproduce_the_original_rollouts():
    lay = make_layout(4)
    assert lay.pose_sigma == 0.12 and lay.odo_sigma == 0.0 and lay.look_fail == 0.0
    a = estimate_model(lay, 8, 4)
    b = estimate_model(replace(lay, odo_sigma=0.0, look_fail=0.0, pose_sigma=0.12), 8, 4)
    assert a == b


def test_odometry_error_makes_the_robot_overshoot_into_a_pit_past_the_node():
    # node 0 (1, 4) -> node 5 (3.5, 4); a pit starts 0.4 m past node 5
    lay = replace(make_layout(6), pits=[(3.9, 3.7, 4.6, 4.3)], heading_sigma=0.0, pose_sigma=0.0)
    lost = lambda l: sum(rollout(l, 0, 5, 0, "square", random.Random(i))[0] == "lost" for i in range(40))
    assert lost(lay) == 0
    assert lost(replace(lay, odo_sigma=0.4)) > 5


def test_failed_look_keeps_the_object_unknown_in_model_and_world():
    seed = 7
    lay = replace(make_layout(seed), look_fail=0.3)
    w = RobotWorld(seed, lay, "square", _Model(estimate_model(lay, 5, seed)))
    node = next(int(n) for n in w.model["look"])
    s = (node, 0, None)
    looks = [(p, nxt) for a, p, nxt, _ in w.transitions(s) if a == LOOK]
    stay = sum(p for p, nxt in looks if nxt == s)
    assert stay == pytest.approx(0.97 * 0.3)
    assert sum(p for p, _ in looks) == pytest.approx(0.97)
    outcomes = {w.real_step(s, LOOK, random.Random(i))[0] for i in range(200)}
    assert outcomes == {s, (node, 0, "square")}


def test_believed_layouts_scale_only_their_own_error():
    real = real_layout(2)
    assert real.odo_sigma == REAL["odo_sigma"] and real.look_fail == REAL["look_fail"]
    assert believed_layout(2, "odometry", -1.0).odo_sigma == pytest.approx(real.odo_sigma / math.e)
    assert believed_layout(2, "localisation", 0.5).pose_sigma == pytest.approx(real.pose_sigma * math.exp(0.5))
    assert believed_layout(2, "heading", 1.0).heading_sigma == pytest.approx(real.heading_sigma * math.e)
    lf = believed_layout(2, "look_fail", 1.0).look_fail
    assert math.log(lf / (1 - lf)) - math.log(0.15 / 0.85) == pytest.approx(1.0, abs=1e-4)
    b = believed_layout(2, "odometry", 1.0)
    assert (b.heading_sigma, b.pose_sigma, b.look_fail, b.pits) == \
        (real.heading_sigma, real.pose_sigma, real.look_fail, real.pits)
    for (x0, y0, *_), (u0, v0, *_) in zip(real.pits, believed_layout(2, "pits", 0.25).pits):
        assert math.hypot(u0 - x0, v0 - y0) == pytest.approx(0.25)
