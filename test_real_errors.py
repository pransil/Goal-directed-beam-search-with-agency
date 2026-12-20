import math

import pytest

from bench.estimator import _logit
from bench.real_errors import (ErrorAgent, believed_layout, make_evaluator,
                               believed_world)
from bench.robotworld import estimate_model, make_layout, make_robot_world, GOAL
from bench.agents import Oracle
from bench.harness import benchmark


def test_believed_layouts_change_only_their_parameter():
    true = make_layout(3)
    crate = believed_layout(3, "crate", 0.5)
    assert crate.crate_mass == pytest.approx(true.crate_mass * math.exp(0.5))
    assert crate.pits == true.pits and crate.p_square == true.p_square
    drive = believed_layout(3, "drive", -1.0)
    assert drive.heading_sigma == pytest.approx(true.heading_sigma * math.exp(-1.0))
    assert drive.crate_mass == true.crate_mass
    hidden = believed_layout(3, "hidden", 1.0)
    assert _logit(hidden.p_square) == pytest.approx(_logit(true.p_square) + 1.0, abs=1e-3)


def test_pits_move_by_the_error_size_and_the_same_way_every_time():
    true = make_layout(5)
    a, b = believed_layout(5, "pits", 0.5), believed_layout(5, "pits", 0.5)
    assert a.pits == b.pits
    for (x0, y0, *_), (u0, v0, *_) in zip(true.pits, a.pits):
        assert math.hypot(u0 - x0, v0 - y0) == pytest.approx(0.5)


def test_calibration_and_optimism_keep_goal_and_dead_ends_exact():
    w = make_robot_world(1, rollouts=20)
    goal = (GOAL, 0, None)
    w.V(w.start_state)
    mid = next(s for s in w._v if 0.2 < w.V(s) < 0.8)
    for src, lvl in (("calib", 0.7), ("optimism", 1.0)):
        ev = make_evaluator(w, src, lvl)
        assert ev(goal) == 1.0
        dead = next(s for s in w._v if w.V(s) == 0.0)
        assert ev(dead) == 0.0
    assert make_evaluator(w, "optimism", 1.0)(mid) > w.V(mid)
    assert make_evaluator(w, "optimism", -1.0)(mid) < w.V(mid)
    # over-confidence pushes values away from 1/2
    over = make_evaluator(w, "calib", 0.7)(mid)
    assert abs(over - 0.5) > abs(w.V(mid) - 0.5)


def test_believed_world_uses_believed_hidden_prior():
    seed = 2
    model = estimate_model(make_layout(seed), 10, seed)
    w = believed_world(seed, "hidden", 2.0, model)
    assert w.lay.p_square == pytest.approx(believed_layout(seed, "hidden", 2.0).p_square)


def test_exact_evaluator_matches_the_oracle_with_a_small_budget():
    r = benchmark([Oracle(), ErrorAgent("exact", "exact", 0, 10)], seed0=1000, worlds=4,
                  episodes=2, make_world=lambda s: make_robot_world(s, 150, cache_dir=".cache/robot"))
    assert r["exact"]["exp_success"] == pytest.approx(r["oracle"]["exp_success"])
