import random

import pytest

from bench.agents import Oracle, Search, standard_agents
from bench.estimator import NoisyValue
from bench.gridworld import make_grid, real_step
from bench.harness import benchmark, run_episode


def test_grid_is_solvable_and_values_are_probabilities():
    for seed in range(5):
        g = make_grid(seed)
        v0 = g.V((g.start, g.blank()))
        assert 0.05 < v0 <= 1.0
        assert all(0.0 <= v <= 1.0 for v in g._v.values())


def test_oracle_value_matches_bellman_equation():
    g = make_grid(3)
    s = (g.start, g.blank())
    assert g.V(s) == pytest.approx(max(g.Q(s).values()), abs=1e-8)


def test_model_probabilities_never_exceed_one():
    g = make_grid(1)
    g.V((g.start, g.blank()))          # solves the world, filling g._v
    for s in list(g._v)[:300]:
        acc = {}
        for a, p, _, _ in g.transitions(s):
            acc[a] = acc.get(a, 0) + p
        assert all(v <= 1 + 1e-9 for v in acc.values())


def test_closed_door_blocks_and_is_learned():
    g = make_grid(0)
    i = 0
    g.truth[i] = False
    dx, dy = g.doors[i]
    s = ((dx - 1, dy), g.blank())
    if (dx - 1, dy) in g.walls:
        pytest.skip("door has a wall to its west in this world")
    s2, alive = real_step(g, s, "E", random.Random(0))
    assert alive and s2[0] == s[0] and s2[1][i] is False


def test_noise_free_estimator_is_exact_and_noisy_one_averages():
    g = make_grid(2)
    s = (g.start, g.blank())
    exact = NoisyValue(g.V, lambda st: st[0], 0, sigma_bias=0, sigma_noise=0)
    assert exact(s) == pytest.approx(g.V(s))
    noisy = NoisyValue(g.V, lambda st: st[0], 0, sigma_bias=0, sigma_noise=1.0)
    for _ in range(400):
        est = noisy(s)
    assert est == pytest.approx(g.V(s), abs=0.05)


def test_oracle_has_zero_regret():
    g = make_grid(5)
    r = run_episode(Oracle(), g, 5, 1, dict(sigma_bias=0, sigma_noise=0), max_steps=48)
    assert r["regret"] == pytest.approx(0.0, abs=1e-12)
    assert r["exp_success"] == pytest.approx(r["v0"])


def test_search_agents_are_optimal_without_noise():
    s = benchmark(standard_agents(150), worlds=8, noise=dict(sigma_bias=0, sigma_noise=0))
    best = s["oracle"]["exp_success"]
    for name in ("beam", "ranked", "ranked+reassess"):
        assert s[name]["exp_success"] == pytest.approx(best, abs=0.02)


def test_value_call_budget_is_respected():
    g = make_grid(4)
    from bench.harness import GridProblem
    p = GridProblem(g, 0)
    a = Search("r", calls=50, top_k=3)
    a.reset(p)
    srch = a.make(p.real)
    srch.run()
    assert srch.value_calls <= 50


# ---- robot world (pymunk) ----
from bench.robotworld import (GAP, JAMMED, SOUTH_EDGE, make_layout, make_robot_world,
                              rollout)


def test_square_blocks_and_circle_is_pushed_through():
    lay = make_layout(0)
    rng = random.Random(0)
    a, b = SOUTH_EDGE
    assert all(rollout(lay, a, b, GAP, "square", rng)[0] == "blocked" for _ in range(10))
    assert sum(rollout(lay, a, b, GAP, "circle", rng)[0] == "arrived" for _ in range(10)) >= 8


def test_jammed_crate_blocks_the_north_gap():
    lay = make_layout(0)
    rng = random.Random(0)
    assert all(rollout(lay, 2, 6, JAMMED, "square", rng)[0] != "arrived" for _ in range(5))


def test_robot_world_model_and_oracle(tmp_path):
    w = make_robot_world(0, rollouts=30, cache_dir=str(tmp_path))
    v0 = w.V(w.start_state)
    assert 0.0 < v0 <= 1.0
    assert v0 == pytest.approx(max(w.Q(w.start_state).values()), abs=1e-8)
    for s in [w.start_state, (4, GAP, None), (2, GAP, "square")]:
        acc = {}
        for a, p, _, _ in w.transitions(s):
            acc[a] = acc.get(a, 0) + p
        assert all(v <= 1 + 1e-9 for v in acc.values())


def test_hidden_object_is_tracked_as_a_guess_branch(tmp_path):
    w = make_robot_world(0, rollouts=30, cache_dir=str(tmp_path))
    a, b = SOUTH_EDGE
    tags = {tag for act, _, _, tag in w.transitions((a, GAP, None)) if act == f"go{b}"}
    assert tags == {("hidden", "square"), ("hidden", "circle")}
    looks = [nxt for act, _, nxt, _ in w.transitions((a, GAP, None)) if act == "look"]
    assert {n[2] for n in looks} == {"square", "circle"}
