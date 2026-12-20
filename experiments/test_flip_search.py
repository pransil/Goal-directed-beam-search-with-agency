"""Mechanism tests for FlipSearch (decision-flip tip selection)."""
from experiments.flip_search import FlipSearch, _exp_excess
from graph_search import GraphSearch


def two_arm_world():
    """Root R: action 'good' -> A (one tip A, then A -> G w.p. 0.95);
    action 'bad' -> B, B has two children B1, B2 with mid estimates.
    The estimate of A is low-biased (0.3, its parent's own estimate 0.8);
    B looks slightly better (0.4). True best is 'good'."""
    T = {
        "R": [("good", 0.95, "A", None), ("bad", 0.95, "B", None)],
        "A": [("go", 0.95, "G", None)],
        "B": [("x", 0.95, "B1", None), ("y", 0.95, "B2", None)],
        "B1": [("x", 0.95, "B3", None)], "B2": [("y", 0.95, "B4", None)],
        "B3": [], "B4": [],
    }
    V = {"R": 0.8, "A": 0.3, "B": 0.4, "B1": 0.38, "B2": 0.37, "B3": 0.36, "B4": 0.35}
    return T, V


def test_flip_expands_low_tip_under_runner_up_that_rv_ignores():
    T, V = two_arm_world()
    goal = lambda s: s == "G"
    out = lambda s: T.get(s, [])
    # r*V picks the plan of the chosen action ('bad'): B, then its children.
    g = GraphSearch("R", out, goal, V.get, max_value_calls=4)
    g.run()
    assert g.best_action() == "bad"
    assert "A" not in g.interior
    # FlipSearch sees that A's low estimate (below its parent's) could flip the
    # root decision and expands A, finding the goal behind it.
    f = FlipSearch("R", out, goal, V.get, max_value_calls=4, sigma=2.0)
    f.run()
    assert f.expansions[1] == "A"
    assert f.best_action() == "good"


def test_score_prefers_tips_with_small_gap_and_high_reach():
    T, V = two_arm_world()
    f = FlipSearch("R", lambda s: T.get(s, []), lambda s: s == "G", V.get, sigma=1.0)
    f.value("R"); f.expand("R")
    s_close = f.flip_score(0.9, "A", "R", gap=0.05, best=False)
    s_far = f.flip_score(0.9, "A", "R", gap=0.5, best=False)
    s_lowreach = f.flip_score(0.1, "A", "R", gap=0.05, best=False)
    assert s_close > s_far > 0 and s_close > s_lowreach
    # a tip below its parent counts as likely low-biased: upward flips favoured
    up = f.flip_score(0.9, "A", "R", gap=0.1, best=False)
    down = f.flip_score(0.9, "A", "R", gap=0.1, best=True)
    assert up > down


def test_exp_excess():
    assert _exp_excess(0.0, 0.0, 0.1) == 0.0
    assert abs(_exp_excess(1.0, 0.0, 0.25) - 0.75) < 1e-12
    assert abs(_exp_excess(0.0, 1.0, 0.0) - 0.3989422804) < 1e-9
