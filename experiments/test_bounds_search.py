"""Mechanism tests for BoundsSearch: the bounds are valid, an action that is
out stays out, and stopping when decided never changes the answer."""
import pytest

from experiments.bounds_search import BoundsSearch
from graph_search import GraphSearch
from test_graph_search import random_mdp


def exact_values(T, goal, n_iter=3000):
    V = {s: 0.0 for s in T}
    val = lambda s: 1.0 if goal(s) else V.get(s, 0.0)
    for _ in range(n_iter):
        for s, outs in T.items():
            q = {}
            for a, p, nxt, _ in outs:
                q[a] = q.get(a, 0.0) + p * val(nxt)
            V[s] = max(q.values()) if q else 0.0
    return val


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("every,bsweeps", [(1, 500), (4, 3)])
def test_bounds_bracket_true_values_and_estimates(seed, every, bsweeps):
    """L <= true Q* <= U and L <= estimated Q <= U at the root, for every action,
    even with stale, few-sweep bounds."""
    T, Vest = random_mdp(seed)
    goal = lambda s: s == "G"
    Vt = exact_values(T, goal)
    for est, check_true in ((Vt, True), (Vest.get, False)):
        # with the true values as estimator, zeros are true dead ends
        b = BoundsSearch("s0", lambda s: T.get(s, []), goal, est, max_value_calls=12,
                         stop=False, every=every, bsweeps=bsweeps)
        b.run()
        ql, qu = b.qb("s0", b.L, 0.0), b.qb("s0", b.U, 1.0)   # possibly stale bounds
        qe = b.action_values()
        for a in ql:
            assert ql[a] - 1e-9 <= qe[a] <= qu[a] + 1e-9
            if check_true:
                qstar = sum(p * Vt(n) for aa, p, n, _ in T["s0"] if aa == a)
                assert ql[a] - 1e-9 <= qstar <= qu[a] + 1e-9


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("calls", [10, 40, 150])
def test_stopping_when_decided_keeps_the_answer(seed, calls):
    """If BoundsSearch stops because one root action is provably best, the
    unbounded GraphSearch with the same budget picks that same action."""
    T, V = random_mdp(seed)
    goal = lambda s: s == "G"
    b = BoundsSearch("s0", lambda s: T.get(s, []), goal, V.get, max_value_calls=calls, prune=False)
    b.run()
    g = GraphSearch("s0", lambda s: T.get(s, []), goal, V.get, max_value_calls=calls)
    g.run()
    assert b.value_calls <= g.value_calls
    if b.stopped_early:
        assert b.best_action() == g.best_action()
    else:
        assert b.expansions == g.expansions


def test_out_action_is_never_expanded_after_pruning():
    """Root action 'safe' reaches the goal w.p. 0.9 (L=0.9); 'risky' can reach at
    most 0.5 (U=0.5) -> 'risky' is out at once and nothing under it is expanded,
    and the search stops without spending budget."""
    T = {"r": [("safe", 0.9, "G", None), ("safe", 0.05, "x", None),
               ("risky", 0.5, "y", None)],
         "x": [("a", 0.9, "x2", None)], "y": [("a", 0.9, "y2", None)],
         "x2": [("a", 0.9, "G", None)], "y2": [("a", 0.9, "G", None)]}
    V = {"r": 0.5, "x": 0.5, "y": 0.99, "x2": 0.5, "y2": 0.99}
    b = BoundsSearch("r", lambda s: T.get(s, []), lambda s: s == "G", V.get, max_value_calls=50)
    b.run()
    assert b.stopped_early
    assert b.pruned_root == ["risky"]
    assert b.expansions == ["r"]
    assert b.best_action() == "safe"
    g = GraphSearch("r", lambda s: T.get(s, []), lambda s: s == "G", V.get, max_value_calls=50)
    g.run()
    assert "y" in g.expansions and g.best_action() == "safe"
