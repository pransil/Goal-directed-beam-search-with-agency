"""Mechanism tests for GraphSearch, the stripped-down `backup-select` planner."""
import random

import pytest

from graph_search import GraphSearch
from select_search import SelectBackupSearch


def random_mdp(seed, n=40):
    rng = random.Random(seed)
    T, V = {}, {}
    for i in range(n):
        s = f"s{i}"
        V[s] = rng.choice([0.0, rng.random(), rng.random(), rng.random()])
        acts = []
        for a in range(rng.randint(1, 3)):
            k = rng.randint(1, 3)
            ps = [rng.random() for _ in range(k)]
            tot = sum(ps) / (0.97 * rng.uniform(0.7, 1.0))
            for p in ps:
                acts.append((f"a{a}", p / tot, f"s{rng.randrange(n)}" if rng.random() > 0.05 else "G", None))
        T[s] = acts
    return T, V


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("calls", [10, 40, 150])
def test_same_expansions_and_answer_as_select_backup(seed, calls):
    """Dropping the ranked-list machinery changes nothing: same expansion
    order, same values spent, same action values as SelectBackupSearch."""
    T, V = random_mdp(seed)
    goal = lambda s: s == "G"
    ref = SelectBackupSearch(start="s0", outcomes=lambda s: T.get(s, []), info_actions=lambda s, u: (),
                             is_goal=goal, value=V.get, feasible=lambda s, a: True, budget=10 ** 6,
                             max_value_calls=calls, top_k=1, widen="all", verify_n=1,
                             final_reserve=0, goal_on_top=True, store_max=40)
    ref.run()
    g = GraphSearch("s0", lambda s: T.get(s, []), goal, V.get, max_value_calls=calls)
    g.run()
    assert g.expansions == ref.expansions
    assert g.value_calls == ref.value_calls
    qa, qb = g.action_values(), ref.action_values()
    assert qa.keys() == qb.keys()
    for a in qa:
        assert qa[a] == pytest.approx(qb[a], abs=1e-5)  # ref caps value iteration at 60 cold sweeps
    assert g.best_action() == ref.best_action()


def test_warm_started_backup_equals_cold_backup():
    T, V = random_mdp(7, n=60)
    goal = lambda s: s == "G"
    w = GraphSearch("s0", lambda s: T.get(s, []), goal, V.get, max_value_calls=150, warm=True)
    c = GraphSearch("s0", lambda s: T.get(s, []), goal, V.get, max_value_calls=150, warm=False)
    w.run(); c.run()
    assert w.expansions == c.expansions
    vw, vc = w.backup(), c.backup()
    for s in vc:
        assert vw[s] == pytest.approx(vc[s], abs=1e-7)


def test_each_state_costs_one_call_and_goals_are_free():
    calls = []
    T = {"S": [("a", 0.5, "A", None), ("a", 0.47, "G", None), ("b", 0.97, "A", None)],
         "A": [("x", 0.97, "S", None)]}
    V = {"S": 0.5, "A": 0.4}
    g = GraphSearch("S", lambda s: T.get(s, []), lambda s: s == "G",
                    lambda s: calls.append(s) or V[s], max_value_calls=10)
    g.run()
    assert sorted(calls) == ["A", "S"]           # A met 3 times, estimated once
    assert g.best_action() == "a"
