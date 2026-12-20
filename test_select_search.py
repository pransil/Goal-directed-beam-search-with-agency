"""Mechanism tests for SelectBackupSearch (expansion driven by the backed-up plan)."""
import pytest

from select_search import SelectBackupSearch


def make(T, V, goal=lambda s: False, **kw):
    kw.setdefault("max_value_calls", 50)
    kw.setdefault("top_k", 1)
    return SelectBackupSearch(start="S", outcomes=lambda s: T.get(s, []),
                              info_actions=lambda s, u: (), is_goal=goal,
                              value=V.get, feasible=lambda s, a: True,
                              budget=100, verify_n=1, final_reserve=0, **kw)


def test_expands_tips_of_backed_up_plan_not_best_single_path():
    # A has 4 equally likely outcomes, each worth 0.7 (E = 0.7); as single
    # paths each has PoS 0.25 * 0.7 = 0.175. B is deterministic, worth 0.5.
    # Path-PoS selection would expand B first; the backed-up plan is A, so the
    # A outcomes must be expanded first, the likeliest-reached first.
    T = {"S": [("A", 0.25, f"A{i}", None) for i in range(4)] + [("B", 1.0, "B", None)]}
    for i in range(4):
        T[f"A{i}"] = [("x", 0.9, f"X{i}", None)]
    T["B"] = [("x", 0.9, "Y", None)]
    V = {"S": 0.5, "B": 0.5, "Y": 0.5, **{f"A{i}": 0.7 for i in range(4)},
         **{f"X{i}": 0.7 for i in range(4)}}
    s = make(T, V, max_value_calls=1 + 5 + 4)   # root + its children + 4 expansions
    s.run()
    assert s.expansions[0] == "S"
    assert set(s.expansions[1:5]) == {"A0", "A1", "A2", "A3"}
    assert "B" not in s.interior
    assert s.best_action() == "A"


def test_selection_follows_backup_when_deeper_estimates_disagree():
    # A looks best at depth 1 (0.8 vs 0.6), but A's successor is a dead end
    # (0.0). Once A is expanded its backed-up value drops to 0, so the next
    # expansion must move to B's branch, and the answer is B.
    T = {"S": [("A", 1.0, "A", None), ("B", 1.0, "B", None)],
         "A": [("a", 0.9, "DA", None)],
         "B": [("b", 0.9, "DB", None)],
         "DB": [("b", 0.9, "G", None)]}
    V = {"S": 0.5, "A": 0.8, "B": 0.6, "DA": 0.0, "DB": 0.7}
    s = make(T, V, goal=lambda st: st == "G")
    s.run()
    assert s.expansions[:3] == ["S", "A", "B"]
    assert s.best_action() == "B"
    assert s.action_values()["A"] == pytest.approx(0.0)


def test_stops_when_best_plan_is_closed_without_widen():
    # S -a-> G (goal) with certainty: the plan is closed after one expansion.
    T = {"S": [("a", 0.9, "G", None), ("b", 1.0, "B", None)], "B": [("b", 0.9, "C", None)]}
    V = {"S": 0.5, "B": 0.3, "C": 0.3}
    s = make(T, V, goal=lambda st: st == "G", widen=False)
    s.run()
    assert s.expansions == ["S"]
    assert s.best_action() == "a"
    w = make(T, V, goal=lambda st: st == "G", widen=True)
    w.run()
    assert "B" in w.interior          # widen spends the rest on other actions
    assert w.best_action() == "a"


def test_widen_all_spends_budget_off_policy_once_every_root_plan_is_closed():
    # Both root plans close (a -> goal; b -> B -> D, which has no moves), but B has an
    # untried action c leading to an open state: widen="all" expands it.
    T = {"S": [("a", 0.9, "G", None), ("b", 1.0, "B", None)],
         "B": [("d", 0.9, "D", None), ("c", 0.5, "C", None)], "C": [("e", 0.9, "E", None)]}
    V = {"S": 0.5, "B": 0.3, "D": 0.5, "C": 0.2, "E": 0.2}   # D: no moves (closed)
    s = make(T, V, goal=lambda st: st == "G", widen=True)
    s.run()
    assert "C" not in s.interior
    w = make(T, V, goal=lambda st: st == "G", widen="all")
    w.run()
    assert "C" in w.interior and w.best_action() == "a"
