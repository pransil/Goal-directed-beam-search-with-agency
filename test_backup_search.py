"""Mechanism tests for BackupCountedSearch (expectimax over the explored graph)."""
import pytest

from backup_search import BackupCountedSearch

# From S: action A has two random outcomes A1, A2 (each worth 0.8, E = 0.8);
# action B is deterministic to B (0.6). A1 and A2 lead to the same state M
# (a transposition), which is expanded once.
T = {
    "S": [("A", 0.5, "A1", None), ("A", 0.5, "A2", None), ("B", 1.0, "B", None)],
    "A1": [("m", 0.9, "M", None)],
    "A2": [("m", 0.9, "M", None)],
}
V = {"S": 0.5, "A1": 0.8, "A2": 0.8, "B": 0.6, "M": 0.9}


def make(**kw):
    kw.setdefault("max_value_calls", 50)
    return BackupCountedSearch(start="S", outcomes=lambda s: T.get(s, []),
                               info_actions=lambda s, u: (), is_goal=lambda s: False,
                               value=V.get, feasible=lambda s, a: True, top_k=3,
                               budget=10, verify_n=1, final_reserve=0, **kw)


def test_all_outcomes_backed_up_over_graph_with_transposition():
    s = make()
    s.run()
    assert {"S", "A1", "A2"} <= s.interior
    q = s.action_values()
    # A1 and A2 are interior: each is worth 0.9 * V(M) = 0.81, so Q(A) = 0.81
    assert q["A"] == pytest.approx(0.5 * 0.81 + 0.5 * 0.81)
    assert q["B"] == pytest.approx(0.6)
    assert s.best_action() == "A"


def test_unfinished_root_expansion_gives_no_backup():
    s = make(max_value_calls=2)      # root + one child only
    s.run()
    assert "S" not in s.interior
    assert s.best_action() is None


def test_cycles_converge():
    # two states that loop into each other with discount 0.9, one exit to X (0.5)
    T2 = {"P": [("go", 0.9, "Q", None), ("exit", 0.9, "X", None)],
          "Q": [("go", 0.9, "P", None)]}
    V2 = {"P": 0.3, "Q": 0.3, "X": 0.5}
    s = BackupCountedSearch(start="P", outcomes=lambda st: T2.get(st, []),
                            info_actions=lambda st, u: (), is_goal=lambda st: False,
                            value=V2.get, feasible=lambda st, a: True, top_k=3,
                            budget=10, max_value_calls=50, verify_n=1, final_reserve=0)
    s.run()
    v = s.backed_up_values()
    assert v["P"] == pytest.approx(0.45)          # exit now beats looping
    assert s.best_action() == "exit"


def test_backup_overrides_best_single_scenario_path():
    # A's outcomes are hypothesis branches (each PoS 0.5 * 0.8 = 0.4 as a path),
    # so the best single path is B (0.6), but the expectation of A is 0.8.
    T3 = {"S": [("A", 0.5, "A1", ("u", 1)), ("A", 0.5, "A2", ("u", 2)), ("B", 1.0, "B", None)]}
    V3 = {"S": 0.5, "A1": 0.8, "A2": 0.8, "B": 0.6}
    s = BackupCountedSearch(start="S", outcomes=lambda st: T3.get(st, []),
                            info_actions=lambda st, u: (), is_goal=lambda st: False,
                            value=V3.get, feasible=lambda st, a: True, top_k=3,
                            budget=10, max_value_calls=50, verify_n=1, final_reserve=0)
    s.run()
    assert s.best.steps == ("B",)
    assert s.best_action() == "A"
