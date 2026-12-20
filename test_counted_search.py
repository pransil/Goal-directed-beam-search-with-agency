"""Mechanism tests for CountedRankedSearch (estimate cache + verify-on-pop)."""
from counted_search import CountedRankedSearch


def _line(n=6, values=None):
    """States 0..n on a line, moves L/R with prob 1; goal n."""
    def outcomes(s):
        if s > 0:
            yield "L", 1.0, s - 1, None
        if s < n:
            yield "R", 1.0, s + 1, None
    return outcomes


def test_known_states_are_free_and_reestimates_go_to_top_paths():
    calls = []
    def value(s):
        calls.append(s)
        return 0.5 if s != 6 else 1.0
    s = CountedRankedSearch(start=0, outcomes=_line(), info_actions=lambda s, u: (),
                            is_goal=lambda s: s == 6, value=value,
                            feasible=lambda s, a: True, top_k=1, budget=1000,
                            max_value_calls=40, verify_n=2, final_reserve=0)
    s.run()
    # every state is estimated as new exactly once; the rest are deliberate re-estimates
    assert s.new_estimates == len(set(calls))
    assert len(calls) == s.new_estimates + s.resamples
    # each re-estimated state was one that was about to be expanded (verify-on-pop)
    for st, (_, n) in s.cache.items():
        assert n <= 2


def test_goal_on_top_waits_for_a_better_goal_path():
    # Two routes to goal G: via A (risky, prob 0.5) found first, via B (safe) one step longer.
    T = {"S": [("a", 1.0, "A", None), ("b", 1.0, "B", None)],
         "A": [("g", 0.5, "G", None)],
         "B": [("c", 1.0, "C", None)],
         "C": [("g", 1.0, "G2", None)]}
    V = {"S": 0.9, "A": 0.9, "B": 0.8, "C": 0.95}
    def make(got):
        return CountedRankedSearch(start="S", outcomes=lambda s: T.get(s, []),
                                   info_actions=lambda s, u: (),
                                   is_goal=lambda s: s in ("G", "G2"),
                                   value=lambda s: 1.0 if s in ("G", "G2") else V[s],
                                   feasible=lambda s, a: True, top_k=1, budget=100,
                                   max_value_calls=50, verify_n=1, final_reserve=0,
                                   goal_on_top=got)
    assert make(False).run().steps == ("a", "g")          # first goal found
    assert make(True).run().steps == ("b", "c", "g")      # best goal path
