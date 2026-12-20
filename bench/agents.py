"""Decision makers for closed-loop benchmark episodes.

Each agent is called once per real step with the real (known) state and returns
an action. Search agents plan from scratch with a budget of value-estimate calls
and take the first real action of the best path they found.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, Optional

from ranked_search import RankedSearch


def first_action(path) -> Optional[Any]:
    if path is None:
        return None
    for step in path.steps:
        if isinstance(step, tuple) and step and step[0] == "assume":
            continue
        return step
    return None


class Agent:
    name = "agent"
    fallbacks = 0

    def reset(self, problem) -> None:
        self.p = problem
        self.fallbacks = 0

    def act(self, state) -> Any:  # pragma: no cover
        raise NotImplementedError

    def _fallback(self, state) -> Any:
        self.fallbacks += 1
        actions = sorted({a for a, *_ in self.p.transitions(state)}, key=str)
        return random.Random(hash(str(state))).choice(actions)


class Oracle(Agent):
    name = "oracle"

    def act(self, state):
        q = self.p.Q(state)
        return max(sorted(q, key=str), key=q.get)


class Greedy(Agent):
    """One-step lookahead on the estimate: argmax_a sum_p p * est(next)."""
    name = "greedy"

    def act(self, state):
        acc: Dict[Any, float] = {}
        for a, p, nxt, _ in self.p.transitions(state):
            acc[a] = acc.get(a, 0.0) + p * self.p.estimate(nxt)
        if not acc:
            return self._fallback(state)
        return max(sorted(acc, key=str), key=acc.get)


class Search(Agent):
    """RankedSearch with a value-call budget per decision."""

    def __init__(self, name: str, calls: int = 150, **search_kw):
        self.name = name
        self.calls = calls
        self.kw = search_kw

    def make(self, state) -> RankedSearch:
        p = self.p
        kw = dict(budget=10 ** 6, max_value_calls=self.calls)
        kw.update(self.kw)
        return RankedSearch(
            start=state,
            outcomes=p.transitions,
            info_actions=lambda s, u: (),
            is_goal=p.is_goal,
            value=p.estimate,
            feasible=lambda s, a: True,
            belief=p.belief,
            assume=p.assume,
            **kw,
        )

    def act(self, state):
        s = self.make(state)
        result = s.run()
        a = first_action(result) or first_action(s.best)
        if a is None:
            return self._fallback(state)
        return a


def standard_agents(calls: int = 150):
    return [
        Oracle(),
        Greedy(),
        Search("beam", calls, top_k=3, store_max=3, reassess_every=10 ** 9),
        Search("ranked", calls, top_k=3, store_max=40, reassess_every=10 ** 9),
        Search("ranked+reassess", calls, top_k=3, store_max=40, reassess_every=3),
        CountedSearch("counted", calls, verify_n=1, final_reserve=0, goal_on_top=True,
                      top_k=3, store_max=40, reassess_every=10 ** 9),
        BackupCountedSearch("counted+backup", calls, verify_n=1, final_reserve=0,
                            goal_on_top=True, top_k=3, store_max=40, reassess_every=10 ** 9),
        SelectBackupAgent("backup-select", calls, top_k=1, widen="all", verify_n=1,
                          final_reserve=0, goal_on_top=True, store_max=40,
                          reassess_every=10 ** 9),
        GraphAgent("graph", calls),
    ]


class CountedSearch(Search):
    """Search with a sample-counting estimate cache (counted_search.py).
    keep_cache: remember estimates across decisions within an episode."""

    def __init__(self, name: str, calls: int = 150, keep_cache: bool = False, **search_kw):
        super().__init__(name, calls, **search_kw)
        self.keep_cache = keep_cache

    def reset(self, problem) -> None:
        super().reset(problem)
        self.cache = {}

    def make(self, state):
        from counted_search import CountedRankedSearch
        p = self.p
        kw = dict(budget=10 ** 6, max_value_calls=self.calls)
        kw.update(self.kw)
        return CountedRankedSearch(
            start=state, outcomes=p.transitions, info_actions=lambda s, u: (),
            is_goal=p.is_goal, value=p.estimate, feasible=lambda s, a: True,
            belief=p.belief, assume=p.assume,
            cache=self.cache if self.keep_cache else {}, **kw)


class BackupCountedSearch(CountedSearch):
    """`counted`, but the first action is argmax of the expectimax backup over
    the explored state graph (backup_search.py)."""

    def __init__(self, name: str, calls: int = 150, mix: float = 0.0, **search_kw):
        super().__init__(name, calls, **search_kw)
        self.mix = mix

    def make(self, state):
        from backup_search import BackupCountedSearch as B
        p = self.p
        kw = dict(budget=10 ** 6, max_value_calls=self.calls)
        kw.update(self.kw)
        return B(start=state, outcomes=p.transitions, info_actions=lambda s, u: (),
                 is_goal=p.is_goal, value=p.estimate, feasible=lambda s, a: True,
                 belief=p.belief, assume=p.assume, mix=self.mix,
                 cache=self.cache if self.keep_cache else {}, **kw)

    def act(self, state):
        s = self.make(state)
        result = s.run()
        a = s.best_action() or first_action(result) or first_action(s.best)
        if a is None:
            return self._fallback(state)
        return a


class SelectBackupAgent(BackupCountedSearch):
    """`counted+backup`, but the budget is spent AO*-style: expand the open tips
    of the current best (backed-up) plan, by reach probability x value
    (select_search.py)."""

    def __init__(self, name: str, calls: int = 150, explore: float = 0.0,
                 tip_score: str = "rv", widen: bool = True, **search_kw):
        super().__init__(name, calls, **search_kw)
        self.sel = dict(explore=explore, tip_score=tip_score, widen=widen)

    def make(self, state):
        from select_search import SelectBackupSearch as S
        p = self.p
        kw = dict(budget=10 ** 6, max_value_calls=self.calls)
        kw.update(self.kw)
        return S(start=state, outcomes=p.transitions, info_actions=lambda s, u: (),
                 is_goal=p.is_goal, value=p.estimate, feasible=lambda s, a: True,
                 belief=p.belief, assume=p.assume, mix=self.mix,
                 cache=self.cache if self.keep_cache else {}, **self.sel, **kw)


class GraphAgent(Agent):
    """The final design in one module (graph_search.GraphSearch): one cached
    estimate per state, expectimax backup over the explored graph, expansion of
    the open tips of the backed-up plan, argmax Q at the root. Makes the same
    decisions as `backup-select` with about a third of the CPU."""

    def __init__(self, name: str = "graph", calls: int = 150, **kw):
        self.name, self.calls, self.kw = name, calls, kw

    def act(self, state):
        from graph_search import GraphSearch
        p = self.p
        s = GraphSearch(state, p.transitions, p.is_goal, p.estimate,
                        max_value_calls=self.calls, **self.kw)
        s.run()
        a = s.best_action()
        return a if a is not None else self._fallback(state)
