"""RankedSearch that spends its value-estimate budget deliberately.

The plain search calls the estimator every time it meets a state, so in graphs
with transpositions (and when an action's outcomes are re-valued for the
expectation) most of the budget goes to unplanned re-estimates of the same few
states. Here every estimate goes through a cache that keeps each state's mean
and sample count:

- Meeting a known state is free: the cached mean is used (and every stored path
  sees the latest mean of its state at each sort).
- New states cost one call each (exploration).
- Re-estimates are spent only where they can change the decision
  ("verify on pop"): before a path is expanded, its state must have at least
  `verify_n` samples, and before the search answers, the best paths of the two
  leading first actions are re-estimated (racing) with a reserved part of the
  budget, `final_reserve`.

Values of exactly 0 or 1 (dead ends, goal) are treated as certain.
"""
from typing import Any, Dict, List, Optional, Tuple

from ranked_search import Path, RankedSearch, _OutOfBudget


class CountedRankedSearch(RankedSearch):
    def __init__(self, *args, verify_n: int = 2, final_reserve: int = 20,
                 final_n: int = 4, goal_on_top: bool = False, cache: Optional[Dict[Any, Tuple[float, int]]] = None,
                 **kw):
        super().__init__(*args, **kw)
        self.verify_n = verify_n
        self.final_reserve = final_reserve
        self.final_n = final_n
        self.goal_on_top = goal_on_top
        self.cache: Dict[Any, Tuple[float, int]] = {} if cache is None else cache
        self.resamples = 0
        self.new_estimates = 0

    # ---- estimates ----
    def _call(self, state: Any) -> float:
        v = RankedSearch.value(self, state)          # counts against the budget
        _, n = self.cache.get(state, (0.0, 0))
        self.cache[state] = (v, n + 1)               # estimator returns the running mean
        return v

    def value(self, state: Any) -> float:
        if state in self.cache:
            return self.cache[state][0]
        self.new_estimates += 1
        return self._call(state)

    def samples(self, state: Any) -> int:
        return self.cache.get(state, (0.0, 0))[1]

    def certain(self, state: Any) -> bool:
        v = self.cache.get(state, (0.5, 0))[0]
        return v <= 0.0 or v >= 1.0

    def needs(self, state: Any, n: int) -> bool:
        return not self.certain(state) and self.samples(state) < n

    def resample(self, state: Any) -> None:
        self.resamples += 1
        self._call(state)

    def _left(self) -> int:
        if self.max_value_calls is None:
            return 10 ** 9
        return self.max_value_calls - self.value_calls

    def _refresh(self, store: List[Path]) -> None:
        """Free: every stored path sees the latest mean of its state."""
        for p in store:
            if p.state in self.cache:
                p.value = self.cache[p.state][0]

    # ---- search ----
    def _sorted(self, store: List[Path]) -> List[Path]:
        self._refresh(store)
        store = [p for p in store if p.pos >= self.min_pos]
        store.sort(key=lambda p: p.pos, reverse=True)
        return store

    def _verify_top(self, store: List[Path], k: int, n: int, reserve: int) -> List[Path]:
        """Re-estimate the top-k paths until each has n samples (or budget hits reserve)."""
        while True:
            store = self._sorted(store)
            todo = [p for p in store[:k] if self.needs(p.state, n)]
            if not todo or self._left() <= reserve:
                return store
            self.resample(todo[0].state)

    def _first(self, p: Path):
        for step in p.steps:
            if isinstance(step, tuple) and step and step[0] == "assume":
                continue
            return step
        return None

    def _final_race(self, store: List[Path]) -> None:
        """Spend what is left on the leading paths of the two best first actions."""
        while self._left() > 0:
            store = self._sorted(store)
            leaders, seen = [], set()
            for p in store:
                a = self._first(p)
                if a is None or a in seen:
                    continue
                seen.add(a)
                leaders.append(p)
                if len(leaders) == 2:
                    break
            todo = [p for p in leaders if self.needs(p.state, self.final_n)]
            if not todo:
                break
            self.resample(min(todo, key=lambda p: self.samples(p.state)).state)
        store = self._sorted(store)
        if store:
            self.best = store[0]

    def _run(self) -> Optional[Path]:
        store = [Path(self.start, (), 1.0, self.value(self.start))]
        self._reached = {self.start: store[0].pos}
        active: List[Path] = []
        try:
            for rnd in range(self.budget):
                self.round = rnd
                if self.on_round:
                    self.on_round(rnd)
                store = self._verify_top(store, self.top_k, self.verify_n, self.final_reserve)
                del store[self.store_max:]
                if not store:
                    return None
                self.best = store[0]
                if self.goal_on_top and self.is_goal(store[0].state):
                    return store[0]       # no open path can beat it any more
                if self._left() <= self.final_reserve:
                    break
                active, store = store[: self.top_k], store[self.top_k:]
                grew = False
                for parent in active:
                    if self.is_goal(parent.state):
                        continue
                    for child in self._children(parent):
                        if self.is_goal(child.state) and not self.goal_on_top:
                            return child
                        # Transpositions: a path to a state already reached
                        # with at least this PoS adds nothing.
                        key = child.state
                        if self._reached.get(key, -1.0) >= child.pos:
                            continue
                        self._reached[key] = child.pos
                        store.append(child)
                        grew = True
                active = []
                if not grew and not store:
                    break
        except _OutOfBudget:
            store = active + store
        try:
            self._final_race(store)
        except _OutOfBudget:
            pass
        return None
