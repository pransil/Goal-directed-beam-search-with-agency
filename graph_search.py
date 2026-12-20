"""GraphSearch: the minimal planner behind `backup-select`, standalone.

Everything `backup-select` actually uses, and nothing else:

- a graph keyed by state, with one cached estimate per state (each new state
  costs one value call; a state met again is free);
- expectimax backup over the expanded (interior) states, V(s) = max_a sum p V(o)
  (probabilities already carry the discount), frontier states keep their
  estimate, goals are 1;
- selection: expand the open tip of the current greedy plan with the largest
  reach * V; when the greedy plan has no open tip, any open tip of the graph
  (`widen`).
- answer: argmax_a Q(root, a).

No ranked list, no guesses, collapses, reassessment, verify/racing, store_max or
goal_on_top: in SelectBackupSearch none of those are reached (its _run never
touches the path list).

Speed: the models of states are computed once; value iteration is warm-started
from the previous V and sweeps the newest states first (children before
parents), so after one expansion it usually converges in a few sweeps.
"""
import heapq
from typing import Any, Callable, Dict, List, Optional, Tuple


class _OutOfBudget(Exception):
    pass


class GraphSearch:
    def __init__(self, start, outcomes: Callable, is_goal: Callable, value: Callable,
                 max_value_calls: int = 150, widen: str = "all", tip_score: str = "rv",
                 sweeps: int = 60, tol: float = 1e-9, warm: bool = True, k: int = 1, **_ignored):
        self.start = start
        self.outcomes = outcomes
        self.is_goal = is_goal
        self.estimate = value
        self.max_value_calls = max_value_calls
        self.widen = widen
        self.tip_score = tip_score
        self.sweeps = sweeps
        self.tol = tol
        self.warm = warm
        self.k = k                                  # tips expanded per backup
        self.value_calls = 0
        self.cache: Dict[Any, float] = {}
        self.models: Dict[Any, Dict[Any, List[Tuple[float, Any]]]] = {}
        self.interior: Dict[Any, None] = {}      # insertion-ordered set
        self.expansions: List[Any] = []
        self.V: Dict[Any, float] = {}

    # ---- model and estimates ----
    def model(self, s):
        m = self.models.get(s)
        if m is None:
            m = {}
            for a, p, nxt, _tag in self.outcomes(s):
                m.setdefault(a, []).append((p, nxt))
            self.models[s] = m
        return m

    def value(self, s) -> float:
        if self.is_goal(s):
            return 1.0
        v = self.cache.get(s)
        if v is None:
            if self.value_calls >= self.max_value_calls:
                raise _OutOfBudget
            self.value_calls += 1
            v = self.cache[s] = self.estimate(s)
        return v

    def leaf(self, s) -> Optional[float]:
        return 1.0 if self.is_goal(s) else self.cache.get(s)

    def terminal(self, s) -> bool:
        v = self.leaf(s)
        return self.is_goal(s) or (v is not None and v <= 0.0) or not self.model(s)

    def expand(self, s) -> None:
        for outs in self.model(s).values():
            for _p, nxt in outs:
                self.value(nxt)
        self.interior[s] = None
        self.expansions.append(s)

    # ---- backup ----
    def q(self, s, V) -> Dict[Any, float]:
        out = {}
        for a, outs in self.model(s).items():
            tot = 0.0
            for p, nxt in outs:
                v = V[nxt] if nxt in V else self.leaf(nxt)
                tot += p * (v or 0.0)
            out[a] = tot
        return out

    def backup(self) -> Dict[Any, float]:
        V = self.V if self.warm else {}
        order = list(self.interior)[::-1]          # newest (deepest) first
        for s in order:
            if s not in V:
                V[s] = self.cache.get(s, 0.0)
        for _ in range(self.sweeps):
            delta = 0.0
            for s in order:
                new = max(self.q(s, V).values())
                d = abs(new - V[s])
                if d > delta:
                    delta = d
                V[s] = new
            if delta < self.tol:
                break
        self.V = V
        return V

    # ---- selection ----
    def tips(self, V, root_actions, all_actions=False) -> List[Tuple[float, Any]]:
        reach: Dict[Any, float] = {}
        heap, n = [], 0
        for a in root_actions:
            for p, nxt in self.model(self.start)[a]:
                if p > reach.get(nxt, 0.0):
                    reach[nxt] = p
                    heapq.heappush(heap, (-p, n, nxt)); n += 1
        done, tips = set(), []
        while heap:
            negr, _, s = heapq.heappop(heap)
            if s in done:
                continue
            done.add(s)
            r = -negr
            if s == self.start or self.terminal(s):
                continue
            if s not in self.interior:
                v = self.leaf(s) or 0.0
                tips.append((r * v if self.tip_score == "rv" else r, s))
                continue
            qs = self.q(s, V)
            acts = list(qs) if all_actions else [max(sorted(qs, key=str), key=qs.get)]
            for a in acts:
                for p, nxt in self.model(s)[a]:
                    if r * p > reach.get(nxt, 0.0):
                        reach[nxt] = r * p
                        heapq.heappush(heap, (-r * p, n, nxt)); n += 1
        return tips

    def pick(self, V) -> List[Any]:
        """widen: "all" (reference: plan, then other root actions, then whole
        graph), "graph" (plan, then whole graph), "none" (plan only, stop when
        closed), "flat" (whole graph always, no plan focus)."""
        qs = self.q(self.start, V)
        order = sorted(sorted(qs, key=str), key=qs.get, reverse=True)
        tiers = [] if self.widen == "flat" else [lambda: self.tips(V, order[:1])]
        if self.widen in ("all", "plans"):
            tiers.append(lambda: self.tips(V, order[1:]))
        if self.widen in ("all", "graph", "flat"):
            tiers.append(lambda: self.tips(V, order, all_actions=True))
        for tier in tiers:
            cand = [t for t in tier() if t[1] not in self.interior]
            if cand:
                cand.sort(key=lambda t: -t[0])
                return [s for _, s in cand[: self.k]]
        return []

    # ---- run ----
    def run(self):
        try:
            self.value(self.start)
            self.expand(self.start)
            while True:
                pick = self.pick(self.backup())
                if not pick:
                    break
                for s in pick:
                    self.expand(s)
        except _OutOfBudget:
            pass
        return None

    def action_values(self) -> Dict[Any, float]:
        if self.start not in self.interior:
            return {}
        return self.q(self.start, self.backup())

    def best_action(self):
        qs = self.action_values()
        if not qs:
            return None
        return max(sorted(qs, key=str), key=qs.get)
