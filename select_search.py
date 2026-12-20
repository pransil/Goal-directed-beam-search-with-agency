"""Backup-driven selection (AO*/RTDP-like) on top of the counted backup search.

`counted+backup` grows the explored graph by path PoS (weight * own estimate of
a single scenario path) and only uses the expectimax backup at the very end to
pick the root action. Here the backup also decides WHERE to spend the budget:

    loop until the value-call budget is spent:
        V      <- expectimax backup over the explored state graph
        policy <- greedy w.r.t. V (the current best partial plan, all outcomes)
        tips   <- unexpanded, non-terminal states reachable under that policy,
                  each with reach probability r (best path probability, which
                  includes the discount and the outcome probabilities)
        expand the `top_k` tips with the largest  r * V(tip)  (their share of
                  the root's value: what a wrong estimate there could change)
    answer: argmax_a Q(root, a)

So the budget goes to the frontier of the plan the agent would actually follow,
weighted by how much of the root value rests on each estimate, and the backed-up
(not single-path) values decide which branch that is. Optional `explore` also
puts the tips of the runner-up root action in the candidate list (scored by
explore * r * V), a guard against locking onto an overestimated branch.

If the best plan has no open tips (all its leaves are goals/dead), the search
stops early: more expansion cannot change the chosen first action under the
current estimates (the AO* termination rule).
"""
import heapq
from typing import Any, Dict, List, Optional, Tuple

from backup_search import BackupCountedSearch
from ranked_search import Path, _OutOfBudget


class SelectBackupSearch(BackupCountedSearch):
    def __init__(self, *args, explore: float = 0.0, tip_score: str = "rv",
                 widen: bool = True, **kw):
        super().__init__(*args, **kw)
        self.explore = explore
        self.tip_score = tip_score
        self.widen = widen
        self.expansions: List[Any] = []        # states expanded, in order
        self._models: Dict[Any, Dict[Any, list]] = {}

    # ---- graph ----
    def _m(self, s):
        if s not in self._models:
            self._models[s] = self._model(s)
        return self._models[s]

    def _leaf(self, s) -> Optional[float]:
        if self.is_goal(s):
            return 1.0
        return self.cache.get(s, (None, 0))[0]

    def _terminal(self, s) -> bool:
        v = self._leaf(s)
        return self.is_goal(s) or (v is not None and v <= 0.0) or not self._m(s)

    def _expand(self, s) -> None:
        """Estimate every outcome of every action of s (raises if budget ends)."""
        for a, outs in self._m(s).items():
            for p, nxt in outs:
                if not self.is_goal(nxt):
                    self.value(nxt)
        self.interior.add(s)
        self.expansions.append(s)

    def _q(self, s, V) -> Dict[Any, float]:
        q = {}
        for a, outs in self._m(s).items():
            tot = 0.0
            for p, nxt in outs:
                v = V[nxt] if nxt in V else self._leaf(nxt)
                tot += p * (0.0 if v is None else v)
            q[a] = tot
        return q

    def _tips(self, V, root_actions, all_actions: bool = False) -> List[Tuple[float, Any]]:
        """Open tips under the greedy policy, starting with root_actions,
        with max reach probability (Dijkstra on -log p; cycle-safe)."""
        reach: Dict[Any, float] = {}
        heap: List[Tuple[float, int, Any]] = []
        n = 0
        for a in root_actions:
            for p, nxt in self._m(self.start)[a]:
                if p > reach.get(nxt, 0.0):
                    reach[nxt] = p
                    heapq.heappush(heap, (-p, n, nxt)); n += 1
        done = set()
        tips = []
        while heap:
            negr, _, s = heapq.heappop(heap)
            if s in done:
                continue
            done.add(s)
            r = -negr
            if s == self.start or self._terminal(s):
                continue
            if s not in self.interior:
                v = self._leaf(s) or 0.0
                sc = {"rv": r * v, "r": r, "rvu": r * v * (1 - v),
                      "ru": r * (v * (1 - v)) ** 0.5}[self.tip_score]
                tips.append((sc, s))
                continue
            q = self._q(s, V)
            acts = list(q) if all_actions else [max(sorted(q, key=str), key=q.get)]
            for p, nxt in [o for a in acts for o in self._m(s)[a]]:
                if r * p > reach.get(nxt, 0.0):
                    reach[nxt] = r * p
                    heapq.heappush(heap, (-r * p, n, nxt)); n += 1
        return tips

    # ---- search ----
    def _run(self) -> Optional[Path]:
        self.value(self.start)
        try:
            self._expand(self.start)
            for rnd in range(self.budget):
                self.round = rnd
                V = self.backed_up_values()
                q = self._q(self.start, V)
                order = sorted(sorted(q, key=str), key=q.get, reverse=True)
                cand = [(sc, s) for sc, s in self._tips(V, order[:1])]
                if self.explore and len(order) > 1:
                    cand += [(self.explore * sc, s) for sc, s in self._tips(V, order[1:2])]
                seen, pick = set(), []
                for sc, s in sorted(cand, key=lambda x: -x[0]):
                    if s not in seen and s not in self.interior:
                        seen.add(s)
                        pick.append(s)
                if not pick and self.widen:
                    # best plan closed: spend the rest on the other root actions
                    alt = self._tips(V, order[1:])
                    if not [t for t in alt if t[1] not in self.interior] and self.widen == "all":
                        alt = self._tips(V, order, all_actions=True)
                    for sc, s in sorted(alt, key=lambda x: -x[0]):
                        if s not in seen and s not in self.interior:
                            seen.add(s)
                            pick.append(s)
                if not pick:
                    break                      # nothing open (AO* stop)
                for s in pick[: self.top_k]:
                    self._expand(s)
        except _OutOfBudget:
            pass
        return None

    def best_action(self):
        return super().best_action()
