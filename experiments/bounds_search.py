"""BoundsSearch: GraphSearch plus exact bounds on each root action's value.

Lower bound L(s): expectimax over the explored graph with every open tip at 0;
upper bound U(s): the same with every open tip at 1. Goals are 1, dead states
(estimate exactly 0) and states with no actions are 0 in both. Since the true
value of a tip lies in [0, 1], L <= V* <= U for every state, and since the
estimates also lie in [0, 1], L <= V_est <= U too.

A root action a is *out* when U(root, a) < max_b L(root, b): neither its true
value nor its estimated value can ever top the best action again, whatever is
learned later. The search

1. stops when only one root action is live (the answer can no longer change);
2. restricts the widening tiers (other plans, whole graph) to live root
   actions, and optionally (local=True) inside the graph to actions that are
   locally live (U(s,a) >= max_b L(s,b)), i.e. the decision-relevant frontier.
"""
from typing import Any, Dict, List, Tuple

from graph_search import GraphSearch


class BoundsSearch(GraphSearch):
    def __init__(self, *a, stop: bool = True, prune: bool = True, local: bool = False,
                 eps: float = 1e-12, every: int = 1, bsweeps: int = 500, **kw):
        super().__init__(*a, **kw)
        self.stop, self.prune, self.local, self.eps = stop, prune, local, eps
        self.L: Dict[Any, float] = {}
        self.U: Dict[Any, float] = {}
        self.stopped_early = False
        self.every, self.bsweeps, self.npick = every, bsweeps, 0
        self.root_live = None
        self.pruned_root: List[Any] = []

    def exact(self, s):
        """Exact value of a non-interior state, or None for an open tip."""
        if self.is_goal(s):
            return 1.0
        v = self.cache.get(s)
        if v is not None and v <= 0.0:
            return 0.0
        if s in self.models and not self.models[s]:
            return 0.0
        return None

    def qb(self, s, B, tip) -> Dict[Any, float]:
        out = {}
        for a, outs in self.model(s).items():
            tot = 0.0
            for p, nxt in outs:
                if nxt in B:
                    v = B[nxt]
                else:
                    e = self.exact(nxt)
                    v = tip if e is None else e
                tot += p * v
            out[a] = tot
        return out

    def bounds(self):
        # Any number of sweeps from L=0 / U=1 (warm or not) gives valid bounds:
        # value iteration is monotone from below for L and from above for U.
        order = list(self.interior)[::-1]
        for B, tip in ((self.L, 0.0), (self.U, 1.0)):
            for s in order:
                if s not in B:
                    B[s] = tip       # L from below / U from above: monotone, warm-start safe
            for _ in range(self.bsweeps):
                delta = 0.0
                for s in order:
                    qs = self.qb(s, B, tip)
                    new = max(qs.values()) if qs else 0.0
                    d = abs(new - B[s])
                    if d > delta:
                        delta = d
                    B[s] = new
                if delta < 1e-12:
                    break

    def live(self, s) -> List[Any]:
        ql, qu = self.qb(s, self.L, 0.0), self.qb(s, self.U, 1.0)
        best = max(ql.values())
        return [a for a in ql if qu[a] >= best - self.eps]

    def tips(self, V, root_actions, all_actions=False):
        if not (self.local and all_actions):
            return super().tips(V, root_actions, all_actions)
        # whole-graph tier restricted to locally live actions
        import heapq
        reach, heap, n = {}, [], 0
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
            for a in self.live(s):
                for p, nxt in self.model(s)[a]:
                    if r * p > reach.get(nxt, 0.0):
                        reach[nxt] = r * p
                        heapq.heappush(heap, (-r * p, n, nxt)); n += 1
        return tips

    def pick(self, V) -> List[Any]:
        if self.npick % self.every == 0:
            self.bounds()                 # stale bounds are looser but still valid
            self.root_live = set(self.live(self.start))
        self.npick += 1
        qs = self.q(self.start, V)
        order = sorted(sorted(qs, key=str), key=qs.get, reverse=True)
        live = self.root_live
        self.pruned_root = [a for a in order if a not in live]
        if self.stop and len(live) <= 1:
            self.stopped_early = True
            return []
        rest = [a for a in order[1:] if (a in live or not self.prune)]
        allr = [a for a in order if (a in live or not self.prune)]
        tiers = [lambda: self.tips(V, order[:1]),
                 lambda: self.tips(V, rest),
                 lambda: self.tips(V, allr, all_actions=True)]
        for tier in tiers:
            cand = [t for t in tier() if t[1] not in self.interior]
            if cand:
                cand.sort(key=lambda t: -t[0])
                return [s for _, s in cand[: self.k]]
        return []
