"""FlipSearch: GraphSearch whose selection targets the tips whose estimate
errors could flip the root decision (value-of-information tip selection).

For every root action a, follow a's greedy sub-plan and collect its open tips t
with their reach r_a(t) (the sensitivity dQ(root,a)/dV(t)). Model the tip's
estimate error in log-odds as N(mu, sigma^2):

- sigma: a prior error scale of the estimator (log-odds);
- mu = kappa * max(0, logit(parent estimate) - logit(V(t))): a tip that sits
  below its parent's own estimate is more likely low-biased (the search sorts
  the estimator's errors: the low leaves are the ones it never revisits).

By the delta method Q(root,a) moves by r * v(1-v) * N(mu, sigma^2). A tip under
a non-chosen action is worth expanding if that could lift Q(a) above Q(best);
a tip under the chosen action if it could drop Q(best) below the runner-up.
Score = expected gain of the flip, E[max(0, X - gap)] (or E[max(0, -X - gap)]),
plus a tiny r*V tie-break. The tip with the largest score is expanded.
When no root action's plan has an open tip, fall back to the whole graph
(reference `widen` tier, r*V).
"""
import heapq
import math
from typing import Any, Dict, List, Tuple

from graph_search import GraphSearch


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


_SQ2PI = math.sqrt(2 * math.pi)


def _exp_excess(mean, sd, gap):
    """E[max(0, X - gap)] for X ~ N(mean, sd^2)."""
    if sd <= 1e-12:
        return max(0.0, mean - gap)
    z = (mean - gap) / sd
    pdf = math.exp(-0.5 * z * z) / _SQ2PI
    cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return (mean - gap) * cdf + sd * pdf


class FlipSearch(GraphSearch):
    def __init__(self, *args, sigma: float = 1.0, kappa: float = 0.5, eps: float = 1e-3,
                 mix: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.sigma, self.kappa, self.eps, self.mix = sigma, kappa, eps, mix
        self.last_scores: List[Tuple[float, Any, Any]] = []   # (score, root action, tip)

    def plan_tips(self, V, a) -> List[Tuple[float, Any, Any]]:
        """Open tips of root action a's greedy sub-plan: (reach, tip, parent)."""
        reach: Dict[Any, float] = {}
        parent: Dict[Any, Any] = {}
        heap, n = [], 0
        for p, nxt in self.model(self.start)[a]:
            if p > reach.get(nxt, 0.0):
                reach[nxt] = p
                parent[nxt] = self.start
                heapq.heappush(heap, (-p, n, nxt)); n += 1
        done, out = set(), []
        while heap:
            negr, _, s = heapq.heappop(heap)
            if s in done:
                continue
            done.add(s)
            r = -negr
            if s == self.start or self.terminal(s):
                continue
            if s not in self.interior:
                out.append((r, s, parent[s]))
                continue
            qs = self.q(s, V)
            b = max(sorted(qs, key=str), key=qs.get)
            for p, nxt in self.model(s)[b]:
                if r * p > reach.get(nxt, 0.0):
                    reach[nxt] = r * p
                    parent[nxt] = s
                    heapq.heappush(heap, (-r * p, n, nxt)); n += 1
        return out

    def flip_score(self, r, tip, par, gap, best) -> float:
        v = self.leaf(tip) or 0.0
        pv = self.cache.get(par, v)
        mu = self.kappa * max(0.0, _logit(pv) - _logit(v))
        slope = r * v * (1 - v)
        mean, sd = slope * mu, slope * self.sigma
        if best:   # chosen action: an error that drops Q(best) below the runner-up
            return _exp_excess(-mean, sd, gap)
        return _exp_excess(mean, sd, gap)

    def pick(self, V) -> List[Any]:
        qs = self.q(self.start, V)
        order = sorted(sorted(qs, key=str), key=qs.get, reverse=True)
        best = order[0]
        q2 = qs[order[1]] if len(order) > 1 else -1.0
        cand: Dict[Any, float] = {}
        scores = []
        for a in order:
            gap = max(self.eps, (qs[best] - q2) if a == best else (qs[best] - qs[a]))
            for r, t, par in self.plan_tips(V, a):
                if t in self.interior:
                    continue
                sc = self.flip_score(r, t, par, gap, a == best)
                sc += self.mix * r * (self.leaf(t) or 0.0) + 1e-9 * r * (self.leaf(t) or 0.0)
                scores.append((sc, a, t))
                if sc > cand.get(t, -1.0):
                    cand[t] = sc
        self.last_scores = sorted(scores, key=lambda x: -x[0])
        if cand:
            ranked = sorted(cand.items(), key=lambda kv: -kv[1])
            return [s for s, _ in ranked[: self.k]]
        tips = [t for t in self.tips(V, order, all_actions=True) if t[1] not in self.interior]
        tips.sort(key=lambda t: -t[0])
        return [s for _, s in tips[: self.k]]
