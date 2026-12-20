"""CountedRankedSearch that decides the first action by backing up values over
the explored state graph (expectimax / bounded value iteration), instead of
taking the first step of the single highest-PoS path.

Why: a single path's PoS scores one scenario of each action (the likeliest, or
one hypothesis branch), so an action whose outcomes are all decent can lose to
one lucky-looking branch of another action. Backing up uses every outcome the
model gives, the estimates of every frontier state already paid for, and the
deeper estimates of expanded states (which are less biased once they are near
the robot or near the goal).

Graph, not tree: the counted search prunes transpositions and caches one
estimate per state, so the explored structure is a graph keyed by state. Every
state whose expansion finished (all its children have estimates) is an
interior node: V(s) = max_a sum_o p_o V(o). Probabilities already include the
discount, so the iteration is a contraction and cycles are fine. Frontier
states keep their (cached) estimate; goals are 1.

`mix` blends the estimate of an interior node into its backed-up value,
V = mix * est + (1 - mix) * max_a Q, a guard against the max over noisy
children being optimistic (optimizer's curse).
"""
from typing import Any, Dict, Optional, Set

from counted_search import CountedRankedSearch


class BackupCountedSearch(CountedRankedSearch):
    def __init__(self, *args, mix: float = 0.0, sweeps: int = 60,
                 backup_root_only_if_expanded: bool = True, **kw):
        super().__init__(*args, **kw)
        self.mix = mix
        self.sweeps = sweeps
        self.interior: Set[Any] = set()

    def _children(self, parent):
        out = super()._children(parent)       # raises _OutOfBudget if unfinished
        self.interior.add(parent.state)
        return out

    def _model(self, state) -> Dict[Any, list]:
        acts: Dict[Any, list] = {}
        for a, p, nxt, _tag in self.outcomes(state):
            if not self.feasible(state, a):
                continue
            acts.setdefault(a, []).append((p, nxt))
        return acts

    def backed_up_values(self) -> Dict[Any, float]:
        """V over the explored graph by value iteration (interior nodes)."""
        model = {s: self._model(s) for s in self.interior}
        V: Dict[Any, float] = {}

        def leaf(s):
            if self.is_goal(s):
                return 1.0
            return self.cache.get(s, (None, 0))[0]

        for s in self.interior:
            V[s] = leaf(s) if leaf(s) is not None else 0.0
        for _ in range(self.sweeps):
            delta = 0.0
            for s, acts in model.items():
                best = None
                for a, outs in acts.items():
                    q = 0.0
                    ok = True
                    for p, nxt in outs:
                        v = V[nxt] if nxt in V else leaf(nxt)
                        if v is None:          # never estimated: cannot back up
                            ok = False
                            break
                        q += p * v
                    if ok and (best is None or q > best):
                        best = q
                if best is None:
                    continue
                est = leaf(s)
                new = best if est is None or not self.mix else self.mix * est + (1 - self.mix) * best
                delta = max(delta, abs(new - V[s]))
                V[s] = new
            if delta < 1e-9:
                break
        return V

    def action_values(self) -> Dict[Any, float]:
        if self.start not in self.interior:
            return {}
        V = self.backed_up_values()
        q: Dict[Any, float] = {}
        for a, outs in self._model(self.start).items():
            tot = 0.0
            for p, nxt in outs:
                v = 1.0 if self.is_goal(nxt) else V.get(nxt, self.cache.get(nxt, (None, 0))[0])
                if v is None:
                    tot = None
                    break
                tot += p * v
            if tot is not None:
                q[a] = tot
        return q

    def best_action(self) -> Optional[Any]:
        q = self.action_values()
        if not q:
            return None
        return max(sorted(q, key=str), key=q.get)
