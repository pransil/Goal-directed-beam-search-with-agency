"""Goal-directed pruned best-first search with periodic reassessment.

Each live node stores an estimate of the probability that the goal is still
reachable from its current state (a value estimate). Nodes are expanded
best-first by that estimate. Estimates are computed when a node is created
and refreshed every `reassess_every` expansions with fresh evidence. Nodes
below `prune_below` are dropped, and the frontier is capped at `beam`.
"""
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Tuple


@dataclass
class Node:
    state: Any
    steps: Tuple[Any, ...]
    p: float          # stored estimate of success from this state
    stamp: int        # expansion count when p was last computed


class PrunedSearch:
    def __init__(
        self,
        start: Any,
        expand: Callable[[Any], Iterable[Tuple[Any, Any]]],
        is_goal: Callable[[Any], bool],
        assess: Callable[[Any], float],
        beam: int = 8,
        prune_below: float = 0.05,
        reassess_every: int = 5,
        budget: int = 1000,
    ):
        """
        expand(state)  -> iterable of (action, next_state)
        is_goal(state) -> bool
        assess(state)  -> estimated probability the goal is reachable from state
        """
        self.start = start
        self.expand = expand
        self.is_goal = is_goal
        self.assess = assess
        self.beam = beam
        self.prune_below = prune_below
        self.reassess_every = reassess_every
        self.budget = budget
        self.pruned = 0
        self.reassessments = 0
        self.expansions = 0

    def _trim(self, frontier: List[Node]) -> List[Node]:
        kept = [n for n in frontier if n.p >= self.prune_below]
        self.pruned += len(frontier) - len(kept)
        kept.sort(key=lambda n: n.p, reverse=True)
        if len(kept) > self.beam:
            self.pruned += len(kept) - self.beam
            kept = kept[: self.beam]
        return kept

    def run(self) -> Optional[Node]:
        frontier = [Node(self.start, (), self.assess(self.start), 0)]
        while self.expansions < self.budget and frontier:
            if self.expansions and self.expansions % self.reassess_every == 0:
                # Reassessment: refresh stored estimates with current evidence.
                self.reassessments += 1
                for n in frontier:
                    n.p = self.assess(n.state)
                    n.stamp = self.expansions
                frontier = self._trim(frontier)
                if not frontier:
                    break
            frontier.sort(key=lambda n: n.p, reverse=True)
            cur = frontier.pop(0)
            self.expansions += 1
            for action, nxt in self.expand(cur.state):
                child = Node(nxt, cur.steps + (action,), 0.0, self.expansions)
                if self.is_goal(nxt):
                    return child
                child.p = self.assess(nxt)
                frontier.append(child)
            frontier = self._trim(frontier)
        return None
