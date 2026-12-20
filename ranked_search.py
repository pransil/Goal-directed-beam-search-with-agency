"""Ranked-list search over scenario paths.

- One list of all candidate paths, sorted by PoS = weight * value.
- Each round, only the top_k paths are expanded. Everything else stays on the
  list (dormant) and can move back up if its PoS rises.
- weight is the probability of the branch history (scenario likelihood).
- value is the estimated probability of success from the path's current state.
- A physics filter removes impossible actions before they enter the list.
- If a path's next step depends on an unknown, the system looks for an
  information-gathering action. If none exists, it records a question.
"""
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Tuple


@dataclass
class Path:
    state: Any
    steps: Tuple[Any, ...]
    weight: float   # probability of this branch history
    value: float    # estimated probability of success from `state`

    @property
    def pos(self) -> float:
        return self.weight * self.value


class RankedSearch:
    def __init__(
        self,
        start: Any,
        outcomes: Callable[[Any], Iterable[Tuple[Any, float, Any, Optional[str]]]],
        info_actions: Callable[[Any, str], Iterable[Tuple[Any, float, Any, None]]],
        is_goal: Callable[[Any], bool],
        value: Callable[[Any], float],
        feasible: Callable[[Any, Any], bool],
        top_k: int = 3,
        store_max: int = 40,
        reassess_every: int = 3,
        budget: int = 60,
        min_pos: float = 1e-6,
        on_round: Optional[Callable[[int], None]] = None,
    ):
        """
        outcomes(state)        -> (action, prob, next_state, unknown_or_None)
        info_actions(state, u) -> (action, prob, next_state, None) that reveal u
        is_goal(state)         -> bool
        value(state)           -> estimated success probability from state
        feasible(state, action)-> physics check
        """
        self.start = start
        self.outcomes = outcomes
        self.info_actions = info_actions
        self.is_goal = is_goal
        self.value = value
        self.feasible = feasible
        self.top_k = top_k
        self.store_max = store_max
        self.reassess_every = reassess_every
        self.budget = budget
        self.min_pos = min_pos
        self.on_round = on_round
        self.questions: List[str] = []
        self.active_log: List[List[Tuple[Tuple[Any, ...], Any]]] = []
        self.dormant_log: List[List[Tuple[Tuple[Any, ...], Any]]] = []
        self.expanded: List[Tuple[Any, Any]] = []   # (state, action) actually taken
        self.rejected_by_physics = 0
        self.reassessments = 0

    def _children(self, parent: Path) -> List[Path]:
        out: List[Path] = []
        unknowns = set()
        for action, prob, nxt, unknown in self.outcomes(parent.state):
            if not self.feasible(parent.state, action):
                self.rejected_by_physics += 1
                continue
            if unknown is not None:
                unknowns.add(unknown)
            self.expanded.append((parent.state, action))
            out.append(Path(nxt, parent.steps + (action,),
                            parent.weight * prob, self.value(nxt)))
        for u in sorted(unknowns):
            infos = list(self.info_actions(parent.state, u))
            if not infos:
                q = f"Can '{u}' be obtained by an action from state {parent.state}?"
                if q not in self.questions:
                    self.questions.append(q)
                continue
            for action, prob, nxt, _ in infos:
                if not self.feasible(parent.state, action):
                    self.rejected_by_physics += 1
                    continue
                self.expanded.append((parent.state, action))
                out.append(Path(nxt, parent.steps + (action,),
                                parent.weight * prob, self.value(nxt)))
        return out

    def run(self) -> Optional[Path]:
        store = [Path(self.start, (), 1.0, self.value(self.start))]
        for rnd in range(self.budget):
            if self.on_round:
                self.on_round(rnd)
            if rnd and rnd % self.reassess_every == 0:
                # Reassessment: refresh stored values with current evidence.
                self.reassessments += 1
                for p in store:
                    p.value = self.value(p.state)
            store = [p for p in store if p.pos >= self.min_pos]
            store.sort(key=lambda p: p.pos, reverse=True)
            del store[self.store_max:]
            if not store:
                return None
            active, store = store[: self.top_k], store[self.top_k:]  # rest stay dormant
            self.active_log.append([(p.steps, p.state) for p in active])
            self.dormant_log.append([(p.steps, p.state) for p in store])
            for parent in active:
                for child in self._children(parent):
                    if self.is_goal(child.state):
                        return child
                    store.append(child)
        return None
