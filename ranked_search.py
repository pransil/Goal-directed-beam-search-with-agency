"""Ranked-list search over scenario paths.

- One list of all candidate paths, sorted by PoS = weight * value.
- Each round, only the top_k paths are expanded. Everything else stays on the
  list (dormant) and can move back up if its PoS rises.
- weight is the probability of the branch history (scenario likelihood).
- value is the estimated probability of success from the path's current state.
- A physics filter removes impossible actions before they enter the list.
- If a path's next step depends on an unknown, the system looks for an
  information-gathering action. If none exists, it does not stop to ask: when
  one value of the unknown is likely enough, it makes a tracked guess (a
  hypothesis) and continues the path under that assumption, with a PoS penalty
  that is small when the guess is very likely. Every guess is reassessed at each
  reassessment step and the PoS of the paths that rely on it is adjusted.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass
class Guess:
    """A hypothesis that `unknown` has `value`, shared by every path that makes it."""
    unknown: str
    value: Any
    confidence: float                 # current estimate that the guess is correct
    history: List[Tuple[int, float]] = field(default_factory=list)  # (round, confidence)

    @property
    def status(self) -> str:
        if self.confidence >= 1.0:
            return "confirmed"
        if self.confidence <= 0.0:
            return "refuted"
        return "open"


@dataclass
class Path:
    state: Any
    steps: Tuple[Any, ...]
    weight: float   # probability of this branch history
    value: float    # estimated probability of success from `state`
    guesses: Tuple[Tuple[str, Any], ...] = ()   # keys of the guesses this path relies on
    guess_factor: float = 1.0                    # combined PoS penalty of those guesses

    @property
    def pos(self) -> float:
        return self.weight * self.guess_factor * self.value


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
        belief: Optional[Callable[[str], Dict[Any, float]]] = None,
        assume: Optional[Callable[[Any, str, Any], Any]] = None,
        guess_threshold: float = 0.8,
        guess_penalty: Callable[[float], float] = lambda confidence: confidence,
    ):
        """
        outcomes(state)        -> (action, prob, next_state, unknown_or_None);
                                  the last field may be (unknown, value) for a
                                  branch in which the unknown has that value; the
                                  branch is then tracked as a guess
        info_actions(state, u) -> (action, prob, next_state, None) that reveal u
        is_goal(state)         -> bool
        value(state)           -> estimated success probability from state
        feasible(state, action)-> physics check
        belief(u)              -> {value: probability} for unknown u, from the
                                  current evidence (optional; enables guessing)
        assume(state, u, v)    -> state with unknown u taken to have value v
        guess_threshold        -> guess only when the likeliest value is at least
                                  this probable
        guess_penalty(conf)    -> PoS multiplier for a guess held with confidence
                                  conf; the default (conf itself) gives a small
                                  penalty for a very likely guess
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
        self.belief = belief
        self.assume = assume
        self.guess_threshold = guess_threshold
        self.guess_penalty = guess_penalty
        self.round = 0
        self.guesses: Dict[Tuple[str, Any], Guess] = {}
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
            hypothesis = None
            if isinstance(unknown, tuple):        # branch where unknown == value
                hypothesis = unknown
                unknown = unknown[0]
            if unknown is not None:
                unknowns.add(unknown)
            self.expanded.append((parent.state, action))
            child = self._child(parent, action, prob, nxt, hypothesis)
            if child is not None:
                out.append(child)
        for u in sorted(unknowns):
            infos = list(self.info_actions(parent.state, u))
            if not infos:
                guessed = self._guess_child(parent, u)
                if guessed is not None:
                    out.append(guessed)
                continue
            for action, prob, nxt, _ in infos:
                if not self.feasible(parent.state, action):
                    self.rejected_by_physics += 1
                    continue
                self.expanded.append((parent.state, action))
                out.append(self._child(parent, action, prob, nxt))
        return out

    def _child(self, parent: Path, action: Any, prob: float, nxt: Any,
               hypothesis: Optional[Tuple[str, Any]] = None) -> Optional[Path]:
        weight, guesses = parent.weight * prob, parent.guesses
        if hypothesis is not None and self.belief is not None:
            # The branch's probability includes the current belief in the
            # hypothesis. Move that part out of the fixed weight and into a
            # tracked guess, so that reassessment can revise it.
            guess = self._register(*hypothesis)
            if guess.confidence <= 0.0:
                return None
            weight /= guess.confidence
            if hypothesis not in guesses:
                guesses = guesses + (hypothesis,)
        return Path(nxt, parent.steps + (action,), weight, self.value(nxt),
                    guesses, self._factor(guesses))

    def _register(self, unknown: str, value: Any) -> Guess:
        key = (unknown, value)
        if key not in self.guesses:
            confidence = (self.belief(unknown) or {}).get(value, 0.0)
            self.guesses[key] = Guess(unknown, value, confidence, [(self.round, confidence)])
        return self.guesses[key]

    def _guess_child(self, parent: Path, unknown: str) -> Optional[Path]:
        """Continue `parent` under the likeliest value of `unknown`, if likely enough."""
        if self.belief is None or self.assume is None:
            return None
        dist = self.belief(unknown)
        if not dist:
            return None
        value, confidence = max(dist.items(), key=lambda kv: kv[1])
        if confidence < self.guess_threshold:
            return None   # too uncertain to assume; the chance branches carry on
        key = (unknown, value)
        self._register(unknown, value)
        nxt = self.assume(parent.state, unknown, value)
        guesses = parent.guesses + ((key,) if key not in parent.guesses else ())
        return Path(nxt, parent.steps + (("assume", unknown, value),), parent.weight,
                    self.value(nxt), guesses, self._factor(guesses))

    def _factor(self, keys: Tuple[Tuple[str, Any], ...]) -> float:
        f = 1.0
        for k in keys:
            f *= self.guess_penalty(self.guesses[k].confidence)
        return f

    def _reassess_guesses(self) -> None:
        for g in self.guesses.values():
            g.confidence = (self.belief(g.unknown) or {}).get(g.value, 0.0)
            g.history.append((self.round, g.confidence))

    def run(self) -> Optional[Path]:
        store = [Path(self.start, (), 1.0, self.value(self.start))]
        for rnd in range(self.budget):
            self.round = rnd
            if self.on_round:
                self.on_round(rnd)
            if rnd and rnd % self.reassess_every == 0:
                # Reassessment: refresh stored values with current evidence.
                self.reassessments += 1
                if self.belief is not None:
                    self._reassess_guesses()
                for p in store:
                    p.value = self.value(p.state)
                    p.guess_factor = self._factor(p.guesses)
            # Paths resting on a refuted guess have PoS 0 and drop out here.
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
