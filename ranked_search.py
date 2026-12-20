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
- When an action has several random outcomes, the search follows the likeliest
  one but scores it by the whole action's expected PoS, so spreading an
  action's result over many outcomes does not sink it. The other outcomes stay
  on the list as dormant paths. Each such choice is tracked and rechecked at a
  later reassessment: soon if the outcomes' PoS differ a lot, later if not.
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
class Collapse:
    """The choice to follow the likeliest of an action's random outcomes."""
    state: Any                 # state the action was taken from
    action: Any
    chosen: Any                # next state followed
    factor: float              # expected PoS of the action / PoS of the chosen outcome
    spread: float              # probability-weighted std. dev. of the outcomes' PoS
    due: int                   # reassessment count at which to recheck it
    history: List[Tuple[int, float, float]] = field(default_factory=list)  # (round, factor, spread)
    unknown: Optional[str] = None  # set when the action is an info action revealing this unknown


@dataclass
class Path:
    state: Any
    steps: Tuple[Any, ...]
    weight: float   # probability of this branch history
    value: float    # estimated probability of success from `state`
    guesses: Tuple[Tuple[str, Any], ...] = ()   # keys of the guesses this path relies on
    guess_factor: float = 1.0                    # combined PoS penalty of those guesses
    collapses: Tuple[int, ...] = ()              # indexes of collapsed random outcomes
    collapse_factor: float = 1.0                 # combined factor of those collapses

    @property
    def pos(self) -> float:
        return self.weight * self.guess_factor * self.collapse_factor * self.value


class _OutOfBudget(Exception):
    pass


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
        spread_threshold: float = 0.05,
        recheck_low_spread: int = 3,
        recheck_high_spread: int = 1,
        max_value_calls: Optional[int] = None,
        info_cost: Callable[[Any, Any], float] = lambda state, action: 0.0,
        min_info_gain: float = 0.0,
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
        spread_threshold       -> outcomes whose PoS spread is below this are
                                  treated as not affecting PoS
        recheck_low_spread     -> reassessments until a low-spread choice of
                                  outcome is rechecked
        recheck_high_spread    -> the same, for a high-spread choice
        max_value_calls        -> stop once value() has been called this many
                                  times (a compute budget); run() then returns
                                  None and `best` holds the highest-PoS path
        info_cost(state, a)    -> fraction of PoS lost by taking information
                                  action a (time, risk); 0 by default
        min_info_gain          -> an information action is proposed only if it
                                  raises the path's expected PoS, after its
                                  cost, by at least this much over the best way
                                  to continue without it (a guess included)
        """
        self.start = start
        self.outcomes = outcomes
        self.info_actions = info_actions
        self.is_goal = is_goal
        self._value = value
        self.max_value_calls = max_value_calls
        self.value_calls = 0
        self.best: Optional[Path] = None   # highest-PoS path at the last sort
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
        self.spread_threshold = spread_threshold
        self.recheck_low_spread = recheck_low_spread
        self.recheck_high_spread = recheck_high_spread
        self.collapses: List[Collapse] = []
        self.info_cost = info_cost
        self.min_info_gain = min_info_gain
        self.info_assessments: List[Tuple[Any, Any, float]] = []   # (state, action, gain)
        self.active_log: List[List[Tuple[Tuple[Any, ...], Any]]] = []
        self.dormant_log: List[List[Tuple[Tuple[Any, ...], Any]]] = []
        self.expanded: List[Tuple[Any, Any]] = []   # (state, action) actually taken
        self.rejected_by_physics = 0
        self.reassessments = 0

    def value(self, state: Any) -> float:
        if self.max_value_calls is not None and self.value_calls >= self.max_value_calls:
            raise _OutOfBudget
        self.value_calls += 1
        return self._value(state)

    def _children(self, parent: Path) -> List[Path]:
        out: List[Path] = []
        unknowns = set()
        random_outcomes: Dict[Any, List[Tuple[float, Any]]] = {}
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
            if unknown is None:
                random_outcomes.setdefault(action, []).append((prob, nxt))
                continue
            child = self._child(parent, action, prob, nxt, hypothesis)
            if child is not None:
                out.append(child)
        for action, results in random_outcomes.items():
            out.extend(self._random_children(parent, action, results))
        for u in sorted(unknowns):
            guessed = self._guess_child(parent, u)
            by_action: Dict[Any, List[Tuple[float, Any]]] = {}
            for action, prob, nxt, _ in self.info_actions(parent.state, u):
                if not self.feasible(parent.state, action):
                    self.rejected_by_physics += 1
                    continue
                by_action.setdefault(action, []).append((prob, nxt))
            # Without the information, the best the path can do is its best
            # other child, the guess included.
            baseline = max([c.pos for c in out] + ([guessed.pos] if guessed else []),
                           default=0.0)
            proposed = False
            for action, results in by_action.items():
                cost = self.info_cost(parent.state, action)
                looked = self._random_children(parent, action, results, unknown=u)
                for c in looked:
                    c.weight *= 1.0 - cost
                # Expected PoS of the path if it takes the action and then
                # follows the best plan for whatever it learns.
                expected = (1.0 - cost) * parent.weight * parent.guess_factor * \
                    parent.collapse_factor * sum(p * self.value(n) for p, n in results)
                gain = expected - baseline
                self.info_assessments.append((parent.state, action, gain))
                if gain >= self.min_info_gain - 1e-12:
                    proposed = True
                    self.expanded.extend((parent.state, action) for _ in results)
                    out.extend(looked)
            if not proposed and guessed is not None:
                out.append(guessed)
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
                    guesses, self._factor(guesses),
                    parent.collapses, parent.collapse_factor)

    def _random_children(self, parent: Path, action: Any,
                         results: List[Tuple[float, Any]],
                         unknown: Optional[str] = None) -> List[Path]:
        """Children for an action whose outcome is random (no unknown involved).

        With one outcome this is an ordinary child. With several, the likeliest
        is followed, carrying the probability of the whole action and the factor
        E[value] / value(chosen), so its PoS equals the action's expected PoS.
        The other outcomes become ordinary (dormant) children.
        """
        children = [self._child(parent, action, prob, nxt) for prob, nxt in results]
        if len(results) < 2:
            return children
        i = max(range(len(results)), key=lambda j: results[j][0])
        chosen = children[i]
        factor, spread = self._expectation(results, chosen.value)
        if factor is None:
            return children   # chosen outcome has no PoS of its own; keep them all
        c = Collapse(parent.state, action, results[i][1], factor, spread,
                     self.reassessments + self._interval(spread),
                     [(self.round, factor, spread)], unknown)
        self.collapses.append(c)
        chosen.weight = parent.weight * sum(p for p, _ in results)
        chosen.collapses = parent.collapses + (len(self.collapses) - 1,)
        chosen.collapse_factor = parent.collapse_factor * factor
        return children

    def _expectation(self, results, chosen_value):
        total = sum(p for p, _ in results)
        values = [self.value(nxt) for _, nxt in results]
        if total <= 0 or chosen_value <= 0:
            return None, 0.0
        mean = sum(p * v for (p, _), v in zip(results, values)) / total
        var = sum(p * (v - mean) ** 2 for (p, _), v in zip(results, values)) / total
        return mean / chosen_value, var ** 0.5

    def _interval(self, spread: float) -> int:
        if spread < self.spread_threshold:
            return self.recheck_low_spread
        return self.recheck_high_spread

    def _recheck_collapses(self) -> None:
        """Re-evaluate each choice of outcome that is due, with current values."""
        for c in self.collapses:
            if c.due > self.reassessments:
                continue
            if c.unknown is not None:
                # An info action: its outcomes come from info_actions, not outcomes.
                source = [(a, p, nxt, None) for a, p, nxt, _ in self.info_actions(c.state, c.unknown)
                          if self.feasible(c.state, a)]
            else:
                source = self.outcomes(c.state)
            results = [(p, nxt) for a, p, nxt, u in source
                       if a == c.action and u is None]
            chosen = [nxt for _, nxt in results if nxt == c.chosen]
            factor, spread = (self._expectation(results, self.value(c.chosen))
                              if chosen else (None, 0.0))
            c.factor = 0.0 if factor is None else factor
            c.spread = spread
            c.due = self.reassessments + self._interval(spread)
            c.history.append((self.round, c.factor, c.spread))

    def _collapse_factor(self, path: Path) -> float:
        f = 1.0
        for i in path.collapses:
            f *= self.collapses[i].factor
        return f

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
                    self.value(nxt), guesses, self._factor(guesses),
                    parent.collapses, parent.collapse_factor)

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
        try:
            return self._run()
        except _OutOfBudget:
            return None

    def _run(self) -> Optional[Path]:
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
                self._recheck_collapses()
                for p in store:
                    p.value = self.value(p.state)
                    p.guess_factor = self._factor(p.guesses)
                    p.collapse_factor = self._collapse_factor(p)
            # Paths resting on a refuted guess have PoS 0 and drop out here.
            store = [p for p in store if p.pos >= self.min_pos]
            store.sort(key=lambda p: p.pos, reverse=True)
            del store[self.store_max:]
            if not store:
                return None
            self.best = store[0]
            # A path that reaches the goal is returned once it ranks first, so a
            # likelier plan still being worked on is not cut short by it.
            if self.is_goal(store[0].state):
                return store[0]
            active, store = store[: self.top_k], store[self.top_k:]  # rest stay dormant
            self.active_log.append([(p.steps, p.state) for p in active])
            self.dormant_log.append([(p.steps, p.state) for p in store])
            for parent in active:
                if self.is_goal(parent.state):
                    store.append(parent)   # finished; wait for it to rank first
                    continue
                store.extend(self._children(parent))
        goals = [p for p in store if self.is_goal(p.state)]
        return max(goals, key=lambda p: p.pos) if goals else None
