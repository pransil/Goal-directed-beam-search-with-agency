import pytest

from ranked_search import Path, RankedSearch
from world import make_world, GOAL, FORBIDDEN

ASSUME_OK = ("assume", "bridge", "ok")


def run(inspect_available=True, top_k=3, budget=120, reassess_every=3, **world):
    w = make_world(inspect_available=inspect_available, **world)
    s = RankedSearch(**w, top_k=top_k, reassess_every=reassess_every, budget=budget)
    return s.run(), s


def assumed(s):
    """Every active path that contained an explicit guess step."""
    return [steps for rnd in s.active_log for steps, _ in rnd if ASSUME_OK in steps]


def test_reaches_goal():
    result, _ = run()
    assert result is not None
    assert result.state[0] >= GOAL


def test_only_top_k_expanded_each_round():
    _, s = run(top_k=3)
    assert s.active_log, "search should run at least one round"
    assert all(len(a) <= 3 for a in s.active_log)


def test_dormant_paths_can_reenter():
    # A path that sits dormant for at least one round and is later promoted
    # into the top list (its PoS rose relative to others).
    _, s = run(top_k=2, budget=200)
    reentered = False
    for rnd, dormant in enumerate(s.dormant_log):
        for key in dormant:
            for later in range(rnd + 2, len(s.active_log)):
                if key in s.active_log[later]:
                    reentered = True
    assert reentered, "expected a dormant path to be promoted later"


def test_physics_blocks_forbidden_action():
    _, s = run()
    for state, action in FORBIDDEN:
        assert all(not (st[0] == state and ac == action) for st, ac in s.expanded), \
            "physically impossible action was expanded"


def test_unknown_uses_info_action_when_available():
    _, s = run(inspect_available=True, budget=200, bridge_prior_ok=0.9)
    assert any(ac == "inspect" for _, ac in s.expanded), \
        "an information-gathering action should be considered"
    assert not assumed(s), "no guess step is needed when the unknown can be revealed"


def test_guesses_instead_of_asking_when_no_info_action():
    result, s = run(inspect_available=False, budget=200, bridge_prior_ok=0.9)
    assert not hasattr(s, "questions"), "the user is never asked"
    guess = s.guesses[("bridge", "ok")]
    assert guess.history[0][1] == pytest.approx(0.9)
    assert assumed(s), "a path should continue under the likely guess"
    assert result is not None and result.state[0] >= GOAL


def test_no_guess_when_unknown_is_not_likely_enough():
    result, s = run(inspect_available=False, budget=200, bridge_prior_ok=0.5)
    assert not assumed(s)
    assert result is not None, "the search continues on the chance branches"


def test_guess_penalty_is_small_when_guess_is_likely():
    def guessed_pos(prior):
        w = make_world(inspect_available=False, bridge_prior_ok=prior)
        s = RankedSearch(**w, guess_threshold=0.5)
        parent = Path((9, None), (), 0.8, w["value"]((9, None)))
        child = s._guess_child(parent, "bridge")
        assumed_value = w["value"]((9, "ok"))
        assert child.pos == pytest.approx(0.8 * prior * assumed_value)
        return child.pos / (parent.weight * assumed_value)   # 1 - penalty

    assert guessed_pos(0.95) == pytest.approx(0.95)   # 5% penalty
    assert guessed_pos(0.6) == pytest.approx(0.6)     # 40% penalty


def test_reassessment_confirms_guess():
    result, s = run(inspect_available=False, budget=200,
                    bridge_prior_ok=0.9, bridge_truth="ok", reveal_at=12)
    guess = s.guesses[("bridge", "ok")]
    confidences = [c for _, c in guess.history]
    assert confidences[0] == pytest.approx(0.9)
    assert confidences[-1] == 1.0 and guess.status == "confirmed"
    assert result is not None
    assert result.guess_factor == 1.0, "a confirmed guess carries no penalty"


def test_refuted_guess_removes_paths_that_rely_on_it():
    reveal_at = 9   # a reassessment round
    result, s = run(inspect_available=False, budget=200,
                    bridge_prior_ok=0.9, bridge_truth="out", reveal_at=reveal_at)
    assert s.guesses[("bridge", "ok")].status == "refuted"
    before = [st for rnd in s.active_log[:reveal_at] for _, st in rnd]
    after = [st for rnd in s.active_log[reveal_at:] for _, st in rnd]
    assert any(b == "ok" for _, b in before), "paths assumed the bridge was ok"
    assert all(b != "ok" for _, b in after), "those paths drop once the guess is refuted"
    assert result is None, "with the bridge out the goal cannot be reached"


@pytest.mark.xfail(strict=True, reason="known issue: outcome fan-out dilutes PoS (README)")
def test_outcome_fanout_does_not_hide_the_better_action():
    """Point 1 of the design review: an action whose result is spread over many
    equally likely outcomes gets a low PoS on every child, even though the
    action succeeds far more often than the alternative.

    "careful" reaches A for sure and then succeeds 40% of the time.
    "drive" lands in one of 10 places, each followed by a 95% success.
    """
    n = 10

    def outcomes(s):
        if s == "S":
            yield "careful", 1.0, "A", None
            for i in range(n):
                yield "drive", 1.0 / n, f"B{i}", None
        elif s == "A":
            yield "finish", 0.4, "G", None
        elif s.startswith("B"):
            yield "finish", 0.95, "G", None

    values = {"S": 0.95, "A": 0.4, "G": 1.0}
    search = RankedSearch("S", outcomes, lambda s, u: [], lambda s: s == "G",
                          lambda s: values.get(s, 0.95), lambda s, a: True, top_k=1)
    result = search.run()
    # Today the search follows "careful" (40%) instead of "drive" (95%),
    # because each "drive" child has PoS 0.1 * 0.95 = 0.095 < 0.4.
    assert result.steps[0] == "drive"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and not hasattr(fn, "pytestmark"):
            fn()
            print("PASS", name)
    result, s = run()
    print("route:", result.steps if result else None,
          "| rounds:", len(s.active_log),
          "| reassessments:", s.reassessments,
          "| physics rejections:", s.rejected_by_physics)
    result, s = run(inspect_available=False, budget=200, bridge_prior_ok=0.9)
    print("no-inspect guesses:", {k: g.history for k, g in s.guesses.items()})
