from functools import lru_cache
from pruned_search import PrunedSearch

GOAL = 20
SHOCK_AT = 10  # expansions after which action +1 degrades

clock = {"t": 0}


def step_p(action):
    if action == 1:
        return 0.9 if clock["t"] < SHOCK_AT else 0.2
    return {2: 0.6, 3: 0.3}[action]


def expand(s):
    clock["t"] += 1  # the world advances once per expansion
    for a in (1, 2, 3):
        yield a, s + a


def is_goal(s):
    return s >= GOAL


@lru_cache(maxsize=None)
def _value_now(s, t_bucket):
    # Best-plan probability from s under the current step probabilities.
    if s >= GOAL:
        return 1.0
    return max(step_p(a) * _value_now(s + a, t_bucket) for a in (1, 2, 3))


def assess(s):
    # Fresh evidence = current step probabilities (cache keyed by shock phase).
    phase = 0 if clock["t"] < SHOCK_AT else 1
    _value_now.cache_clear()
    return _value_now(s, phase)


def run(reassess_every):
    clock["t"] = 0
    search = PrunedSearch(
        start=0,
        expand=expand,
        is_goal=is_goal,
        assess=assess,
        beam=6,
        prune_below=0.02,
        reassess_every=reassess_every,
        budget=500,
    )
    return search.run(), search


def test_finds_goal_with_reassessment():
    result, search = run(reassess_every=3)
    assert result is not None
    assert result.state >= GOAL
    assert search.reassessments > 0


def test_finds_goal_without_reassessment():
    result, search = run(reassess_every=10_000)
    assert result is not None
    assert search.reassessments == 0


def test_pruning_happens():
    _, search = run(reassess_every=3)
    assert search.pruned > 0


def test_expansion_budget_respected():
    _, search = run(reassess_every=3)
    assert search.expansions <= 500


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    for k in (3, 10_000):
        result, search = run(reassess_every=k)
        print(f"reassess_every={k}: steps={result.steps} "
              f"expansions={search.expansions} pruned={search.pruned} "
              f"reassessments={search.reassessments}")
