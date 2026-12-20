from ranked_search import RankedSearch
from world import make_world, GOAL, FORBIDDEN


def run(inspect_available=True, top_k=3, budget=120, reassess_every=3):
    w = make_world(inspect_available=inspect_available)
    s = RankedSearch(
        start=w["start"],
        outcomes=w["outcomes"],
        info_actions=w["info_actions"],
        is_goal=w["is_goal"],
        value=w["value"],
        feasible=w["feasible"],
        top_k=top_k,
        reassess_every=reassess_every,
        budget=budget,
        on_round=w["on_round"],
    )
    return s.run(), s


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
    _, s = run(inspect_available=True, budget=200)
    assert any(ac == "inspect" for _, ac in s.expanded), \
        "an information-gathering action should be considered"
    assert s.questions == []


def test_asks_user_when_no_info_action():
    _, s = run(inspect_available=False, budget=200)
    assert any("bridge" in q for q in s.questions), \
        "system should ask whether the unknown can be obtained"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    result, s = run()
    print("route:", result.steps if result else None,
          "| rounds:", len(s.active_log),
          "| reassessments:", s.reassessments,
          "| physics rejections:", s.rejected_by_physics)
    result, s = run(inspect_available=False, budget=200)
    print("no-inspect questions:", s.questions)
