"""Example world: an item hidden behind a visual barrier.

The agent must pick up an item and deliver it. The item is behind a barrier,
so its shape is unknown: a square with probability p_square, otherwise a
circle. Picking it up needs the grip that matches its shape; the right grip
works 90% of the time, the wrong one never does.

- If can_look is True, the agent knows how to walk around the barrier and see
  the item ("look_around"). Walking costs look_cost: the fraction of PoS lost
  to the time and risk of the walk. The search proposes the walk only if what
  it learns raises PoS by more than that cost.
- If can_look is False, there is no way to see the item. The search guesses
  the likelier shape, if it is likely enough, and plans on that guess with a
  PoS penalty equal to the chance the guess is wrong.

States are (place, shape) with shape None while unknown, then ("holding",
shape), then "delivered".
"""

GRIP_SUCCESS = 0.9


def make_barrier_world(p_square: float = 0.95, can_look: bool = True,
                       look_cost: float = 0.02):
    belief_shape = {"square": p_square, "circle": 1.0 - p_square}

    def outcomes(state):
        if state == "delivered":
            return
        place, shape = state
        if place == "holding":
            yield "deliver", 1.0, "delivered", None
            return
        for grip in ("square", "circle"):
            action = f"grip_{grip}"
            if shape is None:
                # Works only if the hidden item has this shape: a branch that
                # assumes the shape, tracked as a guess by the search.
                yield (action, GRIP_SUCCESS * belief_shape[grip],
                       ("holding", grip), ("shape", grip))
            elif shape == grip:
                yield action, GRIP_SUCCESS, ("holding", grip), None

    def info_actions(state, unknown):
        if unknown == "shape" and can_look and state != "delivered" \
                and state[0] == "front" and state[1] is None:
            for shape, p in belief_shape.items():
                yield "look_around", p, ("side", shape), None

    def value(state):
        if state == "delivered" or state[0] == "holding":
            return 1.0
        shape = state[1]
        if shape is not None:
            return GRIP_SUCCESS
        return GRIP_SUCCESS * max(belief_shape.values())   # best blind grip

    return dict(
        start=("front", None),
        outcomes=outcomes,
        info_actions=info_actions,
        is_goal=lambda s: s == "delivered",
        value=value,
        feasible=lambda s, a: True,
        belief=lambda u: dict(belief_shape) if u == "shape" else {},
        assume=lambda s, u, v: (s[0], v) if u == "shape" else s,
        info_cost=lambda s, a: look_cost if a == "look_around" else 0.0,
    )
