"""The visual-barrier example: look around the barrier, or guess the shape."""
import pytest

from barrier import make_barrier_world
from ranked_search import RankedSearch


def run(**world):
    s = RankedSearch(**make_barrier_world(**world))
    return s.run(), s


def look_gain(s):
    gains = [g for _, a, g in s.info_assessments if a == "look_around"]
    assert gains, "walking around the barrier should be assessed"
    return gains[0]


def test_looks_when_gain_outweighs_cost():
    # Looking: 98% (2% cost) x 90% grip = 0.882. Guessing square: 95% x 90% = 0.855.
    result, s = run(p_square=0.95, look_cost=0.02)
    assert look_gain(s) == pytest.approx(0.882 - 0.855)
    assert result.steps == ("look_around", "grip_square", "deliver")
    assert result.pos == pytest.approx(0.882)
    assert result.guesses == (), "the plan does not rest on a guess"


def test_guesses_square_when_looking_costs_too_much():
    # Looking now gives 90% x 90% = 0.81, less than the 0.855 from guessing.
    result, s = run(p_square=0.95, look_cost=0.10)
    assert look_gain(s) == pytest.approx(0.81 - 0.855)
    assert "look_around" not in result.steps
    assert result.steps == ("grip_square", "deliver")
    assert result.guesses == (("shape", "square"),)
    assert result.pos == pytest.approx(0.95 * 0.9)   # 5% penalty for the guess


def test_guesses_square_when_there_is_no_way_to_look():
    result, s = run(p_square=0.95, can_look=False)
    assert not s.info_assessments
    assert result.steps == ("grip_square", "deliver")
    guess = s.guesses[("shape", "square")]
    assert guess.confidence == pytest.approx(0.95)
    assert result.guesses == (("shape", "square"),)


def test_looks_even_at_high_cost_when_shape_is_a_coin_flip():
    # 50/50: a blind grip succeeds 45% of the time, so looking is worth 10%.
    result, s = run(p_square=0.5, look_cost=0.10)
    assert look_gain(s) == pytest.approx(0.81 - 0.45)
    assert result.steps[0] == "look_around"
