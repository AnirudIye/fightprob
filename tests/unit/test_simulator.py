import numpy as np
import pytest

from fightprob.models.simulator import decision_probability, win_probability


def _active(rounds: int, count: int = 1, total: int = 5) -> np.ndarray:
    mask = np.zeros((count, total), dtype=bool)
    mask[:, :rounds] = True
    return mask


def test_even_rounds_give_an_even_decision() -> None:
    p = np.full((1, 5), 0.5)
    assert decision_probability(p, _active(3), shared=0.0)[0] == pytest.approx(0.5)
    assert decision_probability(p, _active(5), shared=0.4)[0] == pytest.approx(0.5)


def test_certain_rounds_decide_the_fight() -> None:
    won_two = np.array([[1.0, 1.0, 0.0, 0.5, 0.5]])
    assert decision_probability(won_two, _active(3), shared=0.3)[0] == pytest.approx(1.0)
    lost_two = np.array([[0.0, 0.0, 1.0, 0.5, 0.5]])
    assert decision_probability(lost_two, _active(3), shared=0.3)[0] == pytest.approx(0.0)


def test_fully_shared_judges_reduce_to_one_card() -> None:
    # One card, three rounds: A needs at least two of three.
    p = np.array([[0.7, 0.6, 0.4, 0.5, 0.5]])
    a, b, c = 0.7, 0.6, 0.4
    expected = a * b * c + a * b * (1 - c) + a * (1 - b) * c + (1 - a) * b * c
    assert decision_probability(p, _active(3), shared=1.0)[0] == pytest.approx(expected)


def test_independent_judges_match_a_simulation() -> None:
    p = np.array([[0.65, 0.55, 0.45, 0.6, 0.5]])
    exact = decision_probability(p, _active(5), shared=0.0)[0]
    rng = np.random.default_rng(0)
    cards = (rng.uniform(size=(200_000, 3, 5)) < p[0]).sum(axis=2)  # rounds won per judge
    simulated = ((cards >= 3).sum(axis=1) >= 2).mean()
    assert exact == pytest.approx(simulated, abs=0.004)


def test_decision_is_mirror_symmetric() -> None:
    p = np.array([[0.8, 0.3, 0.55, 0.6, 0.2]])
    forward = decision_probability(p, _active(5), shared=0.4)[0]
    mirrored = decision_probability(1 - p, _active(5), shared=0.4)[0]
    assert forward + mirrored == pytest.approx(1.0)


def test_win_probability_adds_finishes_to_the_decision() -> None:
    none = [1.0, 0.0, 0.0]
    # Round 2 still to come: A finishes 20%, B finishes 10%; round 3: A 10%, B 0%.
    hazards = np.array([[none, [0.7, 0.2, 0.1], [0.9, 0.1, 0.0], none, none]])
    p_win, distance = win_probability(hazards, np.array([0.5]))
    assert distance[0] == pytest.approx(0.7 * 0.9)
    assert p_win[0] == pytest.approx(0.2 + 0.7 * 0.1 + 0.63 * 0.5)


def test_no_finish_risk_leaves_the_decision_probability() -> None:
    hazards = np.tile(np.array([1.0, 0.0, 0.0]), (2, 5, 1))
    p_win, distance = win_probability(hazards, np.array([0.3, 0.9]))
    assert p_win == pytest.approx([0.3, 0.9])
    assert distance == pytest.approx([1.0, 1.0])
