import numpy as np
import pytest

from fightprob.eval.sequential import confidence_sequence


def test_the_sequence_covers_the_mean_at_every_look() -> None:
    rng, truth, missed = np.random.default_rng(0), 2 * 2 / 7 - 1, 0
    for _ in range(400):
        low, high = confidence_sequence(rng.beta(2, 5, size=150) * 2 - 1, -1.0, 1.0)
        missed += bool(((low > truth) | (high < truth)).any())
    assert missed / 400 <= 0.05


def test_the_sequence_narrows_and_stays_inside_the_bounds() -> None:
    values = np.random.default_rng(1).uniform(-0.2, 0.2, size=400)
    low, high = confidence_sequence(values, -1.0, 1.0)
    assert (np.diff(low) >= 0).all() and (np.diff(high) <= 0).all()
    assert high[-1] - low[-1] < 0.5 * (high[19] - low[19])
    assert low[0] >= -1.0 and high[0] <= 1.0 and (low <= high).all()


def test_a_value_outside_the_bounds_is_refused() -> None:
    with pytest.raises(ValueError, match="outside"):
        confidence_sequence(np.array([0.0, 2.0]), -1.0, 1.0)
