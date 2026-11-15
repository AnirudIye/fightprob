import numpy as np
import pytest

from fightprob.eval.sequential import asymptotic_sequence, confidence_sequence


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


def test_the_asymptotic_sequence_holds_at_every_look_for_gaussian_values() -> None:
    rng, missed = np.random.default_rng(0), 0
    for _ in range(400):
        low, high = asymptotic_sequence(rng.normal(0.3, 2.0, size=1000))
        missed += bool(((low > 0.3) | (high < 0.3)).any())
    assert missed / 400 <= 0.05


def test_the_asymptotic_sequence_is_narrower_than_the_bounded_one_and_wider_than_one_look() -> None:
    values = np.random.default_rng(1).uniform(-0.2, 0.2, size=400)
    low, high = asymptotic_sequence(values)
    bounded_low, bounded_high = confidence_sequence(values, -4.6, 4.6)
    one_look = 2 * 1.96 * values.std(ddof=1) / np.sqrt(400)
    assert one_look < high[-1] - low[-1] < 0.2 * (bounded_high[-1] - bounded_low[-1])


def test_the_asymptotic_sequence_gives_no_interval_before_its_first_look() -> None:
    low, high = asymptotic_sequence(np.arange(30.0), first=20)
    assert np.isinf(low[:19]).all() and np.isinf(high[:19]).all()
    assert np.isfinite(low[19:]).all() and np.isfinite(high[19:]).all()
