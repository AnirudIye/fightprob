import numpy as np
import pytest
from numpy.typing import NDArray

from fightprob.eval.gap import explains

Array = NDArray[np.float64]


def _data(signal: float, seed: int = 0) -> tuple[Array, Array, NDArray[np.int_]]:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(80), 2)
    features = rng.normal(size=(160, 6))
    return features, signal * features[:, 0] + rng.normal(size=160), groups


def test_a_planted_signal_is_found_for_fights_left_out() -> None:
    found = explains(*_data(0.8))
    assert found["low"] > 0 and found["rows"] == 160 and found["groups"] == 80


def test_noise_is_not_mistaken_for_a_signal() -> None:
    # Predictions for fights left out lean against a target of pure noise, so an interval can
    # sit wholly below zero. What must stay rare is a lower end above it.
    found = [explains(*_data(0.0, seed)) for seed in range(40)]
    assert found[0]["low"] < 0
    assert sum(result["low"] > 0 for result in found) <= 2


def test_swapping_the_fighters_changes_nothing() -> None:
    features, target, groups = _data(0.8)
    assert explains(-features, -target, groups) == pytest.approx(explains(features, target, groups))


def test_too_few_fights_are_refused() -> None:
    with pytest.raises(ValueError, match="fights"):
        explains(np.ones((6, 2)), np.ones(6), np.arange(6))
