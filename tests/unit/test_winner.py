from typing import Any

import numpy as np
import pytest

from fightprob.models.antisym import AntisymmetricBinary, AntisymmetricThreeWay

FAST: dict[str, Any] = {"max_iter": 40}


def test_binary_model_is_exactly_mirror_symmetric() -> None:
    rng = np.random.default_rng(0)
    anti, sym = rng.normal(size=(800, 3)), rng.normal(size=(800, 2))
    labels = (anti[:, 0] + rng.normal(size=800) > 0).astype(float)
    model = AntisymmetricBinary(**FAST).fit(anti, sym, labels)
    forward, mirrored = model.predict(anti, sym), model.predict(-anti, sym)
    assert forward + mirrored == pytest.approx(1.0)
    assert ((forward > 0.5) == (labels == 1)).mean() > 0.7


def test_three_way_model_swaps_a_and_b_under_mirroring() -> None:
    rng = np.random.default_rng(1)
    anti, sym = rng.normal(size=(1200, 2)), rng.normal(size=(1200, 1))
    draw = rng.uniform(size=1200)
    labels = np.where(draw < 0.6, 0, np.where(anti[:, 0] + rng.normal(size=1200) > 0, 1, 2))
    model = AntisymmetricThreeWay(**FAST).fit(anti, sym, labels)
    forward, mirrored = model.predict(anti, sym), model.predict(-anti, sym)
    assert forward.sum(axis=1) == pytest.approx(1.0)
    assert forward[:, 1] == pytest.approx(mirrored[:, 2])
    assert forward[:, 0] == pytest.approx(mirrored[:, 0])
