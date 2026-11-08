"""Gradient-boosted classifiers that cannot tell which fighter is listed first.

Features come in two blocks. The antisymmetric block changes sign when fighters A and B
are swapped (differences such as A's strikes minus B's); the symmetric block does not
(totals, round number). Each model is trained on every example and its mirror image,
and predictions are averaged over both, so P(A) for a fight equals P(B) for its mirror.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier

Array = NDArray[np.float64]

# scikit-learn warns about its own internal thread handling on every prediction.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

DEFAULT_PARAMS: dict[str, Any] = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    # Early stopping would hold out random rows, splitting examples from their mirrors.
    "early_stopping": False,
    "random_state": 0,
}


def _stack(anti: Array, sym: Array) -> Array:
    return np.hstack([anti, sym])


class AntisymmetricBinary:
    """P(A side wins) with p(x) = 1 - p(mirror of x) by construction.

    `rising` lists the feature columns, anti block first, along which P(A) may only rise.
    """

    def __init__(self, rising: tuple[int, ...] = (), **params: Any) -> None:
        self.rising = rising
        self.model = HistGradientBoostingClassifier(**{**DEFAULT_PARAMS, **params})

    def fit(self, anti: Array, sym: Array, a_wins: Array) -> AntisymmetricBinary:
        features = np.vstack([_stack(anti, sym), _stack(-anti, sym)])
        labels = np.concatenate([a_wins, 1 - a_wins]).astype(int)
        if self.rising:
            self.model.set_params(
                monotonic_cst=[int(column in self.rising) for column in range(features.shape[1])]
            )
        self.model.fit(features, labels)
        return self

    def predict(self, anti: Array, sym: Array) -> Array:
        forward = self.model.predict_proba(_stack(anti, sym))[:, 1]
        mirrored = self.model.predict_proba(_stack(-anti, sym))[:, 1]
        result: Array = 0.5 * (forward + 1 - mirrored)
        return result


class AntisymmetricThreeWay:
    """P(neither, A, B) for an event either fighter can cause, such as a finish.

    Labels are 0 for neither, 1 for A and 2 for B; mirroring swaps 1 and 2.
    """

    _SWAP = np.array([0, 2, 1])

    def __init__(self, **params: Any) -> None:
        self.model = HistGradientBoostingClassifier(**{**DEFAULT_PARAMS, **params})

    def fit(self, anti: Array, sym: Array, labels: NDArray[np.int_]) -> AntisymmetricThreeWay:
        features = np.vstack([_stack(anti, sym), _stack(-anti, sym)])
        both = np.concatenate([labels, self._SWAP[labels]])
        if set(np.unique(both)) != {0, 1, 2}:
            raise ValueError("training data must contain all three outcomes")
        self.model.fit(features, both)
        return self

    def predict(self, anti: Array, sym: Array) -> Array:
        forward = self.model.predict_proba(_stack(anti, sym))
        mirrored = self.model.predict_proba(_stack(-anti, sym))[:, self._SWAP]
        result: Array = 0.5 * (forward + mirrored)
        return result
