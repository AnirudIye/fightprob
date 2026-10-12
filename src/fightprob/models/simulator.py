"""Combine finish risk and scorecards into the probability that fighter A wins.

P(A wins) = P(A wins by finish in a remaining round) + P(distance) x P(A wins the decision)
"""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]


def decision_probability(p_rounds: Array, active: Mask, shared: float, chunk: int = 4000) -> Array:
    """Exact P(A wins a decision) given each round's probability of going to A on one card.

    Each round is scored 10-9 one way or the other by three judges. With probability
    `shared` the three judges score the round identically; otherwise independently.
    The winner is whoever leads on at least two of the three cards. `active` marks the
    rounds that are part of the fight (three or five).

    Simplification: 10-8 rounds and point deductions are ignored, so every card moves by
    one point per round and a draw cannot occur.
    """
    count, rounds = p_rounds.shape
    size = 2 * rounds + 1
    margins = np.arange(size) - rounds
    ahead = (margins > 0).astype(int)
    a_wins = (ahead[:, None, None] + ahead[None, :, None] + ahead[None, None, :]) >= 2
    b_wins = (
        ahead[::-1][:, None, None] + ahead[::-1][None, :, None] + ahead[::-1][None, None, :]
    ) >= 2
    patterns = list(product((1, -1), repeat=3))
    result = np.empty(count)
    for start in range(0, count, chunk):
        p = np.nan_to_num(p_rounds[start : start + chunk], nan=0.5)
        on = active[start : start + chunk]
        state = np.zeros((len(p), size, size, size))
        state[:, rounds, rounds, rounds] = 1.0
        for index in range(rounds):
            to_a, to_b = p[:, index], 1 - p[:, index]
            updated = np.zeros_like(state)
            for pattern in patterns:
                for_a = sum(1 for step in pattern if step == 1)
                weight = (1 - shared) * to_a**for_a * to_b ** (3 - for_a)
                if for_a == 3:
                    weight = weight + shared * to_a
                elif for_a == 0:
                    weight = weight + shared * to_b
                updated += weight[:, None, None, None] * np.roll(state, pattern, axis=(1, 2, 3))
            state = np.where(on[:, index][:, None, None, None], updated, state)
        won_a = (state * a_wins).sum(axis=(1, 2, 3))
        won_b = (state * b_wins).sum(axis=(1, 2, 3))
        result[start : start + chunk] = won_a / (won_a + won_b)
    return result


def win_probability(hazards: Array, decision: Array) -> tuple[Array, Array]:
    """P(A wins) and P(the fight goes the distance) from per-round finish risks.

    `hazards[n, r]` holds, for round r + 1, the probabilities [no finish, A finishes,
    B finishes] given the fight reaches that round. Rounds already completed, or beyond
    the scheduled distance, must be [1, 0, 0].
    """
    alive = np.ones(len(decision))
    by_a = np.zeros(len(decision))
    by_b = np.zeros(len(decision))
    for index in range(hazards.shape[1]):
        by_a += alive * hazards[:, index, 1]
        by_b += alive * hazards[:, index, 2]
        alive = alive * hazards[:, index, 0]
    by_a += alive * decision
    by_b += alive * (1 - decision)
    return by_a / (by_a + by_b), alive
