import numpy as np
import polars as pl
import pytest

from fightprob.eval import rounds


def test_a_round_market_is_linked_to_its_fight_and_its_round() -> None:
    markets = pl.DataFrame(
        {
            "ticker": ["KXUFCROUNDS-26MAY02ABCDEF-3", "KXUFCROUNDS-26MAY02ABCDEF-5",
                       "KXUFCROUNDS-26MAY02ABCDEF-X", "KXUFCROUNDS-26MAY02ZZZZZZ-3"],
            "event_ticker": ["KXUFCROUNDS-26MAY02ABCDEF"] * 3 + ["KXUFCROUNDS-26MAY02ZZZZZZ"],
        }
    )  # fmt: skip
    winners = pl.DataFrame({"fight_id": ["f1"], "event_ticker": ["KXUFCFIGHT-26MAY02ABCDEF"]})
    links = rounds.link_markets(markets, winners)
    assert links.rows() == [
        ("KXUFCROUNDS-26MAY02ABCDEF-3", "f1", 3),
        ("KXUFCROUNDS-26MAY02ABCDEF-5", "f1", 5),
    ]


def test_ending_before_a_round_counts_only_the_rounds_still_to_come() -> None:
    finish = np.array([[0.5, 0.2, 0.3, 0.1, 0.1]] * 3)
    after = np.array([0, 1, 2])
    before_3 = rounds.ends_before(finish, after, 3)
    assert before_3[0] == pytest.approx(1 - 0.5 * 0.8)  # rounds 1 and 2
    assert before_3[1] == pytest.approx(0.2)  # round 2 only
    assert before_3[2] == pytest.approx(0.0)  # nothing left before round 3
    before_5 = rounds.ends_before(finish, after, 5)
    assert before_5[2] == pytest.approx(1 - 0.7 * 0.9)  # rounds 3 and 4
