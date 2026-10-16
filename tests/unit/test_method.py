import polars as pl
import pytest

from fightprob.eval import method


def test_each_outcome_is_linked_to_its_fighter_and_method() -> None:
    event = "KXUFCMOV-26OCT17ANHKOS"
    markets = pl.DataFrame(
        {
            "ticker": [
                f"{event}-{s}" for s in ("ANHDEC", "ANHKOTKODQ", "KOSSUB", "DRAW", "XYZDEC")
            ],
            "event_ticker": [event] * 5,
        }
    )
    winners = pl.DataFrame(
        {
            "fight_id": ["f1"],
            "event_ticker": ["KXUFCFIGHT-26OCT17ANHKOS"],
            "ticker_a": ["KXUFCFIGHT-26OCT17ANHKOS-KOS"],
            "ticker_b": ["KXUFCFIGHT-26OCT17ANHKOS-ANH"],
        }
    )
    links = method.link_markets(markets, winners).sort("ticker")
    assert links.select("fighter", "method").rows() == [
        ("b", "decision"),
        ("b", "ko"),
        (None, "draw"),
        ("a", "submission"),
    ]  # a code that is neither fighter's is left out


def test_only_settled_outcomes_are_kept_as_kalshi_paid_them() -> None:
    markets = pl.DataFrame({"ticker": ["x", "y", "z"], "result": ["yes", "no", None]})
    assert method.settlements(markets).rows() == [("x", True), ("y", False)]


def test_a_fighter_s_finish_is_the_win_less_the_decision() -> None:
    scored = pl.DataFrame({"p_sim": [0.6], "p_distance": [0.5], "p_decision": [0.8]})
    (row,) = method.leg_chances(scored).iter_rows(named=True)
    assert row["decision_a"] == pytest.approx(0.4)
    assert row["decision_b"] == pytest.approx(0.1)
    assert row["finish_a"] == pytest.approx(0.2)
    assert row["finish_b"] == pytest.approx(0.3)


def test_a_finish_is_split_between_ko_and_submission_as_the_market_prices_them() -> None:
    chances = {"decision_a": 0.4, "decision_b": 0.1, "finish_a": 0.2, "finish_b": 0.3}
    legs = pl.DataFrame(
        {
            "fight_id": ["f1"] * 6,
            "after_round": [1] * 6,
            "fighter": ["a", "a", "a", "b", "b", None],
            "method": ["decision", "ko", "submission", "ko", "submission", "draw"],
            "p_share": [0.5, 0.30, 0.10, 0.20, None, 0.02],
            **{name: [value] * 6 for name, value in chances.items()},
        }
    )
    model = method.leg_model(legs)["p_model"].to_list()
    assert model[0] == pytest.approx(0.4)  # A by decision
    assert model[1] == pytest.approx(0.2 * 0.30 / 0.40)  # A by KO: three quarters of A's finishes
    assert model[2] == pytest.approx(0.2 * 0.10 / 0.40)
    assert model[3:] == [None, None, None]  # B's submission has no price; the draw has no model
