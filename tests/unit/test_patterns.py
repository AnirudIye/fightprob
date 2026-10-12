from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from fightprob.eval import patterns
from fightprob.eval.outlier import KALSHI, MODEL, POLYMARKET, Settings

BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")
RULE = Settings(rule=MODEL, close=0.0, far=0.05, scan_offsets_s=(10,))


def _at(seconds: float) -> datetime:
    return BELL + timedelta(seconds=seconds)


def _timed() -> pl.DataFrame:
    """Two round breaks: a favourite the model likes more, and a long shot it likes more."""
    rows = [
        {"fight_id": "f1", "after_round": 2, "scheduled_rounds": 3, "p_stack": 0.85,
         "a_won": True, "prior": 0.70, "p_distance": 0.90, "card_lead": 1.6,
         "event_date": date(2026, 3, 1)},
        {"fight_id": "f2", "after_round": 1, "scheduled_rounds": 5, "p_stack": 0.40,
         "a_won": False, "prior": 0.45, "p_distance": 0.50, "card_lead": -0.4,
         "event_date": date(2026, 5, 1)},
        {"fight_id": "f3", "after_round": 1, "scheduled_rounds": 3, "p_stack": 0.51,
         "a_won": True, "prior": 0.5, "p_distance": 0.6, "card_lead": 0.1,
         "event_date": date(2026, 5, 1)},
    ]  # fmt: skip
    return pl.DataFrame(rows, schema_overrides={"after_round": pl.Int32}).with_columns(
        bell_ts=pl.lit(BELL, dtype=TS), next_start_ts=pl.lit(_at(70), dtype=TS)
    )


def _prints(rows: list[tuple[str, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"fight_id": f, "ts": _at(5), "price_a_e4": p, "size_e2": 100} for f, p in rows],
        schema={"fight_id": pl.String, "ts": TS, "price_a_e4": pl.Int64, "size_e2": pl.Int64},
    )


def _asks(rows: list[tuple[str, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"fight_id": f, "ts": _at(15), "side": side, "price_e4": p, "size_e2": 100_000}
            for f, side, p in rows
        ],
        schema={"fight_id": pl.String, "ts": TS, "side": pl.String, "price_e4": pl.Int64,
                "size_e2": pl.Int64},
    )  # fmt: skip


def _placed() -> pl.DataFrame:
    prints = {KALSHI: _prints([("f1", 7500), ("f2", 2000), ("f3", 5000)])}
    asks = {KALSHI: _asks([("f1", "a", 7600), ("f2", "a", 2000), ("f3", "a", 5000)])}
    return patterns.bets(_timed(), prints, asks, RULE).sort("fight_id")


def test_bets_are_placed_on_the_models_side_and_described_by_what_was_known() -> None:
    placed = _placed()
    # f3's gap of 0.01 is under the minimum, so it is not bet.
    assert placed["fight_id"].to_list() == ["f1", "f2"]
    favourite, long_shot = placed.rows(named=True)
    assert favourite["side"] == "a" and favourite["pnl"] > 0
    assert favourite["cost"] == pytest.approx(favourite["far_cost"] + favourite["far_fee"])
    assert favourite["gap_size"] == pytest.approx(0.10)
    assert {name: favourite[name] for name in patterns.TRAITS} == {
        "rounds left": "one",
        "price paid": "over 0.70",
        "gap": "0.10 to 0.20",
        "pick": "same fighter",
        "before the fight": "backs the favourite",
        "distance": "decision likely",
        "scorecard": "backs its leader",
        "length": "three rounds",
    }
    # The model has fighter A at 0.40 against a price of 0.20: it buys A, who is behind
    # on its own cards, was the underdog before the fight, and loses.
    assert long_shot["side"] == "a" and long_shot["pnl"] < 0
    assert {name: long_shot[name] for name in patterns.TRAITS} == {
        "rounds left": "two or more",
        "price paid": "under 0.30",
        "gap": "0.20 or more",
        "pick": "same fighter",
        "before the fight": "backs the underdog",
        "distance": "finish live",
        "scorecard": "backs the one behind",
        "length": "five rounds",
    }
    assert placed["banked_rounds"].to_list() == [False, False]


def test_banked_rounds_needs_a_round_to_go_a_different_pick_and_the_scorecard_lead() -> None:
    timed = _timed().with_columns(p_stack=pl.lit(0.70))
    prints = {KALSHI: _prints([("f1", 4000), ("f2", 4000)])}
    asks = {KALSHI: _asks([("f1", "a", 4000), ("f2", "a", 4000)])}
    placed = patterns.bets(timed, prints, asks, RULE).sort("fight_id")
    # Both bets back A against a market that favours B. Only f1 has one round left and
    # the model's scorecard leader on its side.
    assert placed["pick"].to_list() == ["different fighter", "different fighter"]
    assert placed["banked_rounds"].to_list() == [True, False]


def test_bets_can_be_placed_at_polymarket_and_need_the_model_rule() -> None:
    prints = {POLYMARKET: _prints([("f1", 7500)])}
    asks = {POLYMARKET: _asks([("f1", "a", 7500)])}
    settings = Settings(rule=MODEL, against=POLYMARKET, close=0.0, far=0.05, scan_offsets_s=(10,))
    placed = patterns.bets(_timed(), prints, asks, settings)
    assert placed["far_venue"].to_list() == [POLYMARKET]
    assert placed["p_venue"][0] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="model rule"):
        patterns.bets(_timed(), prints, asks, Settings())
    assert patterns.bets(_timed(), {POLYMARKET: _prints([])}, asks, settings).height == 0


def _ledger(profits: list[float], trait: list[str] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fight_id": [f"f{i}" for i in range(len(profits))],
            "event_date": [date(2026, 1, 1) + timedelta(days=30 * i) for i in range(len(profits))],
            "pnl": profits,
            "cost": [100.0] * len(profits),
            "seen_far": [0.1 + 0.05 * i for i in range(len(profits))],
            "colour": trait or ["red"] * len(profits),
            "size": ["big" if i % 2 else "small" for i in range(len(profits))],
        }
    )


def test_result_reports_the_return_and_an_interval_only_with_enough_fights() -> None:
    nothing = patterns.result(_ledger([]))
    assert nothing["bets"] == 0 and nothing["return"] is None
    few = patterns.result(_ledger([50.0, -100.0, 20.0]))
    assert (few["bets"], few["fights"]) == (3, 3)
    assert few["return"] == pytest.approx(-0.10) and few["low"] is None
    steady = patterns.result(_ledger([10.0] * 12))
    assert steady["return"] == pytest.approx(0.10)
    assert steady["low"] == pytest.approx(0.10) and steady["high"] == pytest.approx(0.10)
    mixed = patterns.result(_ledger([300.0, -100.0] * 10))
    assert mixed["low"] < mixed["return"] < mixed["high"]


def test_two_bets_in_one_fight_are_resampled_together() -> None:
    placed = _ledger([10.0] * 20).with_columns(
        fight_id=pl.lit("f") + (pl.int_range(20) // 2).cast(pl.String)
    )
    summary = patterns.result(placed)
    assert (summary["bets"], summary["fights"]) == (20, 10)


def test_only_groups_that_clearly_paid_are_carried_forward() -> None:
    colours = ["red"] * 30 + ["blue"] * 30 + ["grey"] * 5
    profits = [20.0] * 30 + [400.0, -100.0, -100.0] * 10 + [50.0] * 5
    earlier = _ledger(profits, colours)
    table = patterns.by_trait(earlier, ["colour", "size"])
    assert set(table["trait"]) == {"colour", "size"} and table.height == 5
    rows = {(row["trait"], row["group"]): row for row in table.rows(named=True)}
    assert rows[("colour", "red")]["return"] == pytest.approx(0.20)
    assert rows[("colour", "blue")]["pnl"] == pytest.approx(2000.0)
    # Blue made more money, but on a few long shots: its interval reaches below zero.
    # Grey is too small to count either way.
    assert ("colour", "blue") in patterns.winners(table, clear=False)
    assert ("colour", "blue") not in patterns.winners(table)
    assert ("colour", "red") in patterns.winners(table)
    assert ("colour", "grey") not in patterns.winners(table, clear=False)


def test_split_matching_and_concentration() -> None:
    placed = _ledger([500.0, -100.0, -100.0, 40.0], ["red", "red", "blue", "blue"])
    earlier, later = patterns.split(placed, date(2026, 2, 15))
    assert earlier["fight_id"].to_list() == ["f0", "f1"]
    assert later["fight_id"].to_list() == ["f2", "f3"]
    either = patterns.matching(placed, [("colour", "blue"), ("size", "small")])
    assert either["fight_id"].to_list() == ["f0", "f2", "f3"]
    both = patterns.matching(placed, [("colour", "blue"), ("size", "small")], every=True)
    assert both["fight_id"].to_list() == ["f2"]
    assert patterns.matching(placed, []).height == 0
    spread = patterns.concentration(placed, top=1)
    assert spread["top_pnl"] == pytest.approx(500.0) and spread["total_pnl"] == pytest.approx(340.0)
    assert spread["share_won"] == pytest.approx(0.5)
    assert spread["cheapest_top_price"] == pytest.approx(0.1)
