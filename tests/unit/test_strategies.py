from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from fightprob.eval import strategies as st

BELL = datetime(2026, 5, 2, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")


def _windows(minutes: int = 3) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fight_id": ["f1"],
            "event_date": [date(2026, 5, 1)],
            "a_won": [True],
            "bell_ts": [BELL],
            "end_ts": [BELL + timedelta(minutes=minutes)],
        },
        schema_overrides={"bell_ts": TS, "end_ts": TS},
    )


def _prints(points: list[tuple[float, float]]) -> pl.DataFrame:
    """Prints on fighter A: (seconds after the bell, price)."""
    return pl.DataFrame(
        {
            "fight_id": ["f1"] * len(points),
            "ts": [BELL + timedelta(seconds=s) for s, _ in points],
            "price_a_e4": [round(p * 1e4) for _, p in points],
            "size_e2": [100] * len(points),
        },
        schema_overrides={"ts": TS},
    )


def _asks(points: list[tuple[float, str, float, int]]) -> pl.DataFrame:
    """Purchases: (seconds after the bell, fighter, price, contracts)."""
    return pl.DataFrame(
        {
            "fight_id": ["f1"] * len(points),
            "ts": [BELL + timedelta(seconds=s) for s, _, _, _ in points],
            "side": [side for _, side, _, _ in points],
            "price_e4": [round(p * 1e4) for _, _, p, _ in points],
            "size_e2": [n * 100 for _, _, _, n in points],
        },
        schema_overrides={"ts": TS},
    )


def test_the_grid_carries_the_newest_price_and_forgets_a_stale_one() -> None:
    grid = st.seconds_grid(_prints([(0, 0.5), (2, 0.6), (2, 0.8)]), _windows(minutes=2))
    at = {
        int((row["ts"] - BELL).total_seconds()): row["price"] for row in grid.iter_rows(named=True)
    }
    assert at[0] == pytest.approx(0.5) and at[1] == pytest.approx(0.5)
    assert at[2] == pytest.approx(0.7)  # two prints in one second, volume-weighted
    assert at[62] == pytest.approx(0.7) and at[63] is None  # older than a minute: no price


def test_a_shift_moves_every_print_earlier() -> None:
    moved = st.shift(_prints([(10, 0.5)]), 3.5)
    assert moved["ts"][0] == BELL + timedelta(seconds=6.5)


def test_following_the_leader_buys_on_the_venue_left_behind() -> None:
    windows = _windows()
    grids = {
        "kalshi": st.seconds_grid(_prints([(0, 0.50), (20, 0.65)]), windows),
        "polymarket": st.seconds_grid(_prints([(0, 0.50), (40, 0.66)]), windows),
    }
    signals = st.follow_leader(grids, "kalshi", move=0.10, window_s=10, gap=0.10)
    assert len(signals) == 1  # one per fight within the cool-down
    (signal,) = signals
    assert signal["ts"] == BELL + timedelta(seconds=20)
    assert (signal["venue"], signal["side"]) == ("polymarket", "a")
    assert signal["seen"] == pytest.approx(0.50)
    assert st.follow_leader(grids, "polymarket", move=0.10, window_s=10, gap=0.10) == []


def test_a_jump_is_followed_or_faded() -> None:
    grid = st.seconds_grid(_prints([(0, 0.40), (30, 0.20)]), _windows())
    (follow,) = st.jumps(grid, "kalshi", jump=0.15, window_s=10)
    (fade,) = st.jumps(grid, "kalshi", jump=0.15, window_s=10, fade=True)
    assert (follow["side"], follow["seen"]) == ("b", pytest.approx(0.80))
    assert (fade["side"], fade["seen"]) == ("a", pytest.approx(0.20))


def test_after_a_logged_knockdown_the_fighter_who_scored_it_is_bought() -> None:
    actions = pl.DataFrame(
        {"fight_id": ["f1", "f1"], "round": [1, 1], "elapsed_s": [30, None],
         "type": ["knockdown", "knockdown"], "side": ["b", "a"]},
        schema_overrides={"round": pl.Int32, "elapsed_s": pl.Int32},
    )  # fmt: skip
    round_times = pl.DataFrame(
        {"fight_id": ["f1"], "round": [1], "start_ts": [BELL],
         "end_ts": [BELL + timedelta(minutes=5)]},
        schema_overrides={"round": pl.Int32, "start_ts": TS, "end_ts": TS},
    )  # fmt: skip
    moments = st.event_moments(actions, round_times)
    assert moments["ts"].to_list() == [BELL + timedelta(seconds=30)]  # no clock time: left out
    grid = st.seconds_grid(_prints([(0, 0.70), (33, 0.55)]), _windows())
    (signal,) = st.after_events(moments, grid, "kalshi", kind="knockdown", delay_s=5)
    assert signal["ts"] == BELL + timedelta(seconds=35)
    assert (signal["side"], signal["seen"]) == ("b", pytest.approx(0.45))


def test_signals_fill_against_later_purchases_and_are_marked_later() -> None:
    windows = _windows(minutes=10)
    grids = {
        "kalshi": st.seconds_grid(
            _prints([(0, 0.40), (50, 0.40), (100, 0.60), (290, 0.60)]), windows
        )
    }
    asks = {
        "kalshi": _asks(
            [
                (1, "a", 0.40, 500),  # before the order arrives
                (5, "b", 0.60, 500),  # the other fighter
                (6, "a", 0.45, 500),  # above the limit of 0.40 + 0.02
                (8, "a", 0.41, 100),
                (9, "a", 0.42, 200),
            ]
        )
    }
    signal = {"fight_id": "f1", "ts": BELL, "venue": "kalshi", "side": "a", "seen": 0.40}
    (row,) = st.execute([signal], asks, grids, windows).iter_rows(named=True)
    assert row["contracts"] == pytest.approx(250)  # $100 at 0.40
    assert row["paid"] == pytest.approx((100 * 0.41 + 150 * 0.42) / 250)
    assert row["pnl"] > 0  # fighter A won
    fee = (row["cost"] - row["paid"] * row["contracts"]) / row["contracts"]
    assert row["markout_300"] == pytest.approx(0.60 - row["paid"] - fee)
    assert row["markout_60"] == pytest.approx(0.40 - row["paid"] - fee)  # not moved yet


def test_settings_are_picked_on_earlier_fights_only() -> None:
    def summary(rule: str, part: str, ret: float) -> dict[str, object]:
        return {
            "rule": rule,
            "part": part,
            "bets": 40,
            "fights": 20,
            "return": ret,
            "low": None,
            "high": None,
        }

    results = pl.DataFrame(
        [
            summary("follow kalshi move 0.1 in 10s gap 0.05", "earlier", 0.05),
            summary("follow kalshi move 0.1 in 10s gap 0.05", "later", 0.30),
            summary("follow kalshi move 0.15 in 10s gap 0.05", "earlier", 0.10),
            summary("follow kalshi move 0.15 in 10s gap 0.05", "later", -0.20),
        ]
    )
    (row,) = st.pick(results).iter_rows(named=True)
    assert row["rule"] == "follow kalshi move 0.15 in 10s gap 0.05"
    assert row["return_later"] == pytest.approx(-0.20)
    assert st.family("after knockdown kalshi +5s") == "after knockdown kalshi"
