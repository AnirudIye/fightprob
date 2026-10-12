import dataclasses
import random
from decimal import Decimal

from edge_helpers import FREE, at, quote
from hypothesis import given, settings
from hypothesis import strategies as st

from fightprob.edge.domain import (
    ExperimentConfig,
    FeeKind,
    FeeSchedule,
    FillPolicy,
    OrderStatus,
    Quote,
    Side,
)
from fightprob.edge.simulate import ZERO, SimulationResult, simulate

NOW = dataclasses.replace(FREE, latency_ms=0)


def reconcile(result: SimulationResult, quotes: list[Quote], config: ExperimentConfig) -> None:
    """The accounting invariants every run must satisfy."""
    cash, positions, taken = (
        ZERO,
        dict[tuple[str, str], Decimal](),
        dict[tuple[str, Side], Decimal](),
    )
    ordered = sorted({q.quote_id: q for q in quotes}.values(), key=lambda q: q.sort_key)
    for fill in result.fills:
        assert fill.quantity > 0 and fill.fee >= 0 and fill.slippage >= 0
        signed = fill.quantity if fill.side is Side.BUY else -fill.quantity
        cash -= signed * fill.price + fill.fee + fill.slippage
        key = (fill.venue_id, fill.instrument_id)
        positions[key] = positions.get(key, ZERO) + signed
        assert abs(positions[key]) <= config.max_inventory_abs  # at all times, not only at the end
        # The fill used the venue's latest quote at or before the simulated time: no look-ahead.
        visible = [
            q for q in ordered
            if (q.venue_id, q.instrument_id) == key and q.observed_at <= fill.simulated_at
        ]  # fmt: skip
        source = visible[-1]
        assert (fill.simulated_at - source.observed_at).total_seconds() * 1000 <= (
            config.max_quote_age_ms
        )
        displayed_price = source.ask_price if fill.side is Side.BUY else source.bid_price
        displayed_size = source.ask_size if fill.side is Side.BUY else source.bid_size
        assert displayed_size is not None
        if config.fill_policy is FillPolicy.DISPLAYED_TOP_OF_BOOK:
            assert fill.price == displayed_price
            taken[(source.quote_id, fill.side)] = taken.get((source.quote_id, fill.side), ZERO) + (
                fill.quantity
            )
            assert taken[(source.quote_id, fill.side)] <= displayed_size
    assert result.cash == cash
    assert {k: v for k, v in result.positions.items() if v} == {
        k: v for k, v in positions.items() if v
    }
    assert result.fees == sum((fill.fee for fill in result.fills), ZERO)
    assert result.net_pnl == result.cash + result.residual_value
    for outcome in result.orders:
        assert 0 <= outcome.bought <= outcome.order.quantity <= config.max_quantity
        assert 0 <= outcome.sold <= outcome.order.quantity


def test_an_order_fills_against_what_is_displayed_when_it_arrives_never_later() -> None:
    quotes = [
        quote("A", 0, "99.90", "100.00"),
        quote("B", 0, "100.50", "100.60"),  # candidate at t=0; the order arrives at t=100
        quote("B", 50, "99.95", "100.05"),  # the bid is gone before arrival
        quote("B", 150, "100.50", "100.60"),  # back, but after arrival: must not be used
    ]
    result = simulate(quotes, FREE)
    first = result.orders[0]
    assert (first.order.decided_at, first.order.arrives_at) == (at(0), at(100))
    assert (first.status, first.bought, first.sold) == (
        OrderStatus.PARTIAL_FILL,
        Decimal(10),
        Decimal(0),
    )
    assert "SELL leg" in first.notes[0]
    assert [(f.side, f.price, f.simulated_at) for f in result.fills] == [
        (Side.BUY, Decimal("100.00"), at(100))
    ]
    assert result.max_residual == 10 and result.net_position("X") == 10
    reconcile(result, quotes, FREE)
    # With no delay the same candidate fills both legs at the prices it saw.
    instant = simulate(quotes, NOW)
    assert instant.orders[0].status is OrderStatus.FILLED
    assert instant.net_pnl == Decimal("5.00") and instant.max_residual == 0
    reconcile(instant, quotes, NOW)


def test_displayed_size_is_consumed_once_and_the_position_limit_is_never_breached() -> None:
    quotes = [quote("A", 0, "99.90", "100.00", ask_size=10)]
    quotes += [quote("B", ms, "100.50", "100.60") for ms in range(0, 100, 10)]
    config = dataclasses.replace(NOW, max_quantity=Decimal(4))
    result = simulate(quotes, config)
    assert [o.order.quantity for o in result.orders] == [4, 4, 2]  # then A has nothing left
    assert result.positions[("A", "X")] == 10
    reconcile(result, quotes, config)

    tight = dataclasses.replace(config, max_inventory_abs=Decimal(5))
    limited = simulate(quotes, tight)
    assert [o.order.quantity for o in limited.orders] == [4, 1]
    assert [event.kind for event in limited.events] == ["INVENTORY_LIMIT"]
    reconcile(limited, quotes, tight)


def test_results_do_not_depend_on_input_order_or_on_repeated_events() -> None:
    rng = random.Random(3)
    quotes = []
    for index in range(300):
        venue = "AB"[index % 2]
        mid = 10_000 + rng.randrange(-20, 21) + (25 if venue == "B" and 100 < index < 140 else 0)
        quotes.append(
            quote(venue, index * 40, f"{(mid - 5) / 100:.2f}", f"{(mid + 5) / 100:.2f}",
                  rng.randrange(1, 9), rng.randrange(1, 9))
        )  # fmt: skip
    config = ExperimentConfig()
    expected = simulate(quotes, config)
    assert expected.fills and expected.orders
    shuffled = quotes[:]
    rng.shuffle(shuffled)
    assert simulate(shuffled, config) == expected
    assert simulate(quotes + quotes[50:120], config) == expected  # duplicates change nothing
    assert simulate(quotes, config) == expected  # and a rerun is identical
    reconcile(expected, quotes, config)


def test_depth_aware_fills_walk_the_book_only_while_the_pair_stays_worthwhile() -> None:
    ladder = [("100.00", "2"), ("100.05", "3"), ("100.50", "9")]
    quotes = [
        quote("A", 0, "99.90", "100.00", ask_size=2, ask_levels=ladder),
        quote("B", 0, "100.60", "100.70", bid_levels=[("100.60", "10")]),
    ]
    top = simulate(quotes, NOW)
    assert [(f.price, f.quantity) for f in top.fills if f.side is Side.BUY] == [
        (Decimal("100.00"), Decimal(2))
    ]
    deep_config = dataclasses.replace(NOW, fill_policy=FillPolicy.DEPTH_AWARE)
    deep = simulate(quotes, deep_config)
    # Edge 0.60 over a 0.01 threshold: each leg may give up 0.295, so 100.50 is out of reach.
    assert deep.orders[0].order.buy_limit == Decimal("100.295")
    assert [(f.price, f.quantity) for f in deep.fills if f.side is Side.BUY] == [
        (Decimal("100.00"), Decimal(2)),
        (Decimal("100.05"), Decimal(3)),
    ]
    assert deep.orders[0].status is OrderStatus.FILLED and deep.net_pnl == Decimal("2.85")
    reconcile(deep, quotes, deep_config)


def test_prediction_market_fees_are_charged_per_venue() -> None:
    config = dataclasses.replace(
        NOW,
        max_quantity=Decimal(100),
        venue_fees={
            "KALSHI": FeeSchedule(FeeKind.QUADRATIC, Decimal("0.07"), Decimal("0.01")),
            "POLYMARKET": FeeSchedule(FeeKind.QUADRATIC, Decimal("0.05"), Decimal("0.0001")),
        },
    )
    quotes = [
        quote("KALSHI", 0, "0.43", "0.45", 100, 100),
        quote("POLYMARKET", 0, "0.55", "0.57", 100, 100),
    ]
    result = simulate(quotes, config)
    seen = result.observations[0]
    assert (seen.buy_fee, seen.sell_fee) == (Decimal("1.74"), Decimal("1.2375"))
    assert result.net_pnl == Decimal("10.00") - Decimal("1.74") - Decimal("1.2375")
    reconcile(result, quotes, config)


events = st.lists(
    st.tuples(
        st.integers(0, 2),  # venue
        st.integers(1, 400),  # milliseconds since the previous event
        st.integers(-30, 30),  # mid, in ticks around 100.00
        st.integers(1, 10),  # half spread, in ticks
        st.integers(0, 20),  # bid size; zero offers nothing
        st.integers(0, 20),  # ask size
    ),
    min_size=2,
    max_size=60,
)


@settings(max_examples=150, deadline=None)
@given(
    events=events,
    latency=st.sampled_from([0, 50, 300, 2500]),
    cap=st.integers(1, 15),
    limit=st.integers(1, 40),
    depth=st.booleans(),
)
def test_any_stream_reconciles_and_never_looks_ahead(
    events: list[tuple[int, int, int, int, int, int]], latency: int, cap: int, limit: int,
    depth: bool,
) -> None:  # fmt: skip
    quotes, clock = [], 0
    for venue, wait, mid, half, bid_size, ask_size in events:
        clock += wait
        centre = 10_000 + mid
        bid, ask = f"{(centre - half) / 100:.2f}", f"{(centre + half) / 100:.2f}"
        quotes.append(quote("ABC"[venue], clock, bid, ask, bid_size, ask_size))
    config = ExperimentConfig(
        latency_ms=latency,
        max_quantity=Decimal(cap),
        max_inventory_abs=Decimal(limit),
        fill_policy=FillPolicy.DEPTH_AWARE if depth else FillPolicy.DISPLAYED_TOP_OF_BOOK,
    )
    result = simulate(quotes, config)
    reconcile(result, quotes, config)
    assert simulate(list(reversed(quotes)), config) == result


def test_an_order_cut_below_its_quantity_is_sent_only_if_the_edge_survives() -> None:
    config = dataclasses.replace(
        NOW,
        max_quantity=Decimal(100),
        max_cross_venue_skew_ms=5000,
        venue_fees={
            "KALSHI": FeeSchedule(FeeKind.QUADRATIC, Decimal("0.07"), Decimal("0.01")),
            "POLYMARKET": FeeSchedule(FeeKind.QUADRATIC, Decimal("0.05"), Decimal("0.0001")),
        },
    )
    quotes = [
        quote("KALSHI", 0, "0.44", "0.46", 100, "10.05"),
        quote("POLYMARKET", 0, "0.52", "0.54", 10, 100),
        # Polymarket requotes; Kalshi has 0.05 left. The observation still says 10, but a
        # fee rounded up to a cent makes 0.05 contracts a loss, so nothing is sent.
        quote("POLYMARKET", 1000, "0.52", "0.54", 10, 100),
    ]
    result = simulate(quotes, config)
    assert result.decision_counts["COST_ADJUSTED_CANDIDATE"] == 2
    assert [outcome.order.quantity for outcome in result.orders] == [Decimal(10)]
    assert result.net_pnl == Decimal("0.2952")
    reconcile(result, quotes, config)
