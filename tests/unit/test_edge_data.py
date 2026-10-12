import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from fightprob.edge.domain import (
    Decision,
    ExperimentConfig,
    OrderStatus,
    QualityFlag,
    ReasonCode,
)
from fightprob.edge.experiment import (
    run_experiment,
    synthetic_dataset,
)
from fightprob.edge.ingest import normalise
from fightprob.edge.synthetic import PRESETS, generate_dataset

START = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
Json = dict[str, Any]


def _record(**changes: Any) -> Json:
    record: Json = {
        "source_key": "k1",
        "instrument": "ASSET",
        "venue": "V1",
        "observed_at": "2026-01-05T14:30:00+00:00",
        "bid_price": "99.95",
        "bid_size": "10",
        "ask_price": "100.05",
        "ask_size": "4",
        "currency": "USD",
        "sequence_no": 1,
    }
    record.update(changes)
    return {name: value for name, value in record.items() if value is not ...}


def test_a_valid_record_becomes_a_quote_with_exact_decimals_and_utc_time() -> None:
    eastern = _record(
        observed_at="2026-01-05T09:30:00-05:00", source_at="2026-01-05T09:29:59-05:00"
    )
    result = normalise([eastern], "d1", instrument_map={"ASSET": "CANON-1"})
    assert result.rejections == []
    quote = result.quotes[0]
    assert (quote.quote_id, quote.instrument_id, quote.dataset_id) == ("k1", "CANON-1", "d1")
    assert quote.observed_at == START and quote.observed_at.tzinfo is UTC
    assert (quote.bid_price, quote.ask_size) == (Decimal("99.95"), Decimal(4))
    assert quote.quality_flags == ()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"observed_at": "2026-01-05T14:30:00"}, ReasonCode.INVALID_TIMESTAMP),  # no timezone
        ({"observed_at": "yesterday"}, ReasonCode.INVALID_TIMESTAMP),
        ({"bid_price": "abc"}, ReasonCode.INVALID_PRICE),
        ({"ask_price": "0"}, ReasonCode.INVALID_PRICE),
        ({"ask_price": 100.05}, ReasonCode.INVALID_PRICE),  # binary floats are not accepted
        ({"bid_size": "-1"}, ReasonCode.INVALID_SIZE),
        ({"bid_price": None, "ask_price": None}, ReasonCode.MISSING_EXECUTABLE_SIDE),
        ({"currency": "dollars"}, ReasonCode.CURRENCY_MISMATCH),
        ({"instrument": "UNKNOWN"}, ReasonCode.INSTRUMENT_UNMAPPED),
        ({"venue": ...}, ReasonCode.MALFORMED_RECORD),
        ({"sequence_no": "7"}, ReasonCode.MALFORMED_RECORD),
    ],
)
def test_invalid_records_are_rejected_with_a_reason_code(changes: Json, reason: ReasonCode) -> None:
    result = normalise([_record(**changes)], "d1", instrument_map={"ASSET": "CANON-1"})
    assert result.quotes == []
    assert [rejection.reason for rejection in result.rejections] == [reason]
    assert result.rejected_counts == {reason.value: 1}
    assert "99.95" not in result.rejections[0].detail  # the payload is not echoed


def test_flags_duplicates_and_order_are_handled_without_losing_records() -> None:
    records = [
        _record(source_key="a", observed_at="2026-01-05T14:30:02+00:00"),
        _record(source_key="b", observed_at="2026-01-05T14:30:01+00:00"),  # arrives late
        _record(source_key="c", bid_price="101", sequence_no=3),  # bid above ask
        _record(source_key="d", ask_price=None, ask_size=None, sequence_no=4),
        _record(source_key="a", observed_at="2026-01-05T14:30:02+00:00"),  # repeated
    ]
    result = normalise(records, "d1")
    assert [r.reason for r in result.rejections] == [ReasonCode.DUPLICATE_RECORD]
    flags = {quote.quote_id: quote.quality_flags for quote in result.quotes}
    assert flags["a"] == ()
    assert QualityFlag.OUT_OF_ORDER in flags["b"]
    assert QualityFlag.CROSSED_BOOK in flags["c"]  # kept and flagged, not dropped
    assert QualityFlag.MISSING_SIDE in flags["d"]
    assert [q.quote_id for q in result.quotes] == ["c", "d", "b", "a"]  # replay order
    again = normalise(records + records, "d1")
    assert again.quotes == result.quotes and again.sha256 == result.sha256  # idempotent


def test_generation_is_deterministic_and_validates_its_arguments() -> None:
    first = generate_dataset("brief_discrepancy", 7, START, 20, 20)
    second = generate_dataset("brief_discrepancy", 7, START, 20, 20)
    assert first == second
    assert json.dumps(first.raw_records) == json.dumps(second.raw_records)  # byte for byte
    assert generate_dataset("brief_discrepancy", 8, START, 20, 20).raw_records != first.raw_records
    assert (
        synthetic_dataset("brief_discrepancy", 7).sha256
        == synthetic_dataset("brief_discrepancy", 7).sha256
    )
    for bad in (
        {"preset": "free_money"},
        {"start_time": datetime(2026, 1, 5)},
        {"duration_seconds": 5},
        {"event_rate": 2},
        {"venues": ("ONLY",)},
    ):
        arguments: Json = {
            "preset": "clean_market", "seed": 1, "start_time": START, "duration_seconds": 20,
            "event_rate": 20,
        }  # fmt: skip
        with pytest.raises(ValueError):
            generate_dataset(**(arguments | bad))


@pytest.mark.parametrize("seed", [1, 7, 42])
@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_behaves_as_documented(preset: str, seed: int) -> None:
    dataset = synthetic_dataset(preset, seed, duration_seconds=20)
    run = run_experiment(dataset, ExperimentConfig())
    metrics, result = run.metrics, run.result
    candidates = [o for o in result.observations if o.decision is Decision.COST_ADJUSTED_CANDIDATE]
    assert dataset.rejected_count == 0 and metrics["candidate_observations"] == len(candidates)
    reasons = set(metrics["reason_counts"])
    statuses = {outcome.status for outcome in result.orders}
    if preset in ("brief_discrepancy", "depth_trap", "partial_fill_and_leg_risk",
                  "out_of_order_events"):  # fmt: skip
        assert candidates and metrics["candidate_episodes"] == 1
        assert metrics["detection"]["precision"] == 1.0 and metrics["detection"]["recall"] == 1.0
    else:
        assert not candidates and not result.orders and result.net_pnl == 0
        assert metrics["detection"]["flagged_observations"] == 0
    if preset == "clean_market":
        assert set(metrics["decision_counts"]) == {Decision.NO_POSITIVE_GROSS_SPREAD.value}
        assert result.observations == []
    if preset == "stale_quote_trap":
        assert ReasonCode.STALE_QUOTE.value in reasons and result.observations
    if preset == "timestamp_skew_trap":
        assert reasons == {ReasonCode.TIME_SKEW_TOO_LARGE.value}
    if preset == "cost_erased_edge":
        assert metrics["decision_counts"][Decision.COST_ERASED_EDGE.value] > 0
    if preset == "crossed_book_corruption":
        assert reasons == {ReasonCode.CROSSED_BOOK.value}
        flagged = [q for q in dataset.quotes if QualityFlag.CROSSED_BOOK in q.quality_flags]
        assert len(flagged) == 3
    if preset == "depth_trap":
        assert sum(o.quantity == 2 for o in candidates) >= 30  # capped by the displayed size
        for seen in candidates:
            assert seen.quantity is not None and seen.buy_ask_size is not None
            assert seen.quantity <= seen.buy_ask_size
    if preset == "partial_fill_and_leg_risk":
        assert OrderStatus.PARTIAL_FILL in statuses and metrics["max_residual_position"] >= 7
        assert metrics["residual_exposure_ms"] > 0
    if preset == "out_of_order_events":
        assert any(QualityFlag.OUT_OF_ORDER in q.quality_flags for q in dataset.quotes)
        ordered = run_experiment(
            synthetic_dataset("brief_discrepancy", seed, duration_seconds=20), ExperimentConfig()
        )
        for name in ("decision_counts", "orders", "net_simulated_pnl", "max_drawdown"):
            assert metrics[name] == ordered.metrics[name]
        assert [f.price for f in result.fills] == [f.price for f in ordered.result.fills]


def test_golden_run_and_rerun_reproduce_the_same_numbers() -> None:
    dataset = synthetic_dataset("brief_discrepancy", 42)
    assert dataset.dataset_id == "brief_discrepancy-seed42-b9b72db1"
    assert dataset.sha256.startswith("07de6bfe98760473") and dataset.row_count == 1200
    first = run_experiment(dataset, ExperimentConfig())
    second = run_experiment(dataset, ExperimentConfig())
    assert first.run_id != second.run_id  # a rerun is a new run
    assert first.metrics == second.metrics and first.result == second.result
    metrics = first.metrics
    assert (metrics["candidate_observations"], metrics["orders"]) == (40, 12)
    assert metrics["order_status_counts"] == {
        "FILLED": 11, "PARTIAL_FILL": 1, "SIMULATOR_NOT_FILLED": 0,
    }  # fmt: skip
    assert metrics["gross_simulated_pnl"] == Decimal("20.14")
    assert metrics["modeled_fees"] == Decimal("3.963604")
    assert metrics["net_simulated_pnl"] == Decimal("14.194594")
    assert metrics["max_drawdown"] == Decimal("0.42")
    assert metrics["net_simulated_pnl"] == (
        metrics["gross_simulated_pnl"] - metrics["modeled_fees"] - metrics["modeled_slippage"]
    )
