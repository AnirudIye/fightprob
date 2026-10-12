"""Research metrics of a simulated run. Every figure is modelled; none of it is profit."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from fightprob.edge.detect import Episode
from fightprob.edge.domain import CandidateObservation, Decision, OrderStatus
from fightprob.edge.simulate import ZERO, SimulationResult
from fightprob.edge.synthetic import GroundTruth

# name -> (unit, definition). Shown in every report and served with the metrics.
DEFINITIONS: dict[str, tuple[str, str]] = {
    "quotes_replayed": ("quotes", "Normalised quotes replayed in event-time order."),
    "pair_evaluations": ("evaluations", "Buy-here, sell-there comparisons made, both directions."),
    "candidate_observations": (
        "observations",
        "Evaluations classified COST_ADJUSTED_CANDIDATE. Consecutive observations of one "
        "discrepancy are not independent.",
    ),
    "candidate_episodes": (
        "episodes",
        "Candidate observations grouped by instrument, direction and venue pair until the "
        "pair stops qualifying.",
    ),
    "orders": ("orders", "Simulated two-leg orders sent, at most one in flight per pair."),
    "fill_rate": ("ratio", "Filled leg quantity divided by requested leg quantity."),
    "fill_event_rate": ("ratio", "Orders filled in full on both legs divided by orders sent."),
    "gross_simulated_pnl": (
        "currency",
        "Sell proceeds minus buy cost of all simulated fills, plus residual positions at "
        "their marks, before modelled costs.",
    ),
    "modeled_fees": ("currency", "Sum of modelled venue fees over all simulated fills."),
    "modeled_slippage": ("currency", "Sum of modelled slippage over all simulated fills."),
    "net_simulated_pnl": ("currency", "Gross simulated P&L minus modelled fees and slippage."),
    "residual_value": (
        "currency",
        "Unmatched positions valued at the average of the venues' fresh mids.",
    ),
    "max_drawdown": ("currency", "Largest peak-to-trough fall of the marked-to-market equity."),
    "max_residual_position": ("units", "Largest absolute unmatched position at any time."),
    "residual_exposure_ms": ("ms", "Time spent holding an unmatched position, summed."),
    "episode_persistence_ms_mean": ("ms", "Mean time a candidate episode stayed eligible."),
    "episode_persistence_ms_p95": ("ms", "95th percentile (nearest rank) of episode duration."),
    "precision": (
        "ratio",
        "Flagged observations inside an injected opportunity interval / all flagged "
        "observations. Synthetic data only.",
    ),
    "false_positive_rate": (
        "ratio",
        "Flagged observations outside every injected opportunity interval / all flagged "
        "observations. Synthetic data only.",
    ),
    "recall": (
        "ratio",
        "Injected opportunity intervals with at least one flagged observation / all "
        "injected opportunity intervals. Synthetic data only.",
    ),
}


def max_drawdown(equity: Sequence[tuple[datetime, Decimal]]) -> Decimal:
    """Largest fall from a running peak. Equity starts at zero before the first point."""
    peak = worst = ZERO
    for _, value in equity:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


def detection_quality(
    observations: Iterable[CandidateObservation],
    truth: Sequence[GroundTruth],
    tolerance_ms: int = 0,
) -> dict[str, Any]:
    """Score flagged observations against injected intervals (labels assume default costs)."""
    tolerance = timedelta(milliseconds=tolerance_ms)
    intervals = [interval for interval in truth if interval.kind == "opportunity"]
    hit = [False] * len(intervals)
    flagged = inside = 0
    for observation in observations:
        if observation.decision is not Decision.COST_ADJUSTED_CANDIDATE:
            continue
        flagged += 1
        matched = False
        for index, interval in enumerate(intervals):
            same_pair = observation.key == (
                interval.instrument_id, interval.buy_venue_id, interval.sell_venue_id,
            )  # fmt: skip
            if same_pair and interval.start - tolerance <= observation.event_time < (
                interval.end + tolerance
            ):
                hit[index] = matched = True
        inside += matched
    return {
        "flagged_observations": flagged,
        "flagged_inside_truth": inside,
        "truth_intervals": len(intervals),
        "truth_intervals_found": sum(hit),
        "tolerance_ms": tolerance_ms,
        "precision": inside / flagged if flagged else None,
        "false_positive_rate": (flagged - inside) / flagged if flagged else None,
        "recall": sum(hit) / len(intervals) if intervals else None,
    }


def summarise(
    result: SimulationResult,
    episodes: Sequence[Episode],
    truth: Sequence[GroundTruth] | None = None,
) -> dict[str, Any]:
    """Headline metrics of one run. `truth` adds detection quality on labelled data."""
    requested = sum((2 * outcome.order.quantity for outcome in result.orders), ZERO)
    filled = sum((outcome.bought + outcome.sold for outcome in result.orders), ZERO)
    full = sum(outcome.status is OrderStatus.FILLED for outcome in result.orders)
    durations = sorted(episode.duration_ms for episode in episodes)
    metrics: dict[str, Any] = {
        "quotes_replayed": result.quotes_replayed,
        "pair_evaluations": sum(result.decision_counts.values()),
        "decision_counts": dict(result.decision_counts),
        "reason_counts": dict(result.reason_counts),
        "candidate_observations": result.decision_counts.get(
            Decision.COST_ADJUSTED_CANDIDATE.value, 0
        ),
        "candidate_episodes": len(episodes),
        "orders": len(result.orders),
        "order_status_counts": {
            status.value: sum(outcome.status is status for outcome in result.orders)
            for status in OrderStatus
        },
        "fill_rate": float(filled / requested) if requested else None,
        "fill_event_rate": full / len(result.orders) if result.orders else None,
        "gross_simulated_pnl": result.net_pnl + result.fees + result.slippage,
        "modeled_fees": result.fees,
        "modeled_slippage": result.slippage,
        "net_simulated_pnl": result.net_pnl,
        "residual_value": result.residual_value,
        "max_drawdown": max_drawdown(result.equity),
        "max_residual_position": result.max_residual,
        "residual_exposure_ms": result.exposure_ms,
        "episode_persistence_ms_mean": sum(durations) / len(durations) if durations else None,
        "episode_persistence_ms_p95": (
            durations[max(math.ceil(0.95 * len(durations)) - 1, 0)] if durations else None
        ),
        "currency": result.currency,
        "ledger_events": len(result.events),
    }
    if truth is not None:
        metrics["detection"] = detection_quality(result.observations, truth)
    return metrics
