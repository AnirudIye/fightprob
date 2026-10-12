"""Deterministic synthetic venue data with known discrepancies and traps.

Each preset is a clean two-sided market on every venue, plus one injected situation on
the first instrument between the first two venues. The injected intervals are returned
as ground truth, so detection can be scored. Records come out in the shape a source
adapter would deliver (strings), and go through the same ingestion as real data.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

GENERATOR_VERSION = "1"
TICK = Decimal("0.01")
START_TICKS = 10_000  # 100.00
HALF_SPREAD = 5  # ticks
JUMP = 50  # ticks the market moves while one venue is silent
MIN_DURATION_S = 20
MAX_CYCLE_S = 0.25  # every venue requotes every instrument at least this often

# Seconds the injected situation lasts, and the upward shift of the second venue's quote.
PRESETS: dict[str, tuple[float, int]] = {
    "clean_market": (0.0, 0),
    "brief_discrepancy": (2.0, 30),
    "stale_quote_trap": (6.0, 0),
    "timestamp_skew_trap": (1.5, 0),
    "depth_trap": (2.0, 30),
    "cost_erased_edge": (2.0, 13),
    "partial_fill_and_leg_risk": (2.0, 30),
    "crossed_book_corruption": (2.0, 0),
    "out_of_order_events": (2.0, 30),
}
OPPORTUNITIES = {
    "brief_discrepancy", "depth_trap", "partial_fill_and_leg_risk", "out_of_order_events",
}  # fmt: skip
# Seconds into the window at which the market jumps, for the presets with a silent venue.
JUMP_AT = {"stale_quote_trap": 3.0, "timestamp_skew_trap": 0.8}


@dataclass(frozen=True)
class GroundTruth:
    """An injected interval. `kind` is "opportunity" (should be flagged) or "trap"."""

    kind: str
    instrument_id: str
    buy_venue_id: str
    sell_venue_id: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class SyntheticDataset:
    dataset_id: str
    preset: str
    seed: int
    parameters: dict[str, Any]
    raw_records: list[dict[str, Any]]
    ground_truth: tuple[GroundTruth, ...]


def _price(ticks: int) -> str:
    return format(ticks * TICK, "f")


def generate_dataset(
    preset: str,
    seed: int,
    start_time: datetime,
    duration_seconds: float = 60.0,
    event_rate: float = 20.0,
    instruments: Sequence[str] = ("DEMO-ASSET-01",),
    venues: Sequence[str] = ("SYNTH-A", "SYNTH-B"),
) -> SyntheticDataset:
    """Generate one preset. The same arguments always give the same records."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    if start_time.tzinfo is None:
        raise ValueError("start_time must be timezone-aware")
    slots = len(instruments) * len(venues)
    if len(venues) < 2 or not instruments:
        raise ValueError("need at least one instrument and two venues")
    if duration_seconds < MIN_DURATION_S or slots / event_rate > MAX_CYCLE_S:
        raise ValueError(
            f"need duration >= {MIN_DURATION_S} s and event_rate >= {slots / MAX_CYCLE_S:g}/s"
        )
    parameters = {
        "preset": preset,
        "seed": seed,
        "start_time": start_time.isoformat(),
        "duration_seconds": float(duration_seconds),  # 20 and 20.0 are the same dataset
        "event_rate": float(event_rate),
        "instruments": list(instruments),
        "venues": list(venues),
        "generator_version": GENERATOR_VERSION,
    }
    digest = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    rng = random.Random(seed)
    window_s, shift = PRESETS[preset]
    step_us = round(1_000_000 / event_rate)
    window_start = start_time + timedelta(seconds=0.4 * duration_seconds)
    mids = [START_TICKS] * len(instruments)
    jumped = False
    shifted_quotes = 0
    truth_start: datetime | None = None
    truth_end: datetime | None = None
    records: list[dict[str, Any]] = []

    for index in range(int(duration_seconds * event_rate)):
        when = start_time + timedelta(microseconds=index * step_us)
        instrument, venue = divmod(index % slots, len(venues))
        # Always drawn, whether or not the scenario overrides them, so that every
        # preset shares the same underlying market for a given seed.
        step, noise = rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1))
        bid_size, ask_size = rng.randrange(5, 51), rng.randrange(5, 51)
        elapsed = (when - window_start).total_seconds()
        in_window = instrument == 0 and 0 <= elapsed < window_s
        if in_window:
            step = noise = 0  # the injected situation plays out on a still market
            if preset in JUMP_AT and elapsed >= JUMP_AT[preset] and not jumped:
                mids[0] += JUMP
                jumped = True
        if venue == 0:
            mids[instrument] += step
        if in_window and venue == 0 and preset in JUMP_AT:
            continue  # the first venue is silent while the market moves
        centre = mids[instrument] + noise
        if in_window and venue == 1:
            centre += shift
        bid, ask = centre - HALF_SPREAD, centre + HALF_SPREAD
        if instrument == 0 and venue == 1 and shift:
            if in_window:
                truth_start = truth_start or when
                shifted_quotes += 1
            elif truth_start is not None and truth_end is None:
                truth_end = when
        if in_window and preset == "depth_trap" and venue == 0:
            ask_size = 2
        if in_window and preset == "partial_fill_and_leg_risk":
            bid_size = ask_size = 20 if venue == 0 or shifted_quotes == 1 else 3
        if in_window and preset == "crossed_book_corruption" and venue == 1:
            shifted_quotes += 1
            if shifted_quotes <= 3:
                bid = ask + JUMP
        records.append(
            {
                "source_key": f"{venues[venue]}-{index:08d}",
                "instrument": instruments[instrument],
                "venue": venues[venue],
                "observed_at": when.isoformat(),
                "source_at": when.isoformat(),
                "bid_price": _price(bid),
                "bid_size": str(bid_size),
                "ask_price": _price(ask),
                "ask_size": str(ask_size),
                "currency": "USD",
                "sequence_no": index,
            }
        )

    if preset == "out_of_order_events":
        # Delivery order differs from event order; timestamps and sequence are intact.
        for low in range(0, len(records), 5):
            block = records[low : low + 5]
            rng.shuffle(block)
            records[low : low + 5] = block

    truth: tuple[GroundTruth, ...] = ()
    if window_s:
        end_of_data = start_time + timedelta(seconds=duration_seconds)
        if shift:
            start, end = truth_start or window_start, truth_end or end_of_data
        else:
            start, end = window_start, window_start + timedelta(seconds=window_s)
        kind = "opportunity" if preset in OPPORTUNITIES else "trap"
        truth = (GroundTruth(kind, instruments[0], venues[0], venues[1], start, end),)
    return SyntheticDataset(
        dataset_id=f"{preset}-seed{seed}-{digest[:8]}",
        preset=preset,
        seed=seed,
        parameters=parameters,
        raw_records=records,
        ground_truth=truth,
    )
