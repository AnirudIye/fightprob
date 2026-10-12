# Data dictionary

## Raw record (what a source delivers)

| Field | Type | Notes |
|---|---|---|
| `source_key` | string, optional | The source's own id. Becomes `quote_id`. |
| `instrument`, `venue` | string | Source names; mapped to canonical ids by exact lookup when a map is given |
| `observed_at` | ISO-8601 with offset | When the quote was observed. Naive timestamps are rejected. |
| `source_at` | ISO-8601 with offset, optional | The source's own timestamp, kept separately |
| `bid_price`, `ask_price` | decimal string | Must be > 0. Binary floats are rejected. |
| `bid_size`, `ask_size` | decimal string | Must be >= 0. Absent means unknown. |
| `bid_levels`, `ask_levels` | list of `[price, size]`, optional | Depth, best price first |
| `currency` | three-letter code | |
| `sequence_no` | integer, optional | Source ordering within a timestamp |

## Quote (normalised)

`quote_id`, `dataset_id`, `instrument_id`, `venue_id`, `observed_at`, `source_at`,
`bid_price`, `bid_size`, `ask_price`, `ask_size`, `currency`, `sequence_no`,
`quality_flags`, `bid_levels`, `ask_levels`. Prices and sizes are `Decimal`; times are
UTC. Flags set at ingestion: `CROSSED_BOOK`, `MISSING_SIDE`, `OUT_OF_ORDER`. Staleness
depends on the experiment, so it is judged at detection (`STALE_QUOTE`).

## Reason codes

| Code | Raised at | Action |
|---|---|---|
| `INVALID_TIMESTAMP` | ingestion | record rejected |
| `INVALID_PRICE`, `INVALID_SIZE` | ingestion | record rejected |
| `MALFORMED_RECORD` | ingestion | record rejected (a required field is absent or mistyped) |
| `INSTRUMENT_UNMAPPED` | ingestion | record rejected |
| `DUPLICATE_RECORD` | ingestion | ignored; ingesting twice changes nothing |
| `CURRENCY_MISMATCH` | ingestion (not a currency code) and detection (pair differs) | rejected or pair excluded |
| `MISSING_EXECUTABLE_SIDE` | ingestion (no side at all) and detection | rejected or pair excluded |
| `CROSSED_BOOK` | detection | quote kept and flagged; pair excluded by default |
| `STALE_QUOTE`, `TIME_SKEW_TOO_LARGE` | detection | pair excluded |

## Dataset manifest (`manifest.json`)

`dataset_id`, `name`, `source_type` (`SYNTHETIC`, `HISTORICAL_FILE`, `APPROVED_ADAPTER`),
`created_at`, `time_start`, `time_end`, `row_count`, `rejected_count`,
`rejected_counts`, `sha256` (over the canonical quotes), `seed`, `provenance`,
`ground_truth`.

## Experiment configuration

| Parameter | Default | Meaning |
|---|---|---|
| `max_quote_age_ms` | 2000 | Older quotes are not compared or filled against |
| `max_cross_venue_skew_ms` | 500 | Largest gap between the two quotes' timestamps |
| `max_quantity` | 10 | Upper bound on one order |
| `buy_fee_bps`, `sell_fee_bps` | 2 | Fee on notional where the venue has no schedule |
| `slippage_bps_per_leg` | 1 | Modelled slippage on notional |
| `latency_ms` | 100 | Delay between decision and arrival |
| `min_net_edge` | 0.01 | Net per unit needed to be a candidate |
| `fill_policy` | `DISPLAYED_TOP_OF_BOOK` | or `DEPTH_AWARE` |
| `random_seed` | 42 | Stored with the run; the simulator itself is deterministic |
| `max_inventory_abs` | 100 | Position limit per venue and instrument |
| `episode_gap_ms` | 1000 | Absence that ends an episode |
| `allow_crossed` | false | Compare crossed quotes |
| `venue_fees` | none | Per-venue `{kind, rate, quantum}`; kind is `BPS` or `QUADRATIC` |

## Run artifacts (`data/edge/runs/<run id>/`)

| File | Contents |
|---|---|
| `summary.json` | Label, run and dataset identity, configuration, metrics with definitions, episodes, ledger events, sensitivity, hold-out |
| `candidates.csv` | Every kept observation with all calculation inputs, and what the simulator did |
| `fills.csv` | Every simulated fill |
| `report.html` | The same run for reading; self-contained |
| `checksums.json` | SHA-256 of each file above |

Observations with a positive raw spread are kept row by row. The rest are counted by
decision and reason.
