# Simulation methodology

Every number the engine produces is modelled. A candidate is a theoretical discrepancy
under one configuration; a fill is a row in a list. Nothing here is a trade, and a
simulated result on past or generated data says nothing certain about the future.

## Detection

For each instrument the detector keeps the latest quote from each venue. When a quote
arrives it is compared with every other venue's latest quote, in both directions: buy at
venue A's ask, sell at venue B's bid.

A pair is eligible only if all of these hold, evaluated at the arriving quote's time:

| Check | Reason code when it fails |
|---|---|
| Same currency | `CURRENCY_MISMATCH` |
| Both quotes no older than `max_quote_age_ms` | `STALE_QUOTE` |
| The two timestamps within `max_cross_venue_skew_ms` of each other | `TIME_SKEW_TOO_LARGE` |
| Buy side has an ask and a displayed size; sell side a bid and a displayed size | `MISSING_EXECUTABLE_SIDE` |
| Neither quote is a crossed book (unless `allow_crossed`) | `CROSSED_BOOK` |

A missing size means unknown, never unlimited. Every failing check is listed, not just
the first.

For an eligible pair, with Q the quantity, A the ask and B the bid:

```
Q             = min(ask size, bid size, max_quantity)
gross_pnl     = Q x (B - A)
buy_fee       = fee(buy venue,  A, Q)        sell_fee = fee(sell venue, B, Q)
buy_slippage  = Q x A x slippage_bps_per_leg / 10,000   (same for the sell leg at B)
net_pnl       = gross_pnl - buy_fee - sell_fee - buy_slippage - sell_slippage
net_edge      = net_pnl / Q
```

`fee` is `notional x bps / 10,000` unless the venue has its own schedule in
`venue_fees`. The quadratic schedule, `rate x Q x price x (1 - price)` rounded up to a
quantum, is what Kalshi and Polymarket charge on contracts priced between 0 and 1.

| Decision | Rule |
|---|---|
| `REJECTED_DATA_QUALITY` | Any eligibility check failed |
| `NO_POSITIVE_GROSS_SPREAD` | `gross_pnl <= 0` |
| `COST_ERASED_EDGE` | Gross positive, `net_edge < min_net_edge` |
| `COST_ADJUSTED_CANDIDATE` | `net_edge >= min_net_edge` |

Consecutive candidate observations of one instrument, direction and venue pair form an
episode. It ends when the pair is evaluated and no longer qualifies, or is not seen for
`episode_gap_ms`. The observations are kept; an episode is a summary of them.

## Replay and time

Quotes are replayed in the order (event time, source sequence number, quote id). Input
order does not matter and repeated records are ignored.

A candidate seen at time t becomes one two-leg order that arrives at `t + latency_ms`.
It is executed once every quote with an event time at or before the arrival has been
applied, and before any later quote is. So an order fills against what the venues
displayed when it arrived, and can never read a quote from its own future. Orders that
arrive after the last quote are executed against the final state.

At most one order is in flight per instrument, direction and venue pair.

An order may be smaller than the quantity the candidate was evaluated at, because
displayed size was already taken or a position limit is close. The net edge is then
worked out again at the smaller size, and the order is not sent if it falls below
`min_net_edge`: a fee rounded up to a cent does not shrink with the order.

## Fills

Each leg carries a limit: the price seen at the decision, loosened by half of the edge
above `min_net_edge`. A leg fills only at prices within its limit, only against a quote
that is still fresh and valid at arrival, and only up to what that quote displays.

| Policy | Behaviour | Caveat |
|---|---|---|
| `DISPLAYED_TOP_OF_BOOK` | Up to the displayed top size at the displayed top price | Optimistic; ignores queue position |
| `DEPTH_AWARE` | Walks the quote's depth levels in price order while within the limit | Only as good as the recorded depth |

Displayed size is consumed: quantity taken from a quote cannot be taken again.

The two legs fill independently. If one fills more than the other, the difference is a
residual position. It is held, never unwound, and valued at the average of the venues'
latest fresh mids. Its largest size and the time it was open are reported.

A fill is blocked or cut if it would take the position on a venue beyond
`max_inventory_abs`, and the event is recorded.

## Accounting

- `cash` changes by `-quantity x price - fee - slippage` on a buy and
  `+quantity x price - fee - slippage` on a sell.
- `net simulated P&L = cash + residual positions at their marks`.
- `gross simulated P&L = net + modelled fees + modelled slippage`.
- A ledger holds one currency; a fill in another stops the run with an error.

These identities are checked on random quote streams by property tests.

## Research rules

- Splits are chronological. The hold-out is the later part of the data; the
  configuration is fixed before either part is replayed.
- Sensitivity grids show every combination run. None is selected.
- Overlapping observations of one discrepancy are not independent; count episodes.
- Precision, recall and false-positive rate exist only on synthetic data, against the
  injected intervals, and assume the default costs.

## Real venues

`fightprob edge snapshot` polls Kalshi and Polymarket for fights listed on both. The
instrument is "fighter A wins". Its asks are what it costs to buy A. Its bids are one
dollar minus what it costs to buy the opponent, because on a two-outcome market selling
one side is the same trade as buying the other. A net above zero is therefore what a
pair of contracts, one per venue, would lock in if both venues settle the same way.
