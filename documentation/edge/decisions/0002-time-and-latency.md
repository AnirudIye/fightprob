# 0002. Event time, ordering and latency

**Decision.**

- Event time is `observed_at`. Replay order is (event time, sequence number, quote id).
- An order decided at t arrives at `t + latency_ms`. It is executed after every quote
  with event time at or before the arrival and before any later one.
- Each leg has a limit price: the decision price loosened by half of the edge above
  `min_net_edge`. This applies to both fill policies.
- Residual positions are marked at the average of the venues' latest fresh mids.

**Why.** The plan's wording on latency allows two readings: fill against the state at
arrival, or wait for the next quote after arrival. The first needs no extra assumption
about when the next quote comes and is easy to test: for every fill, the venue's latest
quote at or before the fill time must show that price. Marking at a single venue's mid
made equity swing with every quote while venues disagreed, which is exactly when
positions exist.

**Consequence.** With zero latency an order fills against the quotes that produced it.
A property test checks the no-look-ahead rule on random streams.
