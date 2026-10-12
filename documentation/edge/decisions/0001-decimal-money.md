# 0001. Decimal for prices, sizes and money

**Decision.** The engine uses `decimal.Decimal` for every price, size, fee and P&L
figure. Raw records must supply them as strings or integers; binary floats are rejected
at ingestion. JSON carries them as strings.

**Why.** Fee and P&L checks compare exact values. With floats, `0.1 + 0.2` style noise
would make "net equals gross minus costs" true only approximately, and tests would need
tolerances that can hide real errors.

**Consequence.** The older Kalshi code in `fightprob.markets` works in integer units of
1e-4 dollars and 1e-2 contracts. The venue adapter converts at the boundary. Replaying
100,000 quotes takes under a second, so the cost of `Decimal` is acceptable.
