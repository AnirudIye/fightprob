# Known limitations

## Simulation

- Fills are modelled from displayed quotes. Queue position, hidden liquidity, and other
  traders reacting to the same quote are not modelled.
- Both legs are assumed to arrive together after one fixed delay.
- A residual position is held and marked; it is never unwound, and no financing or
  capital cost is charged.
- Slippage is a flat number of basis points per leg, not a function of size.
- One currency per ledger. Mixed-currency pairs are rejected, never converted.
- Detection uses the top of each book. Depth is used only when filling.

## Data

- Synthetic presets are one injected situation on an otherwise calm market. They test
  correctness; they say nothing about how often real discrepancies occur.
- Ground-truth labels assume the default costs. Raise the fees and a labelled
  opportunity is correctly not flagged, which lowers recall.
- Real-venue data is polled, not streamed. Anything between two polls is unseen, and
  quotes from different polls are usually rejected for time skew.
- Order-book history cannot be downloaded from either venue. Real datasets exist only
  for the periods someone ran the recorder.

- A source's own key is taken as a record's identity across the whole dataset. Two venues
  that reuse the same key would have the second record dropped as a duplicate. Neither
  built-in source does this; a new adapter must make its keys unique.
- Synthetic labels name one venue pair. With three or more venues the same injected
  discrepancy is also visible through the other venues and is scored as a false alarm.
- `false_positive_rate` is flagged-outside-truth over all flagged observations, as the
  plan defines it. That is one minus precision, not a rate over all negatives.
- A dataset's checksum covers the `OUT_OF_ORDER` flags and the dataset id, so the same
  records delivered in another order hash differently although they replay identically.

## Kalshi and Polymarket specifically

- **A cross-venue pair is not riskless.** Both venues settle a draw or no contest at 50
  cents a side, but a cancelled fight settles 50-50 on Polymarket and at a "fair price"
  on Kalshi, and their postponement windows differ. The engine does not model this.
- Capital is tied up until the fight settles. The simulated P&L ignores that.
- Whether the owner can trade on a given venue is not checked. Polymarket's
  international venue is reported to block orders from the United States; this has not
  been verified.
- Fights are matched across venues by fighter names and date. Matches by identical full
  or family names are accepted; matches by letter overlap are left out unless
  `--allow-fuzzy` is passed. The method is stored with each mapping.
- Kalshi's quote merges a fighter's own market with the opponent's. The two can overlap
  by about a cent, so the venue configuration allows crossed books.

## API and dashboard

- Local and single-user. There is no authentication and no rate limit, so the server
  binds to 127.0.0.1 and should not be exposed to a network.
- One worker thread runs one experiment at a time.
- The dashboard has no automated browser test. Its main workflow was exercised by hand.
- Datasets recorded from venues are saved as files by `edge snapshot`; they are not yet
  loaded into the API's database, so the dashboard lists synthetic datasets only.
- The dashboard's charts are the run report embedded in the page.

## Not built

- Docker Compose, PostgreSQL, Next.js and hosted deployment (decision 0003).
- A trade-print history study for Polymarket; the earlier draft was untested.
