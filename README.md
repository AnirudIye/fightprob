# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

Data, market backfill and the stats-only winner model are in place, and the model has
been measured against the live Kalshi price. Video work has not started; its speed test
passed (one 28-minute fight processes in 14 to 18 minutes with the small detector). A
cross-venue research engine compares Kalshi and Polymarket quotes in simulation.

## Results so far

Share of correct winner picks at each round break, among fights still in progress. No
video is involved yet. The model stacks three predictors: a simulator (finish risk for
each remaining round, plus a decision probability from estimated scorecards), a boosted
classifier on the state of the fight, and a logistic regression. Everything is fitted on
fights before 7 October 2023 and tested on the 1,000 most recent fights that have a
pre-fight price.

| After round | Test fights | Model | Pre-fight favourite | Stat-sheet leader |
|---|---|---|---|---|
| 1 | 1,000 | 71.3% | 68.6% | 66.9% |
| 2 | 790 | 79.9% | 68.9% | 72.7% |
| 3 (five-round fights) | 80 | 83.8% | 60.0% | 78.1% |
| 4 (five-round fights) | 71 | 84.5% | 60.6% | 83.1% |

Across all 1,941 test checkpoints the model picks 75.8% correctly, against 68.1% for the
favourite and 70.4% for the stat-sheet leader; both gaps have a 95% bootstrap interval,
clustered by fight, that excludes zero. Two caveats: after round 1 the lead over the
favourite alone (+2.6 points) is not conclusive, and after rounds 3 and 4 the samples
are too small to separate the model from the stat-sheet leader.

The scorecard model on its own agrees with the majority of the three judges on 85.8% of
held-out rounds, against 77.4% for the stat-sheet leader.

Tried and dropped, because they did not help on the validation period: fighter history
profiles and position-time statistics (`--profiles` and `--positions` reproduce this).
On the hold-out that variant scores about one point higher after round 1, which is
within noise; the choice was made on validation and is not revisited on the test set.

The stat-sheet leader is whoever has landed more significant strikes so far. Reproduce
with `uv run fightprob eval model` and `uv run fightprob eval baselines`.

### Against the live market

The hard baseline is the Kalshi price at the same moment. UFC's live feed logs the
wall-clock time of every round start and end, and on finishes the Kalshi tape reacts
within about a second of that log, so each round break can be timed exactly. The market
price is the volume-weighted trade price over the 15 seconds ending at the stated
offset from the bell. Test set: the 821 round breaks of 426 test fights that have a
Kalshi market (May 2025 onwards).

| | Correct picks | Log-loss |
|---|---|---|
| Model (round statistics only) | 75.0% | 0.506 |
| Kalshi, 60 s before the bell | 76.2% | 0.487 |
| Kalshi, at the bell | 79.4% | 0.459 |
| Kalshi, 60 s after the bell | 78.9% | 0.456 |
| Equal blend of model and Kalshi (+60 s) | 77.8% | 0.463 |
| Pre-fight favourite | 67.3% | 0.624 |
| Stat-sheet leader | 70.3% | |

**The market is better than the model.** At the bell the model trails by 4.3 points
(95% interval 1.2 to 7.4, resampling fights) and by 0.047 in log-loss (0.014 to 0.079).
The model with the whole round's statistics is about level with the price from a minute
before the round ended (1.2 points behind, interval -4.4 to +2.1). Averaging the model
with the price does not improve on the price (log-loss +0.007, interval -0.011 to
+0.024), so round statistics add nothing detectable to what the market already knows.
That is the gap the video work has to close. Two caveats: the model uses the final
official statistics, which may differ slightly from what was available live, and the
samples after rounds 3 and 4 are 36 and 33 fights. Reproduce with
`uv run fightprob eval market`.

## Setup

```bash
uv sync --locked
uv run pytest
```

## Pipeline

```bash
uv run fightprob data fetch            # pinned statistics, scorecard and odds files
uv run fightprob data crawl-live       # per-round judges' scores (resumable)
uv run fightprob kalshi backfill       # public trade tape for UFC winner markets
uv run fightprob kalshi verify         # tape volume against published volume
uv run fightprob data build            # processed tables under data/processed/
uv run fightprob eval baselines        # accuracy of the baselines per checkpoint
uv run fightprob eval model            # walk-forward test of the winner model
uv run fightprob eval market           # the model against the live Kalshi price
uv run fightprob corpus list           # list full-fight uploads (ids and titles only)
uv run fightprob corpus build          # match uploads to fights, write corpus/manifest.csv
uv run fightprob video fetch-models    # pinned pose and person-detector weights
uv run fightprob video benchmark FILE  # how long one fight takes to process
```

## Data

| Source | What it provides | Access |
|---|---|---|
| ufcstats.com via [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) | Results and round-by-round statistics, 1994 onwards | Pinned commit and SHA-256 |
| UFC live-stats feed | Each judge's score per round, position-time statistics, wall-clock round times | Crawled, gzipped locally |
| [shortlikeafox/ultimate_ufc_dataset](https://github.com/shortlikeafox/ultimate_ufc_dataset) | Closing sportsbook odds, 2010 to March 2026 | Pinned commit and SHA-256 |
| [komaksym/UFC-DataLab](https://github.com/komaksym/UFC-DataLab) | Judges' total scores, 2020 to 2024 | Pinned commit and SHA-256 |
| Kalshi public API | Every trade in UFC winner markets since May 2025 | No account needed |
| YouTube channel listings | Ids, titles and durations of full-fight uploads | Metadata only |

No video, market data or third-party statistics are stored in this repository: `data/`
is git-ignored. `corpus/manifest.csv` holds video ids and fight ids only. Video is
downloaded by the user and referenced by id and timestamp.

Each fight's prior is the vig-free sportsbook probability where one exists, otherwise
the Kalshi price from a window that ends safely before the first bell. On the fights
that have both, the two agree to within 1.6 points on average.

## Dependency safety

Every dependency is checked before and after it is installed:

- `uv.lock` pins each package to a SHA-256 hash, and `uv sync --locked` refuses anything else.
- `no-build = true`: wheels only, so installing never runs a third-party setup script.
- `exclude-newer`: only versions that have been public for at least two weeks are resolved.
- `tools/audit_env.py` checks the lock (PyPI-only sources, known advisories including
  malware entries from OSV, release age, project age) and the installed environment
  (installed set matches the lock, every file matches its wheel's RECORD hash, no
  unexpected startup files, pattern scan of Python sources).
- Data files and model weights are pinned to a SHA-256, and only the model file is
  taken out of each downloaded archive.

```bash
uv run --no-project python tools/audit_env.py --venv .venv
uv audit --locked
```

These checks establish provenance and integrity. They are not a line-by-line code
review, and compiled extensions cannot be read at all.

## Cross-venue research engine

`fightprob.edge` looks for moments when the same outcome is priced differently on two
venues, and tests whether the difference survives fees, delay and limited size. It is a
simulator: it reads public market data and cannot place an order.

- **Detector.** Buys at one venue's ask and sells at the other's bid, both directions,
  and explains every comparison: the quotes used, each cost line, and the reason it was
  or was not a candidate (stale quote, time skew, crossed book, missing size, costs).
- **Simulator.** Replays quotes in event time. A candidate becomes a two-leg order that
  arrives after a delay and fills against what each venue displays then, never a later
  quote. Legs fill independently, so a shortfall leaves a residual position that is
  tracked and marked.
- **Synthetic presets.** Nine seeded scenarios with known answers (a real discrepancy,
  a stale-quote trap, a time-skew trap, thin depth, costs erasing the edge, a partial
  fill, a corrupt book, out-of-order delivery, and a clean market).
- **Real venues.** `edge snapshot` records Kalshi and Polymarket order books for fights
  listed on both. On 12 October 2026, across 13 fights and three polls, no gap survived
  fees: the best was one cent before fees and two cents short after them.
- **Evidence.** Each run writes a JSON summary, CSV candidate and fill reports and a
  self-contained HTML report, with checksums, the dataset's SHA-256, the resolved
  configuration and the code version.
- **API and dashboard.** `edge serve` starts a local REST API (documented at `/docs`)
  and a dashboard: load a preset, configure and launch a run, watch its status, filter
  candidates and open each one's calculation, and export the results. Runs are stored
  in SQLite and move through `QUEUED`, `RUNNING`, `COMPLETED` or `FAILED`.

A cross-venue pair is not riskless: the two venues settle a cancelled fight
differently. See `documentation/edge/` for the method, the data dictionary, the known
limitations and the decisions taken, and `benchmarks/edge_benchmark.md` for timings.

```bash
uv run fightprob edge run --preset brief_discrepancy --sensitivity --holdout
uv run fightprob edge snapshot --polls 60 --interval 5   # record both venues' books
uv run fightprob edge run --dataset data/edge/datasets/NAME --sensitivity
uv run fightprob edge benchmark        # engine timing at 10k and 100k quotes
uv run fightprob edge serve            # local API and dashboard at http://127.0.0.1:8000
```

Market data for the engine comes from the Kalshi and Polymarket public APIs (live order
books, no account needed). Nothing recorded from them is stored in this repository.
