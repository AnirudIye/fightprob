# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

Week 1 of 8 (data and market backfill) is complete except for the video speed test,
which needs one downloaded fight. A first stats-only model is in place as the starting
point for weeks 2 and 3.

## Results so far

Share of correct winner picks at each round break, among fights still in progress.
The model is a logistic regression on the pre-fight market probability and cumulative
stat differentials, trained on 4,078 fights before 7 October 2023 and tested on the
1,000 most recent fights with a pre-fight price. No video is involved yet.

| After round | Test fights | Model | Pre-fight favourite | Stat-sheet leader |
|---|---|---|---|---|
| 1 | 1,000 | 71.6% | 68.6% | 66.9% |
| 2 | 790 | 78.6% | 68.9% | 72.7% |
| 3 (five-round fights) | 80 | 75.0% | 60.0% | 78.1% |
| 4 (five-round fights) | 71 | 84.5% | 60.6% | 83.1% |

After rounds 1 and 2 the model beats both baselines with a 95% bootstrap interval that
excludes zero. After rounds 3 and 4 the samples are too small to separate it from the
stat-sheet leader, who is ahead after round 3. The stat-sheet leader is whoever has
landed more significant strikes so far.

Reproduce with `uv run fightprob eval model` and `uv run fightprob eval baselines`.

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
uv run fightprob eval model            # first model against the baselines, held-out fights
uv run fightprob corpus list           # list full-fight uploads (ids and titles only)
uv run fightprob corpus build          # match uploads to fights, write corpus/manifest.csv
uv run fightprob video fetch-models    # pinned pose and person-detector weights
uv run fightprob video benchmark FILE  # how long one fight takes to process
```

## Data

| Source | What it provides | Access |
|---|---|---|
| ufcstats.com via [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) | Results and round-by-round statistics, 1994 onwards | Pinned commit and SHA-256 |
| UFC live-stats feed | Each judge's score per round, position-time statistics | Crawled, gzipped locally |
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
