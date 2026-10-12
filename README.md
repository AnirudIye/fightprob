# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

Week 1 of 8: market-data backfill and fight statistics.

## Setup

```bash
uv sync --locked
uv run pytest
```

## Pipeline

```bash
uv run fightprob data fetch            # pinned statistics, scorecard and odds files
uv run fightprob kalshi backfill       # public trade tape for UFC winner markets
uv run fightprob kalshi verify         # tape volume against published volume
uv run fightprob data build            # processed tables under data/processed/
```

## Data

| Source | What it provides | Access |
|---|---|---|
| ufcstats.com via [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) | Results and round-by-round statistics, 1994 onwards | Pinned commit and SHA-256 |
| [shortlikeafox/ultimate_ufc_dataset](https://github.com/shortlikeafox/ultimate_ufc_dataset) | Closing sportsbook odds, 2010 to March 2026 | Pinned commit and SHA-256 |
| [komaksym/UFC-DataLab](https://github.com/komaksym/UFC-DataLab) | Judges' total scores, 2020 to 2024 | Pinned commit and SHA-256 |
| Kalshi public API | Every trade in UFC winner markets since May 2025 | No account needed |

No market data or third-party statistics are stored in this repository: `data/` is
git-ignored.

## Dependency safety

Every dependency is checked before and after it is installed:

- `uv.lock` pins each package to a SHA-256 hash, and `uv sync --locked` refuses anything else.
- `no-build = true`: wheels only, so installing never runs a third-party setup script.
- `exclude-newer`: only versions that have been public for at least two weeks are resolved.
- `tools/audit_env.py` checks the lock (PyPI-only sources, known advisories including
  malware entries from OSV, release age, project age) and the installed environment
  (installed set matches the lock, every file matches its wheel's RECORD hash, no
  unexpected startup files, pattern scan of Python sources).

```bash
uv run --no-project python tools/audit_env.py --venv .venv
uv audit --locked
```

These checks establish provenance and integrity. They are not a line-by-line code
review, and compiled extensions cannot be read at all.
