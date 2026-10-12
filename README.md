# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

Just started: project setup, tooling and the dependency audit.

## Setup

```bash
uv sync --locked
uv run pytest
```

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
