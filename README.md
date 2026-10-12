# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

Just started: project setup and tooling.

## Setup

```bash
uv sync --locked
uv run pytest
```
