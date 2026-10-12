# Cross-venue engine: architecture

The engine lives in `src/fightprob/edge/`. It compares timestamped quotes for the same
instrument on different venues, explains every comparison, and replays the data in
event time to see whether an apparent discrepancy survives costs, delay and limited
size. It is a simulator. Nothing in it can place an order.

```
synthetic.py ──┐
venues.py ─────┤ raw records (strings, as a source delivers them)
               ▼
           ingest.py        validate, normalise, flag, reject with a reason code
               ▼
           domain.Quote     Decimal prices and sizes, UTC timestamps
               ▼
   ┌───────────┴───────────┐
detect.py              simulate.py      event-time replay; calls the detector
(pair evaluation,      (two-leg orders, fills, ledger, residual positions)
 explanation, episodes)     │
   └───────────┬───────────┘
               ▼
           metrics.py       net simulated P&L, drawdown, fill rate, precision/recall
               ▼
        experiment.py       datasets, runs, sensitivity grids, hold-out, artifacts
               ▼
   report.py (HTML)   cli.py (`fightprob edge ...`)
               ▼
           store.py         SQLite: datasets, quotes, runs, candidates, fills, metrics
               ▼
           api.py           REST API, run worker, dashboard.html
```

| Module | Responsibility | Depends on |
|---|---|---|
| `domain.py` | Contracts: `Quote`, `ExperimentConfig`, `CandidateObservation`, `Fill`, enums, fee schedules | standard library only |
| `synthetic.py` | Nine seeded presets with ground-truth intervals | standard library only |
| `ingest.py` | Validation, normalisation, duplicate handling, checksum | `domain` |
| `detect.py` | Eligibility, cost arithmetic, classification, episodes | `domain` |
| `simulate.py` | Event queue, latency, fill models, ledger | `domain`, `detect` |
| `metrics.py` | Metric values and their definitions | `detect`, `simulate` |
| `experiment.py` | Dataset and run records, sensitivity, hold-out, files | all of the above |
| `venues.py` | Kalshi and Polymarket order books as raw records | `fightprob.markets` |
| `report.py`, `cli.py` | Presentation | `experiment` |
| `store.py` | SQLite tables, migrations, run lifecycle | standard library `sqlite3` |
| `api.py`, `dashboard.html` | REST endpoints, run worker, single-page dashboard | FastAPI, uvicorn |

The detector and simulator are plain functions over plain data. They import no web
framework, database or dataframe library, so they can be tested without any of them.
No calculation lives in the API or the dashboard; they validate input, move runs
through `QUEUED -> RUNNING -> COMPLETED | FAILED`, and return stored results.

## Running it

```bash
uv run fightprob edge serve        # http://127.0.0.1:8000, API docs at /docs
```

The server binds to this machine only. Data lives under `data/edge/`:
`edge.sqlite3`, and `runs/<run id>/` for artifact files. Deleting the folder resets
everything; synthetic datasets regenerate identically from their seeds. A run that was
in progress when the server stopped is marked `FAILED` with `WORKER_RESTARTED` on the
next start, and queued runs are picked up again.

## What is built and what is not

| Plan item | State |
|---|---|
| Domain contracts, reason codes, configuration | Built and tested |
| Synthetic generator, nine presets, manifest, checksum | Built and tested |
| Ingestion, validation, rejection reporting | Built and tested |
| Detector, explanations, episodes | Built and tested |
| Event-time simulator, two fill models, ledger, leg risk | Built and tested |
| Metrics, sensitivity grids, chronological hold-out | Built and tested |
| JSON, CSV and HTML run artifacts with checksums | Built and tested |
| Kalshi and Polymarket adapters (read-only) | Built; tested against recorded response shapes |
| Benchmark at 10k and 100k quotes | `benchmarks/edge_benchmark.md` |
| REST API, run lifecycle, pagination, standard errors, OpenAPI | Built and tested (`api.py`, `store.py`) |
| Dashboard: overview, datasets, new experiment, run detail, candidate explorer, methodology | Built (`dashboard.html`); checked by hand in a browser, no automated browser test |
| Docker Compose, PostgreSQL, Next.js, hosted deployment | Not planned; see decision 0003 |
