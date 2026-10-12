# 0003. Where this build departs from the written plan

The MarketEdge plan was written for a standalone, synthetic-only product. The owner
asked for it to be built into this project and said that where the plan conflicts with
the project's own rules, the project's rules win (12 October 2026).

| Plan | This build | Reason |
|---|---|---|
| No Kalshi or Polymarket connector; no real API | Read-only adapters for both public APIs | Owner's instruction; neither needs a key |
| No third-party API key | Allowed when a provider needs one, read from a git-ignored `.env` | Owner's instruction. None is needed today |
| Separate monorepo `marketedge/` | Subpackage `fightprob.edge` | "Into this project"; one toolchain |
| Pydantic models | Frozen dataclasses with explicit validation | No new dependency for the core engine |
| Commit after each phase | Nothing committed | Owner's rule: no commits unless asked |
| `docs/` | `documentation/edge/` | `docs/` is local-only in this repository |
| PostgreSQL, SQLAlchemy, Alembic | SQLite through the standard library, with numbered migrations | Zero cost, laptop only, nothing to install or run |
| Next.js and TypeScript dashboard | One HTML file with plain JavaScript, served by the API | Avoids several hundred npm packages to audit |
| Docker Compose | `uv run fightprob edge serve` | Docker is not installed; one process is enough locally |
| API on 0.0.0.0 | API on 127.0.0.1 | No authentication, so it stays on this machine |
| 400 for invalid input | 400, replacing the framework's default 422 | As the plan specifies |
| Hosted deployment with managed database | Local only | Zero cost |
| Fees in basis points only | Basis points, or a per-venue quadratic schedule | Prediction markets charge `rate x p x (1 - p)` |
| Decisions `SIMULATOR_NOT_FILLED`, `PARTIAL_FILL` on the candidate | Kept on the order (`OrderStatus`) | A detection decision should not change after the fact |
| Reason codes as listed | One added: `MALFORMED_RECORD` | A missing field is none of the listed reasons |

Unchanged from the plan: no order placement of any kind, no look-ahead, deterministic
results, every output labelled as simulated.
