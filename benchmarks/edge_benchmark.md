# Engine benchmark

Synthetic `brief_discrepancy` data, default configuration, one process. Timings are
what this machine measured on this run, not a guarantee for any other.

- Machine: arm64, 15 logical cores, macOS-27.0.1-arm64-arm-64bit
- Python: 3.12.15 (CPython)
- Procedure: `fightprob edge benchmark --sizes 10000 100000`;
  wall-clock time from `time.perf_counter`, a single run per size.

| Quotes | Generate and ingest (s) | Replay and simulate (s) | Comparisons | Candidates |
|---:|---:|---:|---:|---:|
| 10,000 | 0.13 | 0.09 | 19,998 | 200 |
| 100,000 | 1.20 | 0.83 | 199,998 | 200 |
