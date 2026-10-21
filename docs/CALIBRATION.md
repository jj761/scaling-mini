# Calibration (LAPTOP-UQ9FHS9A, 12th Gen Intel(R) Core(TM) i7-1255U)

Recorded 2026-10-21T16:44:24+00:00, 60 s per measurement, random-token batches.

| processes x threads | core grid makespan (h) | CPU-hours | longest job (h) |
|---|---|---|---|
| 1 x 10 | 3.27 | 3.27 | 0.52 |
| 2 x 5 | 2.79 | 5.57 | 0.87 |
| 5 x 2 | 2.69 | 13.29 | 2.20 |
| 10 x 1 | 6.35 | 42.40 | 6.35 |
| 12 x 1 | 13.26 | 55.53 | 13.26 |

**Chosen layout: 5 processes x 2 threads** (shortest makespan).

Throttle re-check (size 4, chosen layout): -11.4% change (within 15%, ignored).

Eval/checkpoint overhead assumed 1.10x until measured from real runs.
Compute allowance: 72 h. Cut rule (IMPLEMENTATION_PLAN F): full plan if pilot + core + slices <= 0.6 x allowance.

## Sustained throughput (added 2026-10-21, during the pilot)

The first 7 pilot runs (5 processes x 2 threads) averaged about 16 GFLOP/s aggregate (exact convention),
about 4x below the 60-second calibration bursts (~70 GFLOP/s for size 4). Evaluation overhead explains
only ~10-15%. The likely cause is sustained all-core thermal/power throttling of the 15 W i7-1255U,
which a 60 s measurement does not capture. Projections from this file are therefore optimistic by
~4x; the grid time is re-estimated from measured run wall-times (results/runs/*.json, wall_seconds).
At ~16 GFLOP/s the full plan (pilot + core + Tier 2 slices) is ~20 h, still within the 72 h allowance,
so no cut rule applies.
