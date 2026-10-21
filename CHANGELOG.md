# CHANGELOG

Every change made after the `protocol-v1` tag needs a dated entry here. Pre-freeze design changes are recorded here too.

## Pre-freeze

- 2026-10-21: Changed the build plan's warmup rule S10. It gave 2 warmup steps for (2,32). The new rule is `clamp(ceil(N_total/tps), max(10, ceil(0.01*steps)), floor(0.2*steps))` steps. See IMPLEMENTATION_PLAN W2.
- 2026-10-21: N_nonemb now includes the LayerNorm weights (2Ld + d). This replaces the 12Ld^2 approximation in the grid design. It changes D per cell by less than 1%.
- 2026-10-21: **Single machine.** The team decided to run everything on one laptop (i7-1255U). The IMPLEMENTATION_PLAN §F sharding, ASSIGNMENT.csv and git result syncing are dropped; the runner is a local process pool. Seed noise is measured on one machine, so it contains no between-machine variation; none exists in the results either.
- 2026-10-21: Fixed `lr_at`: the build plan's version did not reach `final_lr_fraction * peak` at the last step. The fix lands in C6.
- 2026-10-22: **Pilot v1 failed its gates; batch rule S11 replaced by a measured fixed batch.** Findings (docs/PILOT_REPORT.md): at 1e13/(4,80) the loss moved 0.22 nats with tokens/step alone (4096: 1.637, 8192: 1.774, 16384: 1.996), 7x the 2-sd seed noise; LR curves were jagged (LR*(N) fit R^2 = 0.09); bracketing failed at both pilot budgets; the LR optimum moved with budget; R5 failed (pooled sd 0.86%, upper bound 1.89%). Diagnosis: S11 gives only 289-3010 optimizer steps and raises the batch with D, so loss tracked optimizer steps rather than N and D. Change: one fixed tokens-per-step for every run, chosen by a batch x LR study (scripts/batch_study.py, docs/BATCH_STUDY.md) as the largest batch within one seed sd of the best batch at three cells. config batch.tps_min = tps_max = chosen value. The LR sweep, seeds and bracketing are then rerun (pilot v2). v1 pilot runs stay in results/runs for the record and are not used anywhere else.
