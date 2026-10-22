# CHANGELOG

Every change made after the `protocol-v1` tag needs a dated entry here. Pre-freeze design changes are recorded here too.

## Pre-freeze

- 2026-10-21: Changed the build plan's warmup rule S10. It gave 2 warmup steps for (2,32). The new rule is `clamp(ceil(N_total/tps), max(10, ceil(0.01*steps)), floor(0.2*steps))` steps. See IMPLEMENTATION_PLAN W2.
- 2026-10-21: N_nonemb now includes the LayerNorm weights (2Ld + d). This replaces the 12Ld^2 approximation in the grid design. It changes D per cell by less than 1%.
- 2026-10-21: **Single machine.** The team decided to run everything on one laptop (i7-1255U). The IMPLEMENTATION_PLAN §F sharding, ASSIGNMENT.csv and git result syncing are dropped; the runner is a local process pool. Seed noise is measured on one machine, so it contains no between-machine variation; none exists in the results either.
- 2026-10-21: Fixed `lr_at`: the build plan's version did not reach `final_lr_fraction * peak` at the last step. The fix lands in C6.
- 2026-10-22: **Pilot v1 failed its gates; batch rule S11 replaced by a measured fixed batch.** Findings (docs/PILOT_REPORT.md): at 1e13/(4,80) the loss moved 0.22 nats with tokens/step alone (4096: 1.637, 8192: 1.774, 16384: 1.996), 7x the 2-sd seed noise; LR curves were jagged (LR*(N) fit R^2 = 0.09); bracketing failed at both pilot budgets; the LR optimum moved with budget; R5 failed (pooled sd 0.86%, upper bound 1.89%). Diagnosis: S11 gives only 289-3010 optimizer steps and raises the batch with D, so loss tracked optimizer steps rather than N and D. Change: one fixed tokens-per-step for every run, chosen by a batch x LR study (scripts/batch_study.py, docs/BATCH_STUDY.md) as the largest batch within one seed sd of the best batch at three cells. config batch.tps_min = tps_max = chosen value. The LR sweep, seeds and bracketing are then rerun (pilot v2). v1 pilot runs stay in results/runs for the record and are not used anywhere else.
- 2026-10-22: **Pilot v2 (1024 tokens/step).** LR swept per size at its two smallest budgets (13 cells, all optima interior after ladder extension); LR model log LR* = 3.250 - 0.346 log N - 0.282 log D (R^2 0.42) sets every run's LR; verified at an unswept cell (3e13, (3,64)); beta2 0.99 kept. Bracketing passed at 3e12 and 1e13 (interior vertices). Seed noise was 3.25% / 1.49% / 0.58% at 3e12 / 1e13 / 3e13: slow seeds escape the early plateau late and short runs cannot catch up (curves inspected; not loss spikes). R5 failed (pooled 2.09%, upper 4.61%).
- 2026-10-22: **Replicate seeds per grid cell** (response to R5): 6 seeds at 1e12 and 3e12, 4 at 1e13, 2 at 3e13, 1 at 1e14; slices 2 seeds. Fits use cell geometric means; noise is measured per budget from the replicates themselves (1e14 borrows 3e13's value) and the noise bootstrap uses each cell's own sd. Cost ~1.7e15 FLOPs (~30 h), within the allowance.
- 2026-10-22: **Added size (3,80)** (N_nonemb 230,960): the pilot's extrapolated 1e14 optimum (4.9e5) sat at the small edge of 1e14's sizes and (3,64) is infeasible there (needs 95.9M chars). Build plan rule: add one size at that edge before the freeze. (3,80) is feasible at 3e12-1e14 and joins the ladder at every budget.

## Post-freeze (after protocol-v1)

- 2026-10-22: Main grid complete (109/109 runs, 0 diverged, 0 reruns, all at commit 63f9139). Protocol analysis run unchanged.
- 2026-10-22: **Post-hoc sensitivity analysis added** (scripts/sensitivity.py, docs/SENSITIVITY.md), written after seeing the results because surface residuals were +2.5 to +4% at runs with fewer than 2500 steps. Exploratory only; it does not change any headline number.
- 2026-10-22: Figures: tick-label formatting only (no data or fit change).
