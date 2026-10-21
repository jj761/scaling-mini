# CHANGELOG

Every change made after the `protocol-v1` tag needs a dated entry here. Pre-freeze design changes are recorded here too.

## Pre-freeze

- 2026-10-21: Changed the build plan's warmup rule S10. It gave 2 warmup steps for (2,32). The new rule is `clamp(ceil(N_total/tps), max(10, ceil(0.01*steps)), floor(0.2*steps))` steps. See IMPLEMENTATION_PLAN W2.
- 2026-10-21: N_nonemb now includes the LayerNorm weights (2Ld + d). This replaces the 12Ld^2 approximation in the grid design. It changes D per cell by less than 1%.
- 2026-10-21: **Single machine.** The team decided to run everything on one laptop (i7-1255U). The IMPLEMENTATION_PLAN §F sharding, ASSIGNMENT.csv and git result syncing are dropped; the runner is a local process pool. Seed noise is measured on one machine, so it contains no between-machine variation; none exists in the results either.
- 2026-10-21: Fixed `lr_at`: the build plan's version did not reach `final_lr_fraction * peak` at the last step. The fix lands in C6.
