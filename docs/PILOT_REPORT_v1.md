# Pilot report

Generated 2026-10-21T20:15:56+00:00 by scripts/pilot.py from results/runs.
Pilot runs are not used in the main fits.

## Learning rates

| size | budget | ladder | val loss (LR-selection slice) | best | interior |
|---|---|---|---|---|---|
| (2, 32) | 3e+12 | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02, 2.40e-02, 4.80e-02 | 2.3242, 2.0128, 1.8666, 1.8002, 1.7480, 1.8039 | 2.40e-02 | True |
| (2, 48) | 3e+12 | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02 | 2.3512, 2.2138, 2.1161, 2.2475 | 6.00e-03 | True |
| (3, 64) | 3e+12 | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02, 2.40e-02, 4.80e-02 | 2.2433, 2.0002, 1.8567, 1.7826, 1.7733, 2.4079 | 2.40e-02 | True |
| (4, 80) | 3e+12 | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02 | 2.2101, 2.1788, 2.0027, 2.1988 | 6.00e-03 | True |
| (4, 112) | 1e+13 | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02, 2.40e-02 | 2.0136, 1.8827, 1.7558, 1.7499, 1.8101 | 1.20e-02 | True |

LR*(N) fit: log LR = -2.513 + -0.162 log N (R^2 = 0.090); predicted (6, 128): 8.39e-03, (8, 160): 7.45e-03
Size-6 verification at 1e13: predicted 1.9804, x0.5 1.9729, x2 2.2834 -> factor 1.
Final LR table: (2, 32): 2.40e-02, (2, 48): 6.00e-03, (3, 64): 2.40e-02, (4, 80): 6.00e-03, (4, 112): 1.20e-02, (6, 128): 8.39e-03, (8, 160): 7.45e-03

## beta2

- (2, 48): 0.99 -> 2.1161, 0.95 -> 2.1989
- (4, 80): 0.99 -> 2.0027, 0.95 -> 2.1216
- Keep beta2 = 0.99

## Seed noise (rule R5)

| cell | val losses | rel. sd |
|---|---|---|
| 3e+12 (3, 64) | 1.7388, 1.7282, 1.7436 | 0.4520% |
| 1e+13 (4, 80) | 1.7116, 1.7320, 1.7133 | 0.6586% |
| 3e+13 (4, 112) | 1.5675, 1.5876, 1.5482 | 1.2553% |

Pooled relative sd 0.8590% on 6 df; chi-square 95% upper bound 1.8917%. R5 (upper bound <= 1%): **FAIL - stop and ask**.
Early probe (guess LR, 3e12/(3,64)): 1.9605, 2.0082, 1.9560.

## Bracketing (rule R6)

- 3e12 (sweep best LRs, 4 sizes): N_opt nan, interior False
- 1e13 (bracket runs, 6 sizes): N_opt nan, interior False

## LR drift with budget (size 3, 3e12 optimum applied at 1e13)

middle 2.1177, x0.5 1.7908, x2 2.3751 -> optimum moved: True

## Batch-size check (1e13, (4,80))

tps_base: 8192, base: 1.7736, tps_4096: 1.6372, tps_16384: 1.9961; largest effect 0.2225 nats vs 2 sd noise 0.0305.

## Log

- ladder extended (round 1)
- ladder extended (round 2)
- ladder extended (round 3)
