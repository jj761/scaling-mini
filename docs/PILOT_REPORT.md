# Pilot report (v2: fixed 1024 tokens/step)

Generated 2026-10-22T03:52:35+00:00 by scripts/pilot_v2.py. v1 (batch rule S11) is in docs/PILOT_REPORT_v1.md; why it was replaced is in CHANGELOG.md and docs/BATCH_STUDY.md.
Pilot runs are not used in the main fits.

## LR sweep (loss on the LR-selection slice)

| budget | size | LRs | losses | best | interior | LR* (parabola) |
|---|---|---|---|---|---|---|
| 3e+12 | (2, 32) | 6.00e-03, 1.20e-02, 2.40e-02 | 1.7279, 1.6584, 1.7152 | 1.20e-02 | True | 1.24e-02 |
| 1e+13 | (2, 32) | 7.50e-04, 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02, 2.40e-02 | 1.6636, 1.5919, 1.5955, 1.6031, 1.6395, 1.6907 | 1.50e-03 | True | 2.05e-03 |
| 3e+12 | (2, 48) | 6.00e-03, 1.20e-02, 2.40e-02 | 1.6329, 1.6259, 1.6931 | 1.20e-02 | True | 9.06e-03 |
| 1e+13 | (2, 48) | 3.00e-03, 6.00e-03, 1.20e-02, 2.40e-02 | 1.5783, 1.5311, 1.5494, 1.6309 | 6.00e-03 | True | 6.99e-03 |
| 3e+12 | (3, 64) | 3.00e-03, 6.00e-03, 1.20e-02 | 1.8599, 1.8087, 1.8617 | 6.00e-03 | True | 5.96e-03 |
| 1e+13 | (3, 64) | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02 | 1.5913, 1.5114, 1.5135, 1.5645 | 3.00e-03 | True | 4.17e-03 |
| 3e+12 | (4, 80) | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02 | 2.0968, 2.0442, 2.0500, 2.0675 | 3.00e-03 | True | 3.96e-03 |
| 1e+13 | (4, 80) | 3.00e-03, 6.00e-03, 1.20e-02 | 1.6017, 1.5814, 1.6111 | 6.00e-03 | True | 5.62e-03 |
| 1e+13 | (4, 112) | 1.50e-03, 3.00e-03, 6.00e-03, 1.20e-02 | 1.8029, 1.6671, 1.6534, 1.8127 | 6.00e-03 | True | 4.48e-03 |
| 3e+13 | (4, 112) | 1.50e-03, 3.00e-03, 6.00e-03 | 1.4798, 1.4200, 1.4559 | 3.00e-03 | True | 3.27e-03 |
| 1e+13 | (6, 128) | 1.50e-03, 3.00e-03, 6.00e-03 | 1.9884, 1.9093, 2.0813 | 3.00e-03 | True | 2.64e-03 |
| 3e+13 | (6, 128) | 1.50e-03, 3.00e-03, 6.00e-03 | 1.5523, 1.5086, 1.5195 | 3.00e-03 | True | 3.70e-03 |
| 3e+13 | (8, 160) | 7.50e-04, 1.50e-03, 3.00e-03, 6.00e-03 | 1.8547, 1.7675, 1.7019, 1.8606 | 3.00e-03 | True | 2.60e-03 |

LR model: log LR* = 3.250 -0.346 log N -0.282 log D (R^2 = 0.420, rms 0.378 in log LR, 13 cells).
Verification at 3e+13 (3, 64): model LR 3.31e-03; losses x0.5 1.4495, x1 1.4267, x2 1.4032 -> model LR not beaten beyond noise.

## beta2 (at the model LR)

- 3e+12 (2, 48): 0.99 -> 1.6246, 0.95 -> 1.6447
- 3e+12 (4, 80): 0.99 -> 2.0699, 0.95 -> 2.0370
- Keep beta2 = 0.99

## Seed noise (rule R5; fresh seeds, model LR)

| cell | val losses (fit slice) | rel. sd |
|---|---|---|
| 3e+12 (3, 64) | 1.6974, 1.8003, 1.7069 | 3.250% |
| 1e+13 (4, 80) | 1.5793, 1.5404, 1.5376 | 1.494% |
| 3e+13 (4, 112) | 1.4127, 1.4060, 1.3964 | 0.582% |

Pooled relative sd 2.092% on 6 df; chi-square 95% upper bound 4.607%. R5 (upper bound <= 1%): **FAIL**.

## Bracketing (rule R6), from the swept cells' interpolated best losses

- 3e+12: sizes N = 2.47e+04, 5.55e+04, 1.48e+05, 3.08e+05; losses 1.6582, 1.6198, 1.8087, 2.0395; vertex 4.15e+04, interior True
- 1e+13: sizes N = 2.47e+04, 5.55e+04, 1.48e+05, 3.08e+05, 6.03e+05, 1.18e+06; losses 1.5842, 1.5295, 1.5021, 1.5812, 1.6381, 1.9050; vertex 9.66e+04, interior True
- extrapolated 3e+13: N_opt 2.08e+05; at least one tested size on each side: True
- extrapolated 1e+14: N_opt 4.85e+05; at least one tested size on each side: False
- two-point a (indicative only): 0.701

## Log

- ladder extended (round 1)
- ladder extended (round 2)
- ladder extended (round 3)
