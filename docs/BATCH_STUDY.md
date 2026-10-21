# Batch-size study (pilot v2, stage 1)

Generated 2026-10-21T23:04:41+00:00 by scripts/batch_study.py.
Validation loss on the LR-selection slice (nats/char); best LR per batch in bold.

| cell | tokens/step | LR | LR | LR | best |
|---|---|---|---|---|---|
| 3e+12 (2, 32) | 512 | 6.0e-03: **1.7383** | 1.2e-02: 1.7810 | 2.4e-02: 1.7889 | 1.7383 |
| 3e+12 (2, 32) | 1024 | 6.0e-03: 1.7279 | 1.2e-02: **1.6584** | 2.4e-02: 1.7152 | 1.6584 |
| 3e+12 (2, 32) | 2048 | 6.0e-03: 1.6952 | 1.2e-02: **1.6643** | 2.4e-02: 1.6845 | 1.6643 |
| 3e+12 (2, 32) | 4096 | 6.0e-03: 1.6667 | 1.2e-02: **1.6551** | 2.4e-02: 1.6650 | 1.6551 |
| 1e+13 (4, 80) | 512 | 3.0e-03: 1.5794 | 6.0e-03: **1.5780** | 1.2e-02: 1.5942 | 1.5780 |
| 1e+13 (4, 80) | 1024 | 3.0e-03: 1.6017 | 6.0e-03: **1.5814** | 1.2e-02: 1.6111 | 1.5814 |
| 1e+13 (4, 80) | 2048 | 3.0e-03: 1.6398 | 6.0e-03: **1.5628** | 1.2e-02: 1.5821 | 1.5628 |
| 1e+13 (4, 80) | 4096 | 3.0e-03: 1.7150 | 6.0e-03: 1.6372 | 1.2e-02: **1.5972** | 1.5972 |
| 3e+13 (4, 112) | 512 | 3.0e-03: **1.4442** | 6.0e-03: 1.4780 | 1.2e-02: 1.5164 | 1.4442 |
| 3e+13 (4, 112) | 1024 | 3.0e-03: **1.4200** | 6.0e-03: 1.4559 | 1.2e-02: 1.5118 | 1.4200 |
| 3e+13 (4, 112) | 2048 | 3.0e-03: 1.4434 | 6.0e-03: **1.4423** | 1.2e-02: 1.4501 | 1.4423 |
| 3e+13 (4, 112) | 4096 | 3.0e-03: 1.4837 | 6.0e-03: **1.4563** | 1.2e-02: 1.4599 | 1.4563 |

Primary rule: largest tokens/step whose best loss is within 0.86% (one seed sd) of the best batch at every cell. Qualifying: none.
Fallback (used when none qualifies): minimax regret, the batch with the smallest worst-case shortfall from the best batch across cells: 512: 5.03%, 1024: 1.19%, 2048: 1.57%, 4096: 2.56%.
**Chosen: 1024 tokens/step** (8 sequences of 128).

Wall time per run hardly depends on tokens/step on this CPU, so a small batch costs no extra time.
