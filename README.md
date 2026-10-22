# scaling-mini: scaling laws in miniature

We train small GPT-style character-level language models on CPU and measure how validation loss scales with model size N, data D and compute C. The fitted exponents are compared with Kaplan et al. (2020), Hoffmann et al. (2022) and Porian et al. (2024).

The project is a B.Tech minor project (BIT Mesra). It is a scaled-down replication, not a new method.

- **Results:** [docs/RESULTS.md](docs/RESULTS.md); comparison with the papers in [docs/COMPARISON.md](docs/COMPARISON.md).
- **Figures:** `results/figures/`, with captions in `results/figures/captions.md`.
- **Number provenance:** every reported number is in [results/facts_sheet.md](results/facts_sheet.md) with its source table and row.
- **Frozen protocol:** [PROTOCOL.md](PROTOCOL.md) (tag `protocol-v1`). Every deviation from the build plan is in [CHANGELOG.md](CHANGELOG.md).

## Reproduce

These are Windows/PowerShell commands; on Linux or macOS use `.venv/bin/python`. Analysis alone (step 4) reuses the committed run records, which avoids repeating the ~10 h of training.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python tasks.py setup            # 1. record CPU and library versions (docs/ENV_<host>.txt)
.venv\Scripts\python tasks.py test             # 2. unit tests (slow ones: tasks.py test -m slow)
.venv\Scripts\python tasks.py data             # 3. download text8, build token files, write data/MANIFEST.csv
.venv\Scripts\python tasks.py analyze          # 4. fits, bootstraps, tables, figures, facts (~25 min)
.venv\Scripts\python scripts\sensitivity.py    # 5. post-hoc robustness (~8 min)
.venv\Scripts\python scripts\make_results.py   # 6. docs/RESULTS.md
.venv\Scripts\python scripts\make_comparison.py
.venv\Scripts\python tasks.py check-numbers docs\RESULTS.md
```

To rerun the experiment from scratch, run these on top of the steps above:

| Command | What it does | Time on an i7-1255U |
|---|---|---|
| `tasks.py calibrate` | throughput by process layout | ~20 min |
| `scripts/batch_study.py` | batch-size choice | ~3 h |
| `scripts/pilot_v2.py` | LR model, noise, bracketing | ~5 h |
| `tasks.py design` | write `docs/GRID.csv` | seconds |
| `tasks.py run` | the 109 grid runs, resumable | ~9 h |
| `tasks.py final-test` | test split, once; needs `docs/TEST_UNLOCKED` | ~1 h |
| `tasks.py samples` | text samples | minutes |

## Layout

| Path | Contents |
|---|---|
| `config.yaml` | every fixed setting |
| `src/scalemini/` | the code; one paragraph per module in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) |
| `scripts/` | probe, calibration, batch study, pilot, sensitivity, test evaluation, report generators |
| `tests/` | unit tests T1–T16 and more |
| `docs/` | plans, protocol, pilot and calibration reports, paper-extraction sheet |
| `data/` | token files (rebuilt by `tasks.py data`, not committed) |
| `results/runs/` | one JSON record per training run (all committed) |
| `results/tables/` | analysis tables |
| `results/figures/` | figures |
| `results/samples/` | text samples |

## Data

text8 (100,000,000 characters, 27 symbols) is downloaded from http://mattmahoney.net/dc/text8.zip. Its sha256 is recorded in `data/MANIFEST.csv`. It is derived from English Wikipedia; the licence must still be verified.

## Status of human-only items

- [ ] Supervisor approval of the topic, and the deadline (docs/SUPERVISOR.md)
- [ ] Paper numbers checked against the PDFs by two members (docs/PAPER_EXTRACTION.csv)
- [ ] Team predictions: none were recorded before the freeze; PROTOCOL.md §5 says so
- [ ] PROTOCOL.md sign-off by all three members
- [ ] Report and slides written by the team; every number must pass `tasks.py check-numbers`
- [ ] Comprehension gate and rehearsal (docs/IMPLEMENTATION_PLAN.md §J)
