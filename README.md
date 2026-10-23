# scaling-mini: scaling laws in miniature

We train small GPT-style character-level language models on CPU and measure how validation loss scales with model size N, data D and compute C. The fitted exponents are compared with Kaplan et al. (2020), Hoffmann et al. (2022) and Porian et al. (2024).

The project is a B.Tech minor project (BIT Mesra). It is a scaled-down replication, not a new method.

- **Submission:** [docs/REPORT.pdf](docs/REPORT.pdf) and [docs/SLIDES.pptx](docs/SLIDES.pptx); team guide [docs/Project_Walkthrough.pdf](docs/Project_Walkthrough.pdf).
- **Results:** [docs/RESULTS.md](docs/RESULTS.md); comparison with the papers (values verified from the PDFs) in [docs/COMPARISON.md](docs/COMPARISON.md); post-freeze addendum in [docs/ADDENDUM.md](docs/ADDENDUM.md).
- **Figures:** `results/figures/`, with captions in `results/figures/captions.md`.
- **Number provenance:** every reported number is in [results/facts_sheet.md](results/facts_sheet.md) with its source table and row.
- **Frozen protocol:** [PROTOCOL.md](PROTOCOL.md) (tag `protocol-v1`). Every deviation from the build plan is in [CHANGELOG.md](CHANGELOG.md).

## Reproduce

These are Windows/PowerShell commands; on Linux or macOS use `.venv/bin/python`. The analysis reuses the committed run records, which avoids repeating the training (about 20 h on an i7-1255U).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python tasks.py setup                 # record CPU and library versions
.venv\Scripts\python tasks.py test                  # all tests (slow ones: tasks.py test -m slow)
.venv\Scripts\python tasks.py data                  # download text8, build token files
.venv\Scripts\python tasks.py analyze               # protocol analysis, tables, figures, facts (~25 min)
.venv\Scripts\python scripts\sensitivity.py         # post-hoc robustness (~8 min)
.venv\Scripts\python scripts\addendum_analysis.py   # post-freeze addendum analyses C1-C5 (~1 h)
.venv\Scripts\python scripts\design_facts.py        # design and pilot numbers as facts
.venv\Scripts\python scripts\make_results.py        # docs/RESULTS.md
.venv\Scripts\python scripts\make_comparison.py     # docs/COMPARISON.md
.venv\Scripts\python scripts\make_report.py         # docs/REPORT.pdf + REPORT.md
.venv\Scripts\python scripts\make_slides.py         # docs/SLIDES.pptx + SLIDES.md (needs Node; npm install in slides/)
.venv\Scripts\python tasks.py check-numbers docs\REPORT.md   # and SLIDES.md, RESULTS.md, COMPARISON.md: 0 untraced
```

The order matters: `analyze` rewrites results/facts.json, and the later scripts add to it. Paper PDFs are not committed. Re-download them from the URLs in `docs/papers/MANIFEST.csv` (sha256 listed), then `python scripts/verify_papers.py` re-checks every extracted value.

To rerun the experiment itself: `tasks.py calibrate`, `scripts/batch_study.py`, `scripts/pilot_v2.py`, `tasks.py design`, `tasks.py run`, `tasks.py run --grid docs/ADDENDUM_GRID.csv`, `tasks.py final-test` (needs `docs/TEST_UNLOCKED`), `tasks.py samples`.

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

text8 (100,000,000 characters, 27 symbols) is downloaded from http://mattmahoney.net/dc/text8.zip. Its sha256 is recorded in `data/MANIFEST.csv`. The source page states no licence; it describes text8 as cleaned English Wikipedia (dump of 2006-03-03). The licence line is a team decision (docs/HUMAN_TODO.md).

## Status

All computation is complete and reproduced from a fresh clone (docs/REPRO.md). Tags: `protocol-v1` (design frozen), `results-v1`, `addendum-v1`, `submission`. What only the team can do is listed in [docs/HUMAN_TODO.md](docs/HUMAN_TODO.md); the full checklist is [docs/DONE.md](docs/DONE.md).
