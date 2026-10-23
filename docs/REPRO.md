# Reproduction from a fresh clone (F1/F2, 2026-10-23, post-freeze)

Run after the F3 audit fixes, on commit **e2c8a97**. Script: a fresh `git clone` of the repo into an empty directory,
a new venv, then the full chain below. Same laptop (LAPTOP-UQ9FHS9A, i7-1255U, Windows 11); the training runs were
not repeated (their JSON records are committed inputs).

## Environment (new venv)

Python 3.13.5, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, matplotlib 3.11.2, pytest 9.1.1
(`pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`, plus pypdf and pypdfium2).

## Steps and results

| Step | Command | Result | Time |
|---|---|---|---|
| Setup | `python tasks.py setup` | env file written | <1 min |
| Data | `python tasks.py data` then `python tasks.py data --verify` | text8 re-downloaded; 100,000,000 bytes, 27 symbols; split 90M/5M/5M; **OK** | <1 min |
| Paper PDFs | copied (not committed); sha256 checked | all 4 match docs/papers/MANIFEST.csv | — |
| Tests (F2) | `pytest -m "slow or not slow"` | **92 passed**, 0 failed (includes slow T15) | 43 min |
| Protocol analysis | delete results/tables, figures, facts; `python tasks.py analyze` | ran | 22 min |
| Sensitivity | `python scripts/sensitivity.py` | ran | 6 min |
| Addendum analyses | `python scripts/addendum_analysis.py` | ran | 2 h 16 min |
| Facts and docs | `scripts/design_facts.py`, `make_results.py`, `make_comparison.py` | ran | <1 min |
| Number check | `python tasks.py check-numbers docs/{RESULTS,COMPARISON,REPORT,SLIDES}.md` | **0 untraced** on all four | — |

## Byte comparison with the committed files (`git diff` inside the clone)

- 23 of 24 tracked files in results/tables/: **IDENTICAL** (including exponents.csv, range_table.csv, leave_one_out.csv,
  step_audit.csv, misspec.csv, sensitivity.csv and both bootstrap draw arrays).
- results/tables/runs.csv: **DIFFERED**. The committed copy dated from the main-grid commit (0f98867) and lacked the 7
  addendum run rows; `analyze` lists every run record. This table feeds no fit (grid_cells.csv and grid_runs.csv, which
  the fits read, were identical). Fixed: the regenerated runs.csv is committed. Only one fact depended on it:
  design_runs_total (250 → 257), which no document quotes.
- results/facts.json: all 452 values identical to the regenerated ones after that fix. The file differs only in its
  `git_commit` stamp and key order, which record when and where `analyze` ran (expected).
- docs/RESULTS.md, docs/COMPARISON.md, docs/SENSITIVITY.md: **IDENTICAL**.
- Figures: PDFs differ only in embedded metadata (same byte size); not compared further.

## Note on the log

The first block of the log (07:36) came from an earlier reproduction attempt, stopped because it had cloned the
pre-audit commit; it ran for under a minute without a Python environment and produced nothing. The valid run is the
one starting with setup at 07:45 on commit e2c8a97.

## How to repeat

```
git clone <repo> scaling-mini && cd scaling-mini
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python tasks.py setup && python tasks.py data && python tasks.py data --verify
python -m pytest -m "slow or not slow"
python tasks.py analyze && python scripts/sensitivity.py && python scripts/addendum_analysis.py
python scripts/design_facts.py && python scripts/make_results.py && python scripts/make_comparison.py
git diff --stat results/tables docs/RESULTS.md docs/COMPARISON.md docs/SENSITIVITY.md
```
