# Definition of done (IMPLEMENTATION_PLAN §L): status at 2026-10-23 (submission)

Legend: DONE = verified by the command or file shown. **TEAM** = needs a human (details in docs/HUMAN_TODO.md).

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | Supervisor approved the topic; deadline known | **TEAM** | docs/SUPERVISOR.md does not exist yet (HUMAN_TODO 1) |
| 2 | Environment recorded | DONE | docs/ENV_LAPTOP-UQ9FHS9A.txt (single machine, CHANGELOG 2026-10-21) |
| 3 | Corpus provenance | DONE; licence **TEAM** | data/MANIFEST.csv (url, date, sha256, MD5 matches source page); `python tasks.py data --verify` → OK. Source states no licence (HUMAN_TODO 3) |
| 4 | All tests pass, slow tests included | DONE | `pytest -m "slow or not slow"` in a fresh clone: see docs/REPRO.md |
| 5 | Calibration and tier decision | DONE | docs/CALIBRATION.md |
| 6 | Pilot: noise, bracketing, LR, batch | DONE | docs/PILOT_REPORT.md (v2), docs/PILOT_REPORT_v1.md, docs/BATCH_STUDY.md |
| 7 | Protocol frozen before the grid | DONE | tag `protocol-v1`; all 109 grid/slice records carry commit 63f9139, which descends from it |
| 7b | Team predictions dated before the grid | **NOT DONE (TEAM)** | none were recorded; stated in the report; any later prediction is post hoc |
| 7c | Protocol signed by all three members | **TEAM** | PROTOCOL.md §7 (HUMAN_TODO 6) |
| 8 | Post-freeze changes logged | DONE | CHANGELOG.md "Post-freeze" entries, each dated and labelled post-freeze |
| 9 | Tier 1 and Tier 2 complete | DONE | `python tasks.py status`: grid 89, slice 20, addendum 7 done; 0 diverged, 0 failed |
| 10 | Exponents under 4 conventions with intervals | DONE | results/tables/exponents.csv, convention_deltas.csv |
| 11 | Every number in report and slides traced | DONE | `python tasks.py check-numbers docs/REPORT.md` / `docs/SLIDES.md` / `docs/RESULTS.md` / `docs/COMPARISON.md` → 0 untraced each |
| 12 | Paper numbers checked | DONE by agent (two text engines); human spot-check **TEAM** | docs/PAPER_EXTRACTION.csv (35 VERIFIED, 0 CORRECTED, 0 NOT_FOUND); docs/PAPER_VERIFICATION.md (0 mismatches; checker columns empty, HUMAN_TODO 2) |
| 13 | Comparison wording follows the rules | DONE | docs/COMPARISON.md from scripts/make_comparison.py (R1–R6 as amended; cites paper rows by id) |
| 14 | Test set opened once | DONE | docs/TEST_UNLOCKED (single commit after the analysis); final_test.py refuses a second run |
| 15 | Reproducible | DONE | docs/REPRO.md: fresh clone, new venv, full chain, tables compared byte for byte |
| 16 | Defence gate: comprehension check plus outside rehearsal | **TEAM** | docs/Project_Walkthrough.pdf question bank; docs/REHEARSAL.md to be written (HUMAN_TODO 7) |

## Post-freeze additions (Phases A–F)

| Item | Status | Evidence |
|---|---|---|
| A. Paper numbers verified from downloaded PDFs | DONE | docs/papers/MANIFEST.csv, docs/PAPER_EXTRACTION.csv, `python scripts/verify_papers.py` → 0 failures |
| B. Addendum declared before running | DONE | docs/ADDENDUM.md committed in 8844b7f; all 7 run records carry 8844b7f; tag `addendum-v1` |
| C. Analyses C1–C5 | DONE | `python scripts/addendum_analysis.py`; results/tables/{local_exponents,leave_one_out,step_audit,misspec,range_table}.csv |
| D. Wording fixes D1–D7 | DONE | CHANGELOG 2026-10-23 |
| E. Report (8 pages + appendix on pp. 9–10) and slides (14 + 3 backup) | DONE | docs/REPORT.pdf, docs/SLIDES.pptx/.pdf; slides pass the pptx validator |
| F3. Hostile audit | DONE | docs/AUDIT.md; fixes in commit e2c8a97 |
| F4. Human-only items | listed | docs/HUMAN_TODO.md |

## Tags

`protocol-v1` (design frozen), `results-v1` (main results), `addendum-v1` (addendum runs), `submission` (this state).
