# Definition of done (IMPLEMENTATION_PLAN §L): status at 2026-10-22

Legend: DONE = verified by the command or file shown. **TEAM** = needs a human; the agent cannot do it.

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | Supervisor approved the topic; deadline known | **TEAM** | Send the build plan's Appendix C email; record the reply in docs/SUPERVISOR.md |
| 2 | Environment recorded | DONE | docs/ENV_LAPTOP-UQ9FHS9A.txt (single machine, CHANGELOG 2026-10-21) |
| 3 | Corpus provenance | DONE; licence **TEAM** | data/MANIFEST.csv (url, date, sha256, bytes); `python tasks.py data --verify` → OK. Licence column says VERIFY |
| 4 | All tests pass, slow tests included | DONE | `pytest -m "slow or not slow"`: 84 passed; T15 bootstrap coverage 0.940 |
| 5 | Calibration and tier decision | DONE | docs/CALIBRATION.md (with the note on sustained throughput) |
| 6 | Pilot: noise, bracketing, LR, batch | DONE | docs/PILOT_REPORT.md (v2), docs/PILOT_REPORT_v1.md, docs/BATCH_STUDY.md |
| 7 | Protocol frozen before the grid | DONE | tag `protocol-v1`; all 109 grid/slice records carry commit 63f9139, which descends from it |
| 7b | Team predictions dated before the grid | **NOT DONE (TEAM)** | PROTOCOL.md §5 records that none were made; any later prediction must be labelled post hoc |
| 7c | Protocol signed by all three members | **TEAM** | PROTOCOL.md §7 |
| 8 | Post-freeze changes logged | DONE | CHANGELOG.md "Post-freeze" (sensitivity analysis added; figure formatting only) |
| 9 | Tier 1 complete (and Tier 2) | DONE | `python tasks.py status`: grid done = 89, slice done = 20, 0 diverged, 0 failed |
| 10 | Exponents under 4 conventions with intervals | DONE | results/tables/exponents.csv, convention_deltas.csv |
| 11 | Every number in the report traced | DONE for docs/RESULTS.md and docs/COMPARISON.md; **TEAM** for the report | `python tasks.py check-numbers docs/RESULTS.md` → 0 untraced; the team's report must pass the same check |
| 12 | Paper numbers checked by two members | **TEAM** | docs/PAPER_EXTRACTION.csv rows still say UNVERIFIED |
| 13 | Comparison wording follows the rules | DONE (generated) | docs/COMPARISON.md, from scripts/make_comparison.py templates (R1–R6 as amended) |
| 14 | Test set opened once | DONE | docs/TEST_UNLOCKED (single commit after the analysis); results/tables/test_loss.csv; final_test.py refuses a second run |
| 15 | Reproducible | DONE | A fresh clone re-ran `tasks.py analyze` and `scripts/sensitivity.py` from the committed run records: all 10 result tables byte-identical |
| 16 | Defence gate: comprehension check plus outside rehearsal | **TEAM** | docs/WALKTHROUGH.md, IMPLEMENTATION_PLAN §J question bank |

## What the team does next, in order

1. Email the supervisor (G0); record the reply.
2. Two members independently verify each paper number in docs/PAPER_EXTRACTION.csv against the PDF (page, table or equation), then rerun `python scripts/make_comparison.py`.
3. Read docs/RESULTS.md, docs/COMPARISON.md, docs/SENSITIVITY.md and the figures; sign PROTOCOL.md §7.
4. Write the report and slides yourselves (build plan §10). Put every number through `python tasks.py check-numbers <file>`.
5. Comprehension check (docs/WALKTHROUGH.md) and one rehearsal with an outside questioner.
