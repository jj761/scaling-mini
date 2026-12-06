# AI usage

This file records which files a coding agent (Claude Code) produced. The team reviews every module and must be able to explain it. The team writes the report. Check the department's disclosure policy [VERIFY].

| Date | Files | Produced by | Reviewed by |
|---|---|---|---|
| 2026-10-21 | docs/IMPLEMENTATION_PLAN.md | agent, from the team's build plan | |
| 2026-10-21 | config.yaml, tasks.py, src/scalemini/{config,flops,model}.py, tests/test_{config,flops,model,imports}.py | agent | |
| 2026-10-21 | src/scalemini/{data,grid,schedule}.py (partial), scripts/probe.py, tests/test_{data,grid}.py, tasks.py data/probe | agent | |
| 2026-10-21 | src/scalemini/{schedule,grid,train,fits,runner,hostinfo}.py, scripts/{calibrate,pilot}.py, tests/test_{schedule,train,fits,runner}.py | agent | |
| 2026-10-21 | src/scalemini/{analysis,plots,sample}.py, scripts/{fake_runs,final_test,check_numbers}.py, tests/test_analysis.py, tasks.py design/run/analyze/samples | agent | |
| 2026-10-22 | scripts/{batch_study,pilot_v2,sensitivity,make_results,make_comparison}.py, docs/{RESULTS,COMPARISON,SENSITIVITY,BATCH_STUDY,PILOT_REPORT,WALKTHROUGH}.md, README.md, PROTOCOL.md draft | agent | |
| 2026-10-23 | scripts/{verify_papers,addendum,addendum_analysis,design_facts,make_report,make_slides}.py, slides/build.js, docs/{PAPER_EXTRACTION.csv,PAPER_VERIFICATION.md,ADDENDUM.md,REPORT.*,SLIDES.*,HUMAN_TODO.md}, walkthrough rewrite | agent | |
| 2026-10-23 | scripts/make_approval_deck.py, slides/build.js (STEPS/FEATURES layouts), docs/APPROVAL_DECK.*, walkthrough v2, README.md rewrite | agent | |
| 2026-11-12 | scripts/{make_final_report,make_final_deck,make_report_figures}.py, slides/build_report.js, slides/build.js layouts, docs/{FINAL_REPORT,FINAL_PRESENTATION}.*, docs/{REFERENCES.csv,SUBMISSION_PLAN.md,TEAM.json}, check_numbers.py label handling | agent | |
| 2026-11-24 | scripts/make_final_report.py prose revised for plain wording; docs/FINAL_REPORT.* rebuilt (AI use already disclosed to the professor) | agent, at the team's request | |
| 2026-11-25 | scripts/make_viva_guide.py, docs/VIVA_GUIDE.pdf (viva guide for a team member) | agent | |
| 2026-11-25 | scripts/make_final_report.py second plain-wording pass (headings in sentence case, bold run-in labels removed, straight quotes, n/a for empty table cells); docs/FINAL_REPORT.* rebuilt | agent, at the team's request | |
| 2026-11-25 | scripts/make_final_report.py third plain-wording pass (Sections 1.3, 2.3, 2.4, 3.1, 4.5, 4.7, 4.11, 5.4); docs/FINAL_REPORT.* rebuilt | agent, at the team's request | |
| 2026-11-25 | scripts/make_final_report.py fourth plain-wording pass (abstract and all chapter prose in a plainer student voice; numbers, headings, tables and quotes unchanged); docs/FINAL_REPORT.* rebuilt | agent, at the team's request | |
