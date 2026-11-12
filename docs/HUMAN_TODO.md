# HUMAN_TODO: only the team can do these

Everything computational is done and reproducible. These items need a person. Each has a file to update when done.

1. **Supervisor approval and the final deadline.** Send the email in the build plan's Appendix C, then record the reply (topic approved? deadline and format?) in `docs/SUPERVISOR.md`.
2. **Independent spot-check of the paper numbers.** The agent verified all 35 rows of `docs/PAPER_EXTRACTION.csv` from the PDFs in `docs/papers/` (re-download them with the URLs in `docs/papers/MANIFEST.csv` if absent; sha256 listed). Two members, independently:
   - open the PDFs and check at least 10 values, including **every paper value on the slides** (`docs/SLIDES.md`): K5 0.73, K6 0.88, K1 0.076, K2 0.095, H1 0.50, H2 0.49, H3 0.46, P2 0.864, P6 0.518, S1;
   - write your initials and the date next to each checked row in `docs/PAPER_VERIFICATION.md`.
   
   The second agent pass is mechanical (same agent, different PDF engine), not independent.
3. **text8 licence line.** The source page (http://mattmahoney.net/dc/textdata.html, accessed 2026-10-23) states no licence or terms. It says text8 is the first 10^8 bytes of fil9, cleaned from the English Wikipedia dump of 2006-03-03. Decide what to write in `data/MANIFEST.csv` and in the report, for example after checking the terms that applied to that Wikipedia dump. The agent did not guess.
4. **AI-use disclosure.** Done: the team briefed the guide; by the team's decision the final report and slides carry no AI-use statement (the repository keeps `AI_USAGE.md`).
5. **Names on the report and slides.** Done for the final report and presentation (`docs/TEAM.json`). The older `docs/REPORT.pdf` and `docs/SLIDES.pptx` still carry placeholders.
6. **Sign PROTOCOL.md (section 7).** Note when signing that no predictions were recorded before the freeze. Any prediction written now must be dated and labelled post hoc. Do not edit the rest of PROTOCOL.md (it is frozen; corrections live in CHANGELOG.md).
7. **Rehearsal and comprehension check.** Each member answers the questions in `docs/Project_Walkthrough.pdf` chapter 21 without notes; hold one rehearsal with an outside questioner. Record both in `docs/REHEARSAL.md`.
8. **Read `docs/AUDIT.md`** (the hostile-examiner pass) and make sure you can defend every claim in the report as written.
9. **Finish the final report and presentation** (`docs/SUBMISSION_PLAN.md`, section 3): read the report once; run the iThenticate plagiarism check and attach the report; sign and date the front pages; print two copies, both sides, blue tape binding with a transparent sheet.
