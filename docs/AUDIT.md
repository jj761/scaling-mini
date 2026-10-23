# Hostile audit (F3, 2026-10-23, post-freeze)

Method: read every claim in docs/REPORT.md, docs/SLIDES.md, docs/RESULTS.md, docs/COMPARISON.md, docs/SENSITIVITY.md,
docs/ADDENDUM.md section 6 and the walkthrough as a hostile panel member would, and check each against the tables in
results/tables/. A claim stays only if a table supports it. Every fix below is in the generator script, so regenerating
reproduces it. Numbers quoted here come from results/tables/step_audit.csv, leave_one_out.csv and sensitivity.csv.

## A. Findings that changed a conclusion

| # | Claim (before) | Where | What the data show | Fix |
|---|---|---|---|---|
| 1 | "Large models trained on few characters (fewer than 2500 steps) are optimisation-limited" (stated as a finding) | report abstract, 4.4 heading, discussion, conclusion; RESULTS; COMPARISON; slide 10 title, slide 12 title, limitations slide; walkthrough cover, main finding, 11.5, 11.7, 12.2, Q&A; SENSITIVITY; figure C3 caption | step_audit.csv (original grid): of the 6 cells with < 2500 steps only 2 are under-predicted by more than 2% (+3.86% at 1,850 steps, +2.72% at 1,390); the other four are -2.82%, -0.21%, -0.03%, -0.91%. The largest residuals include small models with long runs: +4.03% at 14,449 steps and +3.25% at 23,547 steps. Mean residual by budget: 1e12 -1.87%, 3e12 +2.30%, 1e13 +1.14%, 3e13 -0.40%, 1e14 -0.51%. Dropping 1e12 lowers the surface RMS residual more (1.39%) than dropping the short runs (1.50%) (sensitivity.csv). | Replaced by: "the fitted surface misfits the smallest budgets; optimisation-limited short runs are one candidate explanation, not an established finding". Report 4.4 renamed "Where the surface fails" and reports the per-budget residuals, the 2-of-6 count and the top residuals. |
| 2 | "Leaving one budget out moves the IsoFLOP estimate more than the surface estimate" | report 4.3 | leave_one_out.csv (original): surface 0.749 to 0.911 (spread 0.162); IsoFLOP 0.596 to 0.714 (spread 0.118). The claim was backwards. | Sentence now states both ranges and makes no comparison. |
| 3 | "Allocation is model-heavy at this scale" | report abstract | All point estimates exceed 0.5, but several intervals include 0.5 (range table; addendum IsoFLOP [0.440, 0.838]). | "Every point estimate exceeds 0.5, so allocation leans model-heavy at this scale, but several intervals include 0.5 …" |
| 4 | Figure C3 caption: "cells left of the dotted line are under-predicted by the Chinchilla form" | scripts/addendum_analysis.py, walkthrough | Same as #1. | Caption rewritten; figure regenerated (also: overlapping minor tick labels removed). |
| 5 | SENSITIVITY: "their surface residuals were +2.5 to +4%, consistent with optimization-limited training" | scripts/sensitivity.py | Same as #1: true for 2 of 6 cells. | Text states the two values and points to step_audit.csv. |
| 6 | ADDENDUM section 6, C4: the synthetic short-run penalty was motivated by short-run residuals | docs/ADDENDUM.md | The check is valid as a bound on that one mechanism but does not model the real (budget-organised) misfit. | Correction bullet appended below the results (declaration above the line not edited). Report 4.5 wording says it bounds one candidate mechanism only. |

## B. Wording that overstated or was imprecise

| # | Before | After |
|---|---|---|
| 7 | "a = 0.73 (0.88 against fixed-batch compute)" | "a = 0.73 against batch-adjusted compute (0.88 against fixed-batch compute)" |
| 8 | "trained once over text8" | "each trained with a single pass over its share of text8" |
| 9 | "no character is seen twice" | "no training window is used twice" (windows overlap by one target character at their boundary) |
| 10 | "7.3 times twice the seed noise" | "7.3 times the 2-sd seed noise" |
| 11 | "intervals covered the truth 94%" | "noise-bootstrap intervals covered the truth 94%" (T15 tests that interval type only) |
| 12 | IsoFLOP 0.659 [0.502, 0.869] "consistent with Kaplan" with no qualifier | marked marginal: lower edge 0.502 nearly touches 0.5 |
| 13 | LR check "-1.99% vs original" | "1.99% worse" |
| 14 | "lies between X to Y" / "exponent between X to Y" | "from X to Y", and "point estimates from X to Y" (intervals are wider) |
| 15 | Walkthrough: "surface estimate stays between 0.75 and 0.85" | "between about 0.75 and 0.85" (S4 gives 0.749) |
| 16 | Walkthrough Q&A on 1e14 | adds that with two seeds the 1e14 minimum is only weakly bracketed |

## C. Checked and kept

- R3 verdicts: recomputed from the interval edges in exponents.csv and range_table.csv with the frozen references (0.73, 0.5); all match.
- LR check: x0.5 1.3255 and x2 1.3114 vs original 1.2996; neither beats the original (addendum_lr_check.csv).
- RQ4: Δa shifts -0.008, -0.031, -0.027 with intervals excluding 0; R5 forbids interpreting differences < 0.1. Wording already "no convention effect is claimed".
- FLOP shares (24%, 33%, 2.6%) recomputed from src/scalemini/flops.py by scripts/design_facts.py.
- Paper values: all from docs/PAPER_EXTRACTION.csv (35 rows VERIFIED, second engine 0 mismatches). Hoffmann approach-3 point outside its printed interval is reported as printed with a caveat.
- Test split: opened once (docs/TEST_UNLOCKED); test/validation ratio reported, never used in fits.

## D. Known limits not fixable by wording (stated in the report)

- One corpus, one architecture, character-level, 2.5e4 to 2.5e6 parameters: candidate reasons for any difference from the papers are not identified.
- Surface intervals assume a correct model; the RMS residual (1.83%) exceeds the largest cell-mean sd (0.85%), so they are likely too narrow.
- 1e14 has one seed in the frozen grid and two with the addendum; its minimum is weakly bracketed.
- No predictions were recorded before the results (pre-registration covered the analysis, not the expected values).

## E. After the fixes

check-numbers: REPORT.md, SLIDES.md, RESULTS.md, COMPARISON.md each "0 untraced". Slides validate. F1/F2 re-run after
these fixes: see docs/REPRO.md.
