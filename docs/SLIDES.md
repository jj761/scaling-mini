## 1. Scaling Laws in Miniature
How should compute be split between model size and data? A pre-registered replication on a laptop CPU
[Team member names] · B.Tech CSE Semester V minor project · BIT Mesra

## 2. Two landmark papers disagree on how to spend compute
Porian reproduce Kaplan at 0.864 and remove the gap by counting head FLOPs, fixing warmup and tuning the optimiser. All values read from the PDFs.
- 0.73: Kaplan: N_opt ~ C_min^a (Kaplan 2020, Eq. 6.1; Figure 14 left; Table 6 (p_N))
- 0.88: Kaplan, fixed-batch compute (Kaplan 2020, Figure 14 left (legend))
- 0.50: Hoffmann approach 1 (Hoffmann 2022, Table 2)
- 0.518: Porian after corrections, OWT2 (Porian 2024, Table 1)

## 3. We measure the allocation exponent ourselves, under rules fixed in advance
Research questions
What we claim, and not
- RQ1/RQ2: power laws in N and in D
- RQ3: how N_opt and D_opt grow with compute (main)
- RQ4: do counting conventions matter?
- RQ5: does an offset E matter?
- A measured exponent with intervals
- A comparison that says what is comparable
- Not a new law; not valid for large models
- No team predictions were recorded before the freeze

## 4. 26 cells, 89 runs with replicate seeds, one laptop
text8: 100,000,000 characters, 27 symbols; single pass; design frozen as protocol-v1 before the main grid.
- 8: model sizes, 24,736 to 2,460,320 non-embedding params
- 4: core budgets, 3e12 to 1e14 FLOPs
- 20: slice runs for RQ1/RQ2
- 1024: characters per optimiser step

## 5. Attention adds 33% on top of 6N for our smallest model
- Exact count = 3·(2N + 2·L·ctx·d + 2·V·d)
- (2,32): 202,752 FLOPs per character
- Attention: 24% of the exact count
- Output head: at most 2.6% (27 symbols)
Chart: share of exact training FLOPs (%) ((2,32), (2,48), (3,64), (3,80), (4,80), (4,112), (6,128), (8,160))
- weights (6N): 73.2, 80.3, 84.9, 87.5, 87.7, 90.9, 92.1, 93.6
- attention: 24.2, 17.8, 14.1, 11.6, 11.7, 8.6, 7.7, 6.2
- output head: 2.6, 1.9, 1.0, 0.8, 0.6, 0.5, 0.3, 0.2

## 6. A batch-size rule made loss track steps; the pilot caught it
- Batch alone moved loss 0.22 nats
- = 7.3× twice the seed noise
- Runs had 289–3,010 steps
- Fix: fixed 1024 chars/step, chosen by a batch × LR study
Chart: same cell, same data, different characters per step (4,096, 8,192, 16,384)
- val. loss (nats/char): 1.637, 1.774, 1.996

## 7. Short runs are noisy, so short cells get more seeds
- Seeds per cell: 6, 6, 4, 2, 2 (1e14: 1 + addendum seed)
- Per-run sd 1.66%: R5 fails for single runs
- Largest sd of a cell mean 0.85%
- 1e14 now measured: 0.51% (5 df)
Chart: per-run seed sd by budget, % (grid + addendum) (1e+12, 3e+12, 1e+13, 3e+13, 1e+14)
- pooled seed sd (%): 1.09, 2.09, 1.53, 0.79, 0.51

## 8. Each budget has an interior optimum that moves to larger models
Loss vs model size per budget (cell means); lines are IsoFLOP parabolas, verticals their minima.

## 9. Model-heavy here: a = 0.596 to 0.911 across every estimate
Headline (pre-registered): surface 0.832 [0.636, 0.958], consistent with Kaplan; IsoFLOP 0.659 [0.502, 0.869], consistent with Kaplan. R3 references 0.73 and 0.5; 0.88 is Kaplan's same-definition (fixed-batch) value.
| Data | Variant | Method | a [95%] | R3 |
| original | all cells | surface | 0.83 [0.64, 0.96] | consistent with Kaplan |
| original | all cells | isoflop | 0.66 [0.50, 0.87] | consistent with Kaplan |
| addendum | all cells | surface | 0.82 [0.63, 0.96] | consistent with Kaplan |
| addendum | all cells | isoflop | 0.63 [0.44, 0.84] | cannot distinguish |
| original | steps >= 2500 | surface | 0.77 [0.23, 0.95] | cannot distinguish |
| original | steps >= 2500 | isoflop | 0.69 [0.41, 0.98] | cannot distinguish |
| original | without 1e+13 | surface | 0.91 [0.58, 0.97] | consistent with Kaplan |
| original | without 1e+14 | surface | 0.85 [0.54, 0.97] | consistent with Kaplan |
| original | without 3e+12 | surface | 0.86 [0.54, 0.97] | consistent with Kaplan |
| original | without 3e+13 | surface | 0.77 [0.63, 0.96] | consistent with Kaplan |
| original | without 1e+13 | isoflop | 0.65 [0.62, 0.96] | consistent with Kaplan |
| original | without 1e+14 | isoflop | 0.60 [0.52, 0.93] | consistent with Kaplan |
| original | without 3e+12 | isoflop | 0.71 [0.40, 1.02] | cannot distinguish |
| original | without 3e+13 | isoflop | 0.67 [0.58, 0.95] | consistent with Kaplan |

## 10. The surface misfits small budgets; IsoFLOP depends on budgets
Mean residual -1.87% at 1e12, 2.30% at 3e12, 1.14% at 1e13; only 2 of 6 short-run cells under-predicted. Not every surface variant excludes 0.5. Not every IsoFLOP variant excludes 0.5.

## 11. Counting conventions shift a by at most 0.03: not interpretable
- Paired bootstrap: each shift's interval excludes 0 (R4)
- Rule R5: differences below 0.1 are not interpreted
- So no convention effect is claimed
- Pearce & Song: non-embedding counting matters at small scale (Pearce & Song 2024, text; Figure 1)
Chart: paired change in a vs non-embedding N, exact FLOPs (non-emb., 6N, total, exact, total, 6N)
- Δa vs headline: -0.008, -0.031, -0.027

## 12. The surface misfit exceeds the seed noise
Surface RMS residual 1.83% vs largest cell-mean sd 0.85%: surface intervals assume a correct model and are likely too narrow.

## 13. Same compute, better allocation, more real words
Single draws (temperature 0.8, seed 0): illustrative only.
Largest model at 3e13: (8,160) on few characters
Compute-optimal at 3e13: (3,80) on 10x more characters
- the history of the pold has than to beliers s repations in fore latern counts and ta macy clar re absed the crose exper consived jomber as the euch origing in the us known a project care of 
- the history of the time has that the estable is position use of larget council in th center control sequently have an encouraged tom so all sometimes indical assembly by the project cliff an

## 14. What we can and cannot claim
Supported
Not supported / limits
- a from 0.596 to 0.911 at this scale
- Surface headline consistent with Kaplan (R3)
- LR check at 1e14: no evidence the LR is off at 1e14 (one cell tested)
- Test split agrees with validation
- Anything about large models
- Any convention effect (R5)
- LR model R² 0.42; 1e14 LR extrapolated
- Surface misfits the smallest budgets; one corpus

## 15. Backup: learning-rate model and its check at 1e14
LR model (pilot v2)
Check at 1e14, (6,128)
- ln LR = 3.250 − 0.346 ln N − 0.282 ln D
- 13 swept cells, R² = 0.42
- Porian fit: LR = 3.7 N^-0.36 (R^2 = 0.997)
- original LR: 1.2996 nats
- LR x0.5: 1.3255 nats (1.99% worse)
- LR x2: 1.3114 nats (0.91% worse)
- Verdict: no evidence the LR is off at 1e14 (one cell tested)

## 16. Backup: how trustworthy are the intervals?
Correctly specified data
With a short-run penalty (synthetic)
- T15: 95% intervals covered the truth 94% of the time (200 data sets)
- Headline interval = wider of noise and case bootstrap
- κ = 0: bias +0.007, coverage 0.94
- κ = 0.03: bias +0.014, coverage 0.95
- κ = 0.06: bias +0.019, coverage 0.93
- κ = 0.09: bias +0.024, coverage 0.93

## 17. Backup: every paper value was read from the PDFs
Full sheet: docs/PAPER_EXTRACTION.csv (35 rows, second pass with a different text engine: 0 mismatches).
| Row | Quantity | Value as printed | Where |
| K5 | a (N_opt ~ C_min^a) | 0.73 | p. 5; 16; 20; Eq. 6.1; Figure 14 left; Table 6 (p_N) |
| K6 | a (N_opt ~ C^a), fixed batch | 0.88 | p. 16; Figure 14 left (legend) |
| K1 | alpha_N | 0.076 | p. 4; 20; Eq. 1.1; Table 5 |
| K2 | alpha_D | 0.095 | p. 4; 20; Eq. 1.2; Table 5 |
| H1 | a, b approach 1 | a = 0.50 (0.488, 0.502); b = 0.50 (0.501, 0.512) | p. 5; 8; Table 2 |
| H2 | a, b approach 2 (IsoFLOP) | a = 0.49 (0.462, 0.534); b = 0.51 (0.483, 0.529) | p. 6; 8; Table 2 |
| H3 | a, b approach 3 (parametric) | a = 0.46 (0.454, 0.455); b = 0.54 (0.542, 0.543) | p. 7; 8; Table 2 |
| P2 | a reproducing Kaplan | OpenWebText2 0.864 (0.82, 0.90); RefinedWeb 0.835 (0.82, 0.85) | p. 5; Table 1 |
| P6 | a with optimizer tuning (no decay) | OpenWebText2 0.518 (0.49, 0.54); RefinedWeb 0.497 (0.49, 0.50) | p. 5; Table 1 |
