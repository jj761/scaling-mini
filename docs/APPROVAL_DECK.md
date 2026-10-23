## 1. Scaling Laws in Miniature
Project overview for approval: how should a fixed compute budget be split between model size and training data?
[Team member names] · B.Tech CSE Semester V minor project · BIT Mesra

## 2. The problem: two landmark papers disagree on how to spend compute
The allocation exponent a says how fast the best model size grows with compute: N_opt ~ C^a. Every paper value was read from the PDF, with its page and table.
- 0.73: Kaplan: model should grow much faster than data (Kaplan 2020, Eq. 6.1; Figure 14 left; Table 6 (p_N))
- 0.88: Kaplan, measured against fixed-batch compute (Kaplan 2020, Figure 14 left (legend))
- 0.50: Hoffmann (Chinchilla): grow model and data equally (Hoffmann 2022, Table 2)
- 0.518: Porian after correcting Kaplan's setup, OWT2 (Porian 2024, Table 1)

## 3. Our aim: measure that exponent ourselves, cheaply and rigorously
Objectives
Research questions
- Train small GPT models from scratch on a laptop CPU
- Fit the same scaling laws the papers fit
- Compare fairly, saying what is and is not comparable
- Make every number traceable and reproducible
- RQ1/RQ2: does loss follow a power law in model size N and in data D?
- RQ3 (main): how do the best N and D grow with compute?
- RQ4: do counting conventions change the answer?
- RQ5: does an irreducible-loss offset E matter?

## 4. Approach: six stages from code to a verified result

## 5. Key features of the project

## 6. Design: 26 cells, 89 runs with replicate seeds
Data: text8, 100,000,000 characters of Wikipedia, 27 symbols; each model reads its data once; 1024 characters per optimiser step.
- 8: model sizes, 24,736 to 2,460,320 non-embedding parameters
- 4: core compute budgets, 3e12 to 1e14 FLOPs
- 20: slice runs for RQ1 and RQ2
- 7: addendum runs, declared in writing before they ran

## 7. Rigour in practice: the pilot caught a hidden batch-size effect
- Batch size alone moved the loss 0.22 nats
- 7.3× the 2-sd seed noise
- Fixed before the freeze: 1024 characters per step, chosen by a batch study
Chart: same model and data, different characters per step (4,096, 8,192, 16,384)
- val. loss (nats/char): 1.637, 1.774, 1.996

## 8. Each budget has a best model size, and it grows with compute
Validation loss against model size at each compute budget (cell means). Each curve's minimum is that budget's best model; the minima move right as compute grows.

## 9. Main result: a = 0.596 to 0.911, above Chinchilla's 0.5 at this scale
The best model size grows faster than Chinchilla's rule here; Kaplan's same-definition value 0.88 lies inside the headline interval. The value depends on the method, so the range is the headline.
- 35: estimates of a (every method and variant), from 0.596 to 0.911
- 0.832: pre-registered surface estimate [0.636, 0.958]: consistent with Kaplan
- 0.659: IsoFLOP estimate [0.502, 0.869]: consistent with Kaplan, marginally
- 0.5: Chinchilla reference: outside the headline interval

## 10. The other research questions
Seed noise per run 1.66%; at most 0.85% for the averaged cells that the fits use.
| Question | Finding | Verdict |
| RQ1: power law in N | exponent 0.068 (no offset) | power law holds |
| RQ2: power law in D | exponent 0.143, visibly curved | not a clean power law (curvature) |
| RQ4: counting conventions | a shifts by -0.031 to -0.008 | detectable, but below the 0.1 our rule lets us interpret |
| RQ5: offset E | RMS residual 0.0183 with E, 0.0203 without | weakly identified; cannot be settled |
| Held-out test split | test/validation ratio 1.0257, correlation 0.9999 | agrees with validation |

## 11. Limitations are stated up front, with safeguards
Limitations
Safeguards
- Tiny models, characters not words, one corpus
- Wide intervals; the value depends on the method
- The fitted surface misfits the smallest budgets
- Learning rate from a fitted model (R² 0.42)
- Design frozen before the main runs
- Extra runs declared in writing before they ran
- Hostile audit withdrew one unsupported claim
- Test split opened once, after the analysis

## 12. Status: computation complete, team items remain
Delivered
Remaining (team)
- Report (PDF) and presentation deck
- Results, comparison and audit documents
- End-to-end walkthrough for the team
- Tested, reproducible code repository
- Supervisor approval and deadline
- Two members spot-check the paper values
- text8 licence line; AI-use statement; names
- Comprehension check and a rehearsal

## 13. Request: approve the scope, features and findings
For approval
The finding in one sentence
- Research question and laptop scale
- The feature set: tested model, exact FLOPs, frozen protocol, traceability, verification
- Reporting the result as a range with intervals
- The submission package
- At this small, character-level scale the best model size grows with compute with a from 0.596 to 0.911, above Chinchilla's 0.5; the pre-registered estimate is consistent with Kaplan, and we make no claim about large models.
