# Scaling Laws in Miniature

Project brief · B.Tech CSE Semester V minor project, BIT Mesra · [Team member names]

## The question

Training a language model costs compute. A fixed budget can buy a **bigger model** trained on less text or a **smaller model** trained on more text. Two landmark papers disagree on how the best split changes as the budget grows. They describe it with the exponent **a** in N_opt ~ C^a (best model size N against compute C). **Kaplan et al. (2020)** found a = 0.73 against batch-adjusted compute (0.88 against fixed-batch compute): grow the model much faster than the data. **Hoffmann et al. (2022, Chinchilla)** found a ≈ 0.5: grow both equally. **Porian et al. (2024)** and **Pearce and Song (2024)** trace much of the gap to differences in procedure and counting.

## What we do

We repeat the experiment at laptop scale and measure a ourselves. We train our own GPT-style models (8 sizes, 24,736 to 2,460,320 parameters) on the character-level text8 corpus (100,000,000 characters of Wikipedia). There are 26 combinations of compute budget (3e12 to 1e14 FLOPs) and model size, run as 89 runs with repeated seeds, plus 20 supporting runs, all on one CPU. We then fit the same scaling laws as the papers.

- **Pre-registered:** the design and decision rules were frozen in writing before the main experiment; every later change is logged.
- **Exact compute counting:** FLOPs include attention and the output head, not just the usual 6N (attention adds 33% for our smallest model).
- **Honest uncertainty:** repeated seeds and two bootstrap methods give 95% intervals; the wider one is reported.
- **Verified and traceable:** 35 paper values were checked against the PDFs (page and table); every number in our documents is traced to a result file by an automatic checker.
- **Tested and reproducible:** every component has automated tests, and a fresh copy of the code reproduces every result table exactly.

## What we found

Loss against model size at each compute budget. Each curve's minimum is the best model for that budget, and it moves to larger models as compute grows.

| Question | Result |
| How fast does the best model size grow with compute? (main) | a = 0.596 to 0.911 across all 35 estimates; pre-registered estimate 0.832 [0.636, 0.958]: consistent with Kaplan; Chinchilla's 0.5 lies outside its interval |
| Does loss follow a power law in model size / in data? | In model size, yes (exponent 0.068); in data, the curve bends |
| Do counting conventions change a? | Only by -0.031 to -0.008: too small to matter here |
| Does the result hold on unseen text? | Yes: test loss tracks validation loss (correlation 0.9999) |

## What it means

For small character-level models, the best model size grows **faster with compute than Chinchilla's rule** (every estimate is above 0.5) and is consistent with Kaplan under our pre-registered rule. The intervals are wide, the value depends on the fitting method, and the fitted formula misfits the smallest budgets. We therefore report a range and make **no claim about large models**. The project contributes a careful, fully traceable replication rather than a new method.

## Status

All experiments and analyses are complete and reproduced. Deliverables: the report, presentation slides, a detailed team walkthrough, and the code repository with tests. We request approval of the project scope and its findings.
