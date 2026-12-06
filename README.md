# Scaling Laws in Miniature

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB) ![PyTorch 2.14 (CPU)](https://img.shields.io/badge/PyTorch-2.14%20CPU-EE4C2C)
![96 tests](https://img.shields.io/badge/tests-96%20passing-2E7D32) ![Pre-registered](https://img.shields.io/badge/design-pre--registered-0E5E6F)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

**How should a fixed compute budget be split between a bigger model and more training data?**
We answer this question at laptop scale. We train small GPT-style, character-level language models on a CPU and fit
the same scaling laws as Kaplan et al. (2020) and Hoffmann et al. (2022, "Chinchilla"). We then compare the results
with those two papers and with the follow-up papers by Porian et al. (2024) and Pearce & Song (2024).

This is a B.Tech CSE Semester V minor project at BIT Mesra, built by a team of three students (names are withheld
in this public version). It was presented to the department panel and **graded A**. It is a **controlled,
pre-registered, small-scale replication**, not a new method. Every number in the report traces back to a result file, and every paper value
traces to a page in the PDF. A fresh clone reproduces the analysis byte for byte.

### At a glance

- **Result:** the compute-optimal model size grows as C^a with **a between 0.596 and 0.911** across 35 estimates
  (pre-registered estimate 0.832 [0.636, 0.958]), above Chinchilla's 0.5 at this tiny scale.
- **Built from scratch:** a GPT-style transformer, exact FLOP accounting, a resumable parallel training runner,
  scaling-law fitting (Huber + L-BFGS-B, IsoFLOP parabolas) and bootstrap inference, in about 1,900 lines of library code plus tests.
- **Run like a study:** 257 trained models on one laptop CPU, a design frozen in git before the main runs, a pilot
  that caught a batch-size artefact before it could fake a scaling law, and a hostile self-audit.
- **Checkable:** 96 automated tests, every reported number traced to a result file by a checker, every paper value
  verified against its PDF page, and a fresh-clone rebuild that reproduces the result tables byte for byte.

| Start here | |
|---|---|
| **Final project report** (department template) | [docs/FINAL_REPORT.pdf](docs/FINAL_REPORT.pdf) / [.docx](docs/FINAL_REPORT.docx) (5 chapters, 28 body pages) |
| **Final presentation** (department guidelines) | [docs/FINAL_PRESENTATION.pdf](docs/FINAL_PRESENTATION.pdf) / [.pptx](docs/FINAL_PRESENTATION.pptx) (15 slides, speaker notes) |
| Viva guide: the project from scratch | [docs/VIVA_GUIDE.pdf](docs/VIVA_GUIDE.pdf) (27 pages, worked examples, likely questions) |
| Presentation script | [docs/PRESENTATION_SCRIPT.pdf](docs/PRESENTATION_SCRIPT.pdf) (15-minute talk, slide by slide) |
| Short paper-style report | [docs/REPORT.pdf](docs/REPORT.pdf) (8 pages + appendix) |
| Presentation (panel, long) | [docs/SLIDES.pdf](docs/SLIDES.pdf) / [.pptx](docs/SLIDES.pptx) (14 slides + 3 backup) |
| Presentation (approval, short) | [docs/APPROVAL_DECK.pdf](docs/APPROVAL_DECK.pdf) / [.pptx](docs/APPROVAL_DECK.pptx) (13 slides) |
| Complete walkthrough for newcomers | [docs/Project_Walkthrough.pdf](docs/Project_Walkthrough.pdf) (65 pages, assumes no background) |
| All results | [docs/RESULTS.md](docs/RESULTS.md) |
| Comparison with the papers | [docs/COMPARISON.md](docs/COMPARISON.md) |

---

## Contents

1. [The question in plain words](#1-the-question-in-plain-words)
2. [Headline result](#2-headline-result)
3. [All research questions](#3-all-research-questions)
4. [Key features](#4-key-features)
5. [How the experiment was run](#5-how-the-experiment-was-run)
6. [How the pipeline fits together](#6-how-the-pipeline-fits-together)
7. [Repository layout](#7-repository-layout)
8. [Quick start and full reproduction](#8-quick-start-and-full-reproduction)
9. [Trust: tests, traceability, paper verification, audit](#9-trust-tests-traceability-paper-verification-audit)
10. [Limitations](#10-limitations)
11. [Timeline and git tags](#11-timeline-and-git-tags)
12. [Data, papers and licences](#12-data-papers-and-licences)
13. [Status and AI use](#13-status-and-ai-use)

---

## 1. The question in plain words

A language model's quality improves predictably as it gets **bigger** (more parameters, N), reads **more text**
(more training data, D), or uses more **compute** (C, counted in floating-point operations, FLOPs). Training costs
roughly C ≈ 6·N·D, so a fixed budget can buy a big model trained on little text or a small model trained on a lot.
For every budget there is a best split. Scaling-law papers ask how that best split changes as the budget grows:

> **N_opt ∝ C^a**: the *allocation exponent* `a` says how fast the best model size grows with compute.

| Paper | Value of `a` (read from the PDF) | Message |
|---|---|---|
| Kaplan et al. 2020 | 0.73 against batch-adjusted compute (Table 6); **0.88** against fixed-batch compute (Fig. 14) | grow the model much faster than the data |
| Hoffmann et al. 2022 | 0.50 / 0.49 / 0.46 (three methods, Table 2) | grow model and data equally |
| Porian et al. 2024 | reproduce ≈ 0.86, then reach ≈ 0.50 after fixing head FLOPs, warmup, decay and tuning (Table 1) | most of the gap is procedure |
| Pearce & Song 2024 | counting non-embedding parameters at small scale biases `a` upward | counting conventions matter |

We measure `a` ourselves with models of 24,736 to 2,460,320 non-embedding parameters on the
character-level text8 corpus (100M characters of Wikipedia, 27 symbols).

## 2. Headline result

![IsoFLOP curves](results/figures/fig3_isoflop.png)

*Validation loss against model size at each compute budget. Each curve has a minimum, the best model for that budget,
and the minimum moves to larger models as compute grows.*

| Estimate | `a` [95% interval] | Rule R3 verdict (references 0.73 and 0.5) |
|---|---|---|
| **Range over all 35 estimates** (every method and robustness variant) | **0.596 to 0.911** (interval edges 0.230 to 1.196) | all point estimates above 0.5 |
| Pre-registered headline: parametric surface frontier | **0.832 [0.636, 0.958]** | consistent with Kaplan |
| IsoFLOP minima (Hoffmann approach 2) | 0.659 [0.502, 0.869] | consistent with Kaplan (marginal) |
| IsoFLOP, grid + post-freeze addendum seeds | 0.631 [0.440, 0.838] | cannot distinguish |
| Data exponent `b` (D_opt ∝ C^b), surface | 0.213 [0.099, 0.398] | |

**Verdict.** At this small, character-level scale, the compute-optimal model size grows **faster with compute than
Chinchilla's a ≈ 0.5**. Every estimate lies from 0.596 to 0.911. The pre-registered estimate is consistent with
Kaplan, and its interval also contains Kaplan's same-definition (fixed-batch) value 0.88. The value depends on the
estimator and on which budgets are included, several intervals include 0.5, and the fitted loss surface misfits
the smallest budgets. This is therefore a measurement of this regime, **not a verdict on the papers** and nothing
about large models.

![Every estimate](results/figures/figC5_range.png)

## 3. All research questions

| Question | Finding | Verdict (pre-registered rule) |
|---|---|---|
| **RQ1** Power law in model size N (D = 15M chars) | exponent 0.068 without offset | R1: power law holds |
| **RQ2** Power law in data D (size (4,80)) | exponent 0.143 without offset, visibly curved | R1: not a clean power law (curvature) |
| **RQ3** How do N_opt and D_opt grow with C? | `a` = 0.596 to 0.911; headline 0.832 [0.636, 0.958] | consistent with Kaplan (R3) |
| **RQ4** Do counting conventions change `a`? | shifts of −0.031 to −0.008 (paired bootstrap, intervals exclude 0) | detectable but below 0.1, which rule R5 does not let us interpret |
| **RQ5** Does an offset E matter? | RMS log residual 0.0183 with E, 0.0203 without | E is weakly identified; cannot be settled |
| Held-out test split (opened once) | test/validation loss ratio 1.0257, log correlation 0.9999 | agrees with validation |

Noise: seed-to-seed sd is 1.66% per run, and at most 0.85% for the seed-averaged cells the fits use. The fitted
surface's RMS residual (1.83%) exceeds that noise, so surface intervals are probably too narrow. This is why the
headline is the range over methods. Best validation loss: 1.2996 nats/char (random guessing: ln 27 ≈ 3.296).

More figures: [loss vs N](results/figures/fig1_loss_vs_N.png), [loss vs D](results/figures/fig2_loss_vs_D.png),
[allocation](results/figures/fig4_allocation.png), [residuals](results/figures/fig5_residuals.png),
[conventions](results/figures/fig6_conventions.png), [seed noise](results/figures/fig7_seed_noise.png),
[training curves](results/figures/fig8_curves.png), [comparison with papers](results/figures/fig10_comparison.png),
[local exponents](results/figures/figC1_local_exponents.png), [leave-one-out](results/figures/figC2_leave_one_out.png),
[step audit](results/figures/figC3_step_audit.png). Captions: [captions.md](results/figures/captions.md).

## 4. Key features

- **From-scratch, tested GPT.** A pre-LayerNorm transformer in PyTorch (tied embeddings, learned positions, no biases or
  dropout) in 8 sizes. Tests cover the causal mask, exact parameter counts, bit-identical checkpoint resume,
  determinism, and attention against a hand-written version.
- **Exact compute accounting.** FLOPs per character = 3·(2N + 2·L·ctx·d + 2·V·d), which includes attention and the
  output head as well as the usual 6N. For the smallest model, attention is 24% of the exact count (+33% over 6N),
  and the head is at most 2.6%.
- **Pre-registered protocol.** The design, analysis and decision rules R1–R6 were frozen in
  [PROTOCOL.md](PROTOCOL.md) (tag `protocol-v1`) before the main runs. Every later change is dated and labelled
  post-freeze in [CHANGELOG.md](CHANGELOG.md).
- **Honest uncertainty.** Each cell is repeated with several seeds (more seeds where runs are short and noisy). Two
  bootstraps are computed (a noise bootstrap and a budget-stratified case bootstrap) and the wider interval is
  reported. Verdicts follow fixed wording rules.
- **Full traceability.** Every reported number is a key in [results/facts.json](results/facts.json), with its source
  table, row and column ([facts_sheet.md](results/facts_sheet.md)). `python tasks.py check-numbers FILE` rejects any
  number that is not traceable. The report, both decks, RESULTS and COMPARISON all report **0 untraced**.
- **Verified literature.** 35 paper values were read from the 4 arXiv PDFs, each with its page and
  table/equation/figure. A second text engine cross-checked them: 35 VERIFIED, 0 CORRECTED, 0 NOT_FOUND
  ([PAPER_EXTRACTION.csv](docs/PAPER_EXTRACTION.csv), [PAPER_VERIFICATION.md](docs/PAPER_VERIFICATION.md)).
- **Robust runner on one laptop.** Training runs in parallel worker processes with exclusive locks, checkpoints every
  10% of a run, heartbeats and divergence stops, and resumes after a crash. The main grid ran unattended with no
  failed or diverged run.
- **Declared addendum.** After the main results, 7 extra runs were declared in writing ([ADDENDUM.md](docs/ADDENDUM.md))
  and committed **before** they ran. Their results are shown beside the frozen analysis, never instead of it.
- **Hostile audit.** Every claim was checked against the tables. One unsupported claim was withdrawn and a reversed
  comparison was corrected ([AUDIT.md](docs/AUDIT.md)).
- **Reproducible.** A fresh clone with a new environment re-ran everything: all 92 tests pass, and every fit table is
  byte-identical ([REPRO.md](docs/REPRO.md)).

## 5. How the experiment was run

| Item | Setting |
|---|---|
| Corpus | text8: 90M train / 5M validation / 5M test characters, contiguous splits, vocabulary from train only |
| Model sizes (L, d) | (2,32), (2,48), (3,64), (3,80), (4,80), (4,112), (6,128), (8,160); head dim 16, context 128 |
| Compute budgets | 3·10¹², 10¹³, 3·10¹³, 10¹⁴ FLOPs (core), plus 10¹² (supplementary) |
| Cells | 26 (budget × size, data between 1M and 90M characters); each model reads its data once |
| Runs | 89 grid runs (6/6/4/2/1 seeds per cell by budget) + 20 slice runs (RQ1/RQ2) + 7 addendum runs; 257 runs in total including pilots |
| Training | AdamW (0.9, 0.99), weight decay 0.1, clip 1.0, 1,024 characters per step, warmup ≈ N tokens (floored, capped), cosine decay to 10% at each run's own last step |
| Learning rate | ln LR = 3.250 − 0.346 ln N − 0.282 ln D, fitted in the pilot (R² 0.42); checked at an unswept cell and at 10¹⁴ |
| Fits | Hoffmann-style surface L = E + A/N^α + B/D^β (Huber δ = 10⁻³ on log loss, L-BFGS-B, 60 starts), compute-optimal frontier, IsoFLOP parabolas (rule R6: vertex strictly inside the tested sizes) |
| Uncertainty | 2,000-resample noise and stratified case bootstraps; headline = wider; T15 coverage 94% on synthetic data |
| Hardware | one laptop, Intel i7-1255U, CPU only (5 processes × 2 threads); main grid about 9 hours |

**What went wrong and was fixed (before the freeze).** The build plan's batch-size rule tied the batch size to the
data size. In the first pilot, batch size alone moved the loss by 0.22 nats at one cell, 7.3× the 2-sd seed noise,
so the loss was tracking the number of optimizer steps rather than N and D. A dedicated batch × learning-rate study
fixed the batch at 1,024 characters per step. Pilot v2 then refitted the learning-rate model and found that seed
noise is large for short runs, which led to replicate seeds per cell. All of this is logged in
[CHANGELOG.md](CHANGELOG.md), [PILOT_REPORT_v1.md](docs/PILOT_REPORT_v1.md), [BATCH_STUDY.md](docs/BATCH_STUDY.md)
and [PILOT_REPORT.md](docs/PILOT_REPORT.md).

## 6. How the pipeline fits together

```mermaid
flowchart TD
    A[config.yaml + pilot LR model] -->|tasks.py design| B[docs/GRID.csv<br/>one row per run]
    B -->|tasks.py run| C[results/runs/*.json<br/>one record per training run]
    C -->|tasks.py analyze| D[results/tables/*.csv<br/>cell means, fits, bootstraps, rules]
    C -->|sensitivity.py, addendum_analysis.py| D
    D --> E[results/facts.json<br/>every number + its source]
    E -->|make_results / make_comparison / make_report / make_slides / make_approval_deck| F[docs: RESULTS, COMPARISON,<br/>REPORT, SLIDES, APPROVAL_DECK]
    P[docs/PAPER_EXTRACTION.csv<br/>verified paper values] --> F
    F -->|tasks.py check-numbers| G{0 untraced?}
```

Life of one training run: the runner locks the run, then a worker process sets its thread count before importing
PyTorch. The worker builds the model from its initialisation seed and draws a single-pass window order from its data
seed. It then trains with the per-run schedule, saving a checkpoint every 10% of the run, and evaluates on validation
characters 0–2M. Finally it writes the JSON record atomically, stamped with the git commit and the config hash.

## 7. Repository layout

```
scaling-mini/
├── config.yaml            every fixed setting (single source of truth)
├── tasks.py               command-line entry point (see below)
├── PROTOCOL.md            frozen design and decision rules R1–R6 (tag protocol-v1)
├── CHANGELOG.md           every deviation, dated; post-freeze entries labelled
├── AI_USAGE.md            what the coding agent produced
├── requirements.txt       pinned Python dependencies (torch CPU wheel)
├── src/scalemini/         the library
│   ├── config.py          load/validate config.yaml (frozen dataclasses, hash)
│   ├── flops.py           parameter and FLOP counts, three conventions
│   ├── schedule.py        tokens per step, steps, warmup, learning rate per step
│   ├── data.py            text8 preparation, splits, test-split guard, single-pass windows
│   ├── model.py           the GPT, parameter counting, weight-decay groups
│   ├── grid.py            RunSpec, feasible cells, frozen grid design
│   ├── train.py           one run: train, checkpoint/resume, heartbeat, divergence stop, record
│   ├── runner.py          parallel resumable process pool with lock files
│   ├── fits.py            surface, frontier, IsoFLOP, power laws, bootstraps (numpy/scipy only)
│   ├── analysis.py        runs → cells → fits → bootstraps → rules → tables + facts.json
│   ├── plots.py           figures 1–10
│   ├── sample.py          text generation
│   └── hostinfo.py        CPU, cores, git commit
├── scripts/               probe, calibrate, pilot, batch_study, pilot_v2 (design stages);
│                          sensitivity, addendum, addendum_analysis (analyses);
│                          verify_papers, check_numbers (checks); design_facts, make_results,
│                          make_comparison, make_report, make_slides, make_approval_deck,
│                          make_walkthrough (document generators); final_test, fake_runs
├── slides/                Node.js slide builder (pptxgenjs) fed by the make_*deck scripts
├── tests/                 15 test files, 92 tests (T1–T16 and more; one slow)
├── docs/                  report, decks, walkthrough, protocol-era plans, pilot/calibration/batch
│                          reports, paper sheet, addendum, audit, reproduction log, checklists
├── data/MANIFEST.csv      corpus URL, date, checksums (token files are rebuilt, not committed)
└── results/
    ├── runs/              one JSON record per training run (all committed)
    ├── tables/            analysis tables (CSV) and bootstrap draws
    ├── figures/           PNG + PDF figures and captions
    ├── samples/           generated text
    ├── facts.json         every reported number with its source
    └── facts_sheet.md     the same, readable
```

`tasks.py` commands:

| Command | Does |
|---|---|
| `setup` | records machine and library versions in `docs/ENV_<host>.txt` |
| `test [-m slow]` | runs the tests |
| `data [--verify]` | downloads text8, builds token files, checks checksums |
| `probe`, `calibrate` | measures training throughput |
| `design` | writes `docs/GRID.csv` from config + pilot LR model |
| `run [--grid CSV]` | runs the grid or another run list (resumable) |
| `status` | done / running / stale / diverged counts |
| `analyze` | fits, bootstraps, tables, figures, facts |
| `samples` | text samples |
| `final-test` | evaluates the test split once (needs `docs/TEST_UNLOCKED`) |
| `check-numbers FILE` | every number in FILE must trace to facts or the paper sheet |

## 8. Quick start and full reproduction

Requirements: Python 3.13 on Windows, Linux or macOS. Node.js is needed only to rebuild the slides,
and PowerPoint only for the slide PDFs. The commands are written for Windows; on Linux or macOS use
`.venv/bin/python`.

```bash
git clone <this repository> scaling-mini && cd scaling-mini
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install pypdf pypdfium2        # only for verify_papers.py
.venv\Scripts\python tasks.py setup
.venv\Scripts\python tasks.py data                          # download text8 and build token files
.venv\Scripts\python -m pytest -m "slow or not slow"        # 92 tests (~45 min with the slow one)
```

**Reproduce the analysis from the committed run records** (about 3 hours, mostly the synthetic check). The order
matters, because `analyze` rewrites `results/facts.json` and later scripts add to it:

```bash
.venv\Scripts\python tasks.py analyze                 # ~22 min
.venv\Scripts\python scripts\sensitivity.py           # ~6 min
.venv\Scripts\python scripts\addendum_analysis.py     # ~2 h 15 min
.venv\Scripts\python scripts\design_facts.py
.venv\Scripts\python scripts\make_results.py
.venv\Scripts\python scripts\make_comparison.py
.venv\Scripts\python scripts\make_report.py           # docs/REPORT.pdf + REPORT.md
.venv\Scripts\python scripts\make_slides.py --pdf     # needs: cd slides && npm install
.venv\Scripts\python scripts\make_approval_deck.py --pdf
.venv\Scripts\python scripts\make_walkthrough.py
.venv\Scripts\python tasks.py check-numbers docs\REPORT.md   # also SLIDES.md, APPROVAL_DECK.md, RESULTS.md, COMPARISON.md
git diff --stat results/tables                         # expect no changes
```

**Re-run the experiment itself** (about 20 hours of training on an i7-1255U): `tasks.py calibrate`,
`scripts/batch_study.py`, `scripts/pilot_v2.py`, `tasks.py design`, `tasks.py run`,
`tasks.py run --grid docs/ADDENDUM_GRID.csv`, `tasks.py final-test`, `tasks.py samples`.

**Paper PDFs** are not committed. Download them from the URLs in [docs/papers/MANIFEST.csv](docs/papers/MANIFEST.csv)
(sha256 listed) into `docs/papers/`, then run `python scripts/verify_papers.py` to re-check every extracted value.

## 9. Trust: tests, traceability, paper verification, audit

- **Tests** ([tests/](tests/)): T1 splits and vocabulary · T2 single-pass windows · T3 causal mask · T4 initial loss ·
  T5 overfitting one batch · T6 parameter counts · T7/T7b FLOP counts (also against PyTorch's FLOP counter) ·
  T8 schedule · T9 bit-identical resume · T10 determinism · T11 attention vs hand-written · T12–T14 fit recovery ·
  T15 bootstrap coverage · T16 grid completeness · runner kill-and-resume · analysis recovers a known law ·
  paper cross-check · no module reads the test split.
- **Traceability chain:** report number → `facts.json` key → table row → cell means → run JSON (`git_commit`,
  `config_hash`) → `docs/GRID.csv` row → tag `protocol-v1`.
- **Paper values:** every comparison cites a row id of [PAPER_EXTRACTION.csv](docs/PAPER_EXTRACTION.csv), and a row
  whose status is not VERIFIED/CORRECTED cannot be printed.
- **Audit:** [docs/AUDIT.md](docs/AUDIT.md). The claim "short runs are optimisation-limited" was withdrawn, because
  only 2 of the 6 short-run cells are under-predicted and the misfit is organised by budget. It was replaced
  everywhere by "the fitted surface misfits the smallest budgets; optimisation limits are one candidate explanation".
- **Reproduction:** [docs/REPRO.md](docs/REPRO.md).

## 10. Limitations

- Tiny scale (2.5·10⁴ to 2.5·10⁶ parameters), CPU only. One corpus, one architecture, characters instead of word
  pieces. Scale, tokenization and data are not varied, so they remain candidate reasons for any difference from the
  papers.
- The intervals on `a` are wide, and the value depends on the estimator and on which budgets are included.
- The fitted surface misfits the smallest budgets (RMS 1.83% vs 0.85% noise), so surface intervals are likely too narrow.
- Learning rates come from a fitted model (R² 0.42), and those at 10¹⁴ are extrapolated. A one-cell check at 10¹⁴
  found no evidence that the learning rate is off.
- The batch size was fixed by a fallback rule (minimax regret), because the preferred rule could not be satisfied.
- Text samples are single draws. No team predictions were recorded before the freeze.

## 11. Timeline and git tags

| Tag | Meaning |
|---|---|
| `protocol-v1` | design, settings and decision rules frozen before the main grid |
| `results-v1` | main grid complete; protocol analysis, sensitivity, figures |
| `addendum-v1` | post-freeze addendum declared (before running) and its 7 runs complete |
| `submission` | report, slides, audit, reproduction and walkthrough |

Stages: implementation plan and critique → code and tests → throughput probe and calibration → pilot v1 (failed:
batch confound) → batch study → pilot v2 → freeze → main grid (109 runs, 0 failed) → analysis → test split →
paper verification → addendum → audit → fresh-clone reproduction.

## 12. Data, papers and licences

- **text8** is downloaded by `tasks.py data` from http://mattmahoney.net/dc/text8.zip (checksums in
  [data/MANIFEST.csv](data/MANIFEST.csv)). The source page describes it as cleaned English Wikipedia (dump of
  2006-03-03) and states no licence. The licence line is a pending team decision. The corpus is not redistributed here.
- **Papers** (not redistributed; versions used):
  - Kaplan et al., *Scaling Laws for Neural Language Models*, arXiv:2001.08361v1
  - Hoffmann et al., *Training Compute-Optimal Large Language Models*, arXiv:2203.15556v1
  - Porian et al., *Resolving Discrepancies in Compute-Optimal Scaling of Language Models*, arXiv:2406.19146v4
  - Pearce & Song, *Reconciling Kaplan and Chinchilla Scaling Laws*, arXiv:2406.12907v3

## 13. Status and AI use

**Complete.** The project was presented to the department panel and graded A. All computation is complete and
reproduced; the working checklists from the project are kept in [docs/HUMAN_TODO.md](docs/HUMAN_TODO.md) and
[docs/DONE.md](docs/DONE.md).

A coding agent (Claude Code) wrote much of the code and the generated documents under the tests above. What it
produced is listed in [AI_USAGE.md](AI_USAGE.md), and every team member reviews and must be able to explain each
module.

## License

The code is released under the [MIT License](LICENSE). The text8 corpus and the four papers are not redistributed
here and keep their own terms.
