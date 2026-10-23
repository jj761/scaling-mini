# Abstract

How should a fixed compute budget be split between model size and training data? Kaplan et al. (2020) reported that compute-optimal model size grows as N_opt ~ C^a with a = 0.73 against batch-adjusted compute (0.88 against fixed-batch compute); Hoffmann et al. (2022) reported a ≈ 0.5. We repeat the experiment at laptop-CPU scale: GPT-style character-level models with 24,736 to 2,460,320 non-embedding parameters, each trained with a single pass over its share of text8, in 26 compute-budget × model-size cells (89 runs with replicate seeds) plus 20 slice runs, under a protocol frozen before the main experiment. Across every estimator and robustness variant, a ranges from 0.596 to 0.911; the pre-registered headline (parametric surface) is 0.832 [0.636, 0.958] and the IsoFLOP estimate is 0.659 [0.502, 0.869] (95% intervals). Every point estimate exceeds 0.5, so allocation leans model-heavy at this scale, but several intervals include 0.5, the estimate depends on the estimator and on which budgets are included, and the fitted surface misfits the smallest budgets.

# 1. Introduction

Scaling laws describe how the loss of a language model falls with model size N, training data D and compute C. Their practical value is the allocation question: for a fixed C, how large should the model be? Two influential studies disagree, and later work attributes most of the disagreement to experimental choices: how parameters and FLOPs are counted, warmup length, and per-size optimiser tuning.

We ask the same question at a scale a laptop CPU can afford, with careful accounting and an explicit uncertainty analysis. The contribution is a controlled, pre-registered small-scale replication, not a new method. Our research questions: RQ1/RQ2, does loss follow a power law in N (in D)? RQ3, how do N_opt and D_opt scale with C? RQ4, do counting conventions change the answer? RQ5, does an irreducible offset matter?

# 2. Related work

**Kaplan et al. (2020)** fit L(N) and L(D) power laws (0.076 (Kaplan 2020, p. 4; 20, Eq. 1.1; Table 5); 0.095 (Kaplan 2020, p. 4; 20, Eq. 1.2; Table 5)) and report the compute-optimal allocation against batch-adjusted compute C_min (0.73 (Kaplan 2020, p. 5; 16; 20, Eq. 6.1; Figure 14 left; Table 6 (p_N))); the same optimal-size points fit against ordinary fixed-batch compute give 0.88 (Kaplan 2020, p. 16, Figure 14 left (legend)). They count non-embedding parameters, and their forward compute is C_forward = 2N + 2 n_layer n_ctx d_model (Kaplan 2020, p. 6; 7, Eq. 2.2; Table 1).

**Hoffmann et al. (2022)** estimate the allocation three ways: training-curve minima (a = 0.50 (0.488, 0.502); b = 0.50 (0.501, 0.512) (Hoffmann 2022, p. 5; 8, Table 2)), IsoFLOP profiles (a = 0.49 (0.462, 0.534); b = 0.51 (0.483, 0.529) (Hoffmann 2022, p. 6; 8, Table 2)) and a parametric loss surface L = E + A/N^α + B/D^β (a = 0.46 (0.454, 0.455); b = 0.54 (0.542, 0.543) (Hoffmann 2022, p. 7; 8, Table 2); constants E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28 (Hoffmann 2022, p. 25, Eq. 10)), fitted with a Huber loss (Huber delta = 10^-3 on log loss; L-BFGS from a grid of initialisations (Hoffmann 2022, p. 6; 25, Eq. 11)). They count embedding parameters and FLOPs (all training FLOPs including embeddings; embeddings counted in total parameters; ratio to 6ND between 0.99 and 1.10 (Hoffmann 2022, p. 27; 28, Table A4)).

**Porian et al. (2024)** reproduce Kaplan's procedure (OpenWebText2 0.864 (0.82, 0.90); RefinedWeb 0.835 (0.82, 0.85) (Porian 2024, p. 5, Table 1)) and remove the gap step by step: counting last-layer FLOPs (OpenWebText2 0.699 (0.66, 0.72); RefinedWeb 0.706 (0.69, 0.72) (Porian 2024, p. 5, Table 1)), correcting warmup (OpenWebText2 0.603 (0.57, 0.63); RefinedWeb 0.602 (0.59, 0.62) (Porian 2024, p. 5, Table 1)), cosine decay (OpenWebText2 0.574 (0.54, 0.61); RefinedWeb 0.571 (0.56, 0.59) (Porian 2024, p. 5, Table 1)) and optimiser tuning (OpenWebText2 0.518 (0.49, 0.54); RefinedWeb 0.497 (0.49, 0.50) (Porian 2024, p. 5, Table 1)). **Pearce and Song (2024)** attribute much of the gap to counting non-embedding parameters at small scale (much of the Kaplan-Chinchilla discrepancy comes from counting non-embedding rather than total parameters, at small scale (Pearce & Song 2024, p. 1, text; Figure 1)) and recommend total parameters and compute (use total parameters and total compute, and an offset in the compute-loss relationship (Pearce & Song 2024, p. 1; 2, text (bullet list))).

# 3. Method

## 3.1 Data and model

text8: 100,000,000 characters of cleaned English Wikipedia, 27 symbols, split contiguously into 90,000,000 training, 5,000,000 validation and 5,000,000 test characters. Every run makes a single pass over its training windows (no training window is used twice). The model is a pre-LayerNorm GPT with learned positions, tied embeddings, head dimension 16, context 128, no biases or dropout, in 8 sizes from 24,736 to 2,460,320 non-embedding parameters.

## 3.2 Exact FLOP accounting

Training FLOPs per character = 3·(2N_nonemb + 2·L·ctx·d + 2·V·d): weight matrices, causal attention and the output head, times 3 for forward plus backward. For the smallest model this is 202,752; attention is 24% of the exact count and adds 33% on top of 6N, while the output head is 2.6%. Budgets: 3·10^12, 10^13, 3·10^13, 10^14 (core) and 10^12 (supplementary) FLOPs; each cell's data D = C / FLOPs per character, kept within 1M to 90M characters.

## 3.3 Training

AdamW (β = 0.9, 0.99), weight decay 0.1 on block matrices, gradient clipping 1.0, a fixed 1024 characters per optimiser step, linear warmup over about N_total characters (capped at 20% of steps, with a floor) and a cosine decay to 10% of the peak learning rate at each run's own last step. The peak learning rate is ln LR = 3.250 − 0.346·ln N − 0.282·ln D, fitted to sweeps at 13 cells (R² = 0.42).

## 3.4 Pilot studies

The build plan tied batch size to data size. In the first pilot this made runs take only 289 to 3,010 optimiser steps, and at one cell the batch size alone moved the loss by 0.22 nats, 7.3 times the 2-sd seed noise (1.637, 1.774 and 1.996 nats at 4,096, 8,192 and 16,384 characters per step). The loss was tracking optimiser steps, not N and D. This artefact was caught before the main experiment. A batch-size × learning-rate study then chose 1024 characters per step by minimax regret (worst-case shortfall 1.19%). A second pilot fitted the learning-rate model and measured seed noise of 2.09% per run (95% upper bound 4.61%), largest for short runs. In response each cell was repeated with several seeds, and one model size was added so that the largest budget brackets its optimum.

## 3.5 Main grid, protocol and analysis

26 cells were trained with 6, 4, 2 and 1 seeds at 10^12/3·10^12, 10^13, 3·10^13 and 10^14 FLOPs (89 runs), plus 20 slice runs, after the design and decision rules were frozen (git tag protocol-v1). The team did not record predictions before the freeze. Each cell's loss is the geometric mean over its seeds. We fit Hoffmann's parametric surface (Huber δ = 10^−3 on log loss, 60 random starts) and take its compute-optimal frontier, and fit IsoFLOP parabolas whose minimum counts only if it lies inside the tested sizes. Intervals are the wider of a noise bootstrap (each cell perturbed at its measured noise, never below the surface misfit) and a budget-stratified case bootstrap. On correctly specified synthetic data the noise-bootstrap intervals covered the truth 94% of the time. Verdicts use pre-registered rules: R3 says a value is 'consistent with' a paper when only that paper's reference lies inside the interval, 'cannot distinguish' when both do, and 'between the two' or 'outside both' otherwise; R5 forbids interpreting exponent differences below 0.1 when seed noise exceeds 1%.

## 3.6 Post-freeze addendum

After the main results we declared, and then ran, a second seed for every 10^14 cell (so its noise is measured rather than borrowed) and a learning-rate check at one 10^14 cell (half and double the model's rate). The original analysis is reported unchanged; addendum results are shown beside it.

# 4. Results

## 4.1 Noise

Per-run seed noise pooled over the original grid is 1.66% (95% upper bound 2.01%, 63 degrees of freedom), so R5 fails for single runs; averaging seeds brings the largest sd of a cell mean to 0.85%. Noise shrinks with budget (longer runs). With the addendum's second seeds, the 10^14 seed sd is measured: 0.51% with 5 degrees of freedom.

![fig3_isoflop](../results/figures/fig3_isoflop.png)

*Figure 1. Final validation loss (geometric mean over seeds) against non-embedding parameters at each budget, with IsoFLOP parabolas; vertical lines mark minima inside the tested range (original grid).*

## 4.2 Compute-optimal allocation (RQ3)

Pre-registered headline (original grid): surface-frontier a = 0.832 [0.636, 0.958], R3: **consistent with Kaplan**; IsoFLOP a = 0.659 [0.502, 0.869], R3: **consistent with Kaplan** (marginal: its lower edge 0.502 nearly touches 0.5); b = 0.213 [0.099, 0.398] (surface). With the addendum's second 10^14 seeds, the surface gives 0.816 [0.632, 0.959] (consistent with Kaplan) and IsoFLOP 0.631 [0.440, 0.838] (**cannot distinguish**). Across all estimators, leave-one-budget-out and step-count variants, for the original grid and grid + addendum (Table 1), a ranges from 0.596 to 0.911, with intervals from 0.230 to 1.196.

| Data | Variant | Method | a | 95% interval | R3 (refs 0.73, 0.5) | 0.88 inside? |
|---|---|---|---|---|---|---|
| original | all cells | surface | 0.832 | [0.636, 0.958] | consistent with Kaplan | yes |
| original | all cells | isoflop | 0.659 | [0.502, 0.869] | consistent with Kaplan | no |
| original | all cells | isoflop_local | 0.772 | [0.428, 1.098] | cannot distinguish | yes |
| original | without 3e+12 | surface | 0.860 | [0.537, 0.970] | consistent with Kaplan | yes |
| original | without 3e+12 | isoflop | 0.714 | [0.404, 1.017] | cannot distinguish | yes |
| original | without 3e+12 | isoflop_local | 0.836 | [0.339, 1.196] | cannot distinguish | yes |
| original | without 1e+13 | surface | 0.911 | [0.582, 0.970] | consistent with Kaplan | yes |
| original | without 1e+13 | isoflop | 0.654 | [0.625, 0.958] | consistent with Kaplan | yes |
| original | without 1e+13 | isoflop_local | 0.778 | [0.604, 0.955] | consistent with Kaplan | yes |
| original | without 3e+13 | surface | 0.772 | [0.626, 0.962] | consistent with Kaplan | yes |
| original | without 3e+13 | isoflop | 0.669 | [0.584, 0.950] | consistent with Kaplan | yes |
| original | without 3e+13 | isoflop_local | 0.807 | [0.512, 0.944] | consistent with Kaplan | yes |
| original | without 1e+14 | surface | 0.854 | [0.543, 0.972] | consistent with Kaplan | yes |
| original | without 1e+14 | isoflop | 0.596 | [0.519, 0.931] | consistent with Kaplan | yes |
| original | without 1e+14 | isoflop_local | 0.609 | [0.410, 1.064] | cannot distinguish | yes |
| original | without 1e+12 | surface | 0.749 | [0.638, 0.956] | consistent with Kaplan | yes |
| original | steps >= 2500 | surface | 0.771 | [0.230, 0.952] | cannot distinguish | yes |
| original | steps >= 2500 | isoflop | 0.690 | [0.412, 0.983] | cannot distinguish | yes |
| original | steps >= 2500 | isoflop_local | 0.772 | [0.526, 0.957] | consistent with Kaplan | yes |
| addendum | all cells | surface | 0.816 | [0.632, 0.959] | consistent with Kaplan | yes |
| addendum | all cells | isoflop | 0.631 | [0.440, 0.838] | cannot distinguish | no |
| addendum | all cells | isoflop_local | 0.609 | [0.420, 1.085] | cannot distinguish | yes |
| addendum | without 3e+12 | surface | 0.863 | [0.520, 0.967] | consistent with Kaplan | yes |
| addendum | without 3e+12 | isoflop | 0.665 | [0.346, 0.921] | cannot distinguish | yes |
| addendum | without 1e+13 | surface | 0.902 | [0.585, 0.968] | consistent with Kaplan | yes |
| addendum | without 1e+13 | isoflop | 0.626 | [0.623, 0.957] | consistent with Kaplan | yes |
| addendum | without 3e+13 | surface | 0.761 | [0.628, 0.962] | consistent with Kaplan | yes |
| addendum | without 3e+13 | isoflop | 0.635 | [0.565, 0.935] | consistent with Kaplan | yes |
| addendum | without 1e+14 | surface | 0.854 | [0.543, 0.972] | consistent with Kaplan | yes |
| addendum | without 1e+14 | isoflop | 0.596 | [0.519, 0.931] | consistent with Kaplan | yes |
| addendum | without 1e+14 | isoflop_local | 0.609 | [0.410, 1.064] | cannot distinguish | yes |
| addendum | without 1e+12 | surface | 0.760 | [0.631, 0.948] | consistent with Kaplan | yes |
| addendum | steps >= 2500 | surface | 0.757 | [0.258, 0.946] | cannot distinguish | yes |
| addendum | steps >= 2500 | isoflop | 0.642 | [0.359, 0.899] | cannot distinguish | yes |
| addendum | steps >= 2500 | isoflop_local | 0.609 | [0.505, 0.949] | consistent with Kaplan | yes |

Table 1. Every estimate of a. 'original, all cells' surface and IsoFLOP rows are the frozen protocol values (2000 resamples); other rows use 1000 resamples. R3 is applied exactly as pre-registered; the last column reports whether Kaplan's fixed-batch value 0.88, the definition matching our fixed-batch design, lies inside the interval.

![fig4_allocation](../results/figures/fig4_allocation.png)

*Figure 2. Compute-optimal N and D against compute: surface frontier (line; slope interval in the legend) and accepted IsoFLOP minima (squares), original grid. Reference slopes: Kaplan 0.73/0.27 against batch-adjusted compute; Hoffmann 0.5.*

## 4.3 Which budgets drive the slope?

Local exponents between consecutive IsoFLOP minima: original: 3e+12→1e+13 0.567; original: 1e+13→3e+13 0.628; original: 3e+13→1e+14 0.789; addendum: 3e+12→1e+13 0.567; addendum: 1e+13→3e+13 0.628; addendum: 3e+13→1e+14 0.697. Leaving one budget out (Figure 3), the surface estimate ranges from 0.749 to 0.911 and the IsoFLOP estimate from 0.596 to 0.714 (original grid). Not every surface variant excludes 0.5. Not every IsoFLOP variant excludes 0.5, so the IsoFLOP result depends on which budgets are included. With two seeds at 10^14, the lowest 10^14 cell mean is the smallest size tested there, (3,80): the parabola's vertex is still inside the tested range (rule R6 holds) but the minimum is only weakly bracketed, and the local three-point parabola cannot locate it.

![figC2_leave_one_out](../results/figures/figC2_leave_one_out.png)

*Figure 3. a with one budget left out (95% intervals), original grid and grid + addendum. Dashed 0.73, dash-dot 0.88, dotted 0.5.*

## 4.4 Where the surface fails

The surface's RMS log residual is 1.83%, larger than the largest sd of a cell mean (0.85%). The misfit is organised by budget: the mean residual is -1.87% at 10^12 (over-predicted), +2.30% at 3·10^12 and +1.14% at 10^13 (under-predicted), and near zero above. It is not confined to short runs: of the 6 cells with fewer than 2,500 steps only 2 are under-predicted by more than 2%, and the largest residuals include small models trained for 14,449 and 23,547 steps (+4.0%, +3.3%; RMS 2.28% for short cells vs 1.68% for the rest; Figure 4). Optimisation-limited short runs therefore explain only part of the misfit.

In synthetic data built from our fitted surface plus a short-run penalty (1 + κ·max(0, ln(2500/steps))), the recovered a and the coverage of its 95% interval were: κ = 0: bias +0.007, coverage 0.94; κ = 0.03: bias +0.014, coverage 0.95; κ = 0.06: bias +0.019, coverage 0.93; κ = 0.09: bias +0.024, coverage 0.93. With κ = 0 the data are correctly specified; a short-run penalty of this form biases a upward by at most a few hundredths and leaves coverage near 95%, but the real misfit is not only a short-run effect, so this check bounds just one candidate mechanism.

![figC3_step_audit](../results/figures/figC3_step_audit.png)

*Figure 4. Surface residual of every cell against its optimizer steps; the dotted line marks 2,500 steps.*

## 4.5 Learning-rate check at 10^14

At 10^14, (6,128), with the original seed: original LR 1.2996 nats; ×0.5: 1.3255 (1.99% worse); ×2: 1.3114 (0.91% worse). The 10^14 seed sd is 0.51%. Verdict: **no evidence the LR is off at 1e14 (one cell tested)**.

## 4.6 Counting conventions (RQ4)

| Convention | a | Δa vs headline (paired 95%) | R4 |
|---|---|---|---|
| nonemb, 6N | 0.824 [0.620, 0.938] | -0.008 [-0.022, -0.002] | convention effect detected |
| total, exact | 0.801 [0.596, 0.933] | -0.031 [-0.045, -0.020] | convention effect detected |
| total, 6N | 0.805 [0.588, 0.935] | -0.027 [-0.044, -0.019] | convention effect detected |

R4 detects shifts of -0.031 to -0.008 (intervals exclude 0), but rule R5 forbids interpreting differences below 0.1, so no convention effect is claimed.

## 4.7 Power laws in N and D (RQ1, RQ2) and the offset (RQ5)

At D = 15M characters, loss against N gives a pure power-law exponent of 0.068 over 1.39 decades (R1: power law holds); Kaplan report 0.076 (Kaplan 2020, p. 4; 20, Eq. 1.1; Table 5) for converged models. Loss against D for size (4,80) is curved (R1: not a clean power law (curvature)). Dropping the offset E changes the surface residual from 0.0183 to 0.0203, less than the noise of a cell mean, yet moves α from 0.189 to 0.056: E is weakly identified.

## 4.8 Held-out test split

Evaluated once after the analysis: test loss is on average 2.6% above validation loss and the two correlate at 0.9999 (log scale), so no conclusion changes on held-out text.

# 5. Discussion

**Supported.** At 24,736–2,460,320 non-embedding parameters on character-level text, the surface frontier gives model-heavy allocation (a = 0.832, R3 'consistent with Kaplan'), and every point estimate lies from 0.596 to 0.911, all above 0.5. Because our compute is fixed-batch, the same-definition Kaplan reference is 0.88 (Kaplan et al. Figure 14), not only the usually quoted 0.73.

**Not supported.** That Kaplan's allocation holds for large models; that Chinchilla is wrong at its scale; or any convention effect (R5). The IsoFLOP estimate is less certain and depends more on which budgets enter: with the addendum seeds its verdict is 'cannot distinguish'.

**Candidate explanations (not tested here).** A loss form that does not fit the smallest budgets (partly optimisation-limited short runs of large models, partly long runs of the smallest models); the learning-rate model's limited fit; the much smaller scale; character-level tokenisation; and non-embedding counting at small scale, which Pearce and Song and Porian identify as sources of large a.

# 6. Limitations

- The surface's RMS residual (1.83%) exceeds the cell-mean noise, so surface bootstrap intervals assume a correct model and are likely too narrow.
- The IsoFLOP estimate depends on the 10^14 budget and on which budgets are included (Figure 3, local exponents); with two seeds the 10^14 minimum is only weakly bracketed.
- IsoFLOP intervals from the noise bootstrap are centred on the fitted surface rather than on the IsoFLOP point, so for some variants the point sits near the interval's lower edge; their 'consistent with Kaplan' verdicts should be read as 'cannot distinguish' when the point lies near 0.5.
- The learning-rate model has R² = 0.42, and 10^14 learning rates are extrapolated; the one-cell check found: no evidence the LR is off at 1e14 (one cell tested).
- Scale (24,736–2,460,320 parameters), one corpus, one architecture, context 128, character tokens, CPU only.
- Seed noise per run exceeds 1% (R5 fails for single runs); exponent differences below 0.1 are not interpreted.
- No team predictions were recorded before the freeze.
- Text samples, if shown, are single draws and illustrative only.

# 7. Conclusion

Under a pre-registered protocol, the compute-optimal model size of small character-level transformers grows with compute with point estimates from 0.596 to 0.911 across all estimators and variants. The pre-registered surface estimate 0.832 [0.636, 0.958] is consistent with Kaplan under rule R3, and the IsoFLOP estimate 0.659 [0.502, 0.869] is consistent with Kaplan (with the addendum seeds: cannot distinguish). The fitted surface misfits the smallest budgets, so these exponents carry model-form uncertainty beyond their intervals and describe this regime only.

# 8. Reproduction

All code, run records, tables and figures are in the scaling-mini repository (tags protocol-v1, results-v1, addendum-v1, submission). From a fresh clone: python tasks.py setup; tasks.py test; tasks.py analyze; scripts/sensitivity.py; scripts/addendum_analysis.py; scripts/design_facts.py; scripts/make_results.py; scripts/make_comparison.py; scripts/make_report.py. A fresh-clone re-run reproduced every table byte for byte (docs/REPRO.md).

# Appendix A. Paper-verification summary

| Row | Quantity | Value as printed | Location | Same definition as ours? |
|---|---|---|---|---|
| K1 | alpha_N | 0.076 | p. 4; 20; sec. 1.2; App. A; Eq. 1.1; Table 5 | roughly |
| K2 | alpha_D | 0.095 | p. 4; 20; sec. 1.2; App. A; Eq. 1.2; Table 5 | no |
| K3 | alpha_D (joint L(N,D) fit) | 0.103 | p. 11; sec. 4.2; Table 2 | no |
| K4 | alpha_C_min | 0.050 | p. 4; 15; 20; sec. 1.2; 6.1; App. A; Eq. 1.3; Table 5 | no |
| K5 | a (N_opt ~ C_min^a) | 0.73 | p. 5; 16; 20; sec. 1.2; 6.1; App. A; Eq. 6.1; Figure 14 left; Table 6 (p_N) | roughly |
| K6 | a (N_opt ~ C^a), fixed batch | 0.88 | p. 16; sec. 6.1; Figure 14 left (legend) | yes |
| K7 | a predicted from L(N, S_min) | 0.71 | p. 16; sec. 6.2; Eq. 6.5 | roughly |
| K8 | b (D_opt ~ C_min^b) | 0.27 | p. 3; 20; sec. 1.1; App. A; Table 6 (p_D) | roughly |
| K9 | forward FLOPs per token | C_forward = 2N + 2 n_layer n_ctx d_model | p. 6; 7; sec. 2.1; Eq. 2.2; Table 1 | yes |
| K10 | range of models and data | 768 to 1.5 billion non-embedding parameters; 22 million to 23 billion tokens | p. 7; sec. 2.3; text (bullet list) | no |
| K11 | learning-rate schedule and batch | 3000 step linear warmup followed by a cosine decay to zero; 512 sequences of 1024 tokens | p. 7; sec. 2.2; text | no |
| H1 | a, b approach 1 | a = 0.50 (0.488, 0.502); b = 0.50 (0.501, 0.512) | p. 5; 8; sec. 3.1; Table 2 | no |
| H2 | a, b approach 2 (IsoFLOP) | a = 0.49 (0.462, 0.534); b = 0.51 (0.483, 0.529) | p. 6; 8; sec. 3.2; Table 2 | roughly |
| H3 | a, b approach 3 (parametric) | a = 0.46 (0.454, 0.455); b = 0.54 (0.542, 0.543) | p. 7; 8; sec. 3.3; Table 2 | roughly |
| H4 | parametric constants | E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28 | p. 25; sec. D.2; Eq. 10 | no |
| H5 | fitting procedure | Huber delta = 10^-3 on log loss; L-BFGS from a grid of initialisations | p. 6; 25; sec. 3.3; D.2; Eq. 11 | yes |
| H6 | approach 2 budgets | 9 budgets from 6 x 10^18 to 3 x 10^21 FLOPs | p. 5; sec. 3.2; text | no |
| H7 | scale | over 400 models, 70 million to over 16 billion parameters, 5 to 500 billion tokens | p. 1; sec. Abstract; text | no |
| H8 | FLOP and parameter counting | all training FLOPs including embeddings; embeddings counted in total parameters; ratio to 6ND between 0.99 and 1.10 | p. 27; 28; sec. F; Table A4 | no |
| H9 | schedule findings | cosine cycle matched to steps; overshoot by more than 25% noticeably degrades; 10x decay slightly better than decay to 0 | p. 22; 24; sec. B; D.1; footnote 9; Figure A1 | yes |
| P1 | Kaplan exponent as quoted by Porian | Kaplan et al. WebText2 0.88; Adjusted Kaplan et al. WebText2 0.73 | p. 4; 5; sec. 3.1; Table 1 | yes |
| P2 | a reproducing Kaplan | OpenWebText2 0.864 (0.82, 0.90); RefinedWeb 0.835 (0.82, 0.85) | p. 5; sec. 3.1; Table 1 | roughly |
| P3 | a after counting last-layer FLOPs | OpenWebText2 0.699 (0.66, 0.72); RefinedWeb 0.706 (0.69, 0.72) | p. 5; sec. 3.2; Table 1 | no |
| P4 | a after correcting warmup | OpenWebText2 0.603 (0.57, 0.63); RefinedWeb 0.602 (0.59, 0.62) | p. 5; sec. 3.3; Table 1 | no |
| P5 | a with cosine decay | OpenWebText2 0.574 (0.54, 0.61); RefinedWeb 0.571 (0.56, 0.59) | p. 5; sec. 3.4; Table 1 | no |
| P6 | a with optimizer tuning (no decay) | OpenWebText2 0.518 (0.49, 0.54); RefinedWeb 0.497 (0.49, 0.50) | p. 5; sec. 3.5; Table 1 | roughly |
| P7 | a reproducing adjusted Kaplan | RefinedWeb 0.717 (0.71, 0.72) | p. 5; 7; sec. H; Table 1 | no |
| P8 | warmup heuristic | warmup = minimum of the model size N and 20% of the total token budget | p. 5; 6; sec. 3.3; footnote 5 | yes |
| P9 | beta2 | beta2 = 0.95 suboptimal at small batch sizes; 0.99 and 0.999 improve performance | p. 1; 2; 6; sec. 3.5; text; Figure 3 | yes |
| P10 | per-size tuning fits | LR = 3.7 N^-0.36 (R^2 = 0.997); BS = 0.00037 N^0.703 (R^2 = 0.986) | p. 6; 7; sec. 3.5; Figure 3 | roughly |
| P11 | learning-rate decay | careful learning-rate decay is not essential for the validity of the scaling law | p. 1; 7; sec. Abstract; 3.5; text | yes |
| P12 | setup | 16 models from 5M to 901M parameters; OpenWebText2 (~30B tokens) and RefinedWeb (~600B tokens) | p. 4; sec. 2; text | no |
| S1 | main claim | much of the Kaplan-Chinchilla discrepancy comes from counting non-embedding rather than total parameters, at small scale | p. 1; sec. Abstract; text; Figure 1 | yes |
| S2 | recommendation | use total parameters and total compute, and an offset in the compute-loss relationship | p. 1; 2; sec. Abstract; 1; text (bullet list) | yes |
| S3 | simulated coefficients | 0.51 with total parameters (close to 0.50); local 0.78 with non-embedding parameters (close to 0.73) | p. 1; sec. 1; Figure 1 | roughly |

All rows were read from the arXiv PDFs (docs/papers/MANIFEST.csv) and cross-checked with a second text engine (docs/PAPER_VERIFICATION.md).

# Appendix B. Configuration

Sizes (L, d): (2,32) (2,48) (3,64) (3,80) (4,80) (4,112) (6,128) (8,160); context 128; 1024 characters per step; AdamW β2 0.99; weight decay 0.1; clip 1.0; cosine to 10%; bootstrap 2000 resamples (protocol). Full listing: config.yaml.

# Appendix C. AI-use statement

[TEAM: complete according to the department's policy before submission; see AI_USAGE.md. Draft: a coding agent (Claude Code) wrote the code, ran the experiments and drafted this report under the team's direction; the team reviewed the code and results and is responsible for the content.]
