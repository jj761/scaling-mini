Scaling Laws in Miniature: Compute-Optimal Allocation in Small Character-Level Transformers

A Report

Submitted in partial fulfilment of the requirements for the

award of the Degree of

Bachelor of Technology

in

Computer Science and Engineering

By

TEAM  (TEAM)

TEAM  (TEAM)

TEAM  (TEAM)

Under the guidance of

TEAM, TEAM

Birla Institute of Technology, Mesra

Ranchi, Jharkhand-835215

# APPROVAL OF THE GUIDE

Recommended that the B. Tech. Minor Project titled Scaling Laws in Miniature: Compute-Optimal Allocation in Small Character-Level Transformers submitted by TEAM (TEAM), TEAM (TEAM), TEAM (TEAM) is approved by me for submission. This should be accepted as fulfilling the partial requirements for the award of the Degree of Bachelor of Technology in Computer Science and Engineering. To the best of my knowledge, the report represents work carried out by the students in the Department of Computer Science and Engineering, Birla Institute of Technology, Mesra, and the content of this report does not form a basis for the award of any previous degree to anyone else.

Date:
TEAM
TEAM
Department of Computer Science and Engineering
Birla Institute of Technology, Mesra

# DECLARATION CERTIFICATE

We certify that

- The work contained in the report is original and has been done by us under the general supervision of our supervisor.
- The work has not been submitted to any other Institute for any other degree or diploma.
- We have followed the guidelines provided by the Institute in writing the report.
- We have conformed to the norms and guidelines given in the Ethical Code of Conduct of the Institute.
- Whenever we have used materials (data, theoretical analysis, and text) from other sources, we have given due credit to them by citing them in the text of the report and giving their details in the references.
- Whenever we have quoted written materials from other sources, we have put them under quotation marks and given due credit to the sources by citing them and giving required details in the references.

Date:
TEAM (TEAM)
TEAM (TEAM)
TEAM (TEAM)
Department of Computer Science and Engineering
Birla Institute of Technology, Mesra

# CERTIFICATE OF APPROVAL

This is to certify that the work embodied in this Minor Project Report entitled “Scaling Laws in Miniature: Compute-Optimal Allocation in Small Character-Level Transformers”, is carried out by TEAM (TEAM), TEAM (TEAM), TEAM (TEAM) and has been approved for the degree of Bachelor of Technology in Computer Science and Engineering of Birla Institute of Technology, Mesra, Ranchi.

Date:

Place:

(Chairman)
Head of the Department
Dept. of Comp. Sc. & Engg.
(Panel Coordinator)
Examiner
Dept. of Comp. Sc. & Engg.

# ABSTRACT

Training a language model under a fixed compute budget means dividing that budget between the size of the model and the amount of text it reads. Two influential studies disagree on how this division should change as the budget grows: one finds that the best model size grows almost as fast as compute, the other that model size and data should grow equally. This project measures the same quantity, the allocation exponent a in N_opt ∝ C^a, at a scale that a laptop CPU can afford. We implemented a GPT-style character-level language model in PyTorch and trained 89 models in 26 combinations of compute budget (10^12 to 10^14 FLOPs) and model size (24,736 to 2,460,320 parameters) on the text8 corpus, and fitted the loss-surface and IsoFLOP methods of the literature. The design and decision rules were frozen before the main experiment, compute was counted exactly including attention, every reported number is traced to a result file, and the analysis was reproduced from a fresh copy of the code. Across all 35 estimates, a lies between 0.596 and 0.911, always above the 0.5 of the equal-split rule. The pre-registered estimate is 0.832 with a 95% interval from 0.636 to 0.958, which includes both values reported by the first study and excludes 0.5. The estimate depends on the fitting method, and the fitted loss surface misfits the smallest budgets, so the result is reported as a range. The findings describe small character-level models and do not settle the question for large models.

# ACKNOWLEDGEMENT

We thank our guide, TEAM, TEAM, Department of Computer Science and Engineering, for guidance throughout this project and for pushing us to question our own results before trusting them. We are grateful to TEAM, Head of the Department of Computer Science and Engineering, and to the faculty members of the department for their support and for the facilities made available to us.

We also thank our classmates, whose questions in discussions improved the design of the experiments, and our families for their encouragement during the project.

Date:
(Signature)
TEAM, TEAM
TEAM, TEAM
TEAM, TEAM

# CONTENTS

# LIST OF FIGURES

# LIST OF TABLES

# CHAPTER 1 INTRODUCTION

## 1.1 Background

A language model assigns a probability to every possible next symbol of a text, given the symbols that come before it. Its quality is measured by the cross-entropy loss: the average of −ln p over the symbols that actually come next, expressed in nats. A lower loss means better prediction. Over the past decade, researchers have found that this loss falls in a regular way as models get larger, read more text, or are trained with more compute [1, 2]. The relationship is close to a power law, which appears as a straight line when both axes are drawn on a logarithmic scale. Such regularities are called scaling laws.

Scaling laws matter because training a large model is expensive. If the law is known, a series of small training runs can predict how a much larger run will behave and, more usefully, how a fixed compute budget should be spent before the large run is started.

## 1.2 Problem Statement

Training a transformer with N parameters on D tokens costs approximately C ≈ 6ND floating-point operations (FLOPs) [2]. For a fixed budget C there is a trade-off: a larger model must be trained on fewer tokens, and one split gives the lowest loss. Writing the best split as N_opt(C) and D_opt(C), scaling studies summarise how it changes with the budget by two exponents:

N_opt ∝ C^a,     D_opt ∝ C^b,     a + b ≈ 1 (1.1)

Kaplan et al. [2] report a = 0.73 when compute is adjusted for batch size and 0.88 against the compute actually spent with their fixed batch size, and conclude that additional compute should go mostly into larger models. Hoffmann et al. [3] estimate the exponent with three independent methods and obtain values between 0.46 and 0.50: model size and data should grow at the same rate. The two answers lead to very different training plans for the same budget.

Problem. Measure the allocation exponent a under controlled, fully recorded conditions, determine which of the published values the measurements are consistent with, and establish how much the answer depends on choices made in the experiment and the analysis.

## 1.3 Motivation

Later studies found that much of the disagreement comes from how the experiments were run and counted: whether the compute of the output layer is included, how long the learning-rate warmup lasts, whether the optimiser is tuned separately for each model size, and whether embedding parameters are counted [4, 5]. An exponent is therefore only as trustworthy as the procedure that produced it.

A small experiment can afford what large studies usually cannot: repeating every cell with several random seeds, recording every run, and refitting the result under different counting conventions and fitting methods. This makes it possible to see how fragile an allocation exponent is, which is useful to anyone who reads a scaling-law result. Building the full pipeline, from data preparation and model code to curve fitting and statistical inference, is also a demanding exercise in machine-learning engineering and experimental design.

## 1.4 Objectives

- Implement a GPT-style character-level language model and a training pipeline that runs on a laptop CPU, with automated tests for each component.
- Design a compute-controlled experiment over compute budgets and model sizes, with exact compute accounting, and freeze the design and the decision rules before the main runs.
- Measure the compute-optimal allocation exponents a and b with two methods, the loss-surface frontier and IsoFLOP minima, and quantify their uncertainty.
- Test whether counting conventions (non-embedding or total parameters; 6N or exact FLOPs) change the result.
- Compare the results with published values checked against the original papers, stating which comparisons use the same definitions.
- Make every reported number traceable to a result file and the full analysis reproducible from a fresh copy of the code.

## 1.5 Research Questions

The objectives are made precise as five research questions (Table 1.1).

Table 1.1 Research questions and how each is answered
| ID | Question | How it is answered |
| RQ1 | Does loss fall as a power law in model size N when data is fixed? | Five model sizes trained on the same 15M characters; power-law fit |
| RQ2 | Does loss fall as a power law in data D when the model is fixed? | Size (4,80) trained on six amounts of data; power-law fit |
| RQ3 | How do N_opt and D_opt grow with compute C? | Loss-surface frontier and IsoFLOP minima give a and b (main question) |
| RQ4 | Do counting conventions change a? | Refit under four conventions; paired bootstrap of the differences |
| RQ5 | Does an irreducible-loss offset E matter at this scale? | Fit the surface with and without E |

## 1.6 Scope of the Work

The study covers decoder-only transformers with 24,736 to 2,460,320 non-embedding parameters, trained once over their share of the character-level text8 corpus, with compute budgets from 10^12 to 10^14 FLOPs, on a single laptop CPU. It does not study large models, word-piece tokenisation or other corpora, and it does not claim to decide which published exponent holds at large scale. Differences from the papers are reported as results, together with the reasons that this experiment can and cannot identify.

## 1.7 Organisation of the Report

Chapter 2 reviews the scaling-law literature and the points on which it disagrees. Chapter 3 describes the dataset, the model, the compute accounting, the experimental design, the training procedure, the fitting methods and the statistical decision rules, together with the tools used. Chapter 4 presents and discusses the results, including robustness checks and a comparison with the published values. Chapter 5 summarises the findings, the limitations and the directions for future work.

# CHAPTER 2 LITERATURE REVIEW

## 2.1 Empirical Scaling Studies

Hestness et al. [1] measured how generalisation error falls as training sets grow in four domains: machine translation, language modelling, image processing and speech recognition. They found power-law scaling throughout, and observed that improvements to the model shifted the error curve without appearing to change its exponent. They also reported that the model size required grows sublinearly with the size of the data. This established the empirical basis on which later language-model scaling laws were built.

## 2.2 Scaling Laws for Neural Language Models

Kaplan et al. [2] trained transformer language models over a wide range (768 to 1.5 billion non-embedding parameters; 22 million to 23 billion tokens; p. 7, text (bullet list)) and fitted power laws for the loss against parameters, data and compute. For models limited only by their size the loss falls with the non-embedding parameter count with exponent α_N = 0.076, and for models limited only by data with α_D = 0.095 (p. 4; 20, Eq. 1.1; Table 5). They estimate compute from the forward cost per token, C_forward = 2N + 2 n_layer n_ctx d_model (p. 6; 7, Eq. 2.2; Table 1), which includes the attention context term but not the output layer. Their models were trained with a 3000 step linear warmup followed by a cosine decay to zero; 512 sequences of 1024 tokens (p. 7, text).

For the allocation question they report that the optimal model size grows as C_min^0.73 (p. 5; 16; 20, Eq. 6.1; Figure 14 left; Table 6 (p_N)), where C_min is compute adjusted for the batch size. Fitting the same optimal points against the compute actually spent with a fixed batch gives 0.88 (p. 16, Figure 14 left (legend)). Both values are printed in the paper. Because this project also trains with a fixed batch, 0.88 is the like-for-like reference for our measurements, whereas 0.73 is the value that is usually quoted.

## 2.3 Compute-Optimal Training

Hoffmann et al. [3] trained over 400 models, 70 million to over 16 billion parameters, 5 to 500 billion tokens (p. 1, text) and concluded that model size and the number of training tokens should be scaled equally. They estimated the allocation in three independent ways (Table 2.1). The third approach fits a parametric loss surface to all runs at once:

L(N, D) = E + A / N^α + B / D^β (2.1)

Here E is the loss that no model reaches, A/N^α the penalty for a finite model and B/D^β the penalty for finite data. Their fitted constants are E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28 (p. 25, Eq. 10), obtained with a Huber delta = 10^-3 on log loss; L-BFGS from a grid of initialisations (p. 6; 25, Eq. 11). They count all training FLOPs including embeddings; embeddings counted in total parameters; ratio to 6ND between 0.99 and 1.10 (p. 27; 28, Table A4). They also report on learning-rate schedules: cosine cycle matched to steps; overshoot by more than 25% noticeably degrades; 10x decay slightly better than decay to 0 (p. 22; 24, footnote 9; Figure A1).

Table 2.1 The three estimation approaches of Hoffmann et al. (values as printed, 10th to 90th percentile)
| Approach | Idea | Reported result | Location |
| 1. Training-curve minima | Lowest loss reached by any run at each compute level | a = 0.50 (0.488, 0.502); b = 0.50 (0.501, 0.512) | p. 5; 8, Table 2 |
| 2. IsoFLOP profiles | Fix compute, vary model size, take the minimum of a parabola | a = 0.49 (0.462, 0.534); b = 0.51 (0.483, 0.529) | p. 6; 8, Table 2 |
| 3. Parametric surface | Fit Equation (2.1) and minimise it at fixed compute | a = 0.46 (0.454, 0.455); b = 0.54 (0.542, 0.543) | p. 7; 8, Table 2 |

## 2.4 Explaining the Disagreement

Porian et al. [4] reproduced Kaplan's procedure and then removed the gap to Hoffmann's result one correction at a time (Table 2.2). Counting the compute of the last layer, correcting the warmup length, matching the cosine decay to the run length and tuning the optimiser for each model size each lowered the exponent, until it agreed with the Chinchilla value.

Table 2.2 The step-by-step corrections of Porian et al. (p. 5, Table 1)
| Step | Change to the training procedure | Exponent a (OpenWebText2; RefinedWeb) |
| 0 | Reproduce Kaplan's setup | OpenWebText2 0.864 (0.82, 0.90); RefinedWeb 0.835 (0.82, 0.85) |
| 1 | Count the compute of the last (output) layer | OpenWebText2 0.699 (0.66, 0.72); RefinedWeb 0.706 (0.69, 0.72) |
| 2 | Correct the warmup length | OpenWebText2 0.603 (0.57, 0.63); RefinedWeb 0.602 (0.59, 0.62) |
| 3 | Cosine decay matched to the run length | OpenWebText2 0.574 (0.54, 0.61); RefinedWeb 0.571 (0.56, 0.59) |
| 4 | Tune the optimiser for each model size | OpenWebText2 0.518 (0.49, 0.54); RefinedWeb 0.497 (0.49, 0.50) |

Pearce and Song [5] argue that much of the Kaplan-Chinchilla discrepancy comes from counting non-embedding rather than total parameters, at small scale (p. 1, text; Figure 1). In their simulation the two conventions give 0.51 with total parameters (close to 0.50); local 0.78 with non-embedding parameters (close to 0.73) (p. 1, Figure 1), and they recommend that future studies use total parameters and total compute, and an offset in the compute-loss relationship (p. 1; 2, text (bullet list)).

Besiroglu et al. [6] attempted to replicate Hoffmann's third approach from data reconstructed from the published plots. They found the reported estimates inconsistent with the first two approaches and the reported confidence intervals implausibly narrow, while their own re-derivation agreed with approaches 1 and 2. We observed the same symptom while extracting values for this project: in Hoffmann's Table 2 the approach-3 point estimate for a lies outside its own printed interval (a = 0.46 (0.454, 0.455)).

## 2.5 Transformer Language Models

The transformer [7] replaced recurrence with attention, which lets every position of a sequence combine information from other positions in a single step. A decoder-only language model restricts each position to the positions before it (causal attention), so it can be trained to predict the next symbol at every position at once. Al-Rfou et al. [8] showed that a deep (64-layer) transformer with a fixed context reaches 1.13 bits per character on text8, the corpus used in this project. Our models are far smaller and each reads at most 90 million characters once, so our best validation loss, 1.2996 nats (1.875 bits) per character, is not comparable with that result; the aim here is the scaling relationship, not the best possible model. We train with AdamW, which decouples weight decay from the gradient step [9], implemented in PyTorch [10].

## 2.6 Research Gap

The published studies differ in scale, data, counting conventions and fitting methods, and the later papers show that these choices move the exponent by amounts comparable to the disagreement itself (Table 2.3). What is missing for a reader who wants to understand such results is a small, fully recorded experiment in which each of these choices can be varied and its effect measured, with uncertainty intervals, and in which every comparison with a paper states whether the definitions match. This project provides such an experiment. It also borrows two practices that are common in other empirical sciences but rare in scaling-law work: resampling-based uncertainty [11] and pre-registration of the design and decision rules before the data are collected [12].

Table 2.3 Positioning of this work among the reviewed studies
| Study | Scale studied | Allocation methods | Reported a |
| Kaplan et al. [2] | 768 to 1.5 billion non-embedding parameters; 22 million to 23 billion tokens | Optimal points from training curves | 0.73 (batch-adjusted); 0.88 (fixed batch) |
| Hoffmann et al. [3] | over 400 models, 70 million to over 16 billion parameters, 5 to 500 billion tokens | Curve minima, IsoFLOP, parametric surface | 0.50, 0.49, 0.46 |
| Porian et al. [4] | 16 models from 5M to 901M parameters; OpenWebText2 (~30B tokens) and RefinedWeb (~600B tokens) | Kaplan-style procedure, corrected step by step | 0.864 to 0.518 (OWT2) |
| Pearce and Song [5] | Simulation from a Chinchilla fit | Two parameter-counting conventions | 0.51 with total parameters (close to 0.50); local 0.78 with non-embedding parameters (close to 0.73) |
| This work | 24,736 to 2,460,320 non-embedding parameters; text8 characters; one CPU | IsoFLOP and parametric surface, four conventions, bootstraps | 0.596 to 0.911 |

# CHAPTER 3 METHODOLOGY

## 3.1 Overview of the Approach

The work was organised in three phases (Figure 3.1). In the design phase we prepared the data, implemented and tested the model and its compute accounting, and ran pilot studies to choose the training settings; the phase ended by freezing the design and the decision rules in writing (git tag protocol-v1). In the experiment phase every planned run was trained and recorded. In the analysis phase we fitted the scaling laws, estimated uncertainty, applied the frozen decision rules and verified the results, the paper values and the reproducibility of the whole chain.

Figure 3.1 Methodology: the three phases of the project and the steps within each.

## 3.2 Dataset Description

We use text8 [13]: the first 10^8 bytes of a cleaned English Wikipedia dump of 2006-03-03. Cleaning lower-cases the text and keeps only the letters a to z and the space; digits are spelled out as words. The corpus therefore contains exactly 27 distinct symbols. The text begins:

anarchism originated as a term of abuse first used against early working class radicals including the diggers of the english revolution and the sans culottes of the french revolution ...

Each character is stored as one byte holding its index (0 to 26), in one binary file per split. The splits are contiguous blocks of the file, so no sentence is shared between them, and the vocabulary is built from the training split alone. Table 3.1 summarises the dataset and how each part is used.

Table 3.1 Description of the dataset (text8) and its use
| Property | Value | Use in this project |
| Source | First 10^8 bytes of cleaned English Wikipedia (dump of 2006-03-03) | Downloaded and checked against the source page's MD5 |
| Size | 100,000,000 characters | One byte per character |
| Vocabulary | 27 symbols: a to z and space | Model input and output size V |
| Training split | positions 0 to 90M (90,000,000 characters) | Training; each run reads its share once |
| Validation split | positions 90M to 95M (5,000,000 characters) | Final loss of every run (first 2M characters); learning-rate selection (characters 2M to 3M) |
| Test split | positions 95M to 100M (5,000,000 characters) | Evaluated once, after the analysis was final |
| Integrity | SHA-256 of every split recorded | Verified by python tasks.py data --verify |

Training reads windows of 128 consecutive characters plus the next character as the final target. The training text is cut into non-overlapping windows; each run draws a seeded random permutation of the windows and takes exactly as many as it needs. No window is used twice within a run (a single pass), and asking for more windows than exist raises an error, so data can never be repeated silently.

## 3.3 Model Architecture

The model (Figure 3.2) is a pre-LayerNorm decoder-only transformer [7]. Characters are mapped to vectors of width d by a token embedding and added to a learned position embedding. The sequence then passes through L identical blocks, each consisting of causal self-attention with heads of dimension 16 and a two-layer MLP of width 4d with GELU activation, each preceded by a LayerNorm and wrapped in a residual connection. A final LayerNorm is followed by the output layer, which reuses the token embedding (tied weights) to produce 27 scores. There are no bias terms and no dropout. The number of non-embedding parameters is

N = L (12d^2 + 2d) + d (3.1)

where 12d^2 counts the attention and MLP weight matrices of a block, 2d its two LayerNorms, and the final d the last LayerNorm. Table 3.2 lists the eight model sizes.

Figure 3.2 Architecture of the GPT-style character-level model.

Table 3.2 The eight model sizes, their parameter counts and their training cost per character
| Size (L, d) | Heads | N (non-embedding) | N (embedding) | N (total) | FLOPs per character |
| (2,32) | 2 | 24,736 | 4,960 | 29,696 | 202,752 |
| (2,48) | 3 | 55,536 | 7,440 | 62,976 | 414,720 |
| (3,64) | 4 | 147,904 | 9,920 | 157,824 | 1,045,248 |
| (3,80) | 5 | 230,960 | 12,400 | 243,360 | 1,583,040 |
| (4,80) | 5 | 307,920 | 12,400 | 320,320 | 2,106,240 |
| (4,112) | 7 | 603,120 | 17,360 | 620,480 | 3,980,928 |
| (6,128) | 8 | 1,181,312 | 19,840 | 1,201,152 | 7,698,432 |
| (8,160) | 10 | 2,460,320 | 24,800 | 2,485,120 | 15,770,880 |

## 3.4 Compute Accounting

The usual estimate of training compute, 6N FLOPs per token, ignores attention and the output layer. At our scale these terms are not negligible, so we count the training FLOPs per character as

f(L, d) = 3 · (2N + 2·L·n_ctx·d + 2·V·d) (3.2)

The first term counts one multiplication and one addition per weight in the forward pass; the second is the attention over the context of n_ctx = 128 positions, halved on average by the causal mask, in the form used by Kaplan et al. (p. 6; 7, Eq. 2.2; Table 1); the third is the output layer with V = 27; and the factor 3 accounts for the backward pass. For the smallest model, (2,32), this gives 202,752 FLOPs per character, of which attention is 24%: 33% more than the 6N estimate. The output layer is at most 2.6%, because the vocabulary is tiny. LayerNorm, softmax and GELU are not counted, so 'exact' is a convention, checked against PyTorch's own FLOP counter for the matrix terms. For a budget C, a model of size (L, d) is trained on

D = C / f(L, d) (3.3)

characters, rounded down to whole optimiser steps.

## 3.5 Experimental Design

The experiment crosses five compute budgets, 10^12, 3·10^12, 10^13, 3·10^13 and 10^14 FLOPs, with the eight model sizes (Figure 3.3). A combination is a cell. It is feasible when Equation (3.3) gives between 1 million characters (enough optimiser steps) and 90 million (the size of the training split, so that no text is repeated), which leaves 26 cells. Pilot measurements showed that short runs are noisy, so cells were repeated with more random seeds where runs are short: 6 seeds at the two smallest budgets, 4 at 10^13, 2 at 3·10^13 and 1 at 10^14, giving 89 runs. Each cell's loss is the geometric mean over its seeds. Two supporting slices answer RQ1 and RQ2: five sizes trained on the same 15 million characters, and size (4,80) trained on six amounts of data, each with two seeds (20 runs).

Figure 3.3 The experimental grid: each feasible cell with its training data and number of seeds, and the interpolated position of the IsoFLOP optimum at each budget.

## 3.6 Training Procedure

Table 3.3 lists the training settings, which are the same for every run except for the data size, the number of steps and the learning rate, which are set by the formulas below.

Table 3.3 Training settings (config.yaml, frozen at protocol-v1)
| Setting | Value |
| Optimiser | AdamW [9], β_1 = 0.9, β_2 = 0.99 |
| Weight decay | 0.1 on two-dimensional block weight matrices only |
| Gradient clipping | global norm 1.0 |
| Batch | 1024 characters per optimiser step (8 windows of 128) |
| Steps | D / characters per step, rounded down |
| Learning-rate schedule | linear warmup, then cosine decay to 10% of the peak at the run's own last step |
| Initialisation | normal with standard deviation 0.02; residual projections scaled by 1/√(2L) |
| Precision and hardware | 32-bit floating point on CPU; 5 processes × 2 threads |
| Checkpoints and evaluation | state saved every 10% of steps; 10 intermediate validation points; final loss on 2M validation characters |

The warmup lasts roughly as many characters as the model has parameters, a rule taken from Porian et al. (p. 5; 6, footnote 5), with a floor added because the raw rule gave only two warmup steps to the smallest model:

w = clamp(⌈N_total / B⌉,  max(10, ⌈0.01·S⌉),  ⌊0.2·S⌋) (3.4)

where B is the number of characters per step and S the number of steps. After warmup the learning rate follows a cosine curve from its peak η to a tenth of the peak at the last step s = S − 1:

η(s) = η · [0.1 + 0.9 · ½ (1 + cos(π (s − w) / (S − 1 − w)))] (3.5)

The peak learning rate of each run comes from a model fitted to learning-rate sweeps at 13 cells in the pilot (R^2 = 0.42):

ln η = 3.250 − 0.346 ln N − 0.282 ln D (3.6)

Larger models and longer runs therefore get smaller learning rates. Algorithm 3.1 summarises one run.

Algorithm 3.1 One training run
Input: run specification: size (L, d), budget C, data D, steps S, warmup w, peak learning rate η, two seeds
Output: run record (JSON) with final validation loss, learning curves, parameter counts, FLOPs and git commit
1. Acquire an exclusive lock for the run; skip it if a finished record already exists.
2. Set the number of CPU threads, then load PyTorch; initialise the model with the initialisation seed.
3. Draw a random permutation of the training windows with the data seed and keep the first S × B / 128.
4. for s = 0 to S − 1 do
5. set the learning rate η(s) by Equation (3.5); take the next batch of windows
6. compute the loss, back-propagate, clip the gradient norm to 1, take an AdamW step
7. stop as diverged if the loss is not finite or its moving average exceeds twice its minimum
8. every 10% of the steps, save a checkpoint (a restarted run resumes bit-for-bit)
9. Evaluate the final loss on validation characters 0 to 2M.
10. Write the record to a temporary file, rename it into place, release the lock.

## 3.7 Pilot Studies and Design Decisions

The original build plan set the batch size from the data size. The first pilot showed that this distorted the results: runs had only 289 to 3,010 optimiser steps, and at one cell the batch size alone moved the loss by 0.22 nats, 7.3 times the two-standard-deviation seed noise (Figure 3.4). The loss was tracking the number of optimiser steps rather than the model size and data, so a scaling law fitted to such runs would have measured an artefact of the batch rule.

Figure 3.4 Pilot finding: the same model trained on the same data reaches different losses depending only on the number of characters per optimiser step.

A dedicated batch-size study then trained three cells at four batch sizes, each with three learning rates. No single batch size was best everywhere, so the fallback rule fixed in advance was applied: choose the batch whose worst-case shortfall from the best is smallest. This selected 1024 characters per step (worst-case shortfall 1.19%). A second pilot fitted the learning-rate model of Equation (3.6) and measured the seed noise at 2.09% per run (95% upper bound 4.61%), largest for short runs: small transformers first stay on a plateau and then start learning, and some seeds leave the plateau later than others. This is why short cells received more seeds. Finally, the pilot's extrapolated optimum at the largest budget fell at the edge of the feasible sizes, so the size (3,80) was added. All of these changes were made, and logged, before the design was frozen.

## 3.8 Fitting the Scaling Laws

Parametric surface. Equation (2.1) is fitted to the 26 cell means as Hoffmann et al. did (p. 6; 25, Eq. 11): we minimise the Huber loss of the difference between the logarithms of the predicted and observed losses, with δ = 10^−3, using L-BFGS-B started from 60 random points, because the objective has several local minima:

min_E,A,B,α,β  Σ_cells Huber_δ( ln L̂(N_i, D_i) − ln L_i ) (3.7)

For each budget C the fitted surface is then minimised over N subject to f(N)·D = C, which gives N_opt(C) and D_opt(C); straight lines fitted to their logarithms against ln C give a and b. A fit whose parameters touch their bounds, or whose optimum lands on the edge of the search range, is flagged and not reported.

IsoFLOP minima. At each budget the losses of the tested sizes form a valley. A parabola in ln N is fitted to it,

L = c_0 + c_1 ln N + c_2 (ln N)^2,     N_opt = exp(−c_1 / 2c_2) (3.8)

and the slope of ln N_opt against ln C across budgets is a (Algorithm 3.2).

Algorithm 3.2 IsoFLOP estimate of the allocation exponent
Input: cell means L(C, N) for every feasible cell
Output: exponent a, or 'not estimable'
1. for each budget C do
2. fit the parabola of Equation (3.8) to the cells of budget C
3. accept its vertex only if c_2 > 0, at least 4 sizes were tested, and the vertex lies strictly inside the tested sizes (rule R6)
4. If fewer than 3 budgets are accepted, return 'not estimable'.
5. Fit ln N_opt = a ln C + k by least squares over the accepted budgets; return a.

## 3.9 Uncertainty and Decision Rules

Each exponent is reported with a 95% interval from two bootstraps [11]. The noise bootstrap (Algorithm 3.3) perturbs each cell at its own measured noise level and refits everything; the same perturbed data are used for all four counting conventions, so differences between conventions are estimated in pairs. The case bootstrap resamples runs within each budget. The reported interval is the wider of the two. On synthetic data generated from a known surface, the noise-bootstrap intervals contained the true exponent 94% of the time.

Algorithm 3.3 Noise bootstrap
Input: cell means L_i, fitted surface L̂, per-cell noise σ_i, number of resamples B
Output: 95% interval for each exponent
1. Set s_i = max(σ_i, RMS log residual of the surface fit).
2. for b = 1 to B do
3. draw ε_i ~ Normal(0, s_i^2) and set L_i^(b) = L̂_i · exp(ε_i)
4. refit the surface and the IsoFLOP parabolas; record a and b under every convention
5. Return the 2.5th and 97.5th percentiles of each recorded exponent.

The verdicts are worded by rules that were written down before the main experiment [12] (Table 3.4). The most important is R3: it compares an interval with Kaplan's 0.73 and Hoffmann's 0.5 and allows only four statements.

Table 3.4 Pre-registered decision rules (PROTOCOL.md, tag protocol-v1)
| Rule | Statement |
| R1 | A slice follows a power law if dropping the offset worsens the fit by less than the noise of a slice point |
| R2 | An exponent is reported as the full-data point estimate with the headline 95% interval |
| R3 | 'Consistent with Kaplan' if 0.73 is inside the interval and 0.5 is not (and the reverse for Hoffmann); 'cannot distinguish' if both are inside; 'between the two' or 'outside both' otherwise |
| R4 | A counting-convention effect is claimed only if the 95% interval of the paired difference excludes 0 |
| R5 | If seed noise exceeds 1%, exponent differences smaller than 0.1 are not interpreted |
| R6 | An IsoFLOP minimum counts only if it lies strictly inside the tested sizes |

## 3.10 Implementation and Tools

Table 3.5 lists the tools and techniques used. The code is organised as a small library (data, model, compute accounting, schedule, training, parallel runner, fitting, analysis, figures) with one command-line entry point.

Table 3.5 Tools and techniques used
| Category | Tool or technique | Used for |
| Language and libraries | Python 3.13; PyTorch 2.14 (CPU) [10]; NumPy, SciPy, pandas, Matplotlib | Model and training; fitting, analysis and figures |
| Model | Decoder-only transformer [7]; AdamW [9]; cosine schedule | Language modelling |
| Fitting | Huber loss with L-BFGS-B, multi-start; least squares in log space | Loss surface, IsoFLOP parabolas |
| Statistics | Noise and stratified case bootstraps [11]; paired differences | 95% intervals |
| Experimental design | Pre-registration [12]; replicate seeds; declared addendum | Protecting the analysis from hindsight |
| Engineering | Process pool with lock files; atomic writes; checkpoints | Unattended, resumable runs on one laptop |
| Quality | pytest test suite; number checker; git tags | Correctness, traceability, reproducibility |
| Documents | python-generated Word and slide files | Report and presentation built from the result files |
| AI assistance | Claude Code (coding assistant) | Drafting code and documents under the tests; see Appendix C |

Listing 3.1 shows the function that implements Equation (3.2); the training cost of every run, and therefore every compute budget, depends on it. Its values are checked by hand-computed tests.

Listing 3.1 Parameter and FLOP counting (src/scalemini/flops.py)

Correctness was established by automated tests written before or with each component (Table 3.6). For the most important tests we also checked that they fail on a deliberately broken version of the code, for example with the causal mask removed.

Table 3.6 Selected automated tests
| Test | What it checks |
| T1, T2 | Splits are disjoint and the vocabulary comes from training data only; a run never repeats a window |
| T3, T11 | Changing future characters leaves earlier predictions unchanged; attention equals a hand-written version |
| T6, T7 | Parameter and FLOP counts equal the hand-derived values, including Equation (3.2) |
| T8 | The learning rate at warmup end, mid-run and the last step equals hand-computed values |
| T9, T10 | A run stopped half-way and resumed gives bit-identical parameters; the same seed gives the same curve |
| T12 to T15 | The fits recover known exponents from synthetic data; bootstrap intervals cover the truth |
| T16 | Every planned run has exactly one finished record |

Every number the analysis reports is written to a facts file with the table, row and column it came from, and a checker rejects any document that contains a number that cannot be traced to that file, to the verified sheet of paper values or to the verified reference list. This report passes that check.

# CHAPTER 4 EXPERIMENTAL RESULTS AND DISCUSSION

## 4.1 Experiments Completed

All 109 frozen runs (89 grid runs and 20 slice runs) finished without divergence or failure, and every record carries the same git commit, which descends from the frozen design. After the main results, 7 further runs were declared in writing and then run (the addendum): a second seed for each 10^14 cell, so that its noise is measured rather than borrowed, and a learning-rate check at one 10^14 cell. Including the pilots and studies, 257 models were trained on one laptop with 10 CPU cores.

## 4.2 Seed Noise

Table 4.1 Seed-to-seed noise of the final validation loss by budget
| Budget (FLOPs) | Cells | Seeds per cell | Degrees of freedom | Seed sd per run | 95% upper bound |
| 1e12 | 2 | 6 | 10 | 1.09% | 1.91% |
| 3e12 | 5 | 6 | 25 | 2.09% | 2.88% |
| 1e13 | 7 | 4 | 21 | 1.53% | 2.18% |
| 3e13 | 7 | 2 | 7 | 0.79% | 1.62% |
| 1e14 (addendum) | 5 | 2 | 5 | 0.51% | – |

Pooled over all replicated cells, the loss of a single run varies by 1.66% between seeds (95% upper bound 2.01%, 63 degrees of freedom). This exceeds the 1% threshold of rule R5, so exponent differences below 0.1 are not interpreted. Averaging the seeds of a cell brings the largest standard deviation of a cell mean down to 0.85%. Noise falls as the budget grows, because longer runs leave the initial plateau reliably (Table 4.1).

## 4.3 IsoFLOP Profiles

Figure 4.1 is the central result of the experiment. At each budget, the loss first falls as the model grows, because a small model cannot use the data well, and then rises again, because a large model receives too little data. The minimum of each valley is that budget's compute-optimal model size, and it moves to larger models as compute grows (Table 4.2).

Figure 4.1 Final validation loss against model size at each budget (cell means), with the fitted IsoFLOP parabolas; vertical lines mark minima accepted under rule R6.

Table 4.2 IsoFLOP minima by budget
| Budget (FLOPs) | Sizes tested | N_opt (parameters) | D_opt (million characters) | Inside tested range |
| 1e12 | 2 | – | – | no (only two sizes) |
| 3e12 | 5 | 53,021 | 7.5 | yes |
| 1e13 | 7 | 104,905 | 13.2 | yes |
| 3e13 | 7 | 209,143 | 20.8 | yes |
| 1e14 | 5 | 540,902 | 27.8 | yes |

The valleys are lopsided: very large models trained on very little data lose more than a symmetric parabola predicts. This is one reason the IsoFLOP estimate is treated as an approximation and is cross-checked against the surface.

## 4.4 Compute-Optimal Allocation

Table 4.3 gives the pre-registered estimates. The surface frontier gives a = 0.832 [0.636, 0.958]. Under rule R3 this is consistent with Kaplan: Kaplan's 0.73 lies inside the interval and Hoffmann's 0.5 does not. The interval also contains Kaplan's fixed-batch value 0.88, which is the like-for-like reference for our design. The IsoFLOP minima give 0.659 [0.502, 0.869], also consistent with Kaplan, but only marginally, since the lower edge of the interval is 0.502. With the addendum's second seeds at 10^14, the IsoFLOP verdict becomes 'cannot distinguish'. Figure 4.2 shows the fitted relationships.

Table 4.3 Compute-optimal allocation exponents (95% intervals)
| Estimate | a (N_opt ∝ C^a) | b (D_opt ∝ C^b) | Rule R3 verdict |
| Surface frontier (pre-registered headline) | 0.832 [0.636, 0.958] | 0.213 [0.099, 0.398] | consistent with Kaplan |
| IsoFLOP minima | 0.659 [0.502, 0.869] | 0.376 [0.174, 0.525] | consistent with Kaplan (marginal) |
| Surface, grid + addendum | 0.816 [0.632, 0.959] | – | consistent with Kaplan |
| IsoFLOP, grid + addendum | 0.631 [0.440, 0.838] | – | cannot distinguish |

Figure 4.2 Compute-optimal model size (left) and data (right) against compute: surface frontier (line) and accepted IsoFLOP minima (squares), with reference slopes from Kaplan et al. and Hoffmann et al.

## 4.5 Robustness of the Exponent

A single exponent hides how much it depends on choices in the analysis. We therefore computed 35 estimates: three methods (surface, IsoFLOP, and IsoFLOP with a local three-point parabola), each on all cells, with each budget left out in turn, and without the runs shorter than 2,500 steps, for the original grid and for the grid with the addendum. Every point estimate lies from 0.596 to 0.911, and every one is above 0.5 (Figure 4.3); the interval edges range from 0.230 to 1.196. 23 of the 35 intervals exclude 0.5 and the rest include it, so the statement 'the exponent exceeds 0.5' holds for every point estimate but not for every interval.

Figure 4.3 Every estimate of the allocation exponent with its 95% interval, grouped by method (the full list is in docs/RESULTS.md).

The slope is not constant across budgets. The local exponents between consecutive IsoFLOP minima are 0.567, 0.628, 0.789 from the smallest to the largest pair of budgets, so the slope steepens towards 10^14. Leaving one budget out, the surface estimate ranges from 0.749 to 0.911 and the IsoFLOP estimate from 0.596 to 0.714. The surface method gives the higher values throughout. The learning-rate check at 10^14 found that half the rate was 1.99% worse and double the rate 0.91% worse than the rate used, so there is no evidence the LR is off at 1e14 (one cell tested).

## 4.6 Where the Fitted Surface Fails

The root-mean-square log residual of the surface fit is 1.83%, larger than the largest standard deviation of a cell mean (0.85%), so the formula does not describe every cell within its noise. The misfit is organised by budget: the mean residual is -1.87% at 10^12, +2.30% at 3·10^12 and +1.14% at 10^13, and close to zero at the larger budgets. It is not confined to short runs (Figure 4.4): of the 6 cells trained for fewer than 2,500 steps, only 2 are under-predicted by more than 2%, and the largest residuals include small models trained for 14,449 and 23,547 steps. Optimisation-limited short runs are therefore one candidate explanation, not an established finding. In synthetic data with a short-run penalty added to our fitted surface, the penalty biased a upward by at most 0.024 and left the coverage of the intervals at 0.93 or more. Because the real misfit is larger than the noise, the surface intervals are probably too narrow, which is why the range across methods is the headline result.

Figure 4.4 Surface-fit residual of every cell against its number of optimiser steps; the dotted line marks 2,500 steps.

## 4.7 Counting Conventions

Table 4.4 The allocation exponent under four counting conventions (RQ4)
| Convention | a [95% interval] | Paired difference Δa [95%] | Rule R4 |
| Non-embedding N, exact FLOPs (headline) | 0.832 [0.636, 0.958] | – | – |
| Non-embedding N, 6N FLOPs | 0.824 [0.620, 0.938] | -0.008 [-0.022, -0.002] | convention effect detected |
| Total N, exact FLOPs | 0.801 [0.596, 0.933] | -0.031 [-0.045, -0.020] | convention effect detected |
| Total N, 6N FLOPs | 0.805 [0.588, 0.935] | -0.027 [-0.044, -0.019] | convention effect detected |

The paired bootstrap detects small shifts of -0.031 to -0.008 (Table 4.4), but they are far below the 0.1 that rule R5 allows us to interpret, so no practical convention effect is claimed. This agrees with the explanation of Pearce and Song and of Porian et al.: with only 27 symbols, the embedding tables and the output layer that the conventions treat differently are a small part of our models.

## 4.8 Power Laws in Model Size and Data

With the data fixed at 15 million characters, the loss falls with model size as a power law with exponent 0.068 over 1.39 decades (R1: power law holds). Kaplan et al. report 0.076 for models trained to convergence on unlimited data (p. 4; 20, Eq. 1.1; Table 5), a different definition. With the model fixed at (4,80), the loss against data bends visibly (R1: not a clean power law (curvature)); its no-offset exponent of 0.143 should be read with that caveat (Figure 4.5). For RQ5, removing the offset E changes the RMS residual of the surface only from 0.0183 to 0.0203, less than the noise, yet moves α from 0.189 to 0.056: E is weakly identified by these data.

Figure 4.5 Loss against model size at 15 million characters (left) and against data for size (4,80) (right), with power-law fits without (dashed) and with (solid) an offset.

## 4.9 Held-out Test Split and Generated Text

After the analysis was final, the test split, which had never been used for any decision, was evaluated once for all 89 grid models. Test loss is on average 2.6% higher than validation loss, and the logarithms of the two correlate at 0.9999, so every ranking and conclusion is the same on held-out text.

Table 4.5 Text generated at the same compute (3·10^13 FLOPs) from the prompt 'the history of '
| Model | Cell-mean validation loss | Generated text (temperature 0.8, first characters) |
| Largest, (8,160), 1.9M characters | 1.6726 | the history of the pold has than to beliers s repations in fore latern counts and ta macy clar re absed the crose exper consived jomber as the euch origing in the us known a project care of mone is undence and one eight eight one  |
| Compute-optimal, (3,80), 19.0M characters | 1.3544 | the history of the time has that the estable is position use of larget council in th center control sequently have an encouraged tom so all sometimes indical assembly by the project cliff an one nine six that the described of the  |

Table 4.5 illustrates what the losses mean. At the same compute, the oversized model trained on little text mixes real words with invented ones, while the compute-optimal model writes mostly real words. Both are single samples and only illustrate the difference.

## 4.10 Comparison with Published Results

Figure 4.6 places our estimates beside the published values, all read from the original papers with their locations (Table 4.6). The comparison that uses the same definition as ours is Kaplan's fixed-batch value 0.88, which lies inside our headline interval. Hoffmann's values use total parameters; our total-parameter convention moves a by less than 0.03. Absolute losses and the fitted constants E, A and B are not comparable, because the data, the tokenisation and the scale differ.

Figure 4.6 Our allocation exponents (95% intervals) beside published values read from the papers; scale, data and tokenisation differ.

Table 4.6 Allocation exponents compared, with the definition each uses
| Source | Definition | a | Same definition as ours? |
| Kaplan et al. [2], p. 5; 16; 20, Eq. 6.1; Figure 14 left; Table 6 (p_N) | non-embedding N; batch-adjusted compute | 0.73 | roughly |
| Kaplan et al. [2], p. 16, Figure 14 left (legend) | non-embedding N; fixed-batch compute | 0.88 | yes |
| Hoffmann et al. [3], p. 6; 8, Table 2 | IsoFLOP; total parameters | a = 0.49 (0.462, 0.534) | roughly |
| Hoffmann et al. [3], p. 7; 8, Table 2 | parametric surface; total parameters | a = 0.46 (0.454, 0.455) | roughly |
| Porian et al. [4], p. 5, Table 1 | Kaplan's procedure reproduced | OpenWebText2 0.864 (0.82, 0.90) | roughly |
| Porian et al. [4], p. 5, Table 1 | after all corrections | OpenWebText2 0.518 (0.49, 0.54) | roughly |
| This work (surface) | non-embedding N; exact fixed-batch compute | 0.832 [0.636, 0.958] | – |
| This work (IsoFLOP) | non-embedding N; exact fixed-batch compute | 0.659 [0.502, 0.869] | – |

## 4.11 Discussion

The experiment supports one conclusion firmly: at 24,736 to 2,460,320 parameters on character-level text, the compute-optimal model size grows faster with compute than the equal-split rule implies. Every estimate is above 0.5, and the pre-registered estimate is consistent with Kaplan's value under the rule fixed in advance. It does not support the stronger statement that Kaplan's allocation is correct and Hoffmann's wrong. The value of a depends on the estimator and on which budgets are included, several intervals include 0.5, and the fitted surface misfits the smallest budgets.

Several explanations for a larger exponent at this scale are possible, but this experiment varied none of them, so they remain candidates: the loss form does not fit the smallest budgets; the learning-rate model explains only part of the variation in the best learning rate (R^2 = 0.42), whereas Porian et al. show that per-size tuning lowers the exponent; our models are roughly ten thousand times smaller than those in the papers; and characters carry less information than word pieces. The experiment does rule out two explanations: the counting convention (Section 4.7), and noise in single runs, which the replicate seeds and the bootstraps account for.

The project also produced a methodological finding that is easy to overlook: the batch-size rule of the original plan would have produced a scaling law of the optimiser rather than of the model (Section 3.7). The same kind of hidden procedural effect is what Porian et al. found at large scale, and it is the strongest argument for running pilot studies and freezing the design before the main experiment.

# CHAPTER 5 CONCLUSION AND FUTURE WORK

## 5.1 Summary of the Work

We built a complete, tested pipeline for scaling-law experiments on a laptop CPU, from data preparation and a from-scratch GPT implementation with exact compute accounting to curve fitting, bootstrap inference and automatic verification of every reported number. Using it, we trained 257 models and measured the compute-optimal allocation of small character-level transformers under a design frozen before the main experiment.

## 5.2 Key Findings

- The compute-optimal model size grows with compute with an exponent a from 0.596 to 0.911 across all 35 estimates; every point estimate exceeds the equal-split value of 0.5.
- The pre-registered estimate, 0.832 [0.636, 0.958], is consistent with Kaplan under rule R3, and its interval also contains Kaplan's fixed-batch value 0.88.
- The IsoFLOP estimate is lower and less certain, and its verdict depends on the replicate seeds at the largest budget.
- Counting conventions change a by less than 0.03, too little to interpret here.
- The fitted loss surface misfits the smallest budgets, so its intervals are probably too narrow.
- A batch-size rule that ties batch size to data size can masquerade as a scaling law; the pilot caught it.

## 5.3 Limitations

- Scale: 24,736 to 2,460,320 parameters, one corpus, one architecture, context 128, character tokens, CPU only.
- Exponent intervals are wide, and the estimate depends on the method and on the budgets included.
- The learning rate comes from a fitted model, and the rates at the largest budget are extrapolated, although a check at one cell found no sign that they are wrong.
- The batch size was fixed by a fallback rule because the preferred rule could not be satisfied.
- The team recorded the design and the decision rules in advance, but not its expected results.

## 5.4 Future Scope

- Repeat the experiment on a GPU with models one to two orders of magnitude larger, to see whether the exponent moves towards 0.5 as Porian et al. and Pearce and Song predict.
- Tune the learning rate and batch size separately for each model size, the correction that Porian et al. found to matter most.
- Replace characters with a word-piece tokeniser and add a second corpus, to separate the effect of tokenisation from that of scale.
- Add Hoffmann's first approach (several training lengths per model size) and alternative loss forms that fit the smallest budgets better.
- Release the pipeline as a teaching tool: its tests, pre-registration and number checker apply to any small empirical machine-learning study.

# APPENDIX A  ACCEPTED / COMMUNICATED PAPERS

No paper based on this work has been accepted or communicated so far.

# APPENDIX B  RESULTS OF EVERY CELL

Table B.1 Final validation loss of every cell of the main grid (geometric mean over seeds)
| Budget (FLOPs) | Size (L, d) | D (million chars) | Steps | Seeds | Mean validation loss | Seed sd |
| 1e12 | (2,32) | 4.93 | 4,816 | 6 | 1.7218 | 0.66% |
| 1e12 | (2,48) | 2.41 | 2,354 | 6 | 1.7982 | 1.39% |
| 3e12 | (2,32) | 14.80 | 14,449 | 6 | 1.6656 | 1.92% |
| 3e12 | (2,48) | 7.23 | 7,064 | 6 | 1.5890 | 0.25% |
| 3e12 | (3,64) | 2.87 | 2,802 | 6 | 1.7217 | 1.32% |
| 3e12 | (3,80) | 1.89 | 1,850 | 6 | 1.9010 | 3.33% |
| 3e12 | (4,80) | 1.42 | 1,390 | 6 | 2.0105 | 2.29% |
| 1e13 | (2,32) | 49.32 | 48,165 | 4 | 1.5912 | 1.65% |
| 1e13 | (2,48) | 24.11 | 23,547 | 4 | 1.5358 | 2.25% |
| 1e13 | (3,64) | 9.57 | 9,342 | 4 | 1.4627 | 0.50% |
| 1e13 | (3,80) | 6.32 | 6,168 | 4 | 1.4917 | 1.62% |
| 1e13 | (4,80) | 4.75 | 4,636 | 4 | 1.5598 | 0.48% |
| 1e13 | (4,112) | 2.51 | 2,453 | 4 | 1.6477 | 1.74% |
| 1e13 | (6,128) | 1.30 | 1,268 | 4 | 1.9298 | 1.55% |
| 3e13 | (2,48) | 72.34 | 70,642 | 2 | 1.4388 | 0.68% |
| 3e13 | (3,64) | 28.70 | 28,028 | 2 | 1.3894 | 0.71% |
| 3e13 | (3,80) | 18.95 | 18,506 | 2 | 1.3544 | 1.25% |
| 3e13 | (4,80) | 14.24 | 13,909 | 2 | 1.3845 | 0.42% |
| 3e13 | (4,112) | 7.54 | 7,359 | 2 | 1.4141 | 1.23% |
| 3e13 | (6,128) | 3.90 | 3,805 | 2 | 1.4824 | 0.44% |
| 3e13 | (8,160) | 1.90 | 1,857 | 2 | 1.6726 | 0.16% |
| 1e14 | (3,80) | 63.17 | 61,689 | 1 | 1.3019 | – |
| 1e14 | (4,80) | 47.48 | 46,365 | 1 | 1.3227 | – |
| 1e14 | (4,112) | 25.12 | 24,531 | 1 | 1.3042 | – |
| 1e14 | (6,128) | 12.99 | 12,685 | 1 | 1.2996 | – |
| 1e14 | (8,160) | 6.34 | 6,192 | 1 | 1.3523 | – |

# APPENDIX C  REPRODUCIBILITY AND USE OF AI TOOLS

All code, run records, tables and figures are kept in the project repository (git tags protocol-v1, results-v1, addendum-v1 and submission). From a fresh clone with a new Python environment, the commands python tasks.py setup, tasks.py data, tasks.py test and tasks.py analyze, followed by the analysis and document scripts listed in the repository's README, regenerate every table; a fresh-clone run reproduced every fit table byte for byte (docs/REPRO.md). The paper values quoted in this report are recorded with their page and table in docs/PAPER_EXTRACTION.csv, and the references with the records used to check them in docs/REFERENCES.csv.

Use of AI tools. Team to finalise according to the department's policy. A coding assistant (Claude Code) was used to draft code and documents under the team's direction and under the automated tests described in Section 3.10; AI_USAGE.md in the repository lists what it produced. The team reviewed the code and the results and is responsible for the content of this report.

# REFERENCES

1. Hestness, J., Narang, S., Ardalani, N., Diamos, G., Jun, H., Kianinejad, H., Patwary, M.M.A., Yang, Y. and Zhou, Y., 2017. Deep learning scaling is predictable, empirically. arXiv preprint arXiv:1712.00409.
2. Kaplan, J., McCandlish, S., Henighan, T., Brown, T.B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J. and Amodei, D., 2020. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361.
3. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al., 2022. Training compute-optimal large language models. arXiv preprint arXiv:2203.15556.
4. Porian, T., Wortsman, M., Jitsev, J., Schmidt, L. and Carmon, Y., 2024. Resolving discrepancies in compute-optimal scaling of language models. arXiv preprint arXiv:2406.19146.
5. Pearce, T. and Song, J., 2024. Reconciling Kaplan and Chinchilla scaling laws. Transactions on Machine Learning Research. arXiv preprint arXiv:2406.12907.
6. Besiroglu, T., Erdil, E., Barnett, M. and You, J., 2024. Chinchilla scaling: A replication attempt. arXiv preprint arXiv:2404.10102.
7. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, L. and Polosukhin, I., 2017. Attention is all you need. arXiv preprint arXiv:1706.03762.
8. Al-Rfou, R., Choe, D., Constant, N., Guo, M. and Jones, L., 2018. Character-level language modeling with deeper self-attention. arXiv preprint arXiv:1808.04444.
9. Loshchilov, I. and Hutter, F., 2019. Decoupled weight decay regularization. In International Conference on Learning Representations (ICLR). arXiv preprint arXiv:1711.05101.
10. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al., 2019. PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems (NeurIPS). arXiv preprint arXiv:1912.01703.
11. Efron, B., 1979. Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 7(1), pp.1-26.
12. Nosek, B.A., Ebersole, C.R., DeHaven, A.C. and Mellor, D.T., 2018. The preregistration revolution. Proceedings of the National Academy of Sciences, 115(11), pp.2600-2606.
13. Mahoney, M., n.d. About the test data. [Online] Available at: http://mattmahoney.net/dc/textdata.html [Accessed 23 October 2026].

