# Paper verification: pass 1 vs pass 2

Pass 1: values read from the PDFs (pypdf text, with rendered pages checked where the text layer dropped decimal points; Hoffmann Table 2, Eq. 10 and Kaplan Figure 14 were read from rendered images). Pass 2: `python scripts/verify_papers.py`, using a different text engine (pdfium), checks that every numeric token of every row appears on its stated page, and lists all pages where each token occurs.

Limitation: both passes were made by the same agent, so pass 2 is a mechanical cross-check, not an independent human re-extraction. Two team members must still spot-check the values used on slides (docs/HUMAN_TODO.md).

Rows: 35. Pass 2 failures: 0.

Human spot-check (docs/HUMAN_TODO.md item 2): each checker writes initials and date in their column.

| id | quantity | value as printed | stated page(s) | pass 2 | pages where each token occurs | checker 1 | checker 2 |
|---|---|---|---|---|---|---|---|
| K1 | alpha_N | 0.076 | 4; 20 | pass: all numeric tokens on stated pages | 0.076: p4,11,20,26 |  |  |
| K2 | alpha_D | 0.095 | 4; 20 | pass: all numeric tokens on stated pages | 0.095: p4,17,20 |  |  |
| K3 | alpha_D (joint L(N,D) fit) | 0.103 | 11 | pass: all numeric tokens on stated pages | 0.103: p11 |  |  |
| K4 | alpha_C_min | 0.050 | 4; 15; 20 | pass: all numeric tokens on stated pages | 0.050: p4,15,17,20 |  |  |
| K5 | a (N_opt ~ C_min^a) | 0.73 | 5; 16; 20 | pass: all numeric tokens on stated pages | 0.73: p5,16,20 |  |  |
| K6 | a (N_opt ~ C^a), fixed batch | 0.88 | 16 | pass: all numeric tokens on stated pages | 0.88: p16 |  |  |
| K7 | a predicted from L(N, S_min) | 0.71 | 16 | pass: all numeric tokens on stated pages | 0.71: p16 |  |  |
| K8 | b (D_opt ~ C_min^b) | 0.27 | 3; 20 | pass: all numeric tokens on stated pages | 0.27: p3,20 |  |  |
| K9 | forward FLOPs per token | C_forward = 2N + 2 n_layer n_ctx d_model | 6; 7 | no numeric token (text claim; checked by reading) |  |  |  |
| K10 | range of models and data | 768 to 1.5 billion non-embedding parameters; 22 million to 23 billion tokens | 7 | pass: all numeric tokens on stated pages | 1.5: p5,6,7,8,10,11,12,15,17,18,22,27,29,30 |  |  |
| K11 | learning-rate schedule and batch | 3000 step linear warmup followed by a cosine decay to zero; 512 sequences of 1024 tokens | 7 | no numeric token (text claim; checked by reading) |  |  |  |
| H1 | a, b approach 1 | a = 0.50 (0.488, 0.502); b = 0.50 (0.501, 0.512) | 5; 8 | pass: all numeric tokens on stated pages | 0.50: p5,8,17,24; 0.488: p8; 0.502: p8; 0.501: p8; 0.512: p8 |  |  |
| H2 | a, b approach 2 (IsoFLOP) | a = 0.49 (0.462, 0.534); b = 0.51 (0.483, 0.529) | 6; 8 | pass: all numeric tokens on stated pages | 0.49: p6,8; 0.462: p8; 0.534: p8; 0.51: p6,8; 0.483: p8; 0.529: p8 |  |  |
| H3 | a, b approach 3 (parametric) | a = 0.46 (0.454, 0.455); b = 0.54 (0.542, 0.543) | 7; 8 | pass: all numeric tokens on stated pages | 0.46: p7,8; 0.454: p8; 0.455: p8; 0.54: p7,8; 0.542: p8; 0.543: p8 |  |  |
| H4 | parametric constants | E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28 | 25 | pass: all numeric tokens on stated pages | 1.69: p25; 406.4: p25; 410.7: p25; 0.34: p25; 0.28: p25 |  |  |
| H5 | fitting procedure | Huber delta = 10^-3 on log loss; L-BFGS from a grid of initialisations | 6; 25 | no numeric token (text claim; checked by reading) |  |  |  |
| H6 | approach 2 budgets | 9 budgets from 6 x 10^18 to 3 x 10^21 FLOPs | 5 | no numeric token (text claim; checked by reading) |  |  |  |
| H7 | scale | over 400 models, 70 million to over 16 billion parameters, 5 to 500 billion tokens | 1 | no numeric token (text claim; checked by reading) |  |  |  |
| H8 | FLOP and parameter counting | all training FLOPs including embeddings; embeddings counted in total parameters; ratio to 6ND between 0.99 and 1.10 | 27; 28 | pass: all numeric tokens on stated pages | 0.99: p28; 1.10: p28 |  |  |
| H9 | schedule findings | cosine cycle matched to steps; overshoot by more than 25% noticeably degrades; 10x decay slightly better than decay to 0 | 22; 24 | no numeric token (text claim; checked by reading) |  |  |  |
| P1 | Kaplan exponent as quoted by Porian | Kaplan et al. WebText2 0.88; Adjusted Kaplan et al. WebText2 0.73 | 4; 5 | pass: all numeric tokens on stated pages | 0.88: p4,5,10; 0.73: p5,7,9,10,16,27 |  |  |
| P2 | a reproducing Kaplan | OpenWebText2 0.864 (0.82, 0.90); RefinedWeb 0.835 (0.82, 0.85) | 5 | pass: all numeric tokens on stated pages | 0.864: p5,23; 0.82: p2,5,22,23; 0.90: p5,23; 0.835: p2,5,22; 0.85: p2,5,22 |  |  |
| P3 | a after counting last-layer FLOPs | OpenWebText2 0.699 (0.66, 0.72); RefinedWeb 0.706 (0.69, 0.72) | 5 | pass: all numeric tokens on stated pages | 0.699: p5,23; 0.66: p5,23; 0.72: p2,5,22,23,28; 0.706: p2,5,22; 0.69: p2,5,22 |  |  |
| P4 | a after correcting warmup | OpenWebText2 0.603 (0.57, 0.63); RefinedWeb 0.602 (0.59, 0.62) | 5 | pass: all numeric tokens on stated pages | 0.603: p5,23; 0.57: p5,6,23; 0.63: p5,16,23; 0.602: p2,5,22; 0.59: p2,5,16,22; 0.62: p2,5,22,23 |  |  |
| P5 | a with cosine decay | OpenWebText2 0.574 (0.54, 0.61); RefinedWeb 0.571 (0.56, 0.59) | 5 | pass: all numeric tokens on stated pages | 0.574: p5,23; 0.54: p5,8,23; 0.61: p5,16,23; 0.571: p2,5,22; 0.56: p2,5,8,16,22; 0.59: p2,5,16,22 |  |  |
| P6 | a with optimizer tuning (no decay) | OpenWebText2 0.518 (0.49, 0.54); RefinedWeb 0.497 (0.49, 0.50) | 5 | pass: all numeric tokens on stated pages | 0.518: p5,23; 0.49: p2,5,17,22,23; 0.54: p5,8,23; 0.497: p2,5,22; 0.50: p2,5,8,16,22,26,27,29 |  |  |
| P7 | a reproducing adjusted Kaplan | RefinedWeb 0.717 (0.71, 0.72) | 5; 7 | pass: all numeric tokens on stated pages | 0.717: p5,7,16; 0.71: p5; 0.72: p2,5,22,23,28 |  |  |
| P8 | warmup heuristic | warmup = minimum of the model size N and 20% of the total token budget | 5; 6 | no numeric token (text claim; checked by reading) |  |  |  |
| P9 | beta2 | beta2 = 0.95 suboptimal at small batch sizes; 0.99 and 0.999 improve performance | 1; 2; 6 | pass: all numeric tokens on stated pages | 0.95: p2,6,7,18,25; 0.99: p6,7,18,25; 0.999: p5,6,7,25 |  |  |
| P10 | per-size tuning fits | LR = 3.7 N^-0.36 (R^2 = 0.997); BS = 0.00037 N^0.703 (R^2 = 0.986) | 6; 7 | pass: all numeric tokens on stated pages | 3.7: p7,9,11,13,16,17,18,19,22,23; 0.36: p7; 0.997: p5,7; 0.00037: p7; 0.703: p7; 0.986: p7 |  |  |
| P11 | learning-rate decay | careful learning-rate decay is not essential for the validity of the scaling law | 1; 7 | no numeric token (text claim; checked by reading) |  |  |  |
| P12 | setup | 16 models from 5M to 901M parameters; OpenWebText2 (~30B tokens) and RefinedWeb (~600B tokens) | 4 | no numeric token (text claim; checked by reading) |  |  |  |
| S1 | main claim | much of the Kaplan-Chinchilla discrepancy comes from counting non-embedding rather than total parameters, at small scale | 1 | no numeric token (text claim; checked by reading) |  |  |  |
| S2 | recommendation | use total parameters and total compute, and an offset in the compute-loss relationship | 1; 2 | no numeric token (text claim; checked by reading) |  |  |  |
| S3 | simulated coefficients | 0.51 with total parameters (close to 0.50); local 0.78 with non-embedding parameters (close to 0.73) | 1 | pass: all numeric tokens on stated pages | 0.51: p1,3,9; 0.50: p1,2,3,9; 0.78: p1,4,7,8; 0.73: p1,3,4,7,8,9 |  |  |
