## 1. Scaling Laws in Miniature
Compute-optimal allocation in small character-level transformers
Department of Computer Science and Engineering · Birla Institute of Technology, Mesra
B.Tech Computer Science and Engineering · Minor Project
Introduce the team and the guide. One sentence on the topic: how a fixed compute budget should be split between a bigger model and more training data, measured on small models we trained ourselves.
- TEAM  (TEAM)
- TEAM  (TEAM)
- TEAM  (TEAM)
- TEAM
- TEAM
- Department of CSE, BIT Mesra

## 2. Two landmark papers disagree on how to spend compute
Motivation and background
Sources: [1] p. 16 and Table 6; [3] Table 1; [2] Table 2.
Kaplan found the best model size grows almost as fast as compute; Chinchilla (Hoffmann) found model and data should grow equally. Porian later reproduced Kaplan's high value and removed most of the gap by changing the procedure. So the question is: what do careful measurements give, and how much does the procedure matter?
- Loss falls as a power law in model size, data and compute
- A fixed budget C ≈ 6ND forces a choice: bigger model or more data
- The answer is the exponent a in N_opt ∝ C^a
- Kaplan et al. [1]: grow the model faster than the data
- Hoffmann et al. [2]: grow both equally (a ≈ 0.5)
Chart: published allocation exponents a (read from the papers)
- Kaplan, fixed batch: 0.88
- Kaplan, batch-adjusted: 0.73
- Porian, Kaplan reproduced: 0.864
- Porian, after corrections: 0.518
- Hoffmann, approach 1: 0.5
- Hoffmann, approach 2: 0.49
- Hoffmann, approach 3: 0.46

## 3. Measure the exponent ourselves, under rules fixed in advance
Objectives of the work
Objectives
Research questions
The main question is RQ3. RQ1 and RQ2 check the basic power laws, RQ4 tests the counting explanation proposed in the literature, and RQ5 checks whether the loss formula needs a floor term.
- Build and test a GPT-style model and training pipeline for a laptop CPU
- Run a compute-controlled grid with exact FLOP counting
- Estimate a and b with two methods and 95% intervals
- Compare with paper values checked against the PDFs
- Make every number traceable and reproducible
- RQ1: is loss a power law in model size?
- RQ2: is loss a power law in data?
- RQ3: how do N_opt and D_opt grow with compute? (main)
- RQ4: do counting conventions change a?
- RQ5: does an irreducible offset E matter?

## 4. Three phases: design, experiment, analysis and verification
Methodology
The design and the decision rules were frozen (git tag protocol-v1) before any main run.
Design: data, model, exact compute counting, pilots, then freeze. Experiment: every planned run, each writing a record. Analysis: fits, bootstrap intervals, pre-written decision rules, then verification of the paper values, a hostile audit and a rebuild from a fresh clone.

## 5. 26 cells of budget × model size, 89 runs
Methodology: data, model and grid
Each cell is one compute budget and one model size; the data follows from D = C / FLOPs per character. Cells need between 1 and 90 million characters. Attention adds 33% on top of 6N for the smallest model, which is why we count FLOPs exactly. Triangles mark the optimum.
- text8: 100,000,000 characters of Wikipedia, 27 symbols [4]
- Pre-LayerNorm GPT [5]: 8 sizes, 24,736 to 2,460,320 parameters
- Exact FLOPs: 3(2N + 2·L·ctx·d + 2·V·d)
- Each model reads its data once
- Seeds per cell: 6, 6, 4, 2, 1 (short runs are noisier)

## 6. Two estimators, two bootstraps, rules written down first
Methodology: fitting and decision rules
Fitting the scaling law
Uncertainty and verdicts
Both estimators are the ones used by Hoffmann et al. The bootstrap refits everything thousands of times on simulated data to get intervals. The decision rules decide the wording in advance, so we cannot choose a favourable phrasing after seeing the numbers.
- Surface L = E + A/N^α + B/D^β, fitted as in [2]
- Huber loss on log loss, L-BFGS-B, 60 starts
- Frontier: minimise L at each budget → slope a
- IsoFLOP: parabola per budget → N_opt → slope a
- Noise and case bootstraps [6]; wider 95% interval
- R3: 'consistent with Kaplan' if 0.73 is inside and 0.5 outside
- R5: differences below 0.1 not interpreted (noise > 1%)
- R6: an IsoFLOP minimum must lie inside the tested sizes
- Rules fixed before the runs [7]

## 7. Tools and techniques
Tools and techniques used
Everything runs on one laptop CPU. The quality tools matter as much as the model: the tests check the causal mask, parameter and FLOP counts, and bit-identical resume; the number checker rejects any figure in our documents that cannot be traced to a result file.
| Category | Tools and techniques | Used for |
| Language and libraries | Python 3.13 · PyTorch 2.14 (CPU) [8] · NumPy · SciPy · pandas · Matplotlib | Model, training, fitting, figures |
| Model and training | Decoder-only transformer · AdamW [9] · warmup + cosine schedule | Character-level language model |
| Fitting | Huber loss · L-BFGS-B multi-start · least squares in log space | Loss surface, IsoFLOP parabolas |
| Statistics | Noise and stratified case bootstrap · paired differences | 95% intervals, convention tests |
| Experiment design | Pre-registration · replicate seeds · declared addendum | Protection from hindsight |
| Engineering | Process pool with locks · checkpoints · atomic writes | Unattended, resumable runs |
| Quality | pytest test suite · number checker · git tags | Correctness and traceability |
| AI assistance | Claude Code (coding assistant) | Drafting code and documents under the tests |

## 8. The pilot caught a batch-size artefact before the main runs
Results and discussion
Had we kept the plan's batch rule, our scaling law would have measured the optimiser, not the model. This is the same kind of procedural effect Porian et al. found at large scale, and it is why the design was only frozen after the pilots.
- Original plan: batch size grew with the amount of data
- Same model, same data: loss moved 0.22 nats with batch size alone
- That is 7.3× the 2-sd seed noise
- The loss tracked optimiser steps, not model size or data
- Fix: a batch study chose 1,024 characters per step

## 9. Each budget has a best model size, and it grows with compute
Results and discussion
Small models cannot use the data; big models get too little data. The bottom of each valley is that budget's compute-optimal size. Read the four optimum sizes: they grow roughly tenfold over a hundredfold increase in compute.
- Loss first falls, then rises, as the model grows
- Best size (parameters) by budget:
- 3e12: 53,021
- 1e13: 104,905
- 3e13: 209,143
- 1e14: 540,902

## 10. The best model size grows faster than Chinchilla's rule
Results and discussion
Compute-optimal N (left) and D (right) against compute.
The headline interval contains Kaplan's 0.73 and also 0.88, which is Kaplan's value for a fixed batch, the setting we use. The IsoFLOP estimate is lower and only just excludes 0.5; with the extra seeds at the largest budget its verdict becomes 'cannot distinguish'.
- 0.832: pre-registered surface estimate [0.636, 0.958]: consistent with Kaplan
- 0.659: IsoFLOP [0.502, 0.869]: consistent with Kaplan, marginally
- 0.5: Chinchilla's value lies outside the headline interval

## 11. Every estimate exceeds 0.5; the value depends on the method
Results and discussion
We repeated the estimate with each budget left out, without the short runs, with three methods, and with the extra seeds. All 35 point estimates are above 0.5. The fitted formula misses the smallest budgets by more than the noise, so we report the range rather than one number.
- 35 estimates: a from 0.596 to 0.911
- 23 of 35 intervals exclude 0.5
- Slope steepens with budget: 0.567 → 0.789
- Surface misfit 1.83% vs cell noise 0.85%
- LR check at 1e14: no evidence the LR is off at 1e14 (one cell tested)

## 12. The other research questions
Results and discussion
Counting conventions barely matter here because, with only 27 symbols, the embeddings and the output layer that the conventions treat differently are a small part of our models. That agrees with Pearce and Song's explanation of the gap.
| Question | Finding | Verdict |
| RQ1: power law in model size | exponent 0.068 at 15M characters | power law holds |
| RQ2: power law in data | exponent 0.143, visibly curved | not a clean power law (curvature) |
| RQ4: counting conventions | a shifts by -0.031 to -0.008 | detectable, below the 0.1 we may interpret |
| RQ5: offset E | RMS 0.0183 with E, 0.0203 without | weakly identified |
| Held-out test text | test/validation ratio 1.0257, correlation 0.9999 | conclusions unchanged |

## 13. What the result means, and what it does not
Results and discussion
Our 95% intervals: surface [0.636, 0.958]; IsoFLOP [0.502, 0.869].
Our models are about ten thousand times smaller than those in the papers and read characters, not words. Porian et al. show that per-size tuning lowers the exponent, and we did not tune per size. So we report a measurement of this regime, not a verdict on the papers.
- Like-for-like reference: Kaplan's fixed-batch 0.88, inside our interval
- Supported: model-leaning allocation at this scale
- Not supported: 'Kaplan right, Chinchilla wrong'
- Untested candidates: scale, characters vs words, per-size LR tuning
- Ruled out: counting conventions, single-run noise
Chart: our estimates beside the published ones
- Ours: loss surface: 0.832
- Ours: IsoFLOP: 0.659
- Kaplan, fixed batch: 0.88
- Kaplan, batch-adjusted: 0.73
- Porian, after corrections: 0.518
- Hoffmann, IsoFLOP: 0.49

## 14. Conclusion and future work
Conclusion and future work
Conclusion
Future work
Close with the one-sentence result: at this scale the best model size grows faster than Chinchilla's rule, the exact rate depends on the method, and the experiment is fully traceable. Future work tests whether the exponent moves towards 0.5 at larger scale.
- a from 0.596 to 0.911, all above 0.5
- Pre-registered estimate 0.832: consistent with Kaplan
- Conventions change a by less than 0.03
- A batch rule can fake a scaling law
- Every number traced; rebuilt from a fresh clone
- Larger models on a GPU
- Per-size learning-rate and batch tuning
- Word-piece tokeniser and a second corpus
- Several training lengths per size (approach 1)
- Loss forms that fit the smallest budgets

## 15. References
References
All figures and charts are the authors' own, generated from the project's results.
All paper values used in the slides were read from the original PDFs and checked a second time.
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T.B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J. and Amodei, D., 2020. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al., 2022. Training compute-optimal large language models. arXiv preprint arXiv:2203.15556.
- Porian, T., Wortsman, M., Jitsev, J., Schmidt, L. and Carmon, Y., 2024. Resolving discrepancies in compute-optimal scaling of language models. arXiv preprint arXiv:2406.19146.
- Mahoney, M., n.d. About the test data. [Online] Available at: http://mattmahoney.net/dc/textdata.html [Accessed 23 October 2026].
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, L. and Polosukhin, I., 2017. Attention is all you need. arXiv preprint arXiv:1706.03762.
- Efron, B., 1979. Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 7(1), pp.1-26.
- Nosek, B.A., Ebersole, C.R., DeHaven, A.C. and Mellor, D.T., 2018. The preregistration revolution. Proceedings of the National Academy of Sciences, 115(11), pp.2600-2606.
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al., 2019. PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems (NeurIPS). arXiv preprint arXiv:1912.01703.
- Loshchilov, I. and Hutter, F., 2019. Decoupled weight decay regularization. In International Conference on Learning Representations (ICLR). arXiv preprint arXiv:1711.05101.
