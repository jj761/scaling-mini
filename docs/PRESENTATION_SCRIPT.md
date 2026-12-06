# Presentation script: Scaling Laws in Miniature

## Slide 1: Title (Speaker 1)

Good morning, respected professors. We are [names], and our minor project, under the guidance of Dr. Vandana Bhattacharjee, is called Scaling Laws in Miniature: compute-optimal allocation in small character-level transformers.

In one line: we measured how a fixed training budget should be split between the size of a model and the amount of text it reads, using small GPT models that we built and trained ourselves on a laptop CPU.

Numbers to remember:
- Speakers: speaker 1 slides 1–5, speaker 2 6–10, speaker 3 11–15

## Slide 2: Motivation (Speaker 1)

Let me start with the problem. A language model reads text and predicts the next character. We score it with the loss: the average of minus the log of the probability it gave to the correct next character, measured in nats. Lower is better. Guessing at random among our 27 symbols gives about 3.3 nats; our best model reaches 1.30.

Training costs compute, counted in floating-point operations, or FLOPs. For a transformer with N parameters trained on D tokens, the cost is roughly 6 × N × D: about 2N per token for the forward pass and 4N for the backward pass. So if the budget C is fixed, N times D is fixed: a bigger model must read less text.

 Too small a model cannot absorb the data; too big a model sees too little of it. Somewhere in between is one split with the lowest loss: the compute-optimal model size.

As the budget grows, the best model size grows as C to the power a, and the best amount of data as C to the power b. If compute grows ten times, the best model grows ten to the power a times. With a equal to 0.5, model and data each grow about 3.2 times; with a equal to 0.83, the model grows about 6.8 times and the data only about 1.5 times. That one exponent decides how a training budget should be spent, and our whole project measures it.

Numbers to remember:
- Random guessing: ln 27 = 3.30 nats; our best: 1.2996 nats (1.875 bits per character)
- C ≈ 6ND: 2N forward + 4N backward per token
- 10× compute: a = 0.5 → model ×3.16, data ×3.16; a = 0.83 → model ×6.76, data ×1.48

Q: Why is the backward pass 4N?
A: Each layer needs two more matrix products of the same size: one for the gradient with respect to its input, to pass the error back, and one for the gradient with respect to its weights, to update them.

Q: What does 'compute-optimal' mean?
A: The model size that gives the lowest loss for a given compute budget.

## Slide 3: Background (Speaker 1)

Two landmark papers disagree on this exponent. Kaplan and colleagues, 2020, trained models up to 1.5 billion non-embedding parameters. They report a equal to 0.73 against batch-adjusted compute, and 0.88 against the compute their fixed batch size actually used, which is exactly how our experiment is set up. Their advice: put most extra compute into model size.

Hoffmann and colleagues, 2022, the Chinchilla paper, trained over 400 models up to more than 16 billion parameters and estimated a three ways: 0.50, 0.49 and 0.46. Their advice: grow model and data equally. While extracting these values, we noticed that the third estimate, 0.46, lies outside its own printed interval.

 Later work explains much of the gap. Porian and colleagues, 2024, reproduced Kaplan's setup at 0.864, then applied four corrections one at a time: counting the output layer's compute, 0.699; fixing the warmup, 0.603; matching the cosine decay to each run's length, 0.574; and tuning the optimiser for each model size, 0.518, essentially Chinchilla's value. Pearce and Song showed that counting non-embedding instead of total parameters at small scale turns 0.51 into a local 0.78.

The takeaway: an exponent cannot be judged without knowing exactly how it was measured and counted.

Numbers to remember:
- Kaplan: 0.73 (batch-adjusted), 0.88 (fixed batch, like ours)
- Hoffmann: 0.50, 0.49, 0.46; 0.46 lies outside its own interval (0.454, 0.455)
- Porian (OpenWebText2): 0.864 → 0.699 → 0.603 → 0.574 → 0.518
- Pearce & Song: 0.51 with total parameters, local 0.78 with non-embedding

Q: What is batch-adjusted compute?
A: Kaplan's C_min: the compute a run would need at an ideal batch size. We use a fixed batch, so his fixed-batch value, 0.88, is the like-for-like comparison.

Q: Who found that 0.46 lies outside its interval?
A: We noticed it in Hoffmann's Table 2 while extracting values. Besiroglu et al. separately found the approach-3 intervals implausibly narrow.

## Slide 4: Objectives (Speaker 1)

This leads to our research gap. Among the studies we reviewed, none is a small, fully recorded experiment that varies these choices, measures their effect with uncertainty, and checks that definitions match before comparing. Being small is what makes this possible: we can repeat runs with different seeds, keep every run, and refit under different choices, which large studies cannot afford.

So we set out to measure a ourselves, with every choice recorded. Our six objectives: build and test our own GPT-style model and pipeline on a laptop CPU; design a compute-controlled experiment and freeze it before the main runs; measure a and b two independent ways, with uncertainty; test counting conventions; compare with published values only where definitions match; and make every number traceable and reproducible.

 These give five research questions. RQ3 is the main one: how do the best model size and the best amount of data grow with compute? RQ1 and RQ2 ask whether loss follows a power law in model size and in data, RQ4 whether counting conventions change a, and RQ5 whether the irreducible loss, the floor no model can get below, matters at our scale.

Numbers to remember:
- Say 'among the studies we reviewed', not 'no one has ever'
- RQ3 = main question; RQ1/RQ2 = power laws; RQ4 = conventions; RQ5 = offset E

Q: How do you know nobody did this?
A: We don't claim that; among the studies we reviewed, none does all of it. The point is that a small study can afford repetition and full records that large ones cannot.

## Slide 5: Methodology (Speaker 1)

Here is our pipeline in eight steps.  We take the text8 corpus, build a GPT in eight sizes, and cross them with five compute budgets, which leaves 26 usable cells. my colleague will detail these steps.

 Step four, the pilot study, changed our design. Our first plan set the batch size from the data size. In the pilot, with the model and data fixed, changing only the batch size moved the loss from 1.637 to 1.996 nats. The 0.22-nat deviation is 7.3 times the two-standard-deviation seed noise. A bigger batch means fewer weight updates, and in these short runs, only 289 to 3,010 optimiser steps, the loss followed the number of updates, not model size or data. A law fitted to that would describe the optimiser, not the model: a fake scaling law.

So we ran a separate batch study: three cells, four batch sizes, three learning rates each. No batch won everywhere, so a fallback rule fixed in advance, minimax regret, chose the batch with the least-bad worst case: 1,024 characters per step, never more than 1.19% worse than the best. The pilots also gave us our learning-rate formula and showed that short runs are noisier, so they get more seeds.

Only then did we freeze the design and six decision rules, tagged protocol-v1 in git, before the main runs. Then we trained 89 grid runs and 20 slice runs, estimated a two ways with bootstrap intervals, and worded every verdict using the frozen rules. My colleague will now take you through the details.

Numbers to remember:
- Pilot: 1.637 / 1.774 / 1.996 nats at 4,096 / 8,192 / 16,384 characters per step
- 0.22 nats = 7.3× the 2-sd seed noise; pilot runs had 289 to 3,010 steps
- Batch study: 3 cells × 4 batches × 3 learning rates; 1,024 chosen, worst case 1.19%
- Frozen at git tag protocol-v1; then 89 grid + 20 slice runs

Q: Why freeze the design before the main runs?
A: So we could not choose the method, the cells or the wording after seeing which gives the nicest answer. Every later change is logged with a date.

Q: Why 1,024 and not the best batch?
A: No batch was best at every cell. 1,024 had the smallest worst case, under a rule we fixed before the study.

## Slide 6: Tools and techniques (Speaker 2)

Thank you. Everything runs in Python 3.13 and PyTorch 2.14 on one laptop CPU with 10 cores, with NumPy, SciPy and pandas for the analysis. Training uses AdamW with beta-one 0.9 and beta-two 0.99, weight decay 0.1 and gradient clipping at 1.0; a linear warmup, then cosine decay to 10% of the peak at each run's own last step; 1,024 characters per step, in 32-bit floating point. The peak learning rate comes from a formula fitted on 13 pilot cells. Its R-squared is only 0.42, and we report that as a limitation.

 We estimate a in two ways. Method one is the parametric loss surface from Chinchilla's third approach: L equals E plus A over N to the alpha plus B over D to the beta, where E is the irreducible loss. We fit it with a Huber loss and 60 random starts, then at each budget find the model size with the lowest predicted loss. Method two is IsoFLOP: at each budget, fit a parabola to loss against log N and take its lowest point. In both, a is the slope of the log of the best N against the log of C.

Numbers to remember:
- AdamW β₁ 0.9, β₂ 0.99, weight decay 0.1, clip 1.0; cosine to 10%
- LR formula: 13 cells, R² = 0.42
- Surface: Huber δ = 10⁻³, L-BFGS-B, 60 random starts

Q: Why a Huber loss?
A: It is squared for small errors and linear for large ones, so one badly fitting cell cannot dominate the fit. Hoffmann et al. used the same choice.

Q: Why 60 random starts?
A: The fitting objective has several local minima, so one start can get stuck.

## Slide 7: Data and model (Speaker 2)

A closer look at the data and the model. text8 is the first 10^8 characters of cleaned English Wikipedia, only a to z and space, so 27 symbols. It is split into continuous blocks of 90, 5 and 5 million characters for training, validation and test, checked with SHA-256 hashes, and the test split was used exactly once, after the analysis was final. Each run reads each 128-character window at most once, so more data always means new text.

 The model is a pre-LayerNorm decoder-only transformer written from scratch: character and position embeddings, then L identical blocks. Each block has causal self-attention, so a position only sees earlier characters, with heads of size 16, and an MLP four times wider with GELU, each behind a LayerNorm and inside a residual connection. The output layer reuses the input embedding. Each block has 12 d-squared plus 2 d parameters, so N equals L times 12 d-squared plus 2 d, plus d: from 24,736 for 2 layers of width 32 to 2,460,320 for 8 layers of width 160. These are non-embedding counts, Kaplan's convention.

Numbers to remember:
- Context 128 characters; head size 16; MLP 4d with GELU; tied output; no bias, no dropout
- N = L(12d² + 2d) + d: 4d² attention + 8d² MLP + 2d LayerNorms per block
- (2,32): 24,736 · (8,160): 2,460,320

Q: Why a contiguous split and not a random one?
A: Neighbouring sentences from one article would land in different splits and leak information. Continuous blocks keep the splits apart.

Q: Why no repeated data?
A: Repeated text is worth less than new text, so repetition would mix 'more data' with 'more passes over the same data'.

## Slide 8: Compute grid (Speaker 2)

How do we count compute? The usual 6N rule ignores attention and the output layer. We count FLOPs per character exactly: three times the sum of 2N for the weights, 2 times layers times context times width for attention, and 2 times vocabulary times width for the output layer; the factor three covers forward and backward. For the smallest model this is 202,752 FLOPs per character, and attention alone adds 33% on top of 6N. That share shrinks as models get wider, so 6N would treat model sizes unequally.

A budget C then fixes the data: D equals C divided by the cost per character. We keep a cell only if D is at least 1 million characters, enough optimiser steps, and at most 90 million, the training split, so no text repeats.  That leaves 26 of the 40 combinations. The numbers in the grid are seeds per cell, 6, 6, 4, 2 and 1 from the smallest budget up, because short runs are noisier: 89 grid runs. A cell's loss is the geometric mean over its seeds. Another 20 slice runs answer RQ1 and RQ2.

Numbers to remember:
- f = 3 · (2N + 2·L·n_ctx·d + 2·V·d); n_ctx = 128, V = 27
- (2,32): f = 202,752; attention 24% of f, +33% over 6N; output layer at most 2.6%
- Cells per budget 2 + 5 + 7 + 7 + 5 = 26; runs 2·6 + 5·6 + 7·4 + 7·2 + 5·1 = 89

Q: Why the geometric mean over seeds?
A: Noise is roughly proportional to the loss, and the fits work on the log of the loss; the geometric mean is the average on that log scale.

Q: What does 6N give instead of exact?
A: a = 0.824 instead of 0.832: a small change here, but 6N under-counts the smallest model's compute by about a quarter.

## Slide 9: IsoFLOP results (Speaker 2)

Now the results.  Each curve is one compute budget. As the model grows, the loss first falls, because a small model cannot use its data, then rises, because a big model gets too little data. The bottom of each valley is the best model size for that budget, and it moves to the right as compute grows: from 53,021 parameters at 3·10^12 FLOPs, to 104,905, to 209,143, to 540,902 at 10^14. At the smallest budget only two sizes are feasible, so its minimum cannot be estimated.

Two pre-set rules matter here. Rule R6: a minimum counts only if it lies strictly inside the sizes we tested; otherwise it is an extrapolation. All four core budgets pass. Rule R5: seed-to-seed noise is 1.66% per run, above 1%, so we do not interpret differences in a smaller than 0.1. The valleys are also lopsided: oversized models do worse than a parabola predicts, which is why we cross-check this method with the loss surface.

Numbers to remember:
- Best N: 53,021 (3·10¹²) → 104,905 (10¹³) → 209,143 (3·10¹³) → 540,902 (10¹⁴)
- Best D: 7.5M → 13.2M → 20.8M → 27.8M characters
- Seed noise 1.66% per run (upper bound 2.01%); cell mean at most 0.85%

Q: Why is 10¹² not used here?
A: Only two model sizes fit the 1M–90M window there; a parabola needs at least three points and our rule needs four. It still enters the surface fit.

Q: What is a nat?
A: The unit of loss when the natural log is used; 1 nat is about 1.44 bits.

## Slide 10: Headline result (Speaker 2)

This is our headline. The pre-registered surface estimate is a = 0.832, with a 95% interval from 0.636 to 0.958, and b = 0.213. Under rule R3, which we fixed before the experiment, Kaplan's 0.73 is inside the interval and Chinchilla's 0.5 is outside, so the verdict is 'consistent with Kaplan'. The interval also contains 0.88, Kaplan's value under the same fixed-batch definition we use.

The IsoFLOP method gives 0.659, interval 0.502 to 0.869: also 'consistent with Kaplan', but only just, since the lower edge is 0.002 above 0.5. After the main results we declared seven extra runs in writing, before running them, including a second seed for every cell at the largest budget. With those, the surface barely moves, to 0.816, but the IsoFLOP verdict becomes 'cannot distinguish'. So the surface result is robust, and IsoFLOP is weaker.

The intervals come from two bootstraps, a noise bootstrap and a case bootstrap, each refitting on 2,000 resampled datasets, and we always report the wider of the two. My colleague will now show how robust this result is.

Numbers to remember:
- Surface: a = 0.832 [0.636, 0.958]; b = 0.213 [0.099, 0.398]
- IsoFLOP: a = 0.659 [0.502, 0.869]; b = 0.376
- With addendum: surface 0.816 [0.632, 0.959]; IsoFLOP 0.631 [0.440, 0.838], cannot distinguish
- R3: 'consistent with X' = X's value inside the interval, the other value outside

Q: So Kaplan was right?
A: No. At our scale the pre-registered estimate is consistent with Kaplan under our rule, but the result depends on the method, 12 intervals include 0.5, and nothing here says anything about large models.

Q: What does the 95% interval mean?
A: Across resampled datasets, 95% of refits gave a between those values. Because the formula misfits the smallest budgets, it is probably too narrow.

## Slide 11: A range, not one number (Speaker 3)

Thank you. One number would overstate our certainty, so we report a range. We computed 35 estimates, varying the method, which cells are used, and the seeds: three methods, each budget left out in turn, short runs removed. Every point estimate lies between 0.596 and 0.911, all above 0.5. But only 23 of the 35 intervals exclude 0.5; 12 include it.

 The slope is not constant: between neighbouring budgets it is 0.567, 0.628 and 0.789, getting steeper towards the largest budget.  And this is where the fitted formula fails. Its typical error is 1.83%, more than twice the 0.85% noise of a cell average, and the error follows the budget: about minus 1.9% at 10^12, plus 2.3% at 3·10^12, plus 1.1% at 10^13, and close to zero above. When the formula itself is imperfect, its bootstrap intervals are too narrow. That is why our headline is the range across methods, not a single interval.

Numbers to remember:
- 35 estimates: 0.596 to 0.911; 23 of 35 intervals exclude 0.5
- Leave one budget out: surface 0.749–0.911, IsoFLOP 0.596–0.714
- Local slopes 0.567, 0.628, 0.789
- Surface RMS residual 1.83% vs cell-mean noise 0.85%
- Mean residual −1.87% (10¹²), +2.30% (3·10¹²), +1.14% (10¹³)

Q: Is the misfit just from short runs?
A: Only partly. Of the 6 cells with fewer than 2,500 steps, only 2 are under-predicted by more than 2%, and some of the largest errors are long runs of small models.

## Slide 12: The other questions (Speaker 3)

The other research questions. RQ1, yes: with the data fixed at 15 million characters, the loss falls as a power law in model size, with exponent 0.068 over 1.39 decades. Kaplan reports 0.076, but for models trained to convergence, so it is not a like-for-like comparison. RQ2, not clean: the loss-versus-data curve bends, so it is not a clean power law.

RQ4, negligible: switching between non-embedding and total parameters, or between 6N and exact FLOPs, changes a by only 0.008 to 0.031. That is detectable in paired comparisons, but far too small to explain the gap to 0.5, because with 27 symbols the embeddings are a tiny share of each model. RQ5, weak: dropping the irreducible-loss term barely changes the fit, but moves alpha from 0.189 to 0.056, so our data pin it down only weakly. On the held-out test text, the loss is 2.6% higher than on validation, with a log correlation of 0.9999, so every ranking holds on unseen text.

 To make the loss concrete: at the same compute, the oversized model writes 'the history of the pold has than to beliers', while the compute-optimal model writes mostly real words.

Numbers to remember:
- RQ1: exponent 0.068 over 1.39 decades (Kaplan 0.076 at convergence)
- RQ2: no-offset exponent 0.143, but curved
- RQ4: Δa −0.031 to −0.008; a = 0.832 / 0.824 / 0.801 / 0.805
- RQ5: RMS 0.0183 → 0.0203; α 0.189 → 0.056
- Test: +2.6% vs validation; log correlation 0.9999
- Samples at 3·10¹³: (8,160) loss 1.6726 vs (3,80) loss 1.3544

Q: The table says 'convention effect detected'. Is there an effect or not?
A: A small one: the paired test detects it, but it is −0.031 to −0.008, about a tenth of the gap between 0.832 and 0.5, and our pre-set rule R5 says not to interpret differences below 0.1.

## Slide 13: Discussion (Speaker 3)

 Next to the published values, both our estimates sit above all the Chinchilla-style values, and our surface interval contains 0.88, Kaplan's value under the same compute definition as ours.

What does that mean? Not that Kaplan was right. We had already built in three of Porian's four corrections: exact compute including the output layer, his warmup rule, and cosine decay matched to each run. We also tested Pearce and Song's counting explanation directly. And a is still above 0.5. So at our scale, procedure alone does not explain the large exponent. The candidates are scale, since our models are roughly ten thousand times smaller; characters instead of word pieces; the one correction we applied only partly, per-size tuning of the optimiser; and the formula's misfit at small budgets. We varied none of these, so they remain candidates. And we compare only exponents, never absolute losses, because the data and tokenisation differ.

Numbers to remember:
- Porian corrections we applied: output-layer compute, warmup rule, matched cosine; partly: per-size tuning
- Our models: about 10,000× smaller than the papers'

Q: Then what is your contribution?
A: A careful, fully recorded small-scale measurement showing how much a depends on method and setup, a check that the counting explanation cannot account for our result, and a pilot that caught a procedural artefact before it could distort the law.

## Slide 14: Conclusion and future work (Speaker 3)

To conclude. What we found: across 35 estimates, a lies between 0.596 and 0.911, all above 0.5. The pre-registered estimate, 0.832, is consistent with Kaplan and contains the like-for-like 0.88. Counting conventions move a by less than 0.03. And a batch rule tied to data size can fake a scaling law; our pilot caught that before the main experiment.

What it does not show: that Kaplan is right and Chinchilla is wrong. The value depends on the method, 12 intervals include 0.5, the formula misfits the smallest budgets, the learning rate is not tuned per size, and this is one corpus, characters, a context of 128, on a CPU.

Next steps: repeat the experiment at 10 to 100 times the scale on a GPU, to see whether a falls towards 0.5; tune the learning rate and batch size for each model size; use a word-piece tokeniser and a second corpus; add Chinchilla's first approach; and release the pipeline as a teaching tool. In total, 257 models trained on one laptop, with every number in our report traceable to a result file. Thank you.

Numbers to remember:
- Found: 0.596–0.911; 0.832 [0.636, 0.958]; conventions under 0.03; pilot caught the artefact
- Not shown: Kaplan right / Chinchilla wrong
- 257 models · 1 laptop · 10 CPU cores

Q: What would change your conclusion?
A: A larger, per-size-tuned replication whose exponent falls towards 0.5 would point to scale or tuning as the cause of our large a.

## Slide 15: References (Speaker 3)

These are our references. Every value we quoted from a paper was checked against the original PDF, with its page and table. No images were taken from external sources: every chart and diagram was drawn by us from our own result files. We would be happy to take your questions.

Numbers to remember:
- 13 references; every paper value verified with page and table

## Questions any speaker may get

Q: Why did you use a CPU?
A: It is the hardware we had. The budgets were chosen so the whole grid could finish on one laptop; that scale is also the project's main limitation.

Q: Did you write the model yourselves?
A: The model, training loop and analysis are in our repository, with tests for each part. Answer any AI-use question with the same account the team gave the guide.

Q: How do you know the code is correct?
A: Tests compare parameter and FLOP counts with hand-worked values, check that future characters cannot affect earlier predictions, that a resumed run is bit-identical, and that the fits recover known exponents. Key tests were also shown to fail on deliberately broken code.

Q: Is the analysis reproducible?
A: Yes: a fresh copy of the code reran the analysis and reproduced the result tables. Retraining was not repeated.

Q: Why is your loss worse than published text8 results?
A: Al-Rfou et al. reached 1.13 bits per character with a 64-layer model. Ours are tiny and read at most 90M characters once; the project is about how loss scales, not about the lowest loss.

Q: Why did you not tune the learning rate per size?
A: Compute. Per-size sweeps multiply the cost; we used a fitted formula instead and list it as a limitation and future work.

