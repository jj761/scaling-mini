# Code walkthrough

There is one section per module, in the order data flows through the project. Each member must be able to explain every section without notes (the comprehension check in IMPLEMENTATION_PLAN §J). The test named in each section is the one that would fail if that module were wrong.

## config.py
This module loads `config.yaml` into frozen dataclasses. It rejects unknown keys, missing keys, wrong scalar types and numbers written as strings. The last check exists because PyYAML reads `3.0e12` as text; it must be written `3.0e+12`. `config_hash` is a sha256 of the whole config, and it is stored in every run record so that every result traces back to the exact settings. *Tests:* `test_config.py`.

## flops.py
This module computes parameter counts and training FLOPs per token analytically, with no torch.
- N_nonemb = L(12d² + 2d) + d. The block weights give 12Ld²; the rest is LayerNorm weights.
- N_emb = (V + ctx)·d. The output head is tied to the token embedding, so it is counted once.
- The "exact" count is 3·(2N_nonemb + 2L·ctx·d + 2Vd): forward plus backward ≈ 3× forward. The terms are the block matmuls, attention scores and values (averaged over the causal mask), and the output head.

It is called "exact", but it is a convention: LayerNorm, softmax and GELU are not counted. The two alternative conventions are 6·N_nonemb and 6·N_total. *Tests:* `test_flops.py` checks hand-derived values (202,752 FLOPs per token for (2,32)). `test_model.py::T7b` checks the matmul terms against PyTorch's FLOP counter.

## schedule.py
This module sets the batch size, step count, warmup and learning rate.
- **Tokens per step:** fixed at 1024 (CHANGELOG, docs/BATCH_STUDY.md).
- **Steps:** D_used = steps × 1024, so D is floored to whole steps.
- **Warmup:** N_total tokens, floored at max(10 steps, 1%) and capped at 20% of steps.
- **Learning rate:** linear warmup, then cosine decay to 10% of peak. It reaches exactly 10% at the last step. The build plan's version did not.

*Tests:* `test_schedule.py` (T8).

## data.py
This module builds the dataset and serves it to training.
- **Splits:** text8 split contiguously into train (90M), validation (5M) and test (5M). The vocabulary comes from the train split only, and validation and test must contain no other characters.
- **Windows:** a run's data is the first n windows of a seeded permutation of non-overlapping 128-character windows, each with a 129th character as the last target. A window never repeats within a run (single pass), and asking for more windows than exist raises an error.
- **Test split:** it can only be opened through `load_test`, which requires `docs/TEST_UNLOCKED`.

*Tests:* `test_data.py` (T1, T2, and a scan proving no other module reads test.bin).

## model.py
This is a pre-LN GPT: token plus learned position embeddings, L blocks, and a final LayerNorm. Each block is LayerNorm → causal self-attention (head dimension 16) → residual, then LayerNorm → MLP (d → 4d → d, GELU) → residual. There are no biases and no dropout, and the output head reuses the token embedding matrix. Initialization is normal with sd 0.02, with residual output projections scaled by 1/√(2L). *Tests:*
- T3: changing future tokens leaves earlier logits unchanged.
- T4: the initial loss is near ln 27.
- T5: the model can overfit one batch.
- T6: parameter counts match flops.py.
- T11: attention matches a hand-written softmax.

## grid.py
`RunSpec` is one fully specified run, and its run_id is a hash of all its fields. `cells` lists the feasible (C, size) pairs, where D = C / FLOPs-per-token must lie between 1M and 90M. `design_grid` builds the frozen grid:
- the core budgets;
- the supplementary 1e12 budget;
- the Tier 2 slices.

The LR of every run comes from the pilot's fitted LR model. *Tests:* `test_grid.py`.

## train.py
This module runs one training run. It checkpoints every 10% and resumes exactly, writes a heartbeat, and stops early on NaN or a loss spike above 2× the running minimum. Evaluation runs at 10 intermediate points on a 256k-character sub-slice. At the end, the final validation loss is measured on a fixed 2M-character validation slice, and pilot runs also get a separate 1M-character LR-selection slice. The output is a JSON record with everything needed to trace the result. *Tests:*
- T9: stop at 50% and resume gives identical parameters.
- T10: the same seed gives the same curve, and a different seed gives a different one.
- Bookkeeping checks: step count, final LR, single pass.

## runner.py
This module runs many trainings in parallel. Each run is a separate worker process, with its thread count set before torch is imported. A lock file containing the worker's pid stops two workers from taking the same run. Finished runs are skipped and killed runs resume. A diverged run gets exactly one rerun at half the LR, logged in `results/reruns.json`. *Tests:* `test_runner.py` (kill-and-resume gives the same result, a live lock blocks a second worker, the one-rerun rule holds).

## fits.py
This module fits the scaling laws.
- **Surface** (Hoffmann approach 3): L = E + A/N^α + B/D^β, fitted with a Huber loss on log L and multi-start L-BFGS. A fit that touches a parameter bound is flagged.
- **Frontier:** for each budget, the N that minimises the predicted loss, subject to FLOPs(N)·D = C; then the slopes a and b against log C.
- **IsoFLOP** (approach 2): a parabola of loss against log N at each budget, accepted only if its minimum lies strictly inside the tested sizes (R6).
- **Pure power laws:** for the slices.
- **Bootstrap:**
  - *Noise mode:* refit after multiplying the fitted losses by exp(ε), with ε drawn at the measured seed noise.
  - *Stratified case mode:* resample runs within each budget.

*Tests:* T12–T15. T15 checks coverage: the 95% interval contained the true exponent in 94% of 200 synthetic datasets.

## analysis.py
This module turns run records into tables and facts.
- **Fits:** the four counting conventions (non-embedding/total N × exact/6N FLOPs).
- **Bootstrap:** a paired noise bootstrap (all conventions refitted on the same perturbed losses, so the differences Δa are paired for rule R4), plus the stratified case bootstrap. The headline interval is the wider of the two.
- **Rules:** R1 (power law), R3 (which paper), R4 (convention effect), R6 (bracketing).
- **Outputs:** CSV tables, and `results/facts.json` / `facts_sheet.md` with the source of every number.

*Tests:* `test_analysis.py` recovers a known law from synthetic runs on the real grid.

## plots.py, sample.py, scripts
`plots.py` draws Figures 1–10 from the tables only. `sample.py` generates text from a saved model. The scripts:
- `probe.py`, `calibrate.py`: throughput;
- `batch_study.py`, `pilot_v2.py`: protocol choices;
- `final_test.py`: test loss, once;
- `check_numbers.py`: every number in the report must be in the facts sheet;
- `make_comparison.py`: rule-worded paper comparison.
