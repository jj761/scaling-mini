# PROTOCOL (frozen at tag `protocol-v1`, 2026-10-22)

This protocol fixes the main experiment before any main-grid run exists. The build plan (`Scaling_Laws_Agent_Build_Plan.md`) and `docs/IMPLEMENTATION_PLAN.md` are the design. Every deviation from them is listed in `CHANGELOG.md`, with the pilot evidence behind it. After this tag, any change needs a dated CHANGELOG entry. A change is never made because a result looks bad.

## 1. Frozen design

| Item | Value | Source |
|---|---|---|
| Corpus | text8, 100,000,000 chars, 27 symbols. Contiguous splits: train [0, 90M), validation [90M, 95M), test [95M, 100M) | data/MANIFEST.csv, data/tokens/splits.json |
| Model | Pre-LN GPT, head dim 16, MLP 4d with GELU, learned positions, tied embeddings, no biases, no dropout, context 128 | config.yaml, src/scalemini/model.py |
| Sizes (L, d) | (2,32) (2,48) (3,64) **(3,80)** (4,80) (4,112) (6,128) (8,160); (3,80) added before the freeze | config.yaml |
| Compute | Exact convention: 3(2N_nonemb + 2L·ctx·d + 2Vd) FLOPs per char. 6N_nonemb and 6N_total also stored | src/scalemini/flops.py |
| Budgets | Core 3e12, 1e13, 3e13, 1e14; supplementary 1e12. A cell is feasible if 1M ≤ D ≤ 90M | config.yaml |
| Batch | **Fixed 1024 tokens/step** (8 × 128). Replaces S11 | docs/BATCH_STUDY.md |
| Optimizer | AdamW, betas (0.9, 0.99), weight decay 0.1 on 2-D block weights only, gradient clip 1.0 | config.yaml |
| Schedule | Linear warmup over clamp(ceil(N_total/1024), max(10, 1% of steps), 20% of steps) steps, then cosine to 10% of peak at the last step | src/scalemini/schedule.py |
| Learning rate | log LR = 3.250 − 0.346 log N_nonemb − 0.282 log D, from the pilot v2 sweep (13 cells) | docs/PILOT_REPORT.md, docs/pilot/lr_table.json |
| Data | Single pass. Seeded permutation of non-overlapping 129-char windows; D_used = steps × 1024 | src/scalemini/data.py |
| Seeds | Per cell: 6 at 1e12 and 3e12, 4 at 1e13, 2 at 3e13, 1 at 1e14. Slices 2. Grid seeds start at 3026 (pilot seeds differ) | config.yaml |
| Evaluation | Final validation loss (nats/char) on validation chars [0, 2M), the same for every run. Test split evaluated once, at the end | config.yaml |
| Grid | 26 cells, 89 grid runs plus 20 slice runs; the run list is `docs/GRID.csv` | `python tasks.py design` |
| Runs | One process per run, 5 processes × 2 threads; resumable; a diverged run gets one logged rerun at half LR | src/scalemini/runner.py |

## 2. Analysis plan (fixed now)

1. **Unit of analysis:** a cell's geometric-mean final validation loss over its seeds. Pilot runs are never used.
2. **Surface fit:** L = E + A/N^α + B/D^β, Huber (δ = 1e-3) on log L, L-BFGS with 60 starts. It is fitted on all 26 cells, under 4 conventions: {N_nonemb, N_total} × {exact, 6N}. The headline is N_nonemb with exact FLOPs.
3. **Frontier:** N_opt and D_opt against C over the core budgets, giving the exponents a and b. The search range is 1e3–1e9 and raises an error at its boundary.
4. **IsoFLOP:** a parabola of loss against log N per budget. A vertex counts only if it lies strictly inside the tested sizes, with ≥ 4 sizes and positive curvature (R6). At least 3 accepted budgets are needed.
5. **Intervals:** 95%, 2000 resamples each.
   - *Noise bootstrap (primary):* each cell's loss is perturbed with sd = max(that cell's sd of the mean, RMS surface residual). Per-budget seed sd is measured from the replicates; 1e14 borrows 3e13's value.
   - *Stratified case bootstrap (secondary):* runs resampled within each budget.
   - The headline interval is the wider of the two, unless more than half of the case resamples are degenerate.
6. **RQ1/RQ2:** pure power laws on the Tier 2 slices, with and without an offset (R1).
7. **RQ4:** paired Δa between conventions, computed inside the noise bootstrap (R4 as amended).
8. **RQ5:** the surface with vs without E.

## 3. Decision rules (as amended in docs/IMPLEMENTATION_PLAN.md §H)

- **R1 (power law holds):** RMS log residual without offset − with offset < the noise of a slice point's mean. Otherwise report "not a clean power law (curvature)".
- **R2 (exponent estimate):** the point estimate from the full data, with the interval from item 5 above.
- **R3 (which paper):** "consistent with X" if X is inside the CI and the other value is not; "cannot distinguish" if both are inside; "between the two" if the CI lies strictly within (0.5, 0.73); otherwise "outside both".
- **R4 (convention effect):** an effect is claimed only if the 95% CI of the paired Δa excludes 0.
- **R5 (noise):** evaluated on the pooled per-run seed sd (95% upper bound ≤ 1%) and on the sd of cell means. If it fails, exponent differences smaller than 0.1 are not interpreted.
- **R6 (bracketing):** as in item 4 of the analysis plan.

## 4. Pilot status at the freeze (honest record)

- Pilot v1 failed. Its batch rule tied loss to optimizer steps (CHANGELOG).
- Pilot v2:
  - **Bracketing:** passed at 3e12 and 1e13.
  - **LR verification:** passed at an unswept cell.
  - **R5:** failed on per-run noise (pooled 2.09%, upper bound 4.61%). Replicate seeds are the response; the per-cell noise of the mean is expected near or below ~1.3%, to be measured.
- The LR model has R² 0.42. A cell can be about 1.5× off its own sweep optimum, which the noise-limited sweep could not resolve. This is listed as a limitation.

## 5. Predictions

**The team did not record predictions before this freeze.** The coding agent does not write predictions on the team's behalf. Any prediction written from now on must be dated after `protocol-v1` and labelled as post hoc in the report.

## 6. Known limitations (before results)

- One corpus (character-level Wikipedia text), one architecture family, context 128, CPU scale (2.5e4–2.5e6 non-embedding parameters).
- The LR is set by a model rather than tuned per cell.
- 1e14 has a single seed per cell.
- Seed noise grows for short runs.
- The test split is reported once and plays no part in any decision.
- Paper numbers in docs/PAPER_EXTRACTION.csv are **unverified** until two members check them against the PDFs.

## 7. Sign-off

| Member | Read and agreed (date) |
|---|---|
| A | |
| B | |
| C | |
