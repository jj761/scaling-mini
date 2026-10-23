# ADDENDUM (post-freeze): declared before any addendum run

Written and committed **before** any run listed here started (rule: declare before you look). Everything in this file is **post-freeze**: protocol-v1, PROTOCOL.md, config.yaml values and every existing results/runs/*.json stay unchanged. The original headline analysis is still reported exactly as frozen; every result below is shown **beside** it, never instead of it. When the runs finish, the repository will be tagged `addendum-v1`.

Claim tags: [Certain] = verified by data or arithmetic; [Likely]; [Guessing]; [VERIFY] = must be checked.

## 1. Purpose

1. **Remove the borrowed noise at 1e14.** Each 1e14 cell has one seed, so its noise was borrowed from 3e13 (PROTOCOL.md §2.5). A second seed makes the 1e14 noise measured.
2. **Test whether 1e14 is reliable.** 1e14 sits at the end of every slope fit. The sensitivity analysis showed the IsoFLOP estimate moves from 0.659 to 0.596 without it [Certain, docs/SENSITIVITY.md].
3. **Test the LR at 1e14.** Every 1e14 LR comes from the pilot's LR model, extrapolated to D beyond the swept range. The model has R² = 0.42 [Certain, docs/pilot/lr_table.json].

## 2. Runs (exact settings; the list is docs/ADDENDUM_GRID.csv, written by `python scripts/addendum.py design`)

All runs use the frozen code and the frozen per-cell hyperparameters of docs/GRID.csv: steps, warmup, β2 = 0.99, and 1024 tokens per step. They also use the same 5 processes × 2 threads layout. Kind = `addendum`, so the frozen protocol analysis (kind `grid` only) cannot change. They are launched with `python tasks.py run --grid docs/ADDENDUM_GRID.csv`.

| # | Cell (C, size) | Change from the frozen run | Seed (init = data) | Steps | Peak LR | run_id |
|---|---|---|---|---|---|---|
| a1 | 1e14, (3,80) | second seed | 4026 | 61,689 | 2.2697e-03 | addendum_L3d80_C1e14_6e81b47688 |
| a2 | 1e14, (4,80) | second seed | 4026 | 46,365 | 2.2266e-03 | addendum_L4d80_C1e14_64272853f8 |
| a3 | 1e14, (4,112) | second seed | 4026 | 24,531 | 2.1108e-03 | addendum_L4d112_C1e14_76d59c4104 |
| a4 | 1e14, (6,128) | second seed | 4026 | 12,685 | 2.0139e-03 | addendum_L6d128_C1e14_9dc78f174e |
| a5 | 1e14, (8,160) | second seed | 4026 | 6,192 | 1.9119e-03 | addendum_L8d160_C1e14_21e757c72b |
| b1 | 1e14, (6,128) | peak LR × 0.5 | 3026 (as original) | 12,685 | 1.0070e-03 | addendum_L6d128_C1e14_629e004760 |
| b2 | 1e14, (6,128) | peak LR × 2 | 3026 (as original) | 12,685 | 4.0279e-03 | addendum_L6d128_C1e14_cf4f602250 |

Seed 4026 differs from every earlier seed: 2026–2029 in the pilot and 3026–3031 in the grid [Certain, docs/GRID.csv, results/runs].

**Cost.** 7 × 1e14 FLOPs. The original 1e14 runs took 1.96–2.51 h each with 5 running in parallel [Certain, results/runs]. With 5 workers this is two waves: about 4–5 h [Likely].

## 3. Pre-declared wording rules (applied exactly as written)

- **1e14 cell mean** = geometric mean of its two seeds (3026 and 4026). The 1e14 noise is then measured, not borrowed. Report the pooled 1e14 relative seed sd with its degrees of freedom (5 cells × 1 df = 5 df).
- **LR check** (paired: same seed 3026 as the original (6,128)@1e14 run; metric = final validation loss on the frozen fit slice):
  - If either alternative LR beats the original by more than the 1e14 pooled seed sd, i.e. (L_orig − L_alt)/L_orig > sd_1e14, report: "**LR at 1e14 is not at its optimum; 1e14 results carry an LR caveat**", and quantify the shift (the relative loss change and its direction).
  - Otherwise report: "**no evidence the LR is off at 1e14 (one cell tested)**".
- **No replacement of the headline.** Report "original grid (protocol-v1)" and "grid + addendum" side by side, with the same fitting code. The addendum second seeds enter only the "grid + addendum" analysis, as extra replicates of the 1e14 cells. The LR-check runs (b1, b2) never enter any fit.
- **Failure handling.** A run that diverges gets the runner's single half-LR rerun, and that is reported. If a run fails, it is reported as missing, and the affected comparison is labelled incomplete. No result is dropped silently.

## 4. Analyses declared now (phase C; computed on data already seen, hence exploratory)

All of these use the existing fitting code (src/scalemini/fits.py) on cell means. Each is computed twice, for "original" and "grid + addendum". Every number goes to results/facts.json.

- **C1 Local exponents.** For each pair of consecutive budgets with accepted IsoFLOP vertices: local a = ln(N_opt,k+1 / N_opt,k) / ln(C_k+1 / C_k).
- **C2 Leave-one-budget-out.** Surface-frontier a and IsoFLOP a with each core budget removed in turn (3e12, 1e13, 3e13, 1e14), plus a 1e12-removed surface fit. The frontier uses the remaining core budgets; IsoFLOP needs ≥ 3 accepted budgets, otherwise it is reported as not estimable. Intervals: 1000-resample noise bootstrap for the surface; for IsoFLOP, the wider of the noise and stratified-case bootstrap (the headline's rule, with 1000 instead of 2000 resamples for time). One table, one figure.
- **C3 Step-count audit.** Every cell: steps, whether < 2500, and its headline-surface residual. Surface and IsoFLOP a for all cells vs cells with ≥ 2500 steps; the full-data result is always printed first.
- **C4 Misspecification.**
  - Report the surface RMS log residual against the largest sd of a cell mean.
  - Add a test that T15's synthetic data come from exactly the fitted functional form (correctly specified).
  - New synthetic check: data from the headline fitted surface times an optimisation penalty (1 + κ·max(0, ln(2500/steps))) on the real grid design (cells, steps, seeds), for κ in {0.03, 0.06, 0.09}, plus seed noise at the measured per-budget level. κ = 0.06 roughly reproduces the observed +2.5 to +4% residuals of the shortest runs [Guessing]. For each κ: 100 synthetic data sets, 200-resample noise bootstrap. Report the mean recovered a minus the true a (frontier exponent of the un-penalised surface over the same budgets) and the 95% interval coverage. If this takes more than half a day it is cut and noted in docs/HUMAN_TODO.md.
- **C5 Range table.** One table of every estimate of a: surface, IsoFLOP and IsoFLOP-local; each leave-one-out; ≥ 2500 steps; original and grid + addendum. Each row has its interval, interval type, and the rule-R3 verdict applied exactly as frozen (references 0.73 and 0.5). Beside it, a same-definition column says whether Kaplan's fixed-batch 0.88 [Certain, PAPER_EXTRACTION K6] lies inside the interval.
  - The report's headline is the **range** of point estimates (minimum to maximum over the rows, with the lowest lower bound and highest upper bound), plus the sentence that large-N short runs are optimisation-limited.
  - "The model-heavy allocation is not produced by a few cells" may be said only for a method whose every C2/C3 row excludes 0.5. For any other method it is scoped or dropped.

## 5. What would change the conclusions

- If the 1e14 second seeds move the 1e14 IsoFLOP vertex enough that the IsoFLOP interval includes 0.73 and 0.5 (or excludes 0.73), the IsoFLOP R3 verdict changes. Both verdicts are reported.
- If the LR check fails, every row that uses 1e14 carries the LR caveat.

## 6. Results

*(Filled in after the runs; nothing above this line is edited after the runs start.)*

*Results appended 2026-10-23 after all 7 runs finished (tag addendum-v1). Every number below is in results/facts.json.*

- **Runs.** 7/7 done, 0 diverged, 0 failed, 0 reruns; all at commit 8844b7f (descends from protocol-v1).
- **1e14 noise (rule 1).** Measured pooled seed sd 0.51% with 5 df [Certain].
- **LR check (rule 2).** Original 1.2996; LR x0.5 1.3255 (1.99% worse); LR x2 1.3114 (0.91% worse). Neither beats the original, so by the declared rule: **no evidence the LR is off at 1e14 (one cell tested)** [Certain].
- **Side by side (rule 3).** Original grid (protocol-v1): surface 0.832 [0.636, 0.958] (consistent with Kaplan), IsoFLOP 0.659 [0.502, 0.869] (consistent with Kaplan). Grid + addendum: surface 0.816 [0.632, 0.959] (consistent with Kaplan), IsoFLOP 0.631 [0.440, 0.838] (cannot distinguish). The IsoFLOP verdict changes, as anticipated in section 5; both are reported.
- **C1 local exponents.** Original: 0.567, 0.628, 0.789; grid + addendum last pair 0.697. The slope steepens towards 1e14 [Certain].
- **C2/C3.** Range of a over 35 estimates: 0.596 to 0.911; interval edges 0.230 to 1.196. No method has every variant excluding 0.5 (the >= 2500-step surface interval and several IsoFLOP intervals include it), so by the declared rule the sentence "not produced by a few cells" is dropped for every method [Certain].
- **C4.** Surface RMS residual 1.83% vs largest cell-mean sd 0.85%. Synthetic short-run penalty: bias +0.007 / +0.014 / +0.019 / +0.024 and coverage 0.94 / 0.95 / 0.93 / 0.93 for kappa 0 / 0.03 / 0.06 / 0.09. Not cut (it ran in under half a day).
- **Observed, not declared** (reported as findings, not tests):
  - With two seeds, the lowest 1e14 cell mean is the smallest size tested there, (3,80). The parabola vertex is still interior (R6 holds), but the minimum is weakly bracketed, and the local three-point parabola cannot locate it (several local-IsoFLOP points are not estimable).
  - IsoFLOP noise-bootstrap intervals are centred on the fitted surface, so in some leave-one-out rows the point sits near the lower edge. Those "consistent with Kaplan" verdicts should be read cautiously.
- **Correction (F3 audit, 2026-10-23, post-freeze).** The step audit (results/tables/step_audit.csv) does not support "short runs are optimisation-limited" as a finding: only 2 of the 6 cells with fewer than 2500 steps are under-predicted by more than 2%, and the largest residuals include small models with long runs (14,449 and 23,547 steps). The misfit is organised by budget (mean residual -1.87% at 1e12, +2.30% at 3e12, +1.14% at 1e13). Every document now says the surface misfits the smallest budgets and that optimisation-limited short runs are one candidate explanation. The C4 synthetic check bounds only that one mechanism. Details: docs/AUDIT.md.
