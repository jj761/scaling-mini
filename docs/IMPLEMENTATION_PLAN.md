# Scaling Laws in Miniature: Implementation Plan (for the coding agent)

## Context
The input is `Scaling_Laws_Agent_Build_Plan.md` (the "Plan"). This file does not repeat it. It adds the build order, interfaces, acceptance checks, CPU optimization, failure handling and the defence material. The target folder `C:\Users\LENOVO\Documents\GPT proj` is empty. On approval, step C0 copies this file into the repo as `docs/IMPLEMENTATION_PLAN.md`.

Probed on this machine (read-only, 21 Oct 2026) [Certain]: Intel i7-1255U (10 cores = 2 P + 8 E, 12 threads, 15 W U-series laptop), 15.7 GB RAM, Windows 11, Python 3.13.5, **no torch installed**, **no MSVC (`cl`) on PATH**. Consequences: the code must be Windows-safe (multiprocessing `spawn`, no `fork`). torch.compile is off by default (§E). Hybrid P/E cores and thermal throttling make throughput uneven, so calibration has to cover sustained runs (§E). The other two machines are UNKNOWN until C4.

Tags: [Certain] = arithmetic I did or a fact I probed. [Likely] / [Guessing] as in the Plan. [VERIFY] = check against a primary source or by measurement before use.

---

## A. Critique: the 5 weakest points

| # | Weak point | Evidence | How this plan handles it |
|---|---|---|---|
| W1 | **Compute is budgeted in FLOPs, but cost is wall-clock, and several costs are not counted.** (a) Evaluation: 11 evals × 2M chars per run. A forward pass costs ~1/3 of a training token, so that is ≈7.3M training-token-equivalents per run. For runs with D = 1.3–2.5M this is **≈3–6× the training cost** [Certain, arithmetic]. (b) The LR protocol in §6.5 costs ≈1.6e14 FLOPs, **≈25% of the core grid, against a stated 15% cap** [Certain, arithmetic: 12 runs×3e12 + 3×1e13 + 2×3e13 + 2×3e12 + 3×1e13]. (c) T15 as specified is 200 datasets × 2000 resamples × 25–60 starts ≈ 1e7 fits, i.e. days of CPU [Likely]. (d) Small-d models are overhead-bound, so GFLOP/s varies by size [Likely]. | Intermediate evals use a 256k-char sub-slice; only the final eval uses the full 2M (C11). The LR protocol is trimmed to ≈1.1e14 (≈17%) by reusing bracketing runs and verifying at size 6 instead of size 7 (§C12). T15 is reduced to 200×200 with warm starts and marked `slow` (C8). Projections use measured **seconds per token per size per layout**, not one average GFLOP/s (§E, C11). |
| W2 | **Warmup rule S10 degenerates, and batch size is an uncontrolled confound.** S10 gives warmup = min(N_total, 0.2D) tokens. For (2,32), N_total≈29.7k tokens; at 16,384 tokens/step that is **2 warmup steps** [Certain]. S11 ties batch to D, so along an IsoFLOP curve the small models also get larger batches. A batch effect would then look like a D effect. | I disagree with raw S10 because 1–2 steps is not warmup. Instead: `warmup_steps = clamp(ceil(N_total/tps), lo=max(10, ceil(0.01·steps)), hi=floor(0.2·steps))` [Guessing]. The LR sweep runs under this rule, so the tuned LR absorbs it. Risk of the original: early divergence or LR tuned to an accidental no-warmup regime at the small sizes. Batch: one pilot check (2 runs, §C13). If the batch ×0.5/×2 loss difference exceeds seed noise, it goes in Limitations and the four-way table. |
| W3 | **Bracketing rests on a BPE-token heuristic.** The "5–50 tokens/param" optimum comes from token-level work. A character carries less information than a BPE token, so the char-level optimum is UNKNOWN and could be ~4× higher [Guessing]. At 1e14 the small side **cannot be extended**: (3,64) needs D≈95.9M > 90M of train data [Certain, arithmetic]. The 1e14 curve (61% of compute) cannot be piloted cheaply. | Bracketing is checked from **real** 3e12 and 1e13 IsoFLOP curves in the pilot. The fitted N_opt(C) is then extrapolated to 3e13 and 1e14 and must sit at least one ladder step inside each range (C13). If 1e14 is predicted to be unbracketed, 1e14 runs feed only the surface fit (as 1e12 does). This is decided and logged before the freeze. |
| W4 | **The uncertainty method is fragile.** (a) A case-resampling bootstrap on a 20-point *designed* grid regularly drops a whole budget's interior points. The IsoFLOP then fails or the 5-parameter surface is under-determined, which biases the interval [Likely]. (b) Seed noise comes from 3 seeds × 3 cells = 6 df, so the estimated σ has ±~50% relative error [Certain, χ² with 6 df]. (c) The three team machines have different CPUs, which gives different float results. A per-machine offset is unmodelled noise. (d) R3 and R4 have wording loopholes (§H). | Primary interval = **noise bootstrap**: refit after multiplying each loss by exp(ε), with ε ~ N(0, σ²) and σ = max(pooled seed σ, RMS log-residual of the surface fit). Secondary interval = case bootstrap **stratified by budget**, with the share of degenerate resamples reported. The headline uses the wider of the two [Guessing, conservative]. For R5, report σ together with its χ² 95% upper bound. The extra seeds for each noise cell run on **different machines**, so σ includes machine variation. R3 and R4 are rewritten (§H). |
| W5 | **The schedule is a serial critical path with no slack, and throughput is measured late.** The Plan measures throughput on D5, after the full training loop exists. The pilot is serial: LR, then seeds, then bracketing, then G1 on D7. "Largest runs first" puts the 1e14 runs (Tier 2) ahead of Tier 1 cells. | A **throughput probe** (forward+backward+step timing, no training correctness needed) runs on all 3 machines on **D1–D2**. An **early noise probe** (3 seeds at 3e12/(3,64) with the guess LR) runs D3. The fit code (already tested in the Plan) is built D2. Grid order is Tier 1 first, then 1e14, using LPT within each (§F). D12 and D19 are slack days; D21 is a buffer. |

---

## B. Architecture

```
scaling-mini/
  config.yaml            all settings (Plan App. A + additions marked # ADDED)
  tasks.py               CLI: setup|data|test|probe|calibrate|design|pilot|run|status|analyze|samples|final-test|check-numbers
  requirements.txt       pinned; torch CPU wheel
  README.md PROTOCOL.md CHANGELOG.md AI_USAGE.md
  data/raw/ data/tokens/{train,val,test}.bin vocab.json splits.json  data/MANIFEST.csv
  docs/ IMPLEMENTATION_PLAN.md CALIBRATION.md calib/{host}.json GRID.csv ASSIGNMENT.csv
        PILOT_REPORT.md PAPER_EXTRACTION_{A,B,C}.csv PAPER_EXTRACTION.csv COMPARISON.md WALKTHROUGH.md SUPERVISOR.md
  src/scalemini/
    config.py    load + validate config.yaml -> frozen Config; config hash
    flops.py     analytic params and FLOPs per token, 3 conventions (pure Python)
    schedule.py  tokens_per_step, steps, warmup, lr_at (pure Python)
    data.py      prepare corpus -> uint8 bins; window permutations; batch iterator; eval slices
    model.py     GPT, count_params, param_groups
    train.py     one run: train, eval, checkpoint/resume, heartbeat -> RunRecord
    grid.py      RunSpec list from config + LR table; GRID.csv; hour projection
    runner.py    process pool, shard/assignment, locks, atomic JSON, status
    fits.py      surface, frontier, IsoFLOP, power laws, bootstrap (numpy/scipy only)
    analysis.py  runs -> DataFrame -> tables + facts.json
    plots.py     figures 1-10
    sample.py    text generation
  scripts/ probe.py calibrate.py sweep_lr.py check_numbers.py final_test.py
  tests/ test_*.py (one file per module) ; slow tests marked @pytest.mark.slow
  results/ runs/*.json  ckpt/ (gitignored)  locks/ (gitignored)  tables/ figures/ facts.json facts_sheet.md samples/
```

**Import DAG (no cycles) [Certain by construction]:** `config` ← `flops`, `schedule`, `data`, `model` ← `train` ← `runner`. `grid` ← (config, flops, schedule). `fits` imports only numpy/scipy. `analysis` ← fits, flops. `plots` ← analysis. Test `test_imports.py` parses imports with `ast` and asserts the graph is acyclic and that `fits`/`analysis` never import torch.

**Interfaces** (units: tokens = characters; loss in nats/char; FLOPs absolute):

| Module | Signature | In → Out |
|---|---|---|
| config | `load_config(path) -> Config` (frozen dataclass; unknown key → `ValueError`) ; `config_hash(cfg) -> str` (sha256 of canonical JSON) | |
| flops | `n_params(L,d,ctx,V) -> {N_nonemb, N_emb, N_total}` with N_nonemb = 12Ld² + 2Ld + d (bias-free LN weights) | ints |
| flops | `fpt(L,d,ctx,V,conv) -> float`. exact = 3(2N_nonemb + 2L·ctx·d + 2Vd). 6N_nonemb = 6N_nonemb. 6N_total = 6N_total | training FLOPs per token |
| schedule | `tokens_per_step(D,lo=2048,hi=16384,div=600)->int` ; `n_steps(D,tps)->int` (floor) ; `warmup_steps(N_total,tps,steps)->int` (W2 rule) ; `lr_at(step,steps,warmup,peak,final_frac)->float`, step∈[0,steps-1], `lr_at(steps-1)=final_frac·peak` exactly | |
| data | `prepare(raw, out, n_train, n_val, n_test) -> Manifest` | writes bins, vocab.json (train-only), splits.json (offsets, sha256) |
| data | `load_split(name) -> np.memmap[uint8](n,)`, name∈{train,val}. `load_test(unlock_file)` raises unless the file exists | |
| data | `window_order(n_chars, ctx, seed) -> int64[n_win]` (starts = ctx·k, start+ctx+1 ≤ n_chars, permuted) | |
| data | `get_batch(arr, starts:int64[B], ctx) -> (x Long[B,ctx], y Long[B,ctx])`, y = x shifted by 1 | |
| model | `GPT(V,ctx,L,d,head_dim=16)` ; `forward(idx Long[B,T≤ctx], targets=None) -> (logits f32[B,T,V], loss f32[] or None)` | |
| model | `count_params(m) -> {N_nonemb,N_emb,N_total}` (unique by `data_ptr`) ; `param_groups(m, wd) -> [ {decay}, {no_decay} ]` (2-D block weights decay; LN, tok, pos do not) | |
| grid | `RunSpec(run_id, kind∈{grid,sweep,seed,bracket,batchchk,slice}, tier, C, L, d, D_used, tps, steps, warmup, peak_lr, beta2, seed_init, seed_data)` ; `design(cfg, lr_table) -> list[RunSpec]` ; `project_hours(specs, calib) -> DataFrame` | run_id = hash(spec fields) |
| train | `train_run(spec, data_dir, out_dir, threads) -> dict` (RunRecord = Plan §9.1 + D_used, C_exact_used, config_hash, host, cpu_model, status∈{done,diverged}, lr_last, n_opt_steps, n_unique_windows) | resumes from `ckpt/{run_id}/last.pt` |
| train | `evaluate(model, val_arr, n_chars, ctx, batch) -> float` | nats/char, `torch.inference_mode` |
| runner | `run_queue(specs, workers, threads, assignment)` ; `status(results) -> DataFrame` (done/running/stale/diverged/missing) | |
| fits | `fit_parametric(N,D,L,n_starts,seed,x0=None) -> {E,A,B,alpha,beta,loss,at_bound:list[str]}` ; `frontier_exponent(p,C,fpt_fn,lo,hi)->(a,b)` (raises on boundary) ; `isoflop_vertex(N,L)->(N_opt,interior)` ; `isoflop_exponent(df)->(a,b,n_accepted)` ; `powerlaw(x,L,offset)->dict` ; `bootstrap(df, stat_fn, B, seed, mode∈{noise,case_strat}, sigma=None) -> ndarray[B,k]` | numpy arrays, natural logs |
| analysis | `load_runs(dir)->DataFrame` ; `build_tables(df)->dict[name,DataFrame]` ; `build_facts(...)->list[Fact(key,value,fmt,source_file,locator,commit)]` | |
| sample | `generate(model, vocab, prompt, n_chars, temperature, seed) -> str` | |

---

## C. Build order

Riskiest unknowns first: **throughput (C4), then seed noise (C10 probe, C13), then bracketing (C13)**. A step is not done until its test passes. Runtimes are [Guessing] unless measured.

| # | Day | Files | What to write | Acceptance test (exact) | Runtime | If it fails |
|---|---|---|---|---|---|---|
| C0 | D1 | repo root, requirements.txt, tasks.py, docs stubs | git init. venv. Pin torch CPU, numpy, scipy, pandas, matplotlib, pyyaml, pytest. `tasks.py setup` writes `docs/ENV_{host}.txt` (versions, CPU, cores, RAM) | `python -c "import torch;assert torch.__version__>='2.3'"` [VERIFY a torch CPU wheel for Py 3.13 on Windows exists] ; `pytest` exits 0 | 1 h | No 3.13 wheel → install Python 3.12 via `py` launcher; log in CHANGELOG |
| C1 | D1 | config.py, config.yaml, test_config.py | Loader; frozen dataclass; hash | unknown key → ValueError ; `config_hash` stable across two loads and changes when any value changes | 0.5 h | — |
| C2 | D1 | flops.py, test_flops.py | Plan §6.3 with real N_nonemb | `n_params(2,32,128,27)=={N_nonemb:24736,N_emb:4960,N_total:29696}` ; `fpt(2,32,128,27,'exact')==202752` ; `fpt(8,160,128,27,'exact')==15770880` [Certain, hand arithmetic] ; 6N variants = 6·N exactly | 0.5 h | Fix formula; never edit expected values without a hand derivation in the test docstring |
| C3 | D1 | model.py, test_model.py | Plan App. B3 skeleton, fixed | **T3** causal: change idx[:,t:], then logits[:, :t] equal within atol 1e-6 for all t. **T4** initial loss within 3% of ln V. **T6** count_params == flops.n_params exactly; no duplicate data_ptr; N_nonemb within 1% of 12Ld². **T11** attention == manual softmax(QKᵀ/√h + mask)V within 1e-5. **T7b** `torch.utils.flop_counter.FlopCounterMode` [VERIFY API in pinned torch] forward matmul FLOPs/token == 2(12Ld²) + 4L·ctx·d + 2Vd. This tests the matmul terms; the counter computes full T×T attention, which our convention halves for causality | 3 h | T4 fails → init bug; stop (Plan P3). T7b API absent → replace with a manual hook count, log |
| C4 | D1–D2 | scripts/probe.py | Times forward+backward+AdamW step for sizes 1, 4, 7 at their typical tps. Layouts: 1 thread; all physical cores. 60 s sustained per config, first 10 steps dropped. Writes `docs/calib/{host}_probe.json` | Runs on **all 3 machines** by D2 evening. Output gives a rough projected core-grid hours | 30 min/machine | Projected core grid > 3× allowance → stop-and-ask at D2 (§F cut rules) |
| C5 | D1–D2 | data.py, test_data.py, MANIFEST.csv | Download text8 [VERIFY URL, licence, size = 100,000,000 bytes, 27 symbols] or team places it in data/raw. Prepare bins | **T1** offsets [0,90M),[90M,95M),[95M,100M) disjoint and contiguous; vocab from train only; no OOV in val/test; sha256 recorded. **T2** for D_used: unique window starts = D_used/ctx (no repeats); same seed → identical order; y==x[1:]; max(start)+ctx+1 ≤ 90M | 1 h | <100M chars → stop-and-ask; rerun grid design |
| C6 | D2 | schedule.py, test_schedule.py | W2 warmup rule; corrected lr_at | **T8** lr_at(0)=peak/warmup ; lr_at(warmup-1)=peak ; lr_at(steps-1)=0.1·peak (abs 1e-12) ; monotone non-increasing after warmup ; warmup for (2,32), D=49.6M is ≥10 steps | 0.5 h | Note: the Plan's `lr_at` never reaches final_frac at the last step (t=(s-1-w)/(s-w)). Fixed: t=(step-w)/max(1,steps-1-w) [Certain] |
| C7 | D2 | train.py, test_train.py | Loop, param groups, clip, eval, ckpt every 10%, heartbeat, atomic JSON | **T5** (L=2,d=32) on one batch reaches loss < 0.2 within 300 steps. **T9** stop at 50%, resume → final val loss equal within 1e-5 **and** `torch.equal` on all params (same threads). **T10** same seed → curves equal to 1e-5; seed+1 → differs > 1e-4. Smoke: 200 steps on text8 beats the train-split unigram entropy (computed in the test). Optimizer step count == spec.steps; lr_last == 0.1·peak | 3 h | Resume drift → check that optimizer state, step counter and data position are all saved |
| C8 | D2 | fits.py, test_fits.py | Port Plan App. B2 unchanged; add at_bound, isoflop_exponent, powerlaw, bootstrap modes | **T12** noiseless recovery of (1.69, 406.4, 410.7, 0.34, 0.28) to 3 dp. **T13** frontier 0.4516 ± 0.005; narrow range raises ValueError. **T14** IsoFLOP within 0.01 of frontier. **T15 (slow)** 200 synthetic datasets, 0.5% noise, 200 noise-bootstrap resamples, 10 starts (warm), coverage ≥ 0.90. **T15b** stratified case bootstrap never drops a budget to <3 sizes without flagging. **T15c** a fit whose truth sits outside the bounds sets at_bound | T12–14: 1 min. T15: [Guessing] 0.5–2 h with a process pool | Coverage < 0.90 → widen to max(noise, case); log |
| C9 | D3 | grid.py, GRID.csv, test_grid.py | Plan §6.7 with real fpt, D_used, tps, steps, warmup | Every cell 1e6 ≤ D_used ≤ 9e7. Cell set equals Plan §6.7 (20 core + 2 supp) [VERIFY after real N]. \|C_used/C−1\| < 1% for every cell. **T16** skeleton (completeness checker) passes on a fake run set | 1 h | A cell crosses a D bound → recompute the table; stop-and-ask if the set changes |
| C10 | D3 | runner.py, test_runner.py, tasks.py status | Pool (spawn), locks, assignment, skip done, heartbeat | Kill a worker mid-run (subprocess), rerun → final record identical to an uninterrupted run. Two workers on one spec → exactly one record. **Early noise probe:** launch 3 seeds at 3e12/(3,64) with guess LR 3e-3 [Guessing] | 2 h + probe ~1–3 h | Two records for one spec → lock bug, fix before C11 |
| C11 | D3–D4 | scripts/calibrate.py, CALIBRATION.md | Full §E protocol on all 3 machines | CALIBRATION.md has s/token per size × layout per machine, chosen layout, projected hours for pilot, Tier 1, core grid, and the tier decision from §F | 1–2 h/machine | Projection over allowance → §F cut rules |
| C12 | D4–D5 | scripts/sweep_lr.py | Trimmed protocol: sizes 1–4 at 3e12 and size 5 at 1e13, 3 LRs ×2 ladder. Fit LR*(N). Verify at **size 6** at 1e13 (×0.5, ×2). β2 0.95 at sizes 2 and 4. LR budget-drift check at size 3 at 1e13 reuses the bracketing run as its middle LR. Total ≈1.1e14 ≈17% [Certain arithmetic] | Every swept size: best LR not at a ladder edge (else extend one step and log). LR*(N) fit R² reported | [Guessing] 6–20 machine-h | Best at an edge twice → stop-and-ask |
| C13 | D5–D6 | PILOT_REPORT.md | Seed noise: 3 seeds at the Plan's 3 cells, different machines. Bracketing: all 6 cells at 1e13 with tuned LR, plus 3e12 from the sweep. Batch check: 1e13/(4,80) at tps ×0.5, ×2 | Pooled σ% and χ² 95% upper bound vs R5. Both pilot IsoFLOP vertices interior. Extrapolated N_opt at 3e13 and 1e14 at least one size from each edge. Batch effect vs σ | [Guessing] 8–20 machine-h | §F rules; R5 fail → stop-and-ask |
| C14 | D7 | config.yaml, PROTOCOL.md, CHANGELOG.md | Freeze; team signs; `git tag protocol-v1` | `git tag -l protocol-v1` non-empty ; `tasks.py design` regenerates GRID.csv byte-identical | 1 h | — |
| C15 | D8–D14 | results/runs | Main grid via §F | T16 on the completed set at every check-in | §F | §F |
| C16 | D8–D13 | analysis.py, plots.py, test_analysis.py | Built against synthetic run JSONs made by a fake-run generator | `tasks.py analyze` on fake runs reproduces the generator's truth: a within 0.02 at 0.2% noise ; every table/figure file is written ; facts.json keys all resolve | 1 day | — |
| C17 | D15–D16 | results/* | Real analysis | Same command on the real runs; at_bound empty or reported | <1 h compute | Bounds hit → §D trap 9 |
| C18 | D16–D17 | final_test.py, sample.py | Create `docs/TEST_UNLOCKED` (dated commit), evaluate test once, samples | Test-loss record exists once per model; second invocation refuses | 1 h | — |
| C19 | D18–D20 | check_numbers.py | Parse report text; every number must match a facts.json value at its stated rounding or appear in an allowlist (years, section numbers) | Output "0 untraced" | 2 h | Team fixes text, not facts |
| C20 | D21 | — | Fresh clone, fresh venv, `tasks.py test && tasks.py analyze` | `git diff --exit-code results/tables results/facts.json` | 1 h | Nondeterministic analysis → seed every RNG in fits |

---

## D. Correctness traps

| # | Bug | Test that catches it |
|---|---|---|
| 1 | Data leakage between splits (vocab built on all text; a window crossing 90M) | T1 vocab from train slice only; T2 asserts max(start)+ctx+1 ≤ train_len |
| 2 | Causal-mask leak (`is_causal` dropped, or an `attn_mask` passed together with `is_causal`) | T3 future-perturbation, all t; T11 manual attention |
| 3 | Wrong param or FLOP count | T6 (state_dict vs analytic, exact) ; C2 hand values ; T7b FlopCounterMode on the matmul terms |
| 4 | LR schedule length mismatch (schedule from nominal D, loop from D_used; off-by-one at the last step) | C7 assert optimizer steps == spec.steps and lr_last == 0.1·peak ; T8 |
| 5 | Repeated data in a "single pass" | T2 unique starts == D_used/ctx ; record `n_unique_windows` ; T16 rejects a run where it differs |
| 6 | Validation/test contamination | test.bin is readable only via `load_test(unlock)`. `test_no_test_access.py` greps src/ and scripts/ and allows only `final_test.py` to reference `test.bin`. LR selection uses a val slice [2M,3M) disjoint from the fit slice [0,2M) (one-line add: avoids selecting and reporting on the same chars) |
| 7 | Nondeterminism | T10 at the **chosen thread count**. Record host, cpu_model, threads per run. Noise seeds spread across machines (W4) |
| 8 | Tied-embedding double counting (params, weight decay, FLOPs) | T6 no duplicate data_ptr ; `param_groups` test: tok.weight in no_decay exactly once ; the head counted once (2Vd) in fpt |
| 9 | Fits hitting parameter bounds | `at_bound` non-empty → the fit is reported as "at bound", never as an exponent. T15c |
| 10 | IsoFLOP minimum outside tested range | `isoflop_vertex` returns interior=False → excluded (R6). <3 accepted budgets → "IsoFLOP a not estimable" |
| 11 | Checkpoint-resume drift | T9 with `torch.equal` on params plus the loss tolerance |
| 12 | D nominal vs D_used (floor to whole steps) | Grid stores D_used and C_used; fits read only D_used (test_analysis asserts the column name) |
| 13 | Winner's curse: reusing the best sweep run as a grid point | Grid seed_init = base+1000; runner refuses a grid spec whose run_id matches a sweep run |
| 14 | uint8 arithmetic overflow when indexing (`arr[start]+...`) | get_batch casts the start indices to int64 before adding; T2 with a start near 90M |
| 15 | IsoFLOP under 6ND conventions: the groups are no longer iso-6ND | Convention table uses the surface + frontier only; IsoFLOP only under exact (stated in §G) |
| 16 | `evaluate` left in train mode / grad on / partial last batch | evaluate asserts `n_chars % ctx == 0`, uses inference_mode, and gives the same value twice |
| 17 | Thread env set after torch import (no effect) | Worker sets OMP/MKL env before importing torch; asserts `torch.get_num_threads()==threads` and logs it |

---

## E. CPU optimization (every speed-up is [VERIFY] until measured)

Order, rule, and whether it changes numerics:

| # | Measure | Decision rule | Numerics change? |
|---|---|---|---|
| 1 | Baseline: 1 process, `set_num_threads(1)`, `set_num_interop_threads(1)`, fp32, eager, tokens/s for sizes 1, 4, 7 at their grid tps, **3 min sustained**, first 10 steps dropped | Reference for everything else | — |
| 2 | Threads t ∈ {1,2,4,#P-cores×2,#physical} in one process | Per size, the speed-up curve. Hybrid CPU: pin nothing (Windows) but record it | Multi-thread reductions may change bits → T10 must pass at the chosen t |
| 3 | k concurrent processes × t threads with k·t ≤ #logical; aggregate tokens/s across the actual job mix | Pick the (k,t) that maximizes **cells per hour for this machine's assignment**, subject to RAM ≤ 70% and the longest run finishing before G2 | Same as 2 |
| 4 | Data loading share of step time | Must be < 5%. Else load the bin into RAM (90 MB) and precompute the batch indices | No |
| 5 | Eval cost share | Intermediate evals ≤ 10% of run time (256k sub-slice). Final eval on the 2M slice always | Intermediate evals only (final unchanged) |
| 6 | Batch size | **Not a knob** (protocol S11). Gradient accumulation only if RAM forces it, and then only after a test shows the final loss within 0.1σ_seed vs no accumulation | Yes → gated by the test |
| 7 | torch.compile | **Default off.** This machine has no MSVC [Certain]; Windows support is [VERIFY]. Use it only if ≥1.3× faster on every machine **and** the loss after 200 steps is within 1e-4 relative of eager. All-or-nothing across the grid | Yes → gated by the test |
| 8 | dtype bf16 | **Off.** Not tested unless the CPU reports AMX/avx512_bf16 | Yes |
| 9 | SDPA kernel | Keep `F.scaled_dot_product_attention`; T11 guards it | Kernel choice → T11 |
| 10 | Power and thermals | AC power, "Best performance" mode, sleep off. Re-time size 4 after 30 min to detect throttling; if it drops by >15%, project with the throttled rate | No |

---

## F. Experiment execution

- **Allowance.** `compute_allowance_hours` per machine goes in config.yaml (set at G0). Default [Guessing]: 12 h/day × 6 days (D8–D13) per machine.
- **Projection.** H(spec) = D_used × s_per_token(size, layout, host) × 1.10 (eval and ckpt overhead, re-measured in C11).
- **Cut rules (applied at C11, re-applied at G1).**

  | Condition (machine-total hours) | Action |
  |---|---|
  | H(pilot rest) + H(core) + H(Tier 2 slices) ≤ 0.6·A | Full plan |
  | H(pilot rest) + H(core) ≤ 0.8·A | Drop the Tier 2 slices |
  | H(Tier 1) ≤ 0.8·A < H(core) | Drop the 1e14 budget (it feeds the surface only if partial) |
  | H(Tier 1) > 0.8·A | Drop the 3e13 largest size (Plan App. D); recompute |
  | still > 1.25·A | Stop-and-ask (Plan 4.1); option: shift budgets down one notch |

- **Sharding.** No shared filesystem. `tasks.py design --assign` writes `docs/ASSIGNMENT.csv` by LPT bin-packing weighted by each host's measured throughput. Order: Tier 1 cells first (LPT within), then 1e14, then supplementary. Each machine runs `tasks.py run --host A` with k workers. Results move by git: `results/runs/*.json` only (small). Checkpoints stay local.
- **Resumability.** Write to `.tmp`, then `os.replace` (atomic on Windows [Likely]). The runner skips a spec whose JSON exists with `status=done`. Checkpoints are saved every 10% and on SIGINT. The lock file `locks/{run_id}` holds host, pid and heartbeat.
- **Dead run.** The heartbeat is updated every 1% of steps. `tasks.py status` flags a run as **stale** if its heartbeat is older than 3× the expected interval. Action: kill and restart (it resumes from checkpoint).
- **Diverged run.** NaN/inf → stop immediately. After 10% of steps: EMA(train loss) > 2× running min → stop. One rerun at 0.5×LR, recorded with `rerun_of`. Analysis reports fits with and without rerun cells. >10% of runs diverged → stop-and-ask.
- **Check-ins.** Twice daily (09:00, 21:00) Member A pulls, runs `tasks.py status` and T16 on the partial set, and posts the status table.
- **Rebalancing.** If a machine finishes its list early, it takes the *last* specs of the slowest machine's list after a git pull and posts to the team first. The runner still refuses duplicates by run_id.
- **G2 (D14 23:59).** No new launches. Runs still going finish if they end by D15 12:00; otherwise they are killed and recorded as `not_run`.

---

## G. Analysis pipeline

1. **Synthetic first (C8, C16).** `scripts/fake_runs.py` writes run JSONs from a known surface, the real GRID.csv and chosen noise. Every analysis function is tested on these before any real run exists.
2. **Fits** (on val loss, D_used, exact C): surface (Plan §6.8.1); frontier a, b; IsoFLOP a, b (exact convention only); pure power laws on the Tier 2 slices (if run); surface with vs without E (RQ5); conventions: surface+frontier under {N_nonemb, N_total} × {exact, 6N}.
3. **Intervals.** Noise bootstrap B=2000 (primary); stratified case bootstrap B=2000 (secondary); headline = wider. Report the share of degenerate resamples.
4. **Tables** (`results/tables/*.csv`): runs, lr_sweep, seed_noise, calibration, isoflop_vertices, surface_params, exponents (method × convention × interval), comparison, test_loss.
5. **Figures**: Plan §9.3 1–10, one function each in plots.py, each reading only `results/tables`.
6. **Traceability.** analyze writes `results/facts.json`: key → {value, rounding, source_file, locator (table/row/col or function), git_commit}. `facts_sheet.md` is rendered from it. The report cites facts by key, and check_numbers.py (C19) verifies the text. Chain: report number → facts.json key → table CSV row → run JSONs (run_id) → GRID.csv → config hash → tag.

---

## H. Paper comparison protocol

1. **Extraction.** Members A, B and C each fill `PAPER_EXTRACTION_{X}.csv` independently (Plan App. E columns), from the PDFs (arXiv IDs per Plan §2) [VERIFY versions: record the arXiv version, e.g. v1/v2]. `tasks.py merge-extraction` diffs them; a row enters `PAPER_EXTRACTION.csv` only when ≥2 extractions agree on value and location. Every Plan §2 number is UNKNOWN until then, including Kaplan 0.73 vs Porian's "reproduced" value, Hoffmann's approach 1/2/3 exponents and Porian's factor table.
2. **Definition columns are mandatory:** N convention, C convention (6N / +attention / +head), fit form (with or without offset), data, tokenizer, scale range, and whether the exponent refers to C or C_min (Kaplan).
3. **Comparable:** Plan §2.5 as is. Additionally **not** comparable: the Porian "last-layer FLOPs" effect. At V=27 the head term 2Vd is ≤2.6% of exact fpt; our convention gap is dominated by attention (up to ~24% of exact fpt) [Certain, arithmetic]. Say this explicitly.
4. **Wording rules.**
   - R1 OK. Make it precise: "reduces residuals by less than noise" = (RMS log-resid without E) − (with E) < σ_seed.
   - **R2: I disagree because** case resampling of a 20-cell design is degenerate (W4). **Instead:** noise bootstrap is primary, stratified case is secondary, the wider is reported. **Risk of the original:** intervals that are too narrow or undefined.
   - **R3: I disagree because** "excludes 0.5 → closer to Kaplan" also triggers for a CI of [0.85, 0.95] (beyond both) or [0.55, 0.65] (between both). **Instead:** "consistent with X" if X ∈ CI and the other ∉ CI; "between the two" if the CI excludes both and lies within (0.5, 0.73); "outside both" otherwise; "cannot distinguish" if both ∈ CI. Use 0.5 as the Hoffmann point and show 0.46–0.50 as a band. **Risk of the original:** a panelist spots a false "closer to" claim.
   - **R4: I disagree because** the two estimates use the same runs, so comparing interval widths ignores their correlation, and "either" is ambiguous. **Instead:** compute Δa = a_conv1 − a_conv2 inside each bootstrap resample and claim an effect only if the 95% CI of Δa excludes 0. **Risk of the original:** missing a real effect or claiming a spurious one.
   - R5 OK. Add the χ² upper bound and use it for the threshold.
   - R6 OK. Add: curvature c2 > 0, and at least 4 sizes at that budget.
5. **Sentence templates** (only these): "Our a = {a} [{lo}, {hi}] ({method}, {convention}); under rule R3 this is {verdict} relative to Kaplan (0.73, {loc}) and Hoffmann (≈0.5, {loc})." Every difference sentence lists the candidate reasons (scale, char-level, data, conventions, noise) and names which one the evidence supports, or says "not identified".

---

## I. 21-day calendar

Roles [Guessing]: **A** = data/compute/runs owner; **B** = model/FLOPs/tests owner; **C** = fits/papers/report owner. Everyone extracts papers and passes the comprehension gate. "Agent" = coding-agent sessions driven by any member.

| Day | Date | Gate | Agent | A | B | C |
|---|---|---|---|---|---|---|
| D1 | Thu 22 Oct | **G0** | C0–C3, C4 probe script, start C5 | Send supervisor email; install env on 3 machines; run probe | Read model.py line by line with tests | Start extraction (Kaplan) |
| D2 | Fri 23 | | C5–C8 | Probe on all machines → numbers to agent; download text8 if blocked | Review flops.py + hand-derive C2 values | Extraction (Hoffmann) |
| D3 | Sat 24 | | C9, C10, start early noise probe; C11 script | Run calibration A | Run calibration B | Run calibration C; extraction (Porian) |
| D4 | Sun 25 | | C11 report; C12 sweep launch | Monitor sweep | Review train.py, T9/T10 | Merge extraction; diff |
| D5 | Mon 26 | | C12 finish; C13 launch (noise, bracketing, batch) | Monitor | WALKTHROUGH model + FLOPs | Second-checker pass on extraction |
| D6 | Tue 27 | | C13 report; draft PROTOCOL.md | Review PILOT_REPORT | Review PILOT_REPORT | Write predictions (team, before results) |
| D7 | Wed 28 | **G1** | C14 freeze, ASSIGNMENT.csv | Sign; launch shard A | Sign; launch shard B | Sign; launch shard C |
| D8 | Thu 29 | | C16 fake runs + analysis | Check-ins | Report: method (model, FLOPs) | Report: background, related work |
| D9 | Fri 30 | | C16 | Check-ins | Method | Related work |
| D10 | Sat 31 | | C16 plots | Check-ins | Method | Draft comparison skeleton |
| D11 | Sun 1 Nov | | C16 done; partial-data dry run of analyze | Check-ins | Rehearse Q1–5 | Rehearse Q6–10 |
| D12 | Mon 2 | slack | — | Catch-up / rebalancing | Catch-up | Catch-up |
| D13 | Tue 3 | | Status, rebalance | Check-ins | Draft slides 1–6 | Rehearse Q11–15 |
| D14 | Wed 4 | **G2** | Stop launches; T16 | Collect all runs | Slides 1–6 | Results section skeleton |
| D15 | Thu 5 | | C17 | Verify T16, list `not_run` | Interpret figures | Interpret fits |
| D16 | Fri 6 | | C17, C18 | Test loss, samples review | Results text | COMPARISON.md with rule wording |
| D17 | Sat 7 | | C18, facts sheet | Limitations | Discussion | Discussion |
| D18 | Sun 8 | | C19 checker | Report full draft (all) | | |
| D19 | Mon 9 | slack | — | Fix checker hits | Slides final | Slides final |
| D20 | Tue 10 | | Repo cleanup | **Outside-questioner rehearsal**; comprehension gate | same | same |
| D21 | Wed 11 | buffer | C20 fresh clone | Submit | | |

---

## J. Defence preparation

| # | Question | Answer (short) |
|---|---|---|
| 1 | What is new? | Nothing algorithmic. A controlled small-scale replication with a frozen protocol, exact FLOP accounting, measured noise and a convention-sensitivity check. |
| 2 | Why should exponents at 25k–2.5M params mean anything? | They describe this regime only. We compare form and rough size, never constants (§2.5). |
| 3 | How big is your noise and what can it resolve? | σ = {fact} ({upper bound}). The simulation shows ±{x} on a at that σ, so we only distinguish differences > {y}. |
| 4 | Your bootstrap has 20 points. Is it valid? | Primary is the noise bootstrap at the measured σ; secondary is the stratified case bootstrap; we report the wider one. T15 verified coverage on synthetic data. |
| 5 | Is your "exact" FLOP count exact? | No. It is a convention: matmul FLOPs, causal attention halved, LN/softmax/GELU ignored. T7b checks the matmul terms against PyTorch's counter. |
| 6 | Why does Porian's last-layer effect not appear? | V=27, so the head is ≤2.6% of FLOPs; attention is the big term here. |
| 7 | Batch size changes with D. Isn't that a confound? | Yes. We measured it at one cell; the effect is {fact} vs σ {fact}. |
| 8 | Why 10% final LR, cosine, and your warmup? | Following Hoffmann and Porian; warmup floor because the raw heuristic gave 2 steps (CHANGELOG). |
| 9 | Did you tune on val and report on val? | LR was tuned on a separate val slice; fits use the other val slice; test was opened once (dated commit). |
| 10 | What if an IsoFLOP minimum is at the edge? | It is excluded (R6) and shown flagged; the surface fit is the cross-check. |
| 11 | Different machines give different numbers. Did that bias you? | The noise seeds ran across machines, so σ includes it; host is recorded per run. |
| 12 | Kaplan 0.73 vs your a: same definition? | Kaplan uses C_min and non-embedding N with 6N; our four-way table shows the convention effect. |
| 13 | Why character-level? | Clean counts, small head, CPU-feasible; the cost is weak comparability, which we state. |
| 14 | Show the causal mask is correct. | T3 live: perturb future tokens; earlier logits unchanged to 1e-6. |
| 15 | What did the AI write, and what do you understand? | Per AI_USAGE.md; each member explains any module live. |

**Comprehension check, no notes. Each member passes all of these; the owner is also asked to go deep on their own area:**
1. Derive fpt_exact for (2,32) on paper (= 202,752).
2. Explain why each grid cell is a separate run (schedule length).
3. Write the surface equation and say what E is (and is not).
4. Explain how the IsoFLOP vertex and the R6 test work.
5. Explain how the noise bootstrap works and why it is primary.
6. State one comparison with a paper using the R3 template, with its caveat.
7. Owner deep-dive: A explains the data split and window sampler, B the attention and mask, C the Huber-on-log loss and L-BFGS multi-start.

---

## K. Risks

| # | Risk | Trigger | Action | Decides |
|---|---|---|---|---|
| 1 | Throughput too low | C4/C11 projection > 1.25·A | §F cut rules | Team (A proposes) |
| 2 | Seed noise > 1% | Pooled σ or its upper bound > 1% at C13 | Widen caveats (R5); add seeds only if compute margin ≥ 30% | Team |
| 3 | Optimum unbracketed | Pilot vertex at an edge, or extrapolated N_opt within one size of an edge | Add an edge size (if D ≤ 90M), else that budget goes to the surface only; log before freeze | Team |
| 4 | torch/Python 3.13 install fails | C0 | Python 3.12 | Agent |
| 5 | text8 unavailable or ≠ 100M | C5 | Team downloads; else fallback corpus + regrid; stop-and-ask | Team |
| 6 | Unit test fails > 2 h | Any C-step | Stop-and-ask; no downstream step starts | Agent → B |
| 7 | Divergence > 10% | status | Stop; LR table review | Team |
| 8 | Machine lost (laptop needed, crash) | Stale heartbeats > 12 h | Rebalance its specs to the others | A |
| 9 | Paper number not locatable | Extraction disagreement | The number is not used; marked UNKNOWN | C |
| 10 | Supervisor rejects or shortens the deadline | G0 or later | Stop, or apply the cut order with new dates | Team |

---

## L. Definition of done (each item checked by a command or a file)

| # | Check | Command / file |
|---|---|---|
| 1 | Supervisor approval and deadline | `docs/SUPERVISOR.md` exists with a dated reply |
| 2 | Env recorded | `docs/ENV_A.txt`, `ENV_B.txt`, `ENV_C.txt` |
| 3 | Corpus provenance | `data/MANIFEST.csv` has url, date, sha256, licence; `python tasks.py data --verify` exits 0 |
| 4 | All tests incl. slow | `pytest -m "slow or not slow"` exits 0 |
| 5 | Calibration and tier decision | `docs/CALIBRATION.md` |
| 6 | Pilot: σ, bracketing, LR table, batch check | `docs/PILOT_REPORT.md` |
| 7 | Freeze before grid | `git tag -l protocol-v1` ; every grid record's `git_commit` descends from it (`tasks.py status --check-ancestry`) |
| 8 | Post-freeze changes logged | `git diff protocol-v1 -- config.yaml` hunks each match a CHANGELOG entry (manual) |
| 9 | Tier 1 complete | `python tasks.py status --check-grid` → T16 pass |
| 10 | Exponents × conventions with intervals | `results/tables/exponents.csv` has 4 conventions × 2 interval types |
| 11 | Every report number traced | `python tasks.py check-numbers report.md` → "0 untraced" |
| 12 | Paper numbers double-checked | `PAPER_EXTRACTION.csv`: every row has checker_1 ≠ checker_2 |
| 13 | Comparison wording | `docs/COMPARISON.md` uses only the §H templates |
| 14 | Test set opened once | `git log --format=%ad -- docs/TEST_UNLOCKED` is a single commit after the analysis tag |
| 15 | Reproducible | Fresh clone: `python tasks.py analyze && git diff --exit-code results/` |
| 16 | Defence gate | `docs/REHEARSAL.md` signed by all 3 plus the outside questioner |

## Verification of this plan itself
- The arithmetic tagged [Certain] above (FLOP/param values, eval overhead, sweep cost, 95.9M at 1e14, 2-step warmup) is re-run as unit tests in C2, C6, C9, and in a `test_plan_arithmetic.py`. If a value disagrees, the code wins and this file is corrected.
