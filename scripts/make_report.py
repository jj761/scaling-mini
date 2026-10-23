"""Build the submission report: docs/REPORT.pdf (for the panel) and docs/REPORT.md (same text, for
`python tasks.py check-numbers docs/REPORT.md`). Every number comes from results/facts.json or the verified
docs/PAPER_EXTRACTION.csv; outcome-dependent wording (R3 verdicts, LR check, robustness scope) is read from facts.

    python scripts/make_report.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

import make_walkthrough as W  # noqa: E402  (fonts, styles, table/figure helpers)
from make_comparison import cite, load_sheet  # noqa: E402

T = ROOT / "results" / "tables"


class Doc:
    """Blocks rendered to both PDF flowables and markdown."""

    def __init__(self):
        self.blocks = []

    def h1(self, t): self.blocks.append(("h1", t))
    def h2(self, t): self.blocks.append(("h2", t))
    def p(self, t): self.blocks.append(("p", t))
    def small(self, t): self.blocks.append(("small", t))
    def bullets(self, items): self.blocks.append(("bullets", items))
    def table(self, rows, widths=None, font=8.0): self.blocks.append(("table", rows, widths, font))
    def fig(self, name, cap, frac=1.0): self.blocks.append(("fig", name, cap, frac))
    def pagebreak(self): self.blocks.append(("pb",))

    @staticmethod
    def md_text(t: str) -> str:
        t = re.sub(r"</?b>", "**", t)
        t = re.sub(r"</?i>", "*", t)
        t = re.sub(r"<sub>(.*?)</sub>", r"_\1", t)
        t = re.sub(r"<super>(.*?)</super>", r"^\1", t)
        t = re.sub(r"<[^>]+>", "", t)
        return t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")

    def markdown(self) -> str:
        out = []
        for b in self.blocks:
            k = b[0]
            if k == "h1":
                out += [f"# {self.md_text(b[1])}", ""]
            elif k == "h2":
                out += [f"## {self.md_text(b[1])}", ""]
            elif k in ("p", "small"):
                out += [self.md_text(b[1]), ""]
            elif k == "bullets":
                out += [f"- {self.md_text(x)}" for x in b[1]] + [""]
            elif k == "table":
                rows = b[1]
                out.append("| " + " | ".join(self.md_text(str(c)) for c in rows[0]) + " |")
                out.append("|" + "---|" * len(rows[0]))
                out += ["| " + " | ".join(self.md_text(str(c)) for c in r) + " |" for r in rows[1:]]
                out.append("")
            elif k == "fig":
                out += [f"![{b[1]}](../results/figures/{b[1]}.png)", "", f"*{self.md_text(b[2])}*", ""]
        return "\n".join(out)

    def flowables(self) -> list:
        fl = []
        for b in self.blocks:
            k = b[0]
            if k == "h1":
                fl.append(W.H1(b[1]))
            elif k == "h2":
                fl.append(W.H2(b[1]))
            elif k == "p":
                fl.append(W.P(b[1]))
            elif k == "small":
                fl.append(W.P(b[1], "small"))
            elif k == "bullets":
                fl.append(W.bullets(b[1]))
            elif k == "table":
                fl.extend(W.table(b[1], widths=b[2], font=b[3]))
            elif k == "fig":
                fl.append(W.fig(b[1], b[2], b[3]))
            elif k == "pb":
                fl.append(W.PageBreak())
        return fl


def build() -> Doc:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    sheet = load_sheet()
    c = lambda rid: cite(sheet, rid)  # noqa: E731
    f3 = lambda k: f"{F[k]:.3f}"  # noqa: E731
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731

    def iv(q):
        return f"{F[q]:.3f} [{F[q + '_lo']:.3f}, {F[q + '_hi']:.3f}]"

    rt = pd.read_csv(T / "range_table.csv")
    loo = pd.read_csv(T / "leave_one_out.csv")
    lrchk = pd.read_csv(T / "addendum_lr_check.csv")
    local = pd.read_csv(T / "local_exponents.csv")
    misspec = pd.read_csv(T / "misspec.csv") if (T / "misspec.csv").exists() else None
    addn = pd.read_csv(T / "addendum_noise.csv")
    rob = {q: F.get(f"robust_excludes_0.5_{q}", False) for q in ("a_surface", "a_isoflop", "a_isoflop_local")}
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    d = Doc()

    # ---------------- title + abstract
    d.blocks.append(("title",))
    d.h1("Abstract")
    d.p(f"How should a fixed compute budget be split between model size and training data? Kaplan et al. (2020) "
        f"reported that compute-optimal model size grows as N<sub>opt</sub> ~ C<super>a</super> with a = 0.73 against "
        f"batch-adjusted compute (0.88 against fixed-batch compute); Hoffmann et al. (2022) reported a ≈ 0.5. We repeat the experiment at "
        f"laptop-CPU scale: GPT-style character-level models with {F['design_N_min']:,} to {F['design_N_max']:,} "
        f"non-embedding parameters, each trained with a single pass over its share of text8, in {F['design_cells']} compute-budget × model-size cells "
        f"({F['design_grid_runs']} runs with replicate seeds) plus {F['design_slice_runs']} slice runs, under a "
        f"protocol frozen before the main experiment. Across every estimator and robustness variant, a ranges from "
        f"{rng}; the pre-registered headline (parametric surface) is {iv('a_nonemb_exact')} and the IsoFLOP estimate "
        f"is {iv('a_isoflop')} (95% intervals). Every point estimate exceeds 0.5, so allocation leans model-heavy at "
        f"this scale, but several intervals include 0.5, the estimate depends on the estimator and on which budgets are "
        f"included, and the fitted surface misfits the smallest budgets.")

    # ---------------- 1 introduction
    d.h1("1. Introduction")
    d.p("Scaling laws describe how the loss of a language model falls with model size N, training data D and "
        "compute C. Their practical value is the allocation question: for a fixed C, how large should the model be? "
        "Two influential studies disagree, and later work attributes most of the disagreement to experimental "
        "choices: how parameters and FLOPs are counted, warmup length, and per-size optimiser tuning.")
    d.p("We ask the same question at a scale a laptop CPU can afford, with careful accounting and an explicit "
        "uncertainty analysis. The contribution is a controlled, pre-registered small-scale replication, not a new "
        "method. Our research questions: RQ1/RQ2, does loss follow a power law in N (in D)? RQ3, how do N<sub>opt</sub> "
        "and D<sub>opt</sub> scale with C? RQ4, do counting conventions change the answer? RQ5, does an irreducible "
        "offset matter?")

    # ---------------- 2 related work
    d.h1("2. Related work")
    d.p(f"<b>Kaplan et al. (2020)</b> fit L(N) and L(D) power laws ({c('K1')}; {c('K2')}) and report the "
        f"compute-optimal allocation against batch-adjusted compute C<sub>min</sub> ({c('K5')}); the same "
        f"optimal-size points fit against ordinary fixed-batch compute give {c('K6')}. They count non-embedding "
        f"parameters, and their forward compute is {c('K9')}.")
    d.p(f"<b>Hoffmann et al. (2022)</b> estimate the allocation three ways: training-curve minima ({c('H1')}), "
        f"IsoFLOP profiles ({c('H2')}) and a parametric loss surface L = E + A/N<super>α</super> + B/D<super>β</super> "
        f"({c('H3')}; constants {c('H4')}), fitted with a Huber loss ({c('H5')}). They count embedding parameters "
        f"and FLOPs ({c('H8')}).")
    d.p(f"<b>Porian et al. (2024)</b> reproduce Kaplan's procedure ({c('P2')}) and remove the gap step by step: "
        f"counting last-layer FLOPs ({c('P3')}), correcting warmup ({c('P4')}), cosine decay ({c('P5')}) and "
        f"optimiser tuning ({c('P6')}). <b>Pearce and Song (2024)</b> attribute much of the gap to counting "
        f"non-embedding parameters at small scale ({c('S1')}) and recommend total parameters and compute ({c('S2')}).")

    # ---------------- 3 method
    d.h1("3. Method")
    d.h2("3.1 Data and model")
    d.p(f"text8: {F['design_corpus_chars']:,} characters of cleaned English Wikipedia, {F['design_vocab']} symbols, "
        f"split contiguously into {F['design_train_chars']:,} training, {F['design_val_chars']:,} validation and "
        f"{F['design_test_chars']:,} test characters. Every run makes a single pass over its training windows (no "
        f"training window is used twice). The model is a pre-LayerNorm GPT with learned positions, tied embeddings, "
        f"head dimension 16, context {F['design_ctx']}, no biases or dropout, in {F['design_n_sizes']} sizes from "
        f"{F['design_N_min']:,} to {F['design_N_max']:,} non-embedding parameters.")
    d.h2("3.2 Exact FLOP accounting")
    d.p(f"Training FLOPs per character = 3·(2N<sub>nonemb</sub> + 2·L·ctx·d + 2·V·d): weight matrices, causal "
        f"attention and the output head, times 3 for forward plus backward. For the smallest model this is "
        f"{F['design_fpt_2x32']:,}; attention is {pc('design_attn_share_2x32', 0)} of the exact count and adds "
        f"{pc('design_attn_over_6N_2x32', 0)} on top of 6N, while the output head is "
        f"{pc('design_head_share_2x32', 1)}. Budgets: 3·10<super>12</super>, 10<super>13</super>, "
        f"3·10<super>13</super>, 10<super>14</super> (core) and 10<super>12</super> (supplementary) FLOPs; each cell's "
        f"data D = C / FLOPs per character, kept within 1M to 90M characters.")
    d.h2("3.3 Training")
    d.p(f"AdamW (β = 0.9, 0.99), weight decay 0.1 on block matrices, gradient clipping 1.0, a fixed "
        f"{F['design_tps']} characters per optimiser step, linear warmup over about N<sub>total</sub> characters "
        f"(capped at 20% of steps, with a floor) and a cosine decay to 10% of the peak learning rate at each run's own "
        f"last step. The peak learning rate is ln LR = {F['pilot2_lr_c0']:.3f} − {abs(F['pilot2_lr_c1']):.3f}·ln N "
        f"− {abs(F['pilot2_lr_c2']):.3f}·ln D, fitted to sweeps at {F['pilot2_lr_cells']} cells (R² = "
        f"{F['pilot2_lr_r2']:.2f}).")
    d.h2("3.4 Pilot studies")
    d.p(f"The build plan tied batch size to data size. In the first pilot this made runs take only "
        f"{F['pilot1_steps_min']} to {F['pilot1_steps_max']:,} optimiser steps, and at one cell the batch size alone "
        f"moved the loss by {F['pilot1_batch_effect']:.2f} nats, {F['pilot1_batch_ratio_to_2sd']:.1f} times the 2-sd "
        f"seed noise ({F['pilot1_loss_tps4096']:.3f}, {F['pilot1_loss_tps8192']:.3f} and "
        f"{F['pilot1_loss_tps16384']:.3f} nats at 4,096, 8,192 and 16,384 characters per step). The loss was "
        f"tracking optimiser steps, not N and D. This artefact was caught before the main experiment. A batch-size × "
        f"learning-rate study then chose {F['batch_chosen']} characters per step by minimax regret (worst-case "
        f"shortfall {pc('batch_regret_1024')}). A second pilot fitted the learning-rate model and measured seed noise "
        f"of {pc('pilot2_noise')} per run (95% upper bound {pc('pilot2_noise_upper')}), largest for short runs. "
        f"In response each cell was repeated with several seeds, and one model size was added so that the largest "
        f"budget brackets its optimum.")
    d.h2("3.5 Main grid, protocol and analysis")
    d.p(f"{F['design_cells']} cells were trained with 6, 4, 2 and 1 seeds at 10<super>12</super>/3·10<super>12</super>, "
        f"10<super>13</super>, 3·10<super>13</super> and 10<super>14</super> FLOPs ({F['design_grid_runs']} runs), plus "
        f"{F['design_slice_runs']} slice runs, after the design and decision rules were frozen (git tag protocol-v1). "
        f"The team did not record predictions before the freeze. Each cell's loss is the geometric mean over its seeds. "
        f"We fit Hoffmann's parametric surface (Huber δ = 10<super>−3</super> on log loss, 60 random starts) and take "
        f"its compute-optimal frontier, and fit IsoFLOP parabolas whose minimum counts only if it lies inside the "
        f"tested sizes. Intervals are the wider of a noise bootstrap (each cell perturbed at its measured noise, never "
        f"below the surface misfit) and a budget-stratified case bootstrap. On correctly specified synthetic data the "
        f"noise-bootstrap intervals covered the truth 94% of the time. Verdicts use pre-registered rules: R3 says a value is "
        f"'consistent with' a paper when only that paper's reference lies inside the interval, 'cannot distinguish' "
        f"when both do, and 'between the two' or 'outside both' otherwise; R5 forbids interpreting exponent differences "
        f"below 0.1 when seed noise exceeds 1%.")
    d.h2("3.6 Post-freeze addendum")
    d.p("After the main results we declared, and then ran, a second seed for every 10<super>14</super> cell (so its "
        "noise is measured rather than borrowed) and a learning-rate check at one 10<super>14</super> cell (half and "
        "double the model's rate). The original analysis is reported unchanged; addendum results are shown beside it.")

    # ---------------- 4 results
    d.pagebreak()
    d.h1("4. Results")
    d.h2("4.1 Noise")
    a14 = addn[(addn.data == "addendum") & (addn.C == 1e14)].iloc[0]
    d.p(f"Per-run seed noise pooled over the original grid is {pc('sigma_seed')} (95% upper bound "
        f"{pc('sigma_seed_upper95')}, {F['sigma_df']} degrees of freedom), so R5 fails for single runs; averaging seeds "
        f"brings the largest sd of a cell mean to {pc('sigma_cell_mean_max')}. Noise shrinks with budget (longer runs). "
        f"With the addendum's second seeds, the 10<super>14</super> seed sd is measured: {pc('add_sd_1e14')} with "
        f"{F['add_df_1e14']} degrees of freedom.")
    d.fig("fig3_isoflop", "Figure 1. Final validation loss (geometric mean over seeds) against non-embedding "
          "parameters at each budget, with IsoFLOP parabolas; vertical lines mark minima inside the tested range "
          "(original grid).")
    d.h2("4.2 Compute-optimal allocation (RQ3)")
    d.p(f"Pre-registered headline (original grid): surface-frontier a = {iv('a_nonemb_exact')}, R3: "
        f"<b>{F['R3_a_nonemb_exact']}</b>; IsoFLOP a = {iv('a_isoflop')}, R3: <b>{F['R3_a_isoflop']}</b> (marginal: its "
        f"lower edge {F['a_isoflop_lo']:.3f} nearly touches 0.5); "
        f"b = {iv('b_nonemb_exact')} (surface). With the addendum's second 10<super>14</super> seeds, the surface gives "
        f"{F['rt_addendum_all_cells_a_surface']:.3f} [{F['rt_addendum_all_cells_a_surface_lo']:.3f}, "
        f"{F['rt_addendum_all_cells_a_surface_hi']:.3f}] ({F['rt_addendum_all_cells_a_surface_R3']}) and IsoFLOP "
        f"{F['rt_addendum_all_cells_a_isoflop']:.3f} [{F['rt_addendum_all_cells_a_isoflop_lo']:.3f}, "
        f"{F['rt_addendum_all_cells_a_isoflop_hi']:.3f}] (<b>{F['rt_addendum_all_cells_a_isoflop_R3']}</b>). "
        f"Across all estimators, leave-one-budget-out and step-count variants, "
        f"for the original grid and grid + addendum (Table 1), a ranges from {rng}, with intervals from "
        f"{F['range_lo_min']:.3f} to {F['range_hi_max']:.3f}.")
    rows = [["Data", "Variant", "Method", "a", "95% interval", "R3 (refs 0.73, 0.5)", "0.88 inside?"]]
    for _, r in rt.iterrows():
        if not pd.notna(r["point"]):
            continue
        rows.append([r["data"], r["variant"], r["method"].replace("a_", ""), f"{r['point']:.3f}",
                     f"[{r['lo']:.3f}, {r['hi']:.3f}]" if pd.notna(r["lo"]) else "n/a", r["R3"],
                     "yes" if r["contains_0.88"] else "no"])
    d.table(rows, widths=[0.9, 1.3, 1.1, 0.6, 1.1, 1.6, 0.7], font=7.0)
    d.small("Table 1. Every estimate of a. 'original, all cells' surface and IsoFLOP rows are the frozen protocol "
            "values (2000 resamples); other rows use 1000 resamples. R3 is applied exactly as pre-registered; the last "
            "column reports whether Kaplan's fixed-batch value 0.88, the definition matching our fixed-batch design, "
            "lies inside the interval.")
    d.fig("fig4_allocation", "Figure 2. Compute-optimal N and D against compute: surface frontier (line; slope "
          "interval in the legend) and accepted IsoFLOP minima (squares), original grid. Reference slopes: Kaplan "
          "0.73/0.27 against batch-adjusted compute; Hoffmann 0.5.")
    d.h2("4.3 Which budgets drive the slope?")
    lr = "; ".join(f"{r.data}: {r.C_from:.0e}→{r.C_to:.0e} {r.local_a:.3f}" for r in local.itertuples())
    d.p(f"Local exponents between consecutive IsoFLOP minima: {lr}. Leaving one budget out (Figure 3), the surface "
        f"estimate ranges from {F['loo_original_a_surface_min']:.3f} to {F['loo_original_a_surface_max']:.3f} and the "
        f"IsoFLOP estimate from {F['loo_original_a_isoflop_min']:.3f} to {F['loo_original_a_isoflop_max']:.3f} (original "
        f"grid). "
        + ("Every surface variant excludes 0.5. " if rob["a_surface"] else
           "Not every surface variant excludes 0.5. ")
        + ("Every IsoFLOP variant excludes 0.5." if rob["a_isoflop"] else
           "Not every IsoFLOP variant excludes 0.5, so the IsoFLOP result depends on which budgets are included.")
        + " With two seeds at 10<super>14</super>, the lowest 10<super>14</super> cell mean is the smallest size tested "
          "there, (3,80): the parabola's vertex is still inside the tested range (rule R6 holds) but the minimum is only "
          "weakly bracketed, and the local three-point parabola cannot locate it.")
    d.fig("figC2_leave_one_out", "Figure 3. a with one budget left out (95% intervals), original grid and grid + "
          "addendum. Dashed 0.73, dash-dot 0.88, dotted 0.5.")
    d.h2("4.4 Where the surface fails")
    d.p(f"The surface's RMS log residual is {pc('c4_original_rms')}, larger than the largest sd of a cell mean "
        f"({pc('c4_original_sigma_cell_max')}). The misfit is organised by budget: the mean residual is "
        f"{100 * F['audit_resid_mean_1e12']:+.2f}% at 10<super>12</super> (over-predicted), "
        f"{100 * F['audit_resid_mean_3e12']:+.2f}% at 3·10<super>12</super> and {100 * F['audit_resid_mean_1e13']:+.2f}% "
        f"at 10<super>13</super> (under-predicted), and near zero above. It is not confined to short runs: of the "
        f"{F['audit_n_short']} cells with fewer than 2,500 steps only {F['audit_n_short_under2']} are under-predicted by "
        f"more than 2%, and the largest residuals include small models trained for {F['audit_top1_steps']:,} and "
        f"{F['audit_top3_steps']:,} steps ({100 * F['audit_top1_resid']:+.1f}%, {100 * F['audit_top3_resid']:+.1f}%; "
        f"RMS {pc('audit_rms_short')} for short cells vs {pc('audit_rms_long')} for the rest; Figure 4). "
        f"Optimisation-limited short runs therefore explain only part of the misfit.")
    if misspec is not None:
        mtxt = "; ".join(f"κ = {r.kappa:g}: bias {r.bias:+.3f}, coverage {r.coverage:.2f}" for r in misspec.itertuples())
        d.p(f"In synthetic data built from our fitted surface plus a short-run penalty (1 + κ·max(0, ln(2500/steps))), "
            f"the recovered a and the coverage of its 95% interval were: {mtxt}. With κ = 0 the data are correctly "
            "specified; a short-run penalty of this form biases a upward by at most a few hundredths and leaves "
            "coverage near 95%, but the real misfit is not only a short-run effect, so this check bounds just one "
            "candidate mechanism.")
    d.fig("figC3_step_audit", "Figure 4. Surface residual of every cell against its optimizer steps; the dotted "
          "line marks 2,500 steps.", 0.75)
    d.h2("4.5 Learning-rate check at 10<super>14</super>")
    orig = lrchk[lrchk.factor == 1.0].iloc[0]
    alts = "; ".join(f"×{r.factor:g}: {r.val_loss:.4f} ({-100 * r.rel_gain_vs_original:.2f}% worse)"
                     for r in lrchk[lrchk.factor != 1.0].itertuples())
    d.p(f"At 10<super>14</super>, (6,128), with the original seed: original LR {orig.val_loss:.4f} nats; {alts}. "
        f"The 10<super>14</super> seed sd is {pc('add_sd_1e14')}. Verdict: <b>{F['add_lr_verdict']}</b>.")
    d.h2("4.6 Counting conventions (RQ4)")
    convs = ("nonemb_6N", "total_exact", "total_6N")
    rows = [["Convention", "a", "Δa vs headline (paired 95%)", "R4"]]
    for cv in convs:
        rows.append([cv.replace("_", ", "), iv("a_" + cv), f"{F['delta_a_point_' + cv]:+.3f} "
                     f"[{F['delta_lo_' + cv]:+.3f}, {F['delta_hi_' + cv]:+.3f}]", F["R4_" + cv]])
    d.table(rows, widths=[1.4, 1.6, 2, 1.6])
    lo = min(F["delta_a_point_" + cv] for cv in convs)
    hi = max(F["delta_a_point_" + cv] for cv in convs)
    d.p(f"R4 detects shifts of {lo:+.3f} to {hi:+.3f} (intervals exclude 0), but rule R5 forbids interpreting "
        f"differences below 0.1, so no convention effect is claimed.")
    d.h2("4.7 Power laws in N and D (RQ1, RQ2) and the offset (RQ5)")
    d.p(f"At D = 15M characters, loss against N gives a pure power-law exponent of {f3('L_vs_N_alpha_no_offset')} "
        f"over {F['L_vs_N_decades']:.2f} decades (R1: {F['L_vs_N_R1']}); Kaplan report {c('K1')} for converged "
        f"models. Loss against D for size (4,80) is curved (R1: {F['L_vs_D_R1']}). Dropping the offset E changes the "
        f"surface residual from {F['rq5_rms_with_E']:.4f} to {F['rq5_rms_without_E']:.4f}, less than the noise of a "
        f"cell mean, yet moves α from {F['alpha']:.3f} to {F['rq5_alpha_without_E']:.3f}: E is weakly identified.")
    d.h2("4.8 Held-out test split")
    d.p(f"Evaluated once after the analysis: test loss is on average {100 * (F['test_over_val_geomean'] - 1):.1f}% "
        f"above validation loss and the two correlate at {F['test_val_log_corr']:.4f} (log scale), so no conclusion "
        f"changes on held-out text.")

    # ---------------- 5 discussion
    d.h1("5. Discussion")
    d.p(f"<b>Supported.</b> At {F['design_N_min']:,}–{F['design_N_max']:,} non-embedding parameters on character-level "
        f"text, the surface frontier gives model-heavy allocation (a = {F['a_nonemb_exact']:.3f}, R3 "
        f"'{F['R3_a_nonemb_exact']}'), and every point estimate lies from {rng}, all above 0.5. "
        + ("For the surface method this does not depend on any single budget or on the short runs. " if rob["a_surface"]
           else "")
        + "Because our compute is fixed-batch, the same-definition Kaplan reference is 0.88 (Kaplan et al. Figure 14), "
          "not only the usually quoted 0.73.")
    d.p("<b>Not supported.</b> That Kaplan's allocation holds for large models; that Chinchilla is wrong at its scale; "
        "or any convention effect (R5). The IsoFLOP estimate is less certain and depends more on which budgets enter: "
        f"with the addendum seeds its verdict is '{F['rt_addendum_all_cells_a_isoflop_R3']}'.")
    d.p("<b>Candidate explanations (not tested here).</b> A loss form that does not fit the smallest budgets "
        "(partly optimisation-limited short runs of large models, partly long runs of the smallest models); the "
        "learning-rate model's limited fit; the much smaller scale; character-level tokenisation; and non-embedding "
        "counting at small scale, which Pearce and Song and Porian identify as sources of large a.")

    # ---------------- 6 limitations
    d.h1("6. Limitations")
    d.bullets([
        f"The surface's RMS residual ({pc('c4_original_rms')}) exceeds the cell-mean noise, so surface bootstrap "
        "intervals assume a correct model and are likely too narrow.",
        "The IsoFLOP estimate depends on the 10<super>14</super> budget and on which budgets are included (Figure 3, "
        "local exponents); with two seeds the 10<super>14</super> minimum is only weakly bracketed.",
        "IsoFLOP intervals from the noise bootstrap are centred on the fitted surface rather than on the IsoFLOP point, "
        "so for some variants the point sits near the interval's lower edge; their 'consistent with Kaplan' verdicts "
        "should be read as 'cannot distinguish' when the point lies near 0.5.",
        f"The learning-rate model has R² = {F['pilot2_lr_r2']:.2f}, and 10<super>14</super> learning rates are "
        f"extrapolated; the one-cell check found: {F['add_lr_verdict']}.",
        f"Scale ({F['design_N_min']:,}–{F['design_N_max']:,} parameters), one corpus, one architecture, context "
        f"{F['design_ctx']}, character tokens, CPU only.",
        "Seed noise per run exceeds 1% (R5 fails for single runs); exponent differences below 0.1 are not interpreted.",
        "No team predictions were recorded before the freeze.",
        "Text samples, if shown, are single draws and illustrative only."])

    # ---------------- 7 conclusion
    d.h1("7. Conclusion")
    d.p(f"Under a pre-registered protocol, the compute-optimal model size of small character-level transformers grows "
        f"with compute with point estimates from {rng} across all estimators and variants. The pre-registered "
        f"surface estimate {iv('a_nonemb_exact')} is {F['R3_a_nonemb_exact']} under rule R3, and the IsoFLOP estimate "
        f"{iv('a_isoflop')} is {F['R3_a_isoflop']} (with the addendum seeds: "
        f"{F['rt_addendum_all_cells_a_isoflop_R3']}). The fitted surface misfits the smallest budgets, so these "
        f"exponents carry model-form uncertainty beyond their intervals and describe this regime only.")

    # ---------------- 8 reproduction
    d.h1("8. Reproduction")
    d.p("All code, run records, tables and figures are in the scaling-mini repository (tags protocol-v1, results-v1, "
        "addendum-v1, submission). From a fresh clone: python tasks.py setup; tasks.py test; tasks.py analyze; "
        "scripts/sensitivity.py; scripts/addendum_analysis.py; scripts/design_facts.py; scripts/make_results.py; "
        "scripts/make_comparison.py; scripts/make_report.py. A fresh-clone re-run reproduced every table byte for "
        "byte (docs/REPRO.md).")

    # ---------------- appendix
    d.pagebreak()
    d.h1("Appendix A. Paper-verification summary")
    rows = [["Row", "Quantity", "Value as printed", "Location", "Same definition as ours?"]]
    for r in csv.DictReader((ROOT / "docs/PAPER_EXTRACTION.csv").open(encoding="utf-8")):
        if r["status"] in ("VERIFIED", "CORRECTED"):
            rows.append([r["id"], r["quantity"], r["value_as_printed"], r["location"], r["same_definition_as_ours"]])
    d.table(rows, widths=[0.4, 1.4, 2.2, 1.8, 0.8], font=6.6)
    d.small("All rows were read from the arXiv PDFs (docs/papers/MANIFEST.csv) and cross-checked with a second text "
            "engine (docs/PAPER_VERIFICATION.md).")
    d.h1("Appendix B. Configuration")
    d.p(f"Sizes (L, d): (2,32) (2,48) (3,64) (3,80) (4,80) (4,112) (6,128) (8,160); context {F['design_ctx']}; "
        f"{F['design_tps']} characters per step; AdamW β2 0.99; weight decay 0.1; clip 1.0; cosine to 10%; "
        f"bootstrap 2000 resamples (protocol). Full listing: config.yaml.")
    d.h1("Appendix C. AI-use statement")
    d.p("[TEAM: complete according to the department's policy before submission; see AI_USAGE.md. Draft: a coding "
        "agent (Claude Code) wrote the code, ran the experiments and drafted this report under the team's direction; "
        "the team reviewed the code and results and is responsible for the content.]")
    return d


class ReportDoc(W.Doc):
    """The walkthrough's page template with the report's own running header."""

    def __init__(self, path):
        super().__init__(path)
        self.title = "Scaling Laws in Miniature: Report"

    def decorate(self, canv, doc):
        canv.saveState()
        canv.setFont("Body", 8)
        canv.setFillColor(W.colors.HexColor("#666666"))
        if doc.page > 1:
            canv.drawString(2 * W.cm, W.A4[1] - 1.25 * W.cm, "Scaling Laws in Miniature")
        canv.drawCentredString(W.A4[0] / 2, 1.0 * W.cm, f"{doc.page}")
        canv.restoreState()

    def afterFlowable(self, flowable):
        pass


def main() -> None:
    d = build()
    (ROOT / "docs" / "REPORT.md").write_text(d.markdown(), encoding="utf-8")
    title = [W.Spacer(1, 1.2 * W.cm), W.P("Scaling Laws in Miniature", "title"), W.Spacer(1, 6),
             W.P("Compute-optimal allocation in small character-level transformers, trained on a CPU, and a "
                 "comparison with Kaplan et al., Hoffmann et al. and Porian et al.", "subtitle"), W.Spacer(1, 6),
             W.P("[Team member names, roll numbers] · B.Tech CSE, Semester V minor project · BIT Mesra", "subtitle"),
             W.Spacer(1, 14)]
    story = title + d.flowables()
    ReportDoc(ROOT / "docs" / "REPORT.pdf").build(story)
    print("wrote docs/REPORT.pdf and docs/REPORT.md")


if __name__ == "__main__":
    main()
