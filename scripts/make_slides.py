"""Slides: build slides/content.json from results/facts.json and the verified paper sheet, write the same text to
docs/SLIDES.md (for `python tasks.py check-numbers docs/SLIDES.md`), then run slides/build.js to produce
docs/SLIDES.pptx. With --pdf, export docs/SLIDES.pdf through PowerPoint (Windows) for review.

    python scripts/make_slides.py [--pdf]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from make_comparison import cite, load_sheet  # noqa: E402
from scalemini.config import load_config  # noqa: E402
from scalemini.flops import fpt, n_params  # noqa: E402

T = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"


def content() -> dict:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    sheet = load_sheet()
    cfg = load_config()
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731
    iv = lambda q: f"{F[q]:.3f} [{F[q + '_lo']:.3f}, {F[q + '_hi']:.3f}]"  # noqa: E731
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    val = lambda rid: sheet[rid]["value_as_printed"]  # noqa: E731
    loc = lambda rid: f"{sheet[rid]['paper_id'].split('(')[0].split(' ', 1)[1].strip()}, {sheet[rid]['table_eq_fig']}"  # noqa: E731

    # FLOP composition per size, % of the exact count
    sizes = [tuple(s) for s in cfg.model.sizes]
    comp = {"labels": [f"({L},{d})" for L, d in sizes], "weights": [], "attention": [], "head": []}
    for L, d in sizes:
        e = fpt(L, d, cfg.context, 27)
        n = n_params(L, d, cfg.context, 27)["N_nonemb"]
        comp["weights"].append(round(100 * 6 * n / e, 1))
        comp["attention"].append(round(100 * 3 * 2 * L * cfg.context * d / e, 1))
        comp["head"].append(round(100 * 3 * 2 * 27 * d / e, 1))
    noise = pd.read_csv(T / "addendum_noise.csv")
    nz = noise[noise.data == "addendum"].sort_values("C")
    conv = [("non-emb., 6N", "nonemb_6N"), ("total, exact", "total_exact"), ("total, 6N", "total_6N")]
    lrchk = pd.read_csv(T / "addendum_lr_check.csv")
    rt = pd.read_csv(T / "range_table.csv")
    rt = rt[rt.point.notna()]
    rows = [["Data", "Variant", "Method", "a [95%]", "R3"]]
    keep = rt[(rt.method.isin(["a_surface", "a_isoflop"]))
              & ((rt.variant == "all cells") | ((rt.data == "original") & (rt.variant != "without 1e+12")))]
    order = {"all cells": 0, "steps >= 2500": 1}
    keep = keep.assign(_v=keep.variant.map(order).fillna(2), _d=keep.data.map({"original": 0, "addendum": 1}))
    keep = keep.sort_values(["_v", "_d", "method", "variant"], ascending=[True, True, False, True])
    for r in keep.itertuples():
        rows.append([r.data, r.variant, r.method.replace("a_", ""),
                     f"{r.point:.2f} [{r.lo:.2f}, {r.hi:.2f}]" if pd.notna(r.lo) else f"{r.point:.2f}", r.R3])
    samp = (ROOT / "results/samples/samples.md").read_text(encoding="utf-8")

    def sample(prefix):
        lines = samp.splitlines()
        for i, l in enumerate(lines):
            if l.startswith("## " + prefix):
                for j in range(i, min(i + 30, len(lines))):
                    if lines[j].startswith("temperature 0.8, seed 0"):
                        return l[3:], lines[j + 2][2:][:190]
        return prefix, ""

    s_big, s_opt = sample("C = 3e+13, largest"), sample("C = 3e+13, lowest loss")
    s_big = ("Largest model at 3e13: (8,160) on few characters", s_big[1])
    s_opt = ("Compute-optimal at 3e13: (3,80) on 10x more characters", s_opt[1])
    rob_s, rob_i = F.get("robust_excludes_0.5_a_surface"), F.get("robust_excludes_0.5_a_isoflop")
    S = []
    S.append({"layout": "TITLE", "title": "Scaling Laws in Miniature",
              "subtitle": "How should compute be split between model size and data? A pre-registered replication on a laptop CPU",
              "footer": "[Team member names] · B.Tech CSE Semester V minor project · BIT Mesra"})
    S.append({"layout": "STATS", "section": "Question", "title": "Two landmark papers disagree on how to spend compute",
              "stats": [{"big": val("K5"), "label": f"Kaplan: N_opt ~ C_min^a ({loc('K5')})"},
                        {"big": val("K6"), "label": f"Kaplan, fixed-batch compute ({loc('K6')})"},
                        {"big": "0.50", "label": f"Hoffmann approach 1 ({loc('H1')})"},
                        {"big": "0.518", "label": f"Porian after corrections, OWT2 ({loc('P6')})"}],
              "note": f"Porian reproduce Kaplan at 0.864 and remove the gap by counting head FLOPs, fixing warmup and tuning the optimiser. All values read from the PDFs."})
    S.append({"layout": "TWO", "section": "Question", "title": "We measure the allocation exponent ourselves, under rules fixed in advance",
              "left_head": "Research questions", "left": ["RQ1/RQ2: power laws in N and in D", "RQ3: how N_opt and D_opt grow with compute (main)",
                                                            "RQ4: do counting conventions matter?", "RQ5: does an offset E matter?"],
              "right_head": "What we claim, and not", "right": ["A measured exponent with intervals", "A comparison that says what is comparable",
                                                                "Not a new law; not valid for large models", "No team predictions were recorded before the freeze"]})
    S.append({"layout": "STATS", "section": "Method", "title": f"{F['design_cells']} cells, {F['design_grid_runs']} runs with replicate seeds, one laptop",
              "stats": [{"big": f"{F['design_n_sizes']}", "label": f"model sizes, {F['design_N_min']:,} to {F['design_N_max']:,} non-embedding params"},
                        {"big": "4", "label": "core budgets, 3e12 to 1e14 FLOPs"},
                        {"big": f"{F['design_slice_runs']}", "label": "slice runs for RQ1/RQ2"},
                        {"big": f"{F['design_tps']}", "label": "characters per optimiser step"}],
              "note": f"text8: {F['design_corpus_chars']:,} characters, {F['design_vocab']} symbols; single pass; design frozen as protocol-v1 before the main grid."})
    S.append({"layout": "CHART", "section": "Method", "title": f"Attention adds {pc('design_attn_over_6N_2x32', 0)} on top of 6N for our smallest model",
              "chart": {"type": "stackedbar", "labels": comp["labels"],
                        "series": [["weights (6N)", comp["weights"]], ["attention", comp["attention"]], ["output head", comp["head"]]],
                        "title": "share of exact training FLOPs (%)", "fmt": "0"},
              "side": [f"Exact count = 3·(2N + 2·L·ctx·d + 2·V·d)", f"(2,32): {F['design_fpt_2x32']:,} FLOPs per character",
                       f"Attention: {pc('design_attn_share_2x32', 0)} of the exact count", f"Output head: at most {pc('design_head_share_2x32', 1)} (27 symbols)"]})
    S.append({"layout": "CHART", "section": "Method", "title": "A batch-size rule made loss track steps; the pilot caught it",
              "chart": {"type": "bar", "labels": ["4,096", "8,192", "16,384"],
                        "series": [["val. loss (nats/char)", [round(F["pilot1_loss_tps4096"], 3), round(F["pilot1_loss_tps8192"], 3), round(F["pilot1_loss_tps16384"], 3)]]],
                        "title": "same cell, same data, different characters per step", "fmt": "0.000"},
              "side": [f"Batch alone moved loss {F['pilot1_batch_effect']:.2f} nats", f"= {F['pilot1_batch_ratio_to_2sd']:.1f}× twice the seed noise",
                       f"Runs had {F['pilot1_steps_min']}–{F['pilot1_steps_max']:,} steps", f"Fix: fixed {F['batch_chosen']} chars/step, chosen by a batch × LR study"]})
    S.append({"layout": "CHART", "section": "Results", "title": "Short runs are noisy, so short cells get more seeds",
              "chart": {"type": "bar", "labels": [f"{c:.0e}" for c in nz.C], "series": [["pooled seed sd (%)", [round(100 * v, 2) for v in nz.pooled_rel_sd]]],
                        "title": "per-run seed sd by budget, % (grid + addendum)", "fmt": "0.00"},
              "side": ["Seeds per cell: 6, 6, 4, 2, 2 (1e14: 1 + addendum seed)", f"Per-run sd {pc('sigma_seed')}: R5 fails for single runs",
                       f"Largest sd of a cell mean {pc('sigma_cell_mean_max')}", f"1e14 now measured: {pc('add_sd_1e14')} ({F['add_df_1e14']} df)"]})
    S.append({"layout": "IMAGE", "section": "Results", "title": "Each budget has an interior optimum that moves to larger models",
              "image": str(FIG / "fig3_isoflop.png"), "caption": "Loss vs model size per budget (cell means); lines are IsoFLOP parabolas, verticals their minima."})
    S.append({"layout": "TABLE", "section": "Results", "title": f"Model-heavy here: a = {rng} across every estimate",
              "rows": rows, "fontSize": 8.5, "rowH": 0.205, "note": f"Headline (pre-registered): surface {iv('a_nonemb_exact')}, {F['R3_a_nonemb_exact']}; IsoFLOP {iv('a_isoflop')}, {F['R3_a_isoflop']}. R3 references 0.73 and 0.5; 0.88 is Kaplan's same-definition (fixed-batch) value."})
    S.append({"layout": "TWOIMG", "section": "Results", "title": "The surface misfits small budgets; IsoFLOP depends on budgets",
              "images": [str(FIG / "figC3_step_audit.png"), str(FIG / "figC2_leave_one_out.png")],
              "caption": (f"Mean residual {pc('audit_resid_mean_1e12')} at 1e12, {pc('audit_resid_mean_3e12')} at 3e12, "
                          f"{pc('audit_resid_mean_1e13')} at 1e13; only {F['audit_n_short_under2']} of {F['audit_n_short']} short-run cells "
                          "under-predicted. " if "audit_n_short" in F else "")
                         + ("Surface variants all exclude 0.5. " if rob_s else "Not every surface variant excludes 0.5. ")
                         + ("IsoFLOP variants all exclude 0.5." if rob_i else "Not every IsoFLOP variant excludes 0.5.")})
    S.append({"layout": "CHART", "section": "Results", "title": "Counting conventions shift a by at most 0.03: not interpretable",
              "chart": {"type": "bar", "labels": [c[0] for c in conv], "series": [["Δa vs headline", [round(F["delta_a_point_" + c[1]], 3) for c in conv]]],
                        "title": "paired change in a vs non-embedding N, exact FLOPs", "fmt": "+0.000;-0.000", "axisFmt": "0.000"},
              "side": ["Paired bootstrap: each shift's interval excludes 0 (R4)", "Rule R5: differences below 0.1 are not interpreted",
                       "So no convention effect is claimed", f"Pearce & Song: non-embedding counting matters at small scale ({loc('S1')})"]})
    S.append({"layout": "IMAGE", "section": "Results", "title": "The surface misfit exceeds the seed noise",
              "image": str(FIG / "fig5_residuals.png"),
              "caption": f"Surface RMS residual {pc('c4_original_rms')} vs largest cell-mean sd {pc('c4_original_sigma_cell_max')}: surface intervals assume a correct model and are likely too narrow."})
    S.append({"layout": "TWO", "section": "Results", "title": "Same compute, better allocation, more real words",
              "left_head": s_big[0], "left": [s_big[1]], "right_head": s_opt[0], "right": [s_opt[1]],
              "mono": True, "note": "Single draws (temperature 0.8, seed 0): illustrative only."})
    S.append({"layout": "TWO", "section": "Conclusion", "title": "What we can and cannot claim",
              "left_head": "Supported", "left": [f"a from {rng} at this scale", f"Surface headline {F['R3_a_nonemb_exact']} (R3)",
                                                 f"LR check at 1e14: {F['add_lr_verdict']}", "Test split agrees with validation"],
              "right_head": "Not supported / limits", "right": ["Anything about large models", "Any convention effect (R5)",
                                                                f"LR model R² {F['pilot2_lr_r2']:.2f}; 1e14 LR extrapolated", "Surface misfits the smallest budgets; one corpus"]})
    # backups
    S.append({"layout": "TWO", "section": "Backup", "title": "Backup: learning-rate model and its check at 1e14",
              "left_head": "LR model (pilot v2)", "left": [f"ln LR = {F['pilot2_lr_c0']:.3f} − {abs(F['pilot2_lr_c1']):.3f} ln N − {abs(F['pilot2_lr_c2']):.3f} ln D",
                                                         f"{F['pilot2_lr_cells']} swept cells, R² = {F['pilot2_lr_r2']:.2f}", f"Porian fit: {val('P10').split(';')[0]}"],
              "right_head": "Check at 1e14, (6,128)", "right": [f"original LR: {r.val_loss:.4f} nats" if r.factor == 1 else
                                                                  f"LR x{r.factor:g}: {r.val_loss:.4f} nats ({-100 * r.rel_gain_vs_original:.2f}% worse)"
                                                                  for r in lrchk.itertuples()]
                                                              + [f"Verdict: {F['add_lr_verdict']}"]})
    mis = pd.read_csv(T / "misspec.csv") if (T / "misspec.csv").exists() else None
    S.append({"layout": "TWO", "section": "Backup", "title": "Backup: how trustworthy are the intervals?",
              "left_head": "Correctly specified data", "left": ["T15: 95% intervals covered the truth 94% of the time (200 data sets)",
                                                               "Headline interval = wider of noise and case bootstrap"],
              "right_head": "With a short-run penalty (synthetic)", "right": ([f"κ = {r.kappa:g}: bias {r.bias:+.3f}, coverage {r.coverage:.2f}" for r in mis.itertuples()]
                                                                             if mis is not None else ["not run"])})
    ver = [["Row", "Quantity", "Value as printed", "Where"]] + [
        [rid, sheet[rid]["quantity"], sheet[rid]["value_as_printed"], f"p. {sheet[rid]['page']}; {sheet[rid]['table_eq_fig']}"]
        for rid in ("K5", "K6", "K1", "K2", "H1", "H2", "H3", "P2", "P6")]
    S.append({"layout": "TABLE", "section": "Backup", "title": "Backup: every paper value was read from the PDFs",
              "rows": ver, "fontSize": 8.5, "colW": [0.45, 1.9, 4.15, 2.5], "rowH": 0.3, "note": "Full sheet: docs/PAPER_EXTRACTION.csv (35 rows, second pass with a different text engine: 0 mismatches)."})
    return {"slides": S}


def to_markdown(c: dict) -> str:
    out = []
    for i, s in enumerate(c["slides"], 1):
        out.append(f"## {i}. {s['title']}")
        for k in ("subtitle", "footer", "note", "caption", "left_head", "right_head"):
            if s.get(k):
                out.append(s[k])
        for k in ("left", "right", "side"):
            out += [f"- {x}" for x in s.get(k, [])]
        for st in s.get("stats", []):
            out.append(f"- {st['big']}: {st['label']}")
        if "chart" in s:
            ch = s["chart"]
            out.append(f"Chart: {ch['title']} ({', '.join(ch['labels'])})")
            for name, vals in ch["series"]:
                out.append(f"- {name}: {', '.join(str(v) for v in vals)}")
        for r in s.get("rows", []):
            out.append("| " + " | ".join(str(x) for x in r) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    c = content()
    (ROOT / "slides").mkdir(exist_ok=True)
    (ROOT / "slides" / "content.json").write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "docs" / "SLIDES.md").write_text(to_markdown(c), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "slides" / "build.js")], check=True, cwd=ROOT / "slides")
    if "--pdf" in sys.argv:
        pdf = ROOT / "docs" / "SLIDES.pdf"
        pdf.unlink(missing_ok=True)
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
              f"$d = $p.Presentations.Open('{ROOT / 'docs' / 'SLIDES.pptx'}', $true, $false, $false); "
              f"$d.SaveAs('{ROOT / 'docs' / 'SLIDES.pdf'}', 32); $d.Close(); $p.Quit()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='Stop'; " + ps],
                           capture_output=True, text=True)
        if not pdf.exists():
            raise SystemExit(f"PowerPoint export failed: {r.stderr.strip()[:400]}")
    print("wrote docs/SLIDES.pptx and docs/SLIDES.md")


if __name__ == "__main__":
    main()
