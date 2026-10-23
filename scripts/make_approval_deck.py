"""Approval deck: a short end-to-end overview for the professor in charge (problem, aim, approach, features, results,
limits, status, request). Every number comes from results/facts.json or the verified paper sheet, so
`python tasks.py check-numbers docs/APPROVAL_DECK.md` must report 0 untraced. Uses the slide builder in slides/build.js.

    python scripts/make_approval_deck.py [--pdf]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

from make_comparison import load_sheet  # noqa: E402
from make_slides import to_markdown  # noqa: E402

FIG = ROOT / "results" / "figures"
OUT = ROOT / "docs" / "APPROVAL_DECK.pptx"


def content() -> dict:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    sheet = load_sheet()
    val = lambda rid: sheet[rid]["value_as_printed"]  # noqa: E731
    loc = lambda rid: f"{sheet[rid]['paper_id'].split('(')[0].split(' ', 1)[1].strip()}, {sheet[rid]['table_eq_fig']}"  # noqa: E731
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731
    br = lambda q: f"[{F[q + '_lo']:.3f}, {F[q + '_hi']:.3f}]"  # noqa: E731
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    deltas = [F[f"delta_a_point_{c}"] for c in ("nonemb_6N", "total_exact", "total_6N")]
    S = []
    S.append({"layout": "TITLE", "title": "Scaling Laws in Miniature",
              "subtitle": "Project overview for approval: how should a fixed compute budget be split between model size "
                          "and training data?",
              "footer": "[Team member names] · B.Tech CSE Semester V minor project · BIT Mesra"})
    S.append({"layout": "STATS", "section": "Problem", "title": "The problem: two landmark papers disagree on how to spend compute",
              "stats": [{"big": val("K5"), "label": f"Kaplan: model should grow much faster than data ({loc('K5')})"},
                        {"big": val("K6"), "label": f"Kaplan, measured against fixed-batch compute ({loc('K6')})"},
                        {"big": "0.50", "label": f"Hoffmann (Chinchilla): grow model and data equally ({loc('H1')})"},
                        {"big": "0.518", "label": f"Porian after correcting Kaplan's setup, OWT2 ({loc('P6')})"}],
              "note": "The allocation exponent a says how fast the best model size grows with compute: N_opt ~ C^a. "
                      "Every paper value was read from the PDF, with its page and table."})
    S.append({"layout": "TWO", "section": "Problem", "title": "Our aim: measure that exponent ourselves, cheaply and rigorously",
              "left_head": "Objectives", "left": ["Train small GPT models from scratch on a laptop CPU",
                                                  "Fit the same scaling laws the papers fit",
                                                  "Compare fairly, saying what is and is not comparable",
                                                  "Make every number traceable and reproducible"],
              "right_head": "Research questions", "right": ["RQ1/RQ2: does loss follow a power law in model size N and in data D?",
                                                            "RQ3 (main): how do the best N and D grow with compute?",
                                                            "RQ4: do counting conventions change the answer?",
                                                            "RQ5: does an irreducible-loss offset E matter?"]})
    S.append({"layout": "STEPS", "section": "Approach", "title": "Approach: six stages from code to a verified result",
              "steps": [{"head": "Build and test", "text": "Own GPT model, data pipeline, FLOP counter and fitting code, each "
                                                            "covered by automated tests"},
                        {"head": "Pilot", "text": "Measure speed, noise and learning rates; the pilot caught a batch-size "
                                                  "flaw, which was fixed"},
                        {"head": "Freeze the design", "text": "Design and decision rules frozen in writing (tag protocol-v1) "
                                                              "before the main runs"},
                        {"head": "Train", "text": f"{F['design_grid_runs']} grid runs in {F['design_cells']} cells plus "
                                                  f"{F['design_slice_runs']} slice runs, on one laptop"},
                        {"head": "Analyse", "text": "IsoFLOP curves and a fitted loss surface; 95% intervals by bootstrap; "
                                                    "verdicts by rules R1–R6"},
                        {"head": "Verify", "text": "Paper values checked against the PDFs; hostile audit; rebuild from a "
                                                   "fresh clone"}]})
    S.append({"layout": "FEATURES", "section": "Approach", "title": "Key features of the project",
              "cards": [{"head": "From-scratch GPT", "text": f"{F['design_n_sizes']} model sizes, {F['design_N_min']:,} to "
                                                             f"{F['design_N_max']:,} parameters; causal mask, counts and resume "
                                                             "are tested"},
                        {"head": "Exact compute count", "text": "FLOPs include attention and the output head, not only 6N; "
                                                                f"attention adds {pc('design_attn_over_6N_2x32', 0)} for the "
                                                                "smallest model"},
                        {"head": "Pre-registered", "text": "Design, analysis and decision rules fixed before the experiment; "
                                                           "later changes logged as post-freeze"},
                        {"head": "Honest uncertainty", "text": "Replicate seeds per cell; two bootstrap methods, the wider "
                                                               "interval is reported"},
                        {"head": "Full traceability", "text": "Every reported number is a key in facts.json; a checker "
                                                              "rejects any untraced number"},
                        {"head": "Verified literature", "text": f"{F['papers_n_rows']} paper values from {F['papers_n_pdfs']} "
                                                                f"PDFs with page and table; {F['papers_n_verified']} verified"},
                        {"head": "Robust runner", "text": "Parallel, resumable runs with checkpoints and locks; the whole "
                                                          "grid ran unattended without a failed run"},
                        {"head": "Reproducible", "text": "A fresh clone with a new environment re-ran everything: all tests "
                                                         "pass, every fit table byte-identical"}]})
    S.append({"layout": "STATS", "section": "Approach", "title": f"Design: {F['design_cells']} cells, {F['design_grid_runs']} runs with replicate seeds",
              "stats": [{"big": f"{F['design_n_sizes']}", "label": f"model sizes, {F['design_N_min']:,} to "
                                                                   f"{F['design_N_max']:,} non-embedding parameters"},
                        {"big": "4", "label": "core compute budgets, 3e12 to 1e14 FLOPs"},
                        {"big": f"{F['design_slice_runs']}", "label": "slice runs for RQ1 and RQ2"},
                        {"big": f"{F['design_addendum_runs']}", "label": "addendum runs, declared in writing before they ran"}],
              "note": f"Data: text8, {F['design_corpus_chars']:,} characters of Wikipedia, {F['design_vocab']} symbols; each "
                      f"model reads its data once; {F['design_tps']} characters per optimiser step."})
    S.append({"layout": "CHART", "section": "Approach", "title": "Rigour in practice: the pilot caught a hidden batch-size effect",
              "chart": {"type": "bar", "labels": ["4,096", "8,192", "16,384"],
                        "series": [["val. loss (nats/char)", [round(F["pilot1_loss_tps4096"], 3), round(F["pilot1_loss_tps8192"], 3),
                                                              round(F["pilot1_loss_tps16384"], 3)]]],
                        "title": "same model and data, different characters per step", "fmt": "0.000"},
              "side": [f"Batch size alone moved the loss {F['pilot1_batch_effect']:.2f} nats",
                       f"{F['pilot1_batch_ratio_to_2sd']:.1f}× the 2-sd seed noise",
                       f"Fixed before the freeze: {F['batch_chosen']} characters per step, chosen by a batch study"]})
    S.append({"layout": "IMAGE", "section": "Results", "title": "Each budget has a best model size, and it grows with compute",
              "image": str(FIG / "fig3_isoflop.png"),
              "caption": "Validation loss against model size at each compute budget (cell means). Each curve's minimum is "
                         "that budget's best model; the minima move right as compute grows."})
    S.append({"layout": "STATS", "section": "Results", "title": f"Main result: a = {rng}, above Chinchilla's 0.5 at this scale",
              "stats": [{"big": f"{F['range_n_rows']}",
                         "label": f"estimates of a (every method and variant), from {rng}"},
                        {"big": f"{F['a_nonemb_exact']:.3f}", "label": f"pre-registered surface estimate {br('a_nonemb_exact')}: "
                                                                       f"{F['R3_a_nonemb_exact']}"},
                        {"big": f"{F['a_isoflop']:.3f}", "label": f"IsoFLOP estimate {br('a_isoflop')}: "
                                                                  f"{F['R3_a_isoflop']}, marginally"},
                        {"big": "0.5", "label": "Chinchilla reference: outside the headline interval"}],
              "note": "The best model size grows faster than Chinchilla's rule here; Kaplan's same-definition value 0.88 lies "
                      "inside the headline interval. The value depends on the method, so the range is the headline."})
    S.append({"layout": "TABLE", "section": "Results", "title": "The other research questions",
              "rows": [["Question", "Finding", "Verdict"],
                       ["RQ1: power law in N", f"exponent {F['L_vs_N_alpha_no_offset']:.3f} (no offset)", F["L_vs_N_R1"]],
                       ["RQ2: power law in D", f"exponent {F['L_vs_D_alpha_no_offset']:.3f}, visibly curved", F["L_vs_D_R1"]],
                       ["RQ4: counting conventions", f"a shifts by {min(deltas):+.3f} to {max(deltas):+.3f}",
                        "detectable, but below the 0.1 our rule lets us interpret"],
                       ["RQ5: offset E", f"RMS residual {F['rq5_rms_with_E']:.4f} with E, {F['rq5_rms_without_E']:.4f} without",
                        "weakly identified; cannot be settled"],
                       ["Held-out test split", f"test/validation ratio {F['test_over_val_geomean']:.4f}, correlation "
                                               f"{F['test_val_log_corr']:.4f}", "agrees with validation"]],
              "colW": [2.2, 3.6, 3.2], "rowH": 0.42, "fontSize": 11,
              "note": f"Seed noise per run {pc('sigma_seed')}; at most {pc('sigma_cell_mean_max')} for the averaged cells "
                      "that the fits use."})
    S.append({"layout": "TWO", "section": "Results", "title": "Limitations are stated up front, with safeguards",
              "left_head": "Limitations", "left": ["Tiny models, characters not words, one corpus",
                                                   "Wide intervals; the value depends on the method",
                                                   "The fitted surface misfits the smallest budgets",
                                                   f"Learning rate from a fitted model (R² {F['pilot2_lr_r2']:.2f})"],
              "right_head": "Safeguards", "right": ["Design frozen before the main runs",
                                                    "Extra runs declared in writing before they ran",
                                                    "Hostile audit withdrew one unsupported claim",
                                                    "Test split opened once, after the analysis"]})
    S.append({"layout": "TWO", "section": "Results", "title": "Status: computation complete, team items remain",
              "left_head": "Delivered", "left": ["Report (PDF) and presentation deck",
                                                 "Results, comparison and audit documents",
                                                 "End-to-end walkthrough for the team",
                                                 "Tested, reproducible code repository"],
              "right_head": "Remaining (team)", "right": ["Supervisor approval and deadline",
                                                          "Two members spot-check the paper values",
                                                          "text8 licence line; AI-use statement; names",
                                                          "Comprehension check and a rehearsal"]})
    S.append({"layout": "TWO", "section": "Conclusion", "title": "Request: approve the scope, features and findings",
              "left_head": "For approval", "left": ["Research question and laptop scale",
                                                    "The feature set: tested model, exact FLOPs, frozen protocol, "
                                                    "traceability, verification",
                                                    "Reporting the result as a range with intervals",
                                                    "The submission package"],
              "right_head": "The finding in one sentence", "right": [
                  f"At this small, character-level scale the best model size grows with compute with a from {rng}, above "
                  f"Chinchilla's 0.5; the pre-registered estimate is {F['R3_a_nonemb_exact']}, and we make no claim "
                  "about large models."]})
    return {"slides": S}


def main() -> None:
    c = content()
    cj = ROOT / "slides" / "approval.json"
    cj.write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "docs" / "APPROVAL_DECK.md").write_text(to_markdown(c), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "slides" / "build.js"), str(cj), str(OUT)], check=True, cwd=ROOT / "slides")
    if "--pdf" in sys.argv:
        pdf = OUT.with_suffix(".pdf")
        pdf.unlink(missing_ok=True)
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
              f"$d = $p.Presentations.Open('{OUT}', $true, $false, $false); "
              f"$d.SaveAs('{pdf}', 32); $d.Close(); $p.Quit()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='Stop'; " + ps],
                           capture_output=True, text=True)
        if not pdf.exists():
            raise SystemExit(f"PowerPoint export failed: {r.stderr.strip()[:400]}")
    print(f"wrote {OUT.name}, APPROVAL_DECK.md" + (" and APPROVAL_DECK.pdf" if "--pdf" in sys.argv else ""))


if __name__ == "__main__":
    main()
