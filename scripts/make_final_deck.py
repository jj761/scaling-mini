"""Final presentation, following the department's guidelines (12 to 15 slides including the title slide; separate slides
for motivation and background, objectives, methodology shown graphically, tools and techniques, results and discussion,
conclusion and future work, and references; bullets rather than paragraphs; students, roll numbers and guide on the title
slide). Writes slides/final.json, docs/FINAL_PRESENTATION.md (for check-numbers, speaker notes included) and
docs/FINAL_PRESENTATION.pptx; with --pdf also docs/FINAL_PRESENTATION.pdf (needs PowerPoint).

    python scripts/make_final_deck.py [--pdf]
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from make_comparison import load_sheet  # noqa: E402

FIG, DOCS = ROOT / "results" / "figures", ROOT / "docs"
OUT = DOCS / "FINAL_PRESENTATION.pptx"
TEAM = json.loads((DOCS / "TEAM.json").read_text(encoding="utf-8"))      # names, roll numbers, guide: fill in once
plain = lambda t: t.replace("[[", "[").replace("]]", "]")  # noqa: E731


def content() -> dict:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    S = load_sheet()
    R = {r["key"]: r for r in csv.DictReader((DOCS / "REFERENCES.csv").open(encoding="utf-8"))}
    order: list[str] = []

    def c(*keys):
        for k in keys:
            if k not in order:
                order.append(k)
        return "[" + ", ".join(str(order.index(k) + 1) for k in keys) + "]"

    v = lambda rid: S[rid]["value_as_printed"]  # noqa: E731
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731
    iv = lambda q: f"{F[q]:.3f} [{F[q + '_lo']:.3f}, {F[q + '_hi']:.3f}]"  # noqa: E731
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    fig = lambda n: str(FIG / f"{n}.png")  # noqa: E731
    sl = []

    sl.append({"layout": "TITLE_FULL", "logo": str(DOCS / "assets" / "bit_mesra_logo.png"),
               "institute": "Department of Computer Science and Engineering · Birla Institute of Technology, Mesra",
               "title": "Scaling Laws in Miniature",
               "subtitle": "Compute-optimal allocation in small character-level transformers",
               "students": [plain(f"{x['name']}  ({x['roll']})") for x in TEAM["students"]],
               "guide": [plain(TEAM["guide"]["name"]), plain(TEAM["guide"]["designation"]), "Department of CSE, BIT Mesra"],
               "footer": "B.Tech Computer Science and Engineering · Minor Project",
               "notes": "Introduce the team and the guide. One sentence on the topic: how a fixed compute budget should be split "
                        "between a bigger model and more training data, measured on small models we trained ourselves."})

    sl.append({"layout": "BULLETS_CHART", "section": "Background", "kicker": "Motivation and background",
               "title": "Two landmark papers disagree on how to spend compute",
               "bullets": ["Loss falls as a power law in model size, data and compute",
                           "A fixed budget C ≈ 6ND forces a choice: bigger model or more data",
                           "The answer is the exponent a in N_opt ∝ C^a",
                           f"Kaplan et al. {c('kaplan')}: grow the model faster than the data",
                           f"Hoffmann et al. {c('hoffmann')}: grow both equally (a ≈ 0.5)"],
               "chart": {"title": "published allocation exponents a (read from the papers)", "series": "a",
                         "labels": ["Kaplan, fixed batch", "Kaplan, batch-adjusted", "Porian, Kaplan reproduced",
                                    "Porian, after corrections", "Hoffmann, approach 1", "Hoffmann, approach 2",
                                    "Hoffmann, approach 3"],
                         "values": [float(v("K6")), float(v("K5")), float(v("P2").split()[1]), float(v("P6").split()[1]),
                                    float(v("H1").split()[2]), float(v("H2").split()[2]), float(v("H3").split()[2])],
                         "colors": ["D9902B", "D9902B", "5B6770", "5B6770", "127C7C", "127C7C", "127C7C"], "max": 1},
               "caption": f"Sources: {c('kaplan')} p. 16 and Table 6; {c('porian')} Table 1; {c('hoffmann')} Table 2.",
               "notes": "Kaplan found the best model size grows almost as fast as compute; Chinchilla (Hoffmann) found model and "
                        "data should grow equally. Porian later reproduced Kaplan's high value and removed most of the gap by "
                        "changing the procedure. So the question is: what do careful measurements give, and how much does the "
                        "procedure matter?"})

    sl.append({"layout": "COLS", "section": "Objectives", "kicker": "Objectives of the work",
               "title": "Measure the exponent ourselves, under rules fixed in advance",
               "left_head": "Objectives", "left": ["Build and test a GPT-style model and training pipeline for a laptop CPU",
                                                   "Run a compute-controlled grid with exact FLOP counting",
                                                   "Estimate a and b with two methods and 95% intervals",
                                                   "Compare with paper values checked against the PDFs",
                                                   "Make every number traceable and reproducible"],
               "right_head": "Research questions", "right": ["RQ1: is loss a power law in model size?",
                                                             "RQ2: is loss a power law in data?",
                                                             "RQ3: how do N_opt and D_opt grow with compute? (main)",
                                                             "RQ4: do counting conventions change a?",
                                                             "RQ5: does an irreducible offset E matter?"],
               "notes": "The main question is RQ3. RQ1 and RQ2 check the basic power laws, RQ4 tests the counting explanation "
                        "proposed in the literature, and RQ5 checks whether the loss formula needs a floor term."})

    sl.append({"layout": "IMAGE", "section": "Methodology", "kicker": "Methodology",
               "title": "Three phases: design, experiment, analysis and verification",
               "image": fig("figR1_methodology"),
               "caption": "The design and the decision rules were frozen (git tag protocol-v1) before any main run.",
               "notes": "Design: data, model, exact compute counting, pilots, then freeze. Experiment: every planned run, each "
                        "writing a record. Analysis: fits, bootstrap intervals, pre-written decision rules, then verification of "
                        "the paper values, a hostile audit and a rebuild from a fresh clone."})

    sl.append({"layout": "BULLETS_IMG", "section": "Methodology", "kicker": "Methodology: data, model and grid",
               "title": f"{F['design_cells']} cells of budget × model size, {F['design_grid_runs']} runs",
               "bullets": [f"text8: {F['design_corpus_chars']:,} characters of Wikipedia, {F['design_vocab']} symbols "
                           f"{c('text8')}",
                           f"Pre-LayerNorm GPT {c('vaswani')}: {F['design_n_sizes']} sizes, {F['design_N_min']:,} to "
                           f"{F['design_N_max']:,} parameters",
                           "Exact FLOPs: 3(2N + 2·L·ctx·d + 2·V·d)",
                           "Each model reads its data once",
                           "Seeds per cell: 6, 6, 4, 2, 1 (short runs are noisier)"],
               "image": fig("figR3_grid"), "imageW": 5.3, "size": 13.5,
               "notes": "Each cell is one compute budget and one model size; the data follows from D = C / FLOPs per character. "
                        f"Cells need between 1 and 90 million characters. Attention adds {pc('design_attn_over_6N_2x32', 0)} "
                        "on top of 6N for the smallest model, which is why we count FLOPs exactly. Triangles mark the optimum."})

    sl.append({"layout": "COLS", "section": "Methodology", "kicker": "Methodology: fitting and decision rules",
               "title": "Two estimators, two bootstraps, rules written down first",
               "left_head": "Fitting the scaling law", "left": ["Surface L = E + A/N^α + B/D^β, fitted as in " + c("hoffmann"),
                                                                "Huber loss on log loss, L-BFGS-B, 60 starts",
                                                                "Frontier: minimise L at each budget → slope a",
                                                                "IsoFLOP: parabola per budget → N_opt → slope a"],
               "right_head": "Uncertainty and verdicts", "right": [f"Noise and case bootstraps {c('efron')}; wider 95% interval",
                                                                   "R3: 'consistent with Kaplan' if 0.73 is inside and 0.5 outside",
                                                                   "R5: differences below 0.1 not interpreted (noise > 1%)",
                                                                   "R6: an IsoFLOP minimum must lie inside the tested sizes",
                                                                   f"Rules fixed before the runs {c('nosek')}"],
               "notes": "Both estimators are the ones used by Hoffmann et al. The bootstrap refits everything thousands of times "
                        "on simulated data to get intervals. The decision rules decide the wording in advance, so we cannot "
                        "choose a favourable phrasing after seeing the numbers."})

    sl.append({"layout": "TABLE", "section": "Methodology", "kicker": "Tools and techniques used",
               "title": "Tools and techniques",
               "rows": [["Category", "Tools and techniques", "Used for"],
                        ["Language and libraries", f"Python 3.13 · PyTorch 2.14 (CPU) {c('pytorch')} · NumPy · SciPy · pandas · Matplotlib",
                         "Model, training, fitting, figures"],
                        ["Model and training", f"Decoder-only transformer · AdamW {c('adamw')} · warmup + cosine schedule",
                         "Character-level language model"],
                        ["Fitting", "Huber loss · L-BFGS-B multi-start · least squares in log space", "Loss surface, IsoFLOP parabolas"],
                        ["Statistics", "Noise and stratified case bootstrap · paired differences", "95% intervals, convention tests"],
                        ["Experiment design", "Pre-registration · replicate seeds · declared addendum", "Protection from hindsight"],
                        ["Engineering", "Process pool with locks · checkpoints · atomic writes", "Unattended, resumable runs"],
                        ["Quality", "pytest test suite · number checker · git tags", "Correctness and traceability"],
                        ["AI assistance", "Claude Code (coding assistant)", "Drafting code and documents under the tests"]],
               "colW": [1.9, 4.5, 2.6], "rowH": 0.38, "fontSize": 11,
               "notes": "Everything runs on one laptop CPU. The quality tools matter as much as the model: the tests check the "
                        "causal mask, parameter and FLOP counts, and bit-identical resume; the number checker rejects any figure "
                        "in our documents that cannot be traced to a result file."})

    sl.append({"layout": "BULLETS_IMG", "section": "Results", "kicker": "Results and discussion",
               "title": "The pilot caught a batch-size artefact before the main runs",
               "bullets": [f"Original plan: batch size grew with the amount of data",
                           f"Same model, same data: loss moved {F['pilot1_batch_effect']:.2f} nats with batch size alone",
                           f"That is {F['pilot1_batch_ratio_to_2sd']:.1f}× the 2-sd seed noise",
                           "The loss tracked optimiser steps, not model size or data",
                           f"Fix: a batch study chose {F['batch_chosen']:,} characters per step"],
               "image": fig("figR4_pilot_batch"), "imageW": 4.4,
               "notes": "Had we kept the plan's batch rule, our scaling law would have measured the optimiser, not the model. "
                        "This is the same kind of procedural effect Porian et al. found at large scale, and it is why the design "
                        "was only frozen after the pilots."})

    nopt = [f"{C}: {F[f'iso_{C}_N_opt']:,.0f}" for C in ("3e12", "1e13", "3e13", "1e14")]
    sl.append({"layout": "BULLETS_IMG", "section": "Results", "kicker": "Results and discussion",
               "title": "Each budget has a best model size, and it grows with compute",
               "image": fig("fig3_isoflop"), "imageSide": "left", "imageW": 5.5, "size": 14,
               "bullets": ["Loss first falls, then rises, as the model grows", "Best size (parameters) by budget:"] + nopt,
               "notes": "Small models cannot use the data; big models get too little data. The bottom of each valley is that "
                        "budget's compute-optimal size. Read the four optimum sizes: they grow roughly tenfold over a hundredfold "
                        "increase in compute."})

    sl.append({"layout": "IMG_STATS", "section": "Results", "kicker": "Results and discussion",
               "title": "The best model size grows faster than Chinchilla's rule",
               "image": fig("fig4_allocation"),
               "stats": [{"big": f"{F['a_nonemb_exact']:.3f}", "label": f"pre-registered surface estimate {iv('a_nonemb_exact').split(' ', 1)[1]}: {F['R3_a_nonemb_exact']}"},
                         {"big": f"{F['a_isoflop']:.3f}", "label": f"IsoFLOP {iv('a_isoflop').split(' ', 1)[1]}: {F['R3_a_isoflop']}, marginally"},
                         {"big": "0.5", "label": "Chinchilla's value lies outside the headline interval"}],
               "caption": "Compute-optimal N (left) and D (right) against compute.",
               "notes": f"The headline interval contains Kaplan's 0.73 and also 0.88, which is Kaplan's value for a fixed batch, "
                        "the setting we use. The IsoFLOP estimate is lower and only just excludes 0.5; with the extra seeds at "
                        f"the largest budget its verdict becomes '{F['rt_addendum_all_cells_a_isoflop_R3']}'."})

    sl.append({"layout": "BULLETS_IMG", "section": "Results", "kicker": "Results and discussion",
               "title": "Every estimate exceeds 0.5; the value depends on the method",
               "image": fig("figR5_range_compact"), "imageSide": "left", "imageW": 5.0, "size": 13.5,
               "bullets": [f"{F['range_n_rows']} estimates: a from {rng}",
                           f"{F['range_n_excl_05']} of {F['range_n_with_interval']} intervals exclude 0.5",
                           f"Slope steepens with budget: {F['c1_original_3e+12_1e+13']:.3f} → {F['c1_original_3e+13_1e+14']:.3f}",
                           f"Surface misfit {pc('c4_original_rms')} vs cell noise {pc('c4_original_sigma_cell_max')}",
                           f"LR check at 1e14: {F['add_lr_verdict']}"],
               "notes": "We repeated the estimate with each budget left out, without the short runs, with three methods, and with "
                        "the extra seeds. All 35 point estimates are above 0.5. The fitted formula misses the smallest budgets by "
                        "more than the noise, so we report the range rather than one number."})

    sl.append({"layout": "TABLE", "section": "Results", "kicker": "Results and discussion",
               "title": "The other research questions",
               "rows": [["Question", "Finding", "Verdict"],
                        ["RQ1: power law in model size", f"exponent {F['L_vs_N_alpha_no_offset']:.3f} at 15M characters", F["L_vs_N_R1"]],
                        ["RQ2: power law in data", f"exponent {F['L_vs_D_alpha_no_offset']:.3f}, visibly curved", F["L_vs_D_R1"]],
                        ["RQ4: counting conventions",
                         f"a shifts by {min(F['delta_a_point_' + k] for k in ('nonemb_6N', 'total_exact', 'total_6N')):+.3f} to "
                         f"{max(F['delta_a_point_' + k] for k in ('nonemb_6N', 'total_exact', 'total_6N')):+.3f}",
                         "detectable, below the 0.1 we may interpret"],
                        ["RQ5: offset E", f"RMS {F['rq5_rms_with_E']:.4f} with E, {F['rq5_rms_without_E']:.4f} without",
                         "weakly identified"],
                        ["Held-out test text", f"test/validation ratio {F['test_over_val_geomean']:.4f}, correlation {F['test_val_log_corr']:.4f}",
                         "conclusions unchanged"]],
               "colW": [2.6, 3.6, 2.8], "rowH": 0.5, "fontSize": 12.5,
               "notes": "Counting conventions barely matter here because, with only 27 symbols, the embeddings and the output "
                        "layer that the conventions treat differently are a small part of our models. That agrees with Pearce "
                        "and Song's explanation of the gap."})

    sl.append({"layout": "BULLETS_CHART", "section": "Results", "kicker": "Results and discussion",
               "title": "What the result means, and what it does not", "size": 13.5,
               "chart": {"title": "our estimates beside the published ones", "series": "a",
                         "labels": ["Ours: loss surface", "Ours: IsoFLOP", "Kaplan, fixed batch", "Kaplan, batch-adjusted",
                                    "Porian, after corrections", "Hoffmann, IsoFLOP"],
                         "values": [round(F["a_nonemb_exact"], 3), round(F["a_isoflop"], 3), float(v("K6")), float(v("K5")),
                                    float(v("P6").split()[1]), float(v("H2").split()[2])],
                         "colors": ["1B2A34", "1B2A34", "D9902B", "D9902B", "5B6770", "127C7C"], "fmt": "0.00#", "max": 1},
               "caption": f"Our 95% intervals: surface {iv('a_nonemb_exact').split(' ', 1)[1]}; IsoFLOP {iv('a_isoflop').split(' ', 1)[1]}.",
               "bullets": ["Like-for-like reference: Kaplan's fixed-batch 0.88, inside our interval",
                           "Supported: model-leaning allocation at this scale",
                           "Not supported: 'Kaplan right, Chinchilla wrong'",
                           "Untested candidates: scale, characters vs words, per-size LR tuning",
                           "Ruled out: counting conventions, single-run noise"],
               "notes": "Our models are about ten thousand times smaller than those in the papers and read characters, not "
                        "words. Porian et al. show that per-size tuning lowers the exponent, and we did not tune per size. So "
                        "we report a measurement of this regime, not a verdict on the papers."})

    sl.append({"layout": "COLS", "section": "Conclusion", "kicker": "Conclusion and future work",
               "title": "Conclusion and future work",
               "left_head": "Conclusion", "left": [f"a from {rng}, all above 0.5",
                                                   f"Pre-registered estimate {F['a_nonemb_exact']:.3f}: {F['R3_a_nonemb_exact']}",
                                                   "Conventions change a by less than 0.03",
                                                   "A batch rule can fake a scaling law",
                                                   "Every number traced; rebuilt from a fresh clone"],
               "right_head": "Future work", "right": ["Larger models on a GPU", "Per-size learning-rate and batch tuning",
                                                      "Word-piece tokeniser and a second corpus",
                                                      "Several training lengths per size (approach 1)",
                                                      "Loss forms that fit the smallest budgets"],
               "notes": "Close with the one-sentence result: at this scale the best model size grows faster than Chinchilla's "
                        "rule, the exact rate depends on the method, and the experiment is fully traceable. Future work tests "
                        "whether the exponent moves towards 0.5 at larger scale."})

    sl.append({"layout": "REFS", "section": "References", "kicker": "References", "title": "References",
               "items": [R[k]["formatted"] for k in order], "size": 9,
               "note": "All figures and charts are the authors' own, generated from the project's results.",
               "notes": "All paper values used in the slides were read from the original PDFs and checked a second time."})
    if len(sl) > 15 or len(sl) < 12:
        raise SystemExit(f"{len(sl)} slides; the guidelines allow 12 to 15")
    return {"slides": sl}


def to_md(cnt: dict) -> str:
    out = []
    for i, s in enumerate(cnt["slides"], 1):
        out.append(f"## {i}. {s['title']}")
        for k in ("kicker", "subtitle", "institute", "footer", "caption", "note", "left_head", "right_head", "notes"):
            if s.get(k):
                out.append(s[k])
        for k in ("students", "guide", "bullets", "left", "right", "items"):
            out += [f"- {x}" for x in s.get(k, [])]
        for st in s.get("stats", []):
            out.append(f"- {st['big']}: {st['label']}")
        if "chart" in s:
            out.append(f"Chart: {s['chart']['title']}")
            out += [f"- {a}: {b}" for a, b in zip(s["chart"]["labels"], s["chart"]["values"])]
        for r in s.get("rows", []):
            out.append("| " + " | ".join(str(x) for x in r) + " |")
        out.append("")
    return "\n".join(out)


def strip_dir_entries(path: Path) -> None:
    """Rewrite an Office zip without folder entries (some online viewers refuse files that have them)."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist() if not i.filename.endswith("/")]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, data in items:
            z.writestr(i, data)


def main() -> None:
    cnt = content()
    cj = ROOT / "slides" / "final.json"
    cj.write_text(json.dumps(cnt, indent=1, ensure_ascii=False), encoding="utf-8")
    text = to_md(cnt)
    for x in TEAM["students"]:
        for v in (x["name"], x["roll"]):
            text = text.replace(plain(v), "TEAM")
    for v in (TEAM["guide"]["name"], TEAM["guide"]["designation"]):
        text = text.replace(plain(v), "TEAM")
    (DOCS / "FINAL_PRESENTATION.md").write_text(text, encoding="utf-8")
    subprocess.run(["node", str(ROOT / "slides" / "build.js"), str(cj), str(OUT)], check=True, cwd=ROOT / "slides")
    strip_dir_entries(OUT)
    if "--pdf" in sys.argv:
        pdf = OUT.with_suffix(".pdf")
        pdf.unlink(missing_ok=True)
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; $d = $p.Presentations.Open('{OUT}', $true, $false, $false); "
              f"$d.SaveAs('{pdf}', 32); $d.Close(); $p.Quit()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='Stop'; " + ps],
                           capture_output=True, text=True)
        if not pdf.exists():
            raise SystemExit(f"PowerPoint export failed: {r.stderr.strip()[:400]}")
    print(f"wrote {OUT.name} ({len(cnt['slides'])} slides)" + (" and its PDF" if "--pdf" in sys.argv else ""))


if __name__ == "__main__":
    main()
