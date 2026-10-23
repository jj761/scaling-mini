"""Project brief for the professor: docs/PROJECT_BRIEF.pdf (one page) and docs/PROJECT_BRIEF.md (same text, for
`python tasks.py check-numbers docs/PROJECT_BRIEF.md`). Every number comes from results/facts.json.

    python scripts/make_brief.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path("C:/Windows/Fonts")
for name, f in (("Body", "arial.ttf"), ("Body-B", "arialbd.ttf"), ("Body-I", "ariali.ttf"), ("Body-BI", "arialbi.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")

INK, ACCENT, SOFT, RULE = colors.HexColor("#1b1f24"), colors.HexColor("#127C7C"), colors.HexColor("#EEF3F4"), colors.HexColor("#c9d3dd")
ST = {
    "title": ParagraphStyle("t", fontName="Body-B", fontSize=17, leading=21, textColor=INK),
    "sub": ParagraphStyle("s", fontName="Body", fontSize=9.5, leading=12.5, textColor=colors.HexColor("#555555"), spaceAfter=8),
    "h": ParagraphStyle("h", fontName="Body-B", fontSize=11, leading=14, textColor=ACCENT, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", fontName="Body", fontSize=9.4, leading=13.2, textColor=INK, spaceAfter=4),
    "cell": ParagraphStyle("c", fontName="Body", fontSize=8.6, leading=11, textColor=INK),
    "cellh": ParagraphStyle("ch", fontName="Body-B", fontSize=8.6, leading=11, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Body-I", fontSize=8, leading=10, textColor=colors.HexColor("#444444"), spaceAfter=4),
}
W = A4[0] - 3.6 * cm


def main() -> None:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    iv = lambda q: f"{F[q]:.3f} [{F[q + '_lo']:.3f}, {F[q + '_hi']:.3f}]"  # noqa: E731
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    deltas = [F[f"delta_a_point_{c}"] for c in ("nonemb_6N", "total_exact", "total_6N")]

    # (kind, payload): title, sub, h, p, bullets, table, fig
    B = [
        ("title", "Scaling Laws in Miniature"),
        ("sub", "Project brief · B.Tech CSE Semester V minor project, BIT Mesra · [Team member names]"),
        ("h", "The question"),
        ("p", "Training a language model costs compute. A fixed budget can buy a <b>bigger model</b> trained on less text "
              "or a <b>smaller model</b> trained on more text. Two landmark papers disagree on how the best split changes "
              "as the budget grows. They describe it with the exponent <b>a</b> in N<sub>opt</sub> ~ C<super>a</super> "
              "(best model size N against compute C). <b>Kaplan et al. (2020)</b> found a = 0.73 against batch-adjusted "
              "compute (0.88 against fixed-batch compute): grow the model much faster than the data. <b>Hoffmann et al. "
              "(2022, Chinchilla)</b> found a ≈ 0.5: grow both equally. <b>Porian et al. (2024)</b> and <b>Pearce and "
              "Song (2024)</b> trace much of the gap to differences in procedure and counting."),
        ("h", "What we do"),
        ("p", f"We repeat the experiment at laptop scale and measure a ourselves. We train our own GPT-style models "
              f"({F['design_n_sizes']} sizes, {F['design_N_min']:,} to {F['design_N_max']:,} parameters) on the "
              f"character-level text8 corpus ({F['design_corpus_chars']:,} characters of Wikipedia). There are "
              f"{F['design_cells']} combinations of compute budget (3e12 to 1e14 FLOPs) and model size, run as "
              f"{F['design_grid_runs']} runs with repeated seeds, plus {F['design_slice_runs']} supporting runs, all on "
              "one CPU. We then fit the same scaling laws as the papers."),
        ("bullets", [
            "<b>Pre-registered:</b> the design and decision rules were frozen in writing before the main experiment; "
            "every later change is logged.",
            "<b>Exact compute counting:</b> FLOPs include attention and the output head, not just the usual 6N "
            f"(attention adds {pc('design_attn_over_6N_2x32', 0)} for our smallest model).",
            "<b>Honest uncertainty:</b> repeated seeds and two bootstrap methods give 95% intervals; the wider one is "
            "reported.",
            f"<b>Verified and traceable:</b> {F['papers_n_rows']} paper values were checked against the PDFs (page and "
            "table); every number in our documents is traced to a result file by an automatic checker.",
            "<b>Tested and reproducible:</b> every component has automated tests, and a fresh copy of the code "
            "reproduces every result table exactly.",
        ]),
        ("h", "What we found"),
        ("fig", ("results/figures/fig3_isoflop.png",
                 "Loss against model size at each compute budget. Each curve's minimum is the best model for that "
                 "budget, and it moves to larger models as compute grows.")),
        ("table", [["Question", "Result"],
                   ["How fast does the best model size grow with compute? (main)",
                    f"a = {rng} across all {F['range_n_rows']} estimates; pre-registered estimate {iv('a_nonemb_exact')}: "
                    f"{F['R3_a_nonemb_exact']}; Chinchilla's 0.5 lies outside its interval"],
                   ["Does loss follow a power law in model size / in data?",
                    f"In model size, yes (exponent {F['L_vs_N_alpha_no_offset']:.3f}); in data, the curve bends"],
                   ["Do counting conventions change a?",
                    f"Only by {min(deltas):+.3f} to {max(deltas):+.3f}: too small to matter here"],
                   ["Does the result hold on unseen text?",
                    f"Yes: test loss tracks validation loss (correlation {F['test_val_log_corr']:.4f})"]]),
        ("h", "What it means"),
        ("p", f"For small character-level models, the best model size grows <b>faster with compute than Chinchilla's "
              f"rule</b> (every estimate is above 0.5) and is consistent with Kaplan under our pre-registered rule. "
              f"The intervals are wide, the value depends on the fitting method, and the fitted formula misfits the "
              f"smallest budgets. We therefore report a range and make <b>no claim about large models</b>. The project "
              "contributes a careful, fully traceable replication rather than a new method."),
        ("h", "Status"),
        ("p", "All experiments and analyses are complete and reproduced. Deliverables: the report, presentation slides, "
              "a detailed team walkthrough, and the code repository with tests. We request approval of the project "
              "scope and its findings."),
    ]

    story, md, pending_fig = [], [], None
    for kind, x in B:
        if kind == "fig":
            pending_fig = x
            continue
        elif kind == "table" and pending_fig:
            path, cap = pending_fig
            img = Image(str(ROOT / path))
            r = img.imageHeight / img.imageWidth
            fw = W * 0.44
            img.drawWidth, img.drawHeight = fw, fw * r
            data = [[Paragraph(c, ST["cellh"] if i == 0 else ST["cell"]) for c in row] for i, row in enumerate(x)]
            t = Table(data, colWidths=[(W - fw - 10) * 0.36, (W - fw - 10) * 0.64])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            outer = Table([[[img, Paragraph(cap, ST["cap"])], t]], colWidths=[fw + 10, W - fw - 10])
            outer.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                       ("RIGHTPADDING", (0, 0), (0, 0), 10)]))
            story += [Spacer(1, 3), outer, Spacer(1, 4)]
            md += [cap, ""] + ["| " + " | ".join(r) + " |" for r in x] + [""]
            pending_fig = None
        elif kind == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(t, ST["p"]), leftIndent=10) for t in x], bulletType="bullet",
                                      start="•", leftIndent=12))
            md += ["- " + t for t in x] + [""]
        elif kind == "table":
            data = [[Paragraph(c, ST["cellh"] if i == 0 else ST["cell"]) for c in row] for i, row in enumerate(x)]
            t = Table(data, colWidths=[W * 0.38, W * 0.62])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story += [Spacer(1, 3), t, Spacer(1, 4)]
            md += ["| " + " | ".join(r) + " |" for r in x] + [""]
        else:
            story.append(Paragraph(x, ST[{"title": "title", "sub": "sub", "h": "h", "p": "p"}[kind]]))
            md += [("# " if kind == "title" else "## " if kind == "h" else "") + x, ""]
    doc = SimpleDocTemplate(str(ROOT / "docs" / "PROJECT_BRIEF.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.3 * cm, bottomMargin=1.2 * cm, title="Scaling Laws in Miniature: project brief")
    doc.build(story)
    text = "\n".join(md)
    text = re.sub(r"<super>(.*?)</super>", r"^\1", re.sub(r"<sub>(.*?)</sub>", r"_\1", text))
    (ROOT / "docs" / "PROJECT_BRIEF.md").write_text(re.sub(r"</?b>", "**", text), encoding="utf-8")
    print("wrote docs/PROJECT_BRIEF.pdf and docs/PROJECT_BRIEF.md")


if __name__ == "__main__":
    main()
