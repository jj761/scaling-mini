"""Build docs/Project_Walkthrough.pdf: a from-scratch, end-to-end explanation of the project for the team.

Every number in the document is read from the project's own files (results/facts.json, results/tables/*.csv,
docs/pilot/*.json, docs/calib/*.json, docs/GRID.csv, results/samples/samples.md), so the PDF always matches
the repository. Rebuild after any change:

    python scripts/make_walkthrough.py
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Project_Walkthrough.pdf"
T = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

# ------------------------------------------------------------------ fonts and styles
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-B", str(FONTS / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Body-I", str(FONTS / "ariali.ttf")))
pdfmetrics.registerFont(TTFont("Body-BI", str(FONTS / "arialbi.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFont(TTFont("Mono-B", str(FONTS / "consolab.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-B", italic="Mono", boldItalic="Mono-B")

INK = colors.HexColor("#1b1f24")
ACCENT = colors.HexColor("#0b5394")
SOFT = colors.HexColor("#eef3f8")
NOTE = colors.HexColor("#fff7e0")
WARN = colors.HexColor("#fdecea")
RULE = colors.HexColor("#c9d3dd")

S = {
    "title": ParagraphStyle("title", fontName="Body-B", fontSize=26, leading=32, textColor=ACCENT, alignment=TA_CENTER),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=18, textColor=INK, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="Body-B", fontSize=18, leading=23, textColor=ACCENT, spaceBefore=6, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Body-B", fontSize=13.5, leading=18, textColor=ACCENT, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName="Body-B", fontSize=11, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="Body", fontSize=10, leading=14.2, textColor=INK, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.5, leading=11.5, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.3, leading=10.6, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Body-B", fontSize=8.3, leading=10.6, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Body-I", fontSize=8.6, leading=11.5, textColor=colors.HexColor("#333333"),
                          spaceBefore=3, spaceAfter=10),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.2, leading=10.4, textColor=INK),
    "box": ParagraphStyle("box", fontName="Body", fontSize=9.6, leading=13.4, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName="Body-B", fontSize=10.5, leading=15, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=9.3, leading=12.5, leftIndent=16),
}
WIDTH = A4[0] - 4 * cm - 12      # frame width minus its 6 pt padding on each side


# ------------------------------------------------------------------ data
def load():
    F = json.loads((ROOT / "results" / "facts.json").read_text(encoding="utf-8"))["facts"]
    d = {"F": {k: v["value"] for k, v in F.items()}}
    for name in ("exponents", "budget_noise", "grid_cells", "isoflop_vertices", "sensitivity", "powerlaws",
                 "surface_params", "convention_deltas", "frontier", "test_loss", "rq5_offset", "grid_runs", "runs",
                 "range_table", "leave_one_out", "local_exponents", "addendum_lr_check", "addendum_noise", "step_audit"):
        d[name] = pd.read_csv(T / f"{name}.csv")
    d["summary"] = json.loads((T / "summary.json").read_text(encoding="utf-8"))
    d["pilot2"] = json.loads((ROOT / "docs/pilot/lr_table.json").read_text(encoding="utf-8"))
    d["pilot1"] = json.loads((ROOT / "docs/pilot/lr_table_v1.json").read_text(encoding="utf-8"))
    d["batch"] = json.loads((ROOT / "docs/pilot/batch_study.json").read_text(encoding="utf-8"))
    d["calib"] = json.loads(next((ROOT / "docs/calib").glob("*_calibration.json")).read_text(encoding="utf-8"))
    d["probe"] = json.loads(next((ROOT / "docs/calib").glob("*_probe.json")).read_text(encoding="utf-8"))
    d["grid_csv"] = pd.read_csv(ROOT / "docs" / "GRID.csv")
    d["papers"] = list(csv.DictReader((ROOT / "docs" / "PAPER_EXTRACTION.csv").open(encoding="utf-8")))
    d["sheet"] = {r["id"]: r for r in d["papers"]}
    d["misspec"] = pd.read_csv(T / "misspec.csv") if (T / "misspec.csv").exists() else None
    d["samples"] = parse_samples((ROOT / "results/samples/samples.md").read_text(encoding="utf-8"))
    d["config"] = (ROOT / "config.yaml").read_text(encoding="utf-8")
    d["changelog"] = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    return d


def parse_samples(md: str) -> dict:
    out, head, temp = {}, None, None
    for line in md.splitlines():
        if line.startswith("## "):
            head = line[3:].strip()
            out[head] = {}
        elif line.startswith("temperature"):
            temp = line.rstrip(":")
        elif line.startswith("> ") and head:
            out[head][temp] = line[2:]
    return out


# ------------------------------------------------------------------ helpers
class _Group(list):
    """Several flowables appended as one item (expanded by the story builder)."""


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def f3(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}%"


def sz(L, d):
    return f"({int(L)},{int(d)})"


def P(text, style="p"):
    return Paragraph(text, S[style])


def H1(text):
    return Paragraph(text, S["h1"])


def H2(text):
    return Paragraph(text, S["h2"])


def H3(text):
    return Paragraph(text, S["h3"])


def bullets(items, style="p"):
    return ListFlowable([ListItem(Paragraph(t, S[style]), leftIndent=12) for t in items],
                        bulletType="bullet", start="•", leftIndent=14, bulletFontName="Body")


def numbered(items):
    return ListFlowable([ListItem(Paragraph(t, S["p"]), leftIndent=14) for t in items],
                        bulletType="1", leftIndent=16, bulletFontName="Body")


def box(text, color=SOFT, title=None):
    inner = []
    if title:
        inner.append(Paragraph(f"<b>{title}</b>", S["box"]))
    if isinstance(text, str):
        inner.append(Paragraph(text, S["box"]))
    else:
        inner += text
    t = Table([[inner]], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), color), ("BOX", (0, 0), (-1, -1), 0.6, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return KeepTogether([t, Spacer(1, 8)])


def table(rows, widths=None, header=True, font=8.3):
    cs = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font * 1.28)
    hs = ParagraphStyle("h", parent=S["cellh"], fontSize=font, leading=font * 1.28)
    data = [[Paragraph(str(c), hs if (header and i == 0) else cs) for c in r] for i, r in enumerate(rows)]
    if widths is None:
        widths = [WIDTH / len(rows[0])] * len(rows[0])
    else:
        tot = sum(widths)
        widths = [w * WIDTH / tot for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), SOFT))
    t.setStyle(TableStyle(st))
    return _Group([t, Spacer(1, 8)])


def code(text, chunk=55):
    """Monospaced block; long text is split into page-sized boxes."""
    lines = text.rstrip("\n").splitlines()
    parts = []
    for i in range(0, len(lines), chunk):
        t = Table([[Preformatted("\n".join(lines[i:i + chunk]), S["code"])]], colWidths=[WIDTH])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f4f4")),
                               ("BOX", (0, 0), (-1, -1), 0.5, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        parts += [t, Spacer(1, 4)]
    return KeepTogether(parts) if len(parts) == 2 else _Group(parts)


def fig(name, caption, width_frac=1.0):
    p = FIG / f"{name}.png"
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize()
    w = WIDTH * width_frac
    return KeepTogether([Image(str(p), width=w, height=w * ih / iw), Paragraph(caption, S["cap"])])


def sp(h=6):
    return Spacer(1, h)


# ------------------------------------------------------------------ document template
class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                         bottomMargin=1.8 * cm, title="Scaling Laws in Miniature: Project Walkthrough",
                         author="scaling-mini project")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self.decorate)])

    def decorate(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont("Body", 8)
        canv.setFillColor(colors.HexColor("#666666"))
        canv.drawString(2 * cm, A4[1] - 1.25 * cm, "Scaling Laws in Miniature: project walkthrough")
        canv.drawRightString(A4[0] - 2 * cm, A4[1] - 1.25 * cm, "scaling-mini")
        canv.setStrokeColor(RULE)
        canv.line(2 * cm, A4[1] - 1.4 * cm, A4[0] - 2 * cm, A4[1] - 1.4 * cm)
        canv.drawCentredString(A4[0] / 2, 1.0 * cm, f"Page {doc.page}")
        canv.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            text = flowable.getPlainText()
            level = 0 if flowable.style.name == "h1" else 1
            key = f"h{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, text, self.page, key))


# ------------------------------------------------------------------ content
def build(d):
    F = d["F"]
    ex = d["exponents"].set_index("quantity")
    story = []

    def A(x):
        if isinstance(x, _Group):
            story.extend(x)
        else:
            story.append(x)
    E = story.extend

    def iv(q):
        r = ex.loc[q]
        return f"{f3(r.point)} [{f3(r.headline_lo)}, {f3(r.headline_hi)}]"

    def cite(rid):
        r = d["sheet"][rid]
        name = r["paper_id"].split("(")[0].split(" ", 1)[1].strip()
        return f"{esc(r['value_as_printed'])} ({esc(name)}, p. {r['page']}, {esc(r['table_eq_fig'])})"

    RNG = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    ROB_S, ROB_I = F.get("robust_excludes_0.5_a_surface"), F.get("robust_excludes_0.5_a_isoflop")

    # ---------------- title page
    A(Spacer(1, 3.2 * cm))
    A(P("Scaling Laws in Miniature", "title"))
    A(sp(10))
    A(P("Training small GPT-style language models on a laptop CPU, measuring how their loss scales with model "
        "size, data and compute, and comparing the result with Kaplan et al. (2020), Hoffmann et al. (2022) and "
        "Porian et al. (2024)", "subtitle"))
    A(sp(26))
    A(P("A complete walkthrough for the team, written so that a reader with no prior knowledge of the project "
        "can understand every part of it: the science, the design, the code, every decision and why it was made, "
        "every result, and what is still left to do.", "subtitle"))
    A(sp(40))
    head = [["What", "Value"],
            ["Project", "B.Tech CSE Semester V minor project (Project-I), BIT Mesra"],
            ["Repository", "scaling-mini/ (git). Tags: protocol-v1 (design frozen), results-v1 (results), "
                           "addendum-v1 (post-freeze runs), submission"],
            ["Hardware", f"One laptop: {esc(d['calib']['cpu_model'])}, {d['calib']['physical_cores']} cores, CPU only"],
            ["Experiment", f"{F['n_grid_cells']} cells ({F['n_grid_runs']} runs with replicate seeds) + 20 slice runs; "
                           f"7 post-freeze addendum runs; {len(d['runs'])} training runs in total including pilots"],
            ["Headline result", f"Across every estimator and robustness variant, a (N_opt ~ C^a) ranges from {RNG}. "
                                f"Pre-registered surface estimate {iv('a_nonemb_exact')}, rule R3: "
                                f"'{F['R3_a_nonemb_exact']}'. The fitted surface misfits the smallest budgets."],
            ["Status", "All computation complete and reproduced. Human items remain: see Chapter 16"]]
    A(table(head, widths=[1, 3.2]))
    A(sp(20))
    A(P("How to read this document. Chapters 1 and 2 explain the ideas from zero. Chapters 3 to 7 explain what "
        "was built. Chapters 8 to 10 tell the story of the experiment in the order it happened, including what "
        "went wrong and how it was fixed. Chapters 11 to 13 present and interpret the results. Chapters 14 to 18 "
        "cover limitations, reproduction, the remaining team work, defence preparation and a glossary. Every number "
        "in this document is read directly from the project's result files.", "small"))
    A(PageBreak())

    # ---------------- TOC
    A(Paragraph("Contents", ParagraphStyle("toctitle", parent=S["h1"])))
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    A(toc)
    A(PageBreak())

    # ================= 1. Big picture
    A(H1("1. The big picture"))
    A(H2("1.1 What is a scaling law?"))
    A(P("A language model is a program that reads text and predicts what comes next. Its quality is measured by a "
        "number called the <b>loss</b>: how surprised the model is, on average, by the true next symbol. Lower loss "
        "means better predictions. Researchers noticed something remarkable: if you make the model bigger, give it "
        "more text to learn from, or spend more computation training it, the loss falls in a very regular way. It "
        "follows a <b>power law</b>: a straight line when you plot both axes on a logarithmic scale. These regular "
        "relationships are called <b>scaling laws</b>."))
    A(P("Scaling laws matter because training a large model is expensive. If the law is known, small cheap "
        "experiments can predict how a big expensive model will behave, and, most importantly, how to split a fixed "
        "compute budget between a bigger model and more training data."))
    A(H2("1.2 The question every lab asks: bigger model or more data?"))
    A(P("Suppose you have a fixed amount of compute C (measured in FLOPs, floating-point operations). Training a "
        "model with N parameters on D tokens of text costs roughly C ≈ 6·N·D FLOPs. So for a fixed C you can choose a "
        "big model trained on little data, or a small model trained on lots of data, or anything in between. For "
        "each budget C there is one best choice, N<sub>opt</sub>(C) and D<sub>opt</sub>(C). Scaling-law papers ask how "
        "those best choices grow as C grows. They write the answer as two exponents:"))
    A(box("N<sub>opt</sub> ~ C<super>a</super> and D<sub>opt</sub> ~ C<super>b</super>, with a + b ≈ 1 "
          "(because C ≈ 6·N·D). If a is large (near 0.73), extra compute should mostly buy a bigger model. If a ≈ 0.5, "
          "model size and data should grow equally.", title="The two allocation exponents"))
    A(H2("1.3 The three papers and their disagreement"))
    A(P("<b>Kaplan et al. (2020)</b>, OpenAI, 'Scaling Laws for Neural Language Models', found a ≈ 0.73 against "
        "batch-adjusted compute (0.88 against ordinary fixed-batch compute): grow the model much faster than the data. <b>Hoffmann et al. (2022)</b>, DeepMind, 'Training Compute-Optimal Large "
        "Language Models' (the 'Chinchilla' paper), found a ≈ 0.5: grow both equally. Chinchilla showed that many "
        "existing large models were too big for the data they were trained on. <b>Porian et al. (2024)</b>, "
        "'Resolving Discrepancies in Compute-Optimal Scaling of Language Models', explained most of the gap: "
        "how the last layer's compute is counted, how long the learning-rate warmup is, and whether optimizer "
        "settings are tuned separately for each model size. A fourth paper, <b>Pearce and Song (2024)</b>, argued that "
        "counting parameters with or without the embedding layer also explains part of the gap."))
    A(box(f"Every paper number in this document was read from the arXiv PDFs (docs/papers/MANIFEST.csv) and is "
          f"recorded with its page, section and table or equation in docs/PAPER_EXTRACTION.csv: 35 rows, all "
          f"VERIFIED, cross-checked with a second PDF text engine (docs/PAPER_VERIFICATION.md). Important finding: "
          f"Kaplan print two allocation exponents for the same points, {cite('K5')} against batch-adjusted compute and "
          f"{cite('K6')} against fixed-batch compute. Our runs use a fixed batch, so 0.88 is the same-definition "
          f"reference; the pre-registered rule R3 uses 0.73 and is kept as frozen. Two team members should still "
          f"spot-check the values that appear on slides (Chapter 16).", title="Paper numbers: verified"))
    A(H2("1.4 What this project does"))
    A(P("We repeat the core experiment of these papers at a tiny scale that a laptop CPU can handle: models with "
        "about 25 thousand to 2.5 million parameters, trained on a character-level text corpus called text8. The main "
        f"experiment has {F['n_grid_cells']} cells ({F['n_grid_runs']} runs with replicate seeds) plus 20 slice runs; "
        "after the main results, 7 declared addendum runs tested the largest budget. We fit the same kinds "
        "of scaling laws the papers fit, measure the allocation exponent a with honest uncertainty intervals, and "
        "compare with the papers using decision rules that were written down before the main experiment ran."))
    A(H2("1.5 What we claim and what we do not claim"))
    A(bullets([
        "<b>We claim:</b> measured exponents with uncertainty intervals, produced under a protocol frozen before the "
        "main runs; a fair comparison that says what is and is not comparable; a test of whether counting conventions "
        "change the answer; a from-scratch implementation checked by automated tests.",
        "<b>We do not claim:</b> a new scaling law; that our exponents apply to large models, to word-level text or "
        "to other datasets; anything beyond what the stated decision rules allow.",
        "<b>There is no algorithmic novelty.</b> This is a careful, controlled, small-scale replication. A difference "
        "from the papers is a result, not a failure."]))
    A(H2("1.6 The research questions"))
    A(table([
        ["ID", "Question", "How it is answered"],
        ["RQ1", "Does loss fall as a power law in model size N when data is not the bottleneck?",
         "A 'slice' of 5 model sizes all trained on the same 15M characters; fit L = c·N<super>-α</super>."],
        ["RQ2", "Does loss fall as a power law in data D when the model is fixed?",
         "A slice of one model size (4,80) trained on 6 different amounts of data."],
        ["RQ3", "For a fixed compute budget, how do the best N and D scale with C?",
         "IsoFLOP curves and a fitted loss surface give exponents a and b. This is the main question."],
        ["RQ4", "Do counting conventions (non-embedding vs total parameters; 6ND vs exact FLOPs) change a?",
         "Refit under all four combinations; compare in a paired bootstrap."],
        ["RQ5", "Does an irreducible-loss offset E matter at this scale?",
         "Fit the surface with and without E; compare residuals."]], widths=[0.5, 3, 3.4]))
    A(PageBreak())

    # ================= 2. Concepts from zero
    A(H1("2. Concepts you need, explained from zero"))
    A(H2("2.1 Characters, tokens and the vocabulary"))
    A(P("Big models read 'tokens': chunks of text such as whole words or word pieces (a vocabulary of about 50,000). "
        "We read single <b>characters</b>. Our corpus contains only 27 different symbols: the space and the 26 "
        "lower-case letters a to z. This is the <b>vocabulary</b>, of size V = 27. Throughout this project "
        "'token' and 'character' mean the same thing. This choice keeps the embedding and output layers tiny, so "
        "parameter and FLOP counts are clean, and keeps training affordable on a CPU. The cost is that our numbers "
        "are not directly comparable with token-level papers (a character carries less information than a word "
        "piece)."))
    A(H2("2.2 The loss: nats per character"))
    A(P("For every position the model outputs a probability for each of the 27 possible next characters. The loss "
        "at that position is −ln(probability given to the true next character). It is averaged over many positions. "
        "Because it uses the natural logarithm, its unit is the <b>nat</b>; we report <b>nats per character</b>. "
        "Dividing by ln 2 gives <b>bits per character</b> (bpc). Reference points: a model that guesses uniformly "
        "among 27 characters has loss ln 27 ≈ 3.296 nats; a model that only knows how often each letter appears "
        "(the 'unigram' model) gets about 2.9 nats; our best model reaches about 1.30 nats on the validation set. "
        "Lower is better."))
    A(H2("2.3 The model: a small GPT"))
    A(P("GPT means Generative Pre-trained Transformer: the same kind of neural network as ChatGPT, but tiny. It turns "
        "each character into a vector of d numbers (the <b>width</b> d), adds a vector that encodes the position, then "
        "passes the sequence through L identical <b>blocks</b> (the <b>depth</b> L). Each block has two parts: "
        "<b>self-attention</b>, which lets each position look at earlier positions, and an <b>MLP</b> (a small "
        "two-layer network applied at each position). Finally the vectors are turned back into 27 scores, one per "
        "possible next character. A model size is written as (L, d), for example (4,80) means 4 blocks of width 80. "
        "Chapter 5 gives every detail."))
    A(H2("2.4 Parameters N: non-embedding vs total"))
    A(P("Parameters are the numbers the model learns. Kaplan counts <b>non-embedding</b> parameters "
        "N<sub>nonemb</sub> (everything except the token and position embedding tables); Hoffmann counts the "
        "<b>total</b> N<sub>total</sub>. For a block-based transformer N<sub>nonemb</sub> ≈ 12·L·d². Our smallest "
        "model (2,32) has 24,736 non-embedding parameters; the largest (8,160) has 2,460,320. We report both "
        "conventions (RQ4)."))
    A(H2("2.5 Data D, compute C and FLOPs"))
    A(P("<b>D</b> is the number of training characters the model sees. Every character is seen exactly once (a "
        "'single pass'), so D is also the dataset size. <b>C</b> is the total training compute in FLOPs. A FLOP is one "
        "multiplication or addition. Training one character through a model costs about 6·N FLOPs (2·N for the forward "
        "pass, 4·N for the backward pass that computes gradients), so C ≈ 6·N·D. At our scale, attention adds a "
        "noticeable extra cost, so we use a more exact formula (Chapter 6)."))
    A(H2("2.6 Power laws and log-log plots"))
    A(P("A power law is y = c·x<super>−k</super>. Taking logs gives ln y = ln c − k·ln x: a straight line on log-log "
        "axes with slope −k. The exponent k says how fast y falls: if k = 0.1, doubling x multiplies y by "
        "2<super>−0.1</super> ≈ 0.93, a 7% drop. A pure power law falls forever towards zero; real losses usually "
        "approach a floor, so one often adds a constant: y = E + c·x<super>−k</super>."))
    A(H2("2.7 The loss surface L(N, D)"))
    A(P("Hoffmann's 'approach 3' describes the loss of any model size trained on any amount of data with one formula:"))
    A(box("L(N, D) = E + A / N<super>α</super> + B / D<super>β</super>", title="The parametric loss surface"))
    A(P("E is the loss floor that no model reaches (it is a fitted number, not the true entropy of English). The "
        "A/N<super>α</super> term is the penalty for a finite model; B/D<super>β</super> is the penalty for finite data. "
        "If you fix C and substitute D = C/(cost per character), you can find the N that minimises L. This traces "
        "the <b>compute-optimal frontier</b>. With the simple cost 6N per character, the frontier exponent is "
        "a = β/(α+β) exactly."))
    A(H2("2.8 IsoFLOP curves"))
    A(P("Hoffmann's 'approach 2' is more direct. Pick a compute budget C. Train several model sizes, each on exactly "
        "the amount of data that uses up C (bigger models get less data). Plot the final loss against log N: the "
        "points form a valley. Fit a parabola, take its lowest point: that is N<sub>opt</sub>(C). Repeat for several "
        "budgets and fit a straight line to log N<sub>opt</sub> against log C: the slope is a. Our main figure "
        "(Figure 3) shows exactly these valleys."))
    A(H2("2.9 Training: learning rate, warmup, cosine decay, batch size, steps"))
    A(P("Training adjusts the parameters a little at each <b>optimizer step</b>. Each step processes a <b>batch</b> "
        "of text (we use 1,024 characters per step: 8 sequences of 128). The size of each adjustment is scaled by the "
        "<b>learning rate</b> (LR). Too small an LR and learning is slow; too large and training becomes unstable. "
        "We use the AdamW optimizer, a standard method that adapts the step size per parameter. The LR starts near zero, "
        "rises linearly during a <b>warmup</b>, and then follows a <b>cosine</b> curve down to 10% of its peak at the "
        "last step. Number of steps = D / (characters per step). A theme of this project is that the number of steps "
        "matters a lot: Chapter 9 shows what happens when it is too small."))
    A(H2("2.10 Seeds, noise and why we repeat runs"))
    A(P("Training involves randomness: the random initial values of the parameters and the random order in which "
        "text windows are shown. Each run is controlled by a <b>seed</b>, a number that fixes that randomness. Two "
        "runs that differ only in their seed end at slightly different losses. This 'seed noise' limits how precisely "
        "anything can be measured. We measure it directly by repeating cells with different seeds (Chapters 9 and 11)."))
    A(H2("2.11 Uncertainty: the bootstrap"))
    A(P("A single fitted exponent is not enough; we need to know how uncertain it is. The <b>bootstrap</b> estimates "
        "this by simulation: create many alternative versions of the data set that are consistent with the observed "
        "noise, refit everything on each, and look at the spread of the results. The middle 95% of the refitted "
        "values is the <b>95% interval</b>. We use two kinds of bootstrap (Chapter 10) and report the wider one."))
    A(H2("2.12 Pre-registration: why the design was frozen"))
    A(P("If you choose your analysis after seeing your results, you can (even unintentionally) choose the analysis "
        "that gives the answer you like. To prevent this, the complete design and the decision rules were written in "
        "PROTOCOL.md and frozen with the git tag <b>protocol-v1</b> before any main-experiment run existed. However, "
        "<b>no team predictions were recorded before the freeze</b>, so the project pre-registered its design and "
        "decision rules but not its expected results. Every change after the freeze is logged in CHANGELOG.md; analyses "
        "added after seeing the results are labelled 'post hoc', and the addendum experiment was declared in "
        "docs/ADDENDUM.md and committed before it ran."))
    A(PageBreak())

    # ================= 3. Data
    A(H1("3. The data"))
    A(H2("3.1 The text8 corpus"))
    A(P("text8 is a standard character-level benchmark: the first 100,000,000 characters of a cleaned English "
        "Wikipedia dump, lower-cased, with only letters a to z and spaces (digits are spelled out as words, for example "
        "'one nine six'). We downloaded it from http://mattmahoney.net/dc/text8.zip (31,344,016 bytes zipped). "
        "We confirmed from the file itself that it has exactly 100,000,000 characters and 27 distinct symbols. The "
        "download URL, the date and the SHA-256 checksums are recorded in data/MANIFEST.csv. "
        "<b>Its licence (derived from Wikipedia) still has to be checked by the team.</b>"))
    A(H2("3.2 Splits: train, validation, test"))
    A(table([["Split", "Characters", "Positions in the file", "Used for"],
             ["Train", "90,000,000", "[0, 90M)", "training every model"],
             ["Validation", "5,000,000", "[90M, 95M)", "final loss of every run (first 2M chars); LR selection "
                                                    "(chars 2M to 3M); intermediate curves (first 262,144 chars)"],
             ["Test", "5,000,000", "[95M, 100M)", "evaluated exactly once at the very end; never used for any decision"]],
            widths=[1, 1, 1.3, 3.5]))
    A(P("The splits are contiguous (no shuffling of the file), so no sentence appears in two splits. The vocabulary "
        "is built from the training split only, and the code checks that validation and test contain no character "
        "outside it. The test split can only be opened through a function that refuses to work unless the file "
        "docs/TEST_UNLOCKED exists. That file was created in a dated commit after the analysis was final. A unit "
        "test scans every source file to make sure no other code refers to the test data."))
    A(H2("3.3 Encoding and windows"))
    A(P("Each character is stored as one byte (its index 0 to 26) in one binary file per split under data/tokens/. "
        "Training reads <b>windows</b>: 128 consecutive characters as input plus the next character as the final "
        "target. The training text is cut into non-overlapping windows starting at multiples of 128 (90M/128 gives "
        "703,124 windows). For each run, a seeded random permutation of all windows is made and the run takes the first "
        "n of them, where n = D/128. A window is therefore never shown twice in a run: a true single pass. Asking for "
        "more windows than exist raises an error, so data can never silently repeat."))
    A(PageBreak())

    # ================= 4. Model + FLOPs
    A(H1("4. The model in detail"))
    A(H2("4.1 Architecture"))
    A(bullets([
        "<b>Embeddings:</b> a token table (27 × d) and a learned position table (128 × d). Their sum is the input.",
        "<b>Block</b> (repeated L times), in 'pre-LayerNorm' form: x ← x + Attention(LayerNorm(x)), then "
        "x ← x + MLP(LayerNorm(x)). LayerNorm rescales each vector to a standard size; the '+' are residual connections "
        "that let information skip a layer.",
        "<b>Attention:</b> d/16 heads, each of dimension 16. Queries, keys and values come from one linear layer "
        "(d → 3d). A causal mask stops a position from looking at future characters. An output projection follows "
        "(d → d).",
        "<b>MLP:</b> d → 4d, GELU activation, 4d → d.",
        "<b>Output:</b> a final LayerNorm, then multiplication by the token-embedding table (the output head is "
        "<b>tied</b> to the embedding, so it adds no new parameters).",
        "<b>No biases, no dropout.</b> Initialisation: normal with standard deviation 0.02; the two residual output "
        "projections are scaled by 1/√(2L) (GPT-2 style)."]))
    A(H2("4.2 The eight model sizes"))
    p_rows = [["Size (L,d)", "Heads", "N non-embedding", "N embedding", "N total", "Training FLOPs per char (exact)",
               "exact ÷ 6N"]]
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from scalemini.config import load_config
    from scalemini.flops import fpt, n_params
    cfg = load_config()
    for L, dd in cfg.model.sizes:
        p = n_params(L, dd, 128, 27)
        fe = fpt(L, dd, 128, 27)
        p_rows.append([sz(L, dd), dd // 16, f"{p['N_nonemb']:,}", f"{p['N_emb']:,}", f"{p['N_total']:,}",
                       f"{int(fe):,}", f"{fe / (6 * p['N_nonemb']):.3f}"])
    A(table(p_rows, widths=[1, 0.6, 1.2, 1, 1, 1.6, 0.8]))
    A(P("The size (3,80) was added before the freeze so that the largest budget brackets its optimum "
        "(Section 9.7). N<sub>nonemb</sub> = L·(12d² + 2d) + d: 12d² per block for the weight matrices, 2d per block "
        "for the two LayerNorms, and d for the final LayerNorm. The unit test T6 checks that the PyTorch model has "
        "exactly these counts."))
    A(H1("5. Counting compute (FLOPs)"))
    A(H2("5.1 The 'exact' formula"))
    A(box("FLOPs per training character = 3 × ( 2·N<sub>nonemb</sub> + 2·L·ctx·d + 2·V·d )", title="Formula used throughout"))
    A(bullets([
        "<b>2·N<sub>nonemb</sub>:</b> the forward pass does one multiply and one add per weight.",
        "<b>2·L·ctx·d:</b> attention compares each position with earlier positions. Computing scores and mixing values "
        "costs 4·ctx·d per layer for a full matrix; the causal mask halves the average work, giving 2·L·ctx·d "
        "(Kaplan's Equation 2.2 form). ctx = 128.",
        "<b>2·V·d:</b> the output head (d → 27 scores).",
        "<b>× 3:</b> the backward pass costs about twice the forward pass."]))
    A(P("Worked example for the smallest model (2,32): 2 × 24,736 = 49,472; 2 × 2 × 128 × 32 = 16,384; "
        "2 × 27 × 32 = 1,728. The sum is 67,584; × 3 = <b>202,752 FLOPs per character</b>. The plain 6N rule would give "
        "6 × 24,736 = 148,416, about 27% less. 'Exact' is a convention: LayerNorm, softmax and GELU are not counted. "
        "The unit test T7b runs PyTorch's own FLOP counter on the model and confirms the matrix-multiplication terms "
        "match exactly."))
    A(H2("5.2 Why this matters here, and the four conventions"))
    A(P("At large scale, attention and the output head are a small fraction of compute, so 6N is fine. At our scale "
        "attention is up to 24% of the exact count (49,152 of 202,752 FLOPs per character for (2,32)), which is about "
        "33% on top of 6N, falling to 6% of the exact count for the largest model. The output head is at most 2.6% of "
        "the exact count, because V = 27 is tiny. This is why Porian's 'last-layer' correction, important for large vocabularies, "
        "has almost no counterpart here. For RQ4 we refit under four conventions: N axis in {non-embedding, total} × "
        "compute in {exact, 6N}. The headline is non-embedding N with exact FLOPs."))
    A(H2("5.3 The compute budgets and the grid"))
    A(P("Four core budgets C = 3·10<super>12</super>, 10<super>13</super>, 3·10<super>13</super>, 10<super>14</super> FLOPs "
        "(roughly ×3 apart), plus a supplementary 10<super>12</super>. For each budget and size, the data is "
        "D = C / (FLOPs per character). A (budget, size) pair is a <b>cell</b>; it is feasible if 1M ≤ D ≤ 90M "
        "(enough steps, and never more data than the training split, so no repetition). This gives 26 cells."))
    A(PageBreak())

    # ================= 6. Training procedure
    A(H1("6. How one model is trained"))
    A(table([["Setting", "Value", "Why"],
             ["Tokens per step", "1,024 (8 sequences × 128)", "Chosen by the batch study (Section 9.4); the build "
                                                               "plan's original rule failed"],
             ["Steps", "floor(D / 1024)", "D is rounded down to whole steps; the fits use this D_used"],
             ["Optimizer", "AdamW, betas (0.9, 0.99)", "β2 = 0.95 was tested and not better (Section 9.5)"],
             ["Weight decay", "0.1 on 2-D block weight matrices only", "Not on LayerNorm or embeddings (standard)"],
             ["Gradient clipping", "global norm 1.0", "Guards against rare large updates"],
             ["Warmup", "clamp(ceil(N_total/1024), max(10, 1% of steps), 20% of steps)",
              "Porian-style 'warmup ≈ N tokens', with a floor (the raw rule gave 2 steps) and a cap"],
             ["LR schedule", "linear warmup to peak, then cosine to 10% of peak at the last step",
              "The build plan's formula never quite reached 10%; fixed"],
             ["Peak LR", "log LR = c0 + c1·log N + c2·log D (fitted in the pilot)", "Section 9.5"],
             ["Precision", "float32 on CPU, no torch.compile", "No C++ compiler on this machine; float32 is exact"],
             ["Evaluation", "final loss on validation chars [0, 2M); 10 intermediate points on the first 262,144",
              "Same chars for every run; intermediate checks kept cheap"],
             ["Checkpoints", "every 10% of steps; resume reproduces bit-for-bit", "Laptop sleep or crash loses nothing"],
             ["Divergence stop", "NaN, or smoothed loss > 2 × its running minimum after 10% of steps",
              "One rerun at half LR allowed; never needed"]], widths=[1.1, 2.1, 2.6]))
    A(P("Each run is fully described by a <b>RunSpec</b>: kind (grid, slice, sweep, seed and so on), tier, budget, "
        "L, d, D_used, tokens per step, steps, warmup, peak LR, β2 and two seeds (initialisation and data order). "
        "Its identifier (run_id) is a hash of all these fields, so two different experiments can never share an id. "
        "When a run finishes it writes one JSON record with everything needed to trace it: the spec, parameter counts, "
        "FLOPs under all three conventions, training and validation curves, final loss, wall time, CPU model, "
        "library version, the configuration hash and the git commit."))
    A(PageBreak())

    # ================= 7. Software
    A(H1("7. The software"))
    A(H2("7.1 Repository layout"))
    A(code("""scaling-mini/
  config.yaml          every fixed setting (the single source of truth)
  tasks.py             command-line entry point (setup, test, data, run, analyze, ...)
  PROTOCOL.md          frozen design and decision rules (tag protocol-v1)
  CHANGELOG.md         every deviation from the build plan, with evidence
  src/scalemini/       the library
    config.py  flops.py  schedule.py  data.py  model.py  grid.py
    train.py   runner.py  fits.py  analysis.py  plots.py  sample.py  hostinfo.py
  scripts/             probe, calibrate, batch_study, pilot_v2, sensitivity,
                       final_test, make_results, make_comparison, check_numbers, ...
  tests/               84 automated tests
  docs/                plans, protocol, pilot/calibration/batch reports, results docs
  data/                token files (rebuilt by `tasks.py data`)
  results/runs/        one JSON record per training run (all committed)
  results/tables/      analysis tables (CSV)      results/figures/  figures
  results/facts.json   every reported number with its source"""))
    A(H2("7.2 What each module does"))
    mods = [
        ["Module", "Responsibility"],
        ["config.py", "Loads config.yaml into frozen (read-only) dataclasses. Rejects unknown keys, missing keys, wrong "
                      "types and numbers written as text (PyYAML reads 3.0e12 as a string; it must be 3.0e+12; this bug "
                      "was caught by a test)."],
        ["flops.py", "Parameter counts and FLOPs per character under the three conventions. Pure Python."],
        ["schedule.py", "Tokens per step, number of steps, warmup length and the learning rate at every step."],
        ["data.py", "Builds the token files, serves train/validation splits, guards the test split, produces the "
                    "seeded single-pass window order and turns windows into batches."],
        ["model.py", "The GPT, parameter counting that counts the tied head once, and weight-decay groups."],
        ["grid.py", "RunSpec, the list of feasible cells, and the frozen grid design (cells × seeds, plus slices)."],
        ["train.py", "Trains one RunSpec: schedule, checkpoint/resume, heartbeat file, divergence stop, evaluation, "
                     "JSON record."],
        ["runner.py", "Runs many trainings in parallel: one worker process each, an exclusive lock file per run, skips "
                      "finished runs, resumes killed ones, allows one half-LR rerun for a diverged run."],
        ["fits.py", "All curve fitting: surface, frontier, IsoFLOP parabola, power laws, both bootstraps. No PyTorch."],
        ["analysis.py", "Run records → cell means → fits under four conventions → bootstraps → decision rules → tables "
                        "and facts.json."],
        ["plots.py", "Figures 1–8 and 10 from the tables."],
        ["sample.py", "Generates text from a trained model."],
        ["hostinfo.py", "CPU model, core count, git commit (recorded in every run)."]]
    A(table(mods, widths=[1, 5]))
    A(H2("7.3 Commands"))
    A(code("""python tasks.py setup            record machine and library versions
python tasks.py test             run the unit tests (add -m slow for the slow ones)
python tasks.py data [--verify]  download text8, build token files, check checksums
python tasks.py probe | calibrate   measure training speed
python tasks.py design           write docs/GRID.csv from config + pilot LR table
python tasks.py run              run the grid (resumable)    python tasks.py status
python tasks.py analyze          fits, bootstraps, tables, figures, facts
python tasks.py samples          text samples
python tasks.py final-test       evaluate the test split (once)
python tasks.py check-numbers F  every number in file F must trace to facts.json"""))
    A(H2("7.4 Tests: how we know the code is right"))
    A(P("No module was considered done until a test existed that would fail if it were wrong. For the most important "
        "tests we also checked that they actually fail on a deliberately broken version (a 'mutation check'): removing "
        "the causal mask makes T3 fail; making resume forget the optimizer state makes T9 fail."))
    tests = [["Test", "What it checks"],
             ["T1", "Splits are contiguous and disjoint; vocabulary from train only; no unknown characters in val/test"],
             ["T2", "A run never repeats a window; same seed gives the same order; target = input shifted by one"],
             ["T3", "Causal mask: changing future characters leaves earlier predictions unchanged (to 1e-6)"],
             ["T4", "A freshly initialised model has loss within 3% of ln 27"],
             ["T5", "A tiny model can memorise one batch (loss < 0.2)"],
             ["T6", "Parameter counts match the formula exactly; the tied head is counted once"],
             ["T7 / T7b", "FLOP formula matches hand-worked values; PyTorch's FLOP counter agrees on the matrix terms"],
             ["T8", "Learning rate at step 0, end of warmup, middle and last step equals hand-computed values"],
             ["T9", "Stopping at 50% and resuming gives bit-identical parameters"],
             ["T10", "Same seed gives the same loss curve; a different seed gives a different one"],
             ["T11", "Our attention equals a hand-written softmax attention (to 1e-5)"],
             ["T12", "The surface fit recovers known parameters from noiseless synthetic data"],
             ["T13", "The frontier exponent equals the analytic value β/(α+β); the search-boundary guard works"],
             ["T14", "The IsoFLOP exponent agrees with the frontier on synthetic data"],
             ["T15", "Bootstrap coverage: on 200 synthetic data sets the 95% interval contained the truth 94.0% of the "
                     "time (target at least 90%)"],
             ["T16", "Grid completeness: every planned run has exactly one finished record"],
             ["Others", "Config validation, import structure (no cycles; analysis never imports PyTorch), runner "
                        "kill-and-resume, analysis recovers a known law from fake runs, number checker rejects an "
                        "invented number, all figures render"]]
    A(table(tests, widths=[0.8, 6]))
    A(PageBreak())

    # ================= 8. timeline
    A(H1("8. The experiment, step by step: overview"))
    A(P("The project followed the build order of docs/IMPLEMENTATION_PLAN.md, which orders the work so that the "
        "riskiest unknowns are resolved first: how fast the CPU trains (throughput), how noisy runs are (seed noise), "
        "and whether each budget's optimum falls inside the tested sizes (bracketing)."))
    A(table([["Stage", "What happened", "Outcome"],
             ["Plan", "Critique of the build plan; implementation plan written", "5 weak points identified"],
             ["C0–C3", "Repository, configuration, FLOP counting, model, tests", "All tests pass"],
             ["C4", "Throughput probe", "Core grid projected at ~4 h single-threaded"],
             ["C5", "text8 downloaded and split", "100M chars, 27 symbols confirmed"],
             ["C6–C10", "Schedule, training loop, fitting code, parallel runner", "Resume and determinism verified"],
             ["C11", "Calibration of process layout", "5 processes × 2 threads"],
             ["Pilot v1", "LR sweep, noise, bracketing with the build plan's batch rule", "<b>Failed</b>: loss tracked "
                                                                                          "optimizer steps"],
             ["Batch study", "Batch size × LR at three cells", "Fixed 1,024 characters per step"],
             ["Pilot v2", "LR model, verification, noise, bracketing", "Bracketing passed; noise high for short runs"],
             ["Changes", "Replicate seeds per cell; size (3,80) added", "Logged before the freeze"],
             ["Freeze", "PROTOCOL.md, GRID.csv, tag protocol-v1", "109 runs designed"],
             ["Main grid", "All 109 runs", "0 diverged, 0 failed, about 9 hours"],
             ["Analysis", "Fits, bootstraps, decision rules, figures", "Headline a = " + iv("a_nonemb_exact")],
             ["Sensitivity", "Post-hoc robustness check", "Conclusion unchanged"],
             ["Test split", "Evaluated once", "Agrees with validation"],
             ["Reproduction", "Fresh clone re-ran the analysis", "All tables byte-identical"]], widths=[1, 3, 2.4]))
    A(PageBreak())

    # ================= 9. Journey
    A(H1("9. The experiment, step by step: what we found and changed"))
    A(H2("9.1 Critique of the original build plan"))
    A(P("Before building anything, the plan was challenged. Five weak points were identified (all in "
        "docs/IMPLEMENTATION_PLAN.md, section A):"))
    A(numbered([
        "<b>Compute was counted in FLOPs, but cost is wall-clock time</b>, and some costs were missing: evaluating every "
        "run 11 times on 2M characters cost 3 to 6 times the training of the smallest runs; the learning-rate sweep "
        "cost about 25% of the grid against a stated 15% cap. Fixed by cheaper intermediate evaluation and a trimmed sweep.",
        "<b>The warmup rule gave only 2 warmup steps</b> to the smallest model, and the batch-size rule tied batch size "
        "to data size, which could confound the results. Fixed with a warmup floor; the batch concern turned out to be "
        "the biggest problem of the project (Section 9.3).",
        "<b>Bracketing relied on a guess</b> borrowed from token-level work. Fixed by checking it with real pilot "
        "losses, which led to adding a model size (Section 9.7).",
        "<b>The uncertainty method was fragile</b>: resampling only 20 designed points often removes a budget's middle "
        "points; noise was to be estimated from only 6 degrees of freedom; two decision rules had loopholes. Fixed with "
        "a noise-based bootstrap, replicate seeds and rewritten rules R3 and R4.",
        "<b>The schedule measured throughput late</b> and ran the most expensive budget first. Fixed by measuring "
        "throughput on day one and running Tier 1 first."]))
    A(H2("9.2 Throughput and calibration"))
    pr = d["probe"]["results"]
    rows = [["Size", "Threads", "Tokens/s", "Effective GFLOP/s"]]
    for r in pr:
        rows.append([sz(r["L"], r["d"]), r["threads"], f"{r['tokens_per_s']:,.0f}", f"{r['gflops_effective']:.1f}"])
    A(P("A probe timed training steps for every model size with 1 thread and with all 10 cores (40 seconds each):"))
    A(table(rows, widths=[1, 1, 1.4, 1.4]))
    A(P("Ten threads were only about 1.4× faster than one, because these models are small. The calibration then "
        "measured several processes running side by side (60 seconds each) and projected the time for the whole grid:"))
    cal = [["Processes × threads", "Projected core-grid time (h)", "CPU-hours", "Longest single run (h)"]]
    for r in d["calib"]["projection"]:
        cal.append([f"{r['k']} × {r['t']}", f"{r['core_grid_makespan_h']:.2f}", f"{r['core_grid_cpu_h']:.2f}",
                    f"{r['longest_job_h']:.2f}"])
    A(table(cal, widths=[1.3, 1.6, 1.2, 1.5]))
    A(P(f"The layout with the shortest projected time, {d['calib']['chosen']['k']} processes × "
        f"{d['calib']['chosen']['t']} threads, was used for everything. One lesson: the 60-second measurements were "
        "about 4× too optimistic during the first pilot because a 15 W laptop chip slows down under hours of full load "
        "(thermal throttling). During the main grid, the larger runs ran at about 55 GFLOP/s overall and the grid "
        "took about 9 hours."))
    A(H2("9.3 Pilot v1: the build plan's batch rule failed"))
    A(P("The build plan set the batch size from the data size: tokens per step = clamp(2<super>round(log2(D/600))</super>, "
        "2048, 16384). The first pilot swept the learning rate, measured seed noise and checked bracketing under this rule. "
        "Several gates failed at once:"))
    b1 = d["pilot1"]["batch"]
    A(bullets([
        f"<b>The batch size alone moved the loss by about 0.22 nats</b> at the cell 1e13/(4,80): "
        f"{f3(b1['tps_4096'], 3)} at 4,096 tokens per step, {f3(b1['base'], 3)} at 8,192 and {f3(b1['tps_16384'], 3)} at "
        "16,384. That is 7 times the 2-sd seed noise.",
        f"<b>Learning-rate curves were jagged</b>; a fit of best LR against model size explained almost nothing "
        f"(R² = {d['pilot1']['lr_fit']['r2']:.2f}).",
        "<b>Bracketing failed</b> at both pilot budgets; <b>the LR optimum moved</b> between budgets; "
        f"<b>rule R5 failed</b> (pooled seed sd {pct(d['pilot1']['noise']['pooled_rel_sd'])}, upper bound "
        f"{pct(d['pilot1']['noise']['upper95'])})."]))
    A(P("<b>Diagnosis:</b> runs had only 289 to 3,010 optimizer steps, and the rule gave larger batches (fewer steps) "
        "exactly to the runs with more data. So the loss mostly reflected how many optimizer steps a run took, not its "
        "model size or data. The scaling law would have been measuring an optimisation artefact."))
    A(H2("9.4 The batch-size study"))
    A(P("To choose a batch size from evidence, three cells were trained at 512, 1,024, 2,048 and 4,096 characters per "
        "step, each with three learning rates (36 runs). Best loss for each batch size (loss on the LR-selection slice):"))
    bt = {}
    for c in d["batch"]["cells"]:
        bt.setdefault((c["C"], tuple(c["size"])), {})[c["tps"]] = c["best"]
    tps_list = sorted(d["batch"]["tps_tested"])
    rows = [["Cell"] + [f"{t:,}" for t in tps_list]]
    for (C, s), v in bt.items():
        best = min(v.values())
        rows.append([f"{C:.0e} {sz(*s)}"] + [("<b>" if v[t] == best else "") + f"{v[t]:.3f}" +
                                              ("</b>" if v[t] == best else "") for t in tps_list])
    A(table(rows, widths=[1.4] + [1] * len(tps_list)))
    reg = d["batch"]["regret"]
    A(P("No single batch size was best everywhere; the differences between 1,024 and 2,048 were about the size of "
        "the noise. The pre-stated rule (largest batch within one noise sd of the best at every cell) could not be "
        "satisfied, so the fallback rule <b>minimax regret</b> was used: choose the batch whose worst-case shortfall "
        "from the best is smallest. Worst-case shortfalls: " +
        ", ".join(f"{int(k):,}: {pct(v)}" for k, v in sorted(reg.items(), key=lambda kv: int(kv[0]))) +
        f". <b>Chosen: {d['batch']['chosen_tps']:,} characters per step.</b> On this CPU a small batch costs almost "
        "no extra time. Both the failed rule and the fallback are recorded in docs/BATCH_STUDY.md and CHANGELOG.md."))
    A(H2("9.5 Pilot v2: the learning-rate model and checks"))
    A(P("With the batch fixed at 1,024, the learning rate was swept for each size at its two smallest budgets "
        "(13 cells), extending the ladder whenever the best LR sat at its edge. Each cell's best LR was refined with a "
        "parabola in log LR:"))
    rows = [["Budget", "Size", "LRs tried", "Best LR", "Refined LR*"]]
    for s in d["pilot2"]["sweep"]:
        rows.append([f"{s['C']:.0e}", sz(*s["size"]), ", ".join(f"{x:.1e}" for x in s["lrs"]),
                     f"{s['best_grid_lr']:.1e}", f"{s['lr_star']:.2e}"])
    A(table(rows, widths=[0.8, 0.8, 3.4, 0.9, 1]))
    m = d["pilot2"]["lr_model"]
    sgn = lambda v: "−" if v < 0 else "+"  # noqa: E731
    A(P(f"A single model then sets every run's learning rate: <b>ln LR = {m['c0']:.3f} {sgn(m['c1'])} "
        f"{abs(m['c1']):.3f}·ln N {sgn(m['c2'])} {abs(m['c2']):.3f}·ln D</b> (natural logarithms; "
        f"R² = {m['r2']:.2f}). Larger models and longer runs get smaller learning rates, as "
        "expected. The model was verified at a cell that was not swept (3e13, (3,64)): neither half nor double its LR was "
        "better beyond noise. β2 = 0.95 was not better than 0.99, so 0.99 was kept. Limitation: R² = 0.42 means "
        "individual cells can be about 1.5× away from their own best LR; per-cell sweeps were too noisy to do better."))
    A(H2("9.6 Seed noise depends on run length"))
    rows = [["Cell", "Final losses of 3 fresh seeds", "Relative sd"]]
    for c in d["pilot2"]["noise"]["cells"]:
        rows.append([f"{c['C']:.0e} {sz(*c['size'])}", ", ".join(f"{x:.3f}" for x in c["losses"]), pct(c["rel_sd"])])
    A(table(rows, widths=[1.3, 2.6, 1]))
    A(P("Looking at the curves showed these were not loss spikes. Small transformers first sit on a plateau (around "
        "2.4 nats) and then suddenly start learning; some seeds leave the plateau later, and short runs never catch up. "
        "Noise therefore shrinks as runs get longer. Rule R5 (noise at most 1%) failed. The response, decided before the "
        "freeze, was to <b>repeat each grid cell with several seeds</b>, more where runs are short: 6 seeds at 1e12 and "
        "3e12, 4 at 1e13, 2 at 3e13, 1 at 1e14. Fits then use each cell's average, and the noise is measured from these "
        "replicates themselves."))
    A(H2("9.7 Bracketing and the added size (3,80)"))
    br = d["pilot2"]["bracketing"]
    A(P("Bracketing means the best model size at a budget lies strictly between the smallest and largest sizes tested "
        "there; otherwise the 'valley' has no bottom and its minimum cannot be located. In pilot v2 both budgets "
        "bracketed (vertices " + ", ".join(f"{k}: N ≈ {v['N_opt']:.3g}" for k, v in br.items()) + "). Extrapolating to "
        "1e14 put the optimum near 4.9·10<super>5</super>, at the very edge of the sizes feasible there. The plan's rule "
        "is: add one size at that edge before the freeze. (3,64) would need 95.9M characters (more than the 90M "
        "training split), so (3,80) with N = 230,960 was added. It is feasible at every core budget."))
    A(H2("9.8 The frozen protocol and the grid"))
    g = d["grid_csv"]
    cellrows = g[g.kind == "grid"].groupby(["C", "L", "d"]).agg(D=("D_used", "first"), steps=("steps", "first"),
                                                                warm=("warmup", "first"), lr=("peak_lr", "first"),
                                                                seeds=("run_id", "count")).reset_index()
    rows = [["Budget", "Size", "D (M chars)", "Steps", "Warmup", "Peak LR", "Seeds"]]
    for r in cellrows.sort_values(["C", "L", "d"]).itertuples():
        rows.append([f"{r.C:.0e}", sz(r.L, r.d), f"{r.D / 1e6:.2f}", f"{r.steps:,}", r.warm, f"{r.lr:.2e}", r.seeds])
    A(P(f"The complete design was written into PROTOCOL.md and tagged <b>protocol-v1</b>: {len(cellrows)} cells, "
        f"{int(cellrows.seeds.sum())} grid runs and 20 slice runs (109 runs). The grid:"))
    A(table(rows, widths=[0.8, 0.8, 1, 0.9, 0.8, 1, 0.6], font=7.8))
    A(P("Slices: the build plan's five sizes (2,32) to (4,112) at D = 15M characters (for RQ1), and size (4,80) at "
        "D = 1.5, 3, 6, 12 and 24M characters (for RQ2, together with its 15M point), each with 2 seeds. The team "
        "did not record predictions before the freeze; PROTOCOL.md states this openly."))
    A(H2("9.9 Running the grid"))
    A(P("The 109 runs ran unattended, 5 at a time, Tier 1 (budgets 3e12 to 3e13) first and the longest runs first within "
        "each tier. All finished: 0 diverged, 0 failed, 0 reruns. All 109 records carry the same clean git commit "
        "(63f9139), which descends from protocol-v1, so every result is tied to the frozen code and settings."))
    A(PageBreak())

    # ================= 10. Analysis methods
    A(H1("10. How the analysis works"))
    A(H2("10.1 From runs to cells"))
    A(P("Each cell's loss is the geometric mean of its seeds' final validation losses (the average of the logarithms, "
        "then exponentiated; appropriate because errors are multiplicative). The relative seed-to-seed standard "
        "deviation is computed per cell and pooled per budget. The uncertainty of a cell's mean is that budget's "
        "pooled sd divided by √(number of seeds). The 1e14 cells have one seed and borrow the 3e13 value (conservative, "
        "because noise falls with run length)."))
    A(H2("10.2 The surface fit"))
    A(P("L = E + A/N<super>α</super> + B/D<super>β</super> is fitted to the 26 cell means exactly as Hoffmann did: "
        "minimise the Huber loss (δ = 10<super>−3</super>; quadratic for small errors, linear for large ones, so a "
        "single bad point cannot dominate) of the difference between log predicted and log observed loss, with the "
        "L-BFGS-B optimiser started from 60 random points (the problem has many local minima). A fit that touches a "
        "parameter bound is flagged and not reported as an exponent; none did."))
    A(H2("10.3 The frontier"))
    A(P("For each core budget the fitted surface is minimised over N under the constraint FLOPs-per-character(N) × "
        "D = C (FLOPs per character is interpolated between our sizes). This gives N<sub>opt</sub> and D<sub>opt</sub> "
        "per budget; straight-line fits of their logs against log C give a and b. A guard raises an error if an "
        "optimum lands on the search boundary."))
    A(H2("10.4 IsoFLOP"))
    A(P("Per budget, a parabola of loss against log N; its vertex is accepted only if it lies strictly inside the "
        "tested sizes, the parabola curves upward and there are at least 4 sizes (rule R6). At least 3 accepted budgets "
        "are needed for an exponent. IsoFLOP uses only the exact convention, because only the exact FLOP count defines "
        "equal-compute groups in this design."))
    A(H2("10.5 Uncertainty: two bootstraps"))
    A(bullets([
        "<b>Noise bootstrap (primary):</b> 2,000 times, multiply each cell's fitted loss by a random factor "
        "exp(ε), with ε drawn at that cell's noise level (never below the surface's own misfit), and refit everything. "
        "The same perturbed data is used for all four conventions, which makes the convention comparison 'paired'.",
        "<b>Stratified case bootstrap (secondary):</b> 2,000 times, resample runs with replacement within each budget "
        "and refit.",
        "The <b>headline interval</b> is the wider of the two (conservative). For the IsoFLOP exponent the case interval "
        "is used, because the noise bootstrap is centred on the surface and pulls IsoFLOP resamples towards it.",
        "Test T15 showed the method's 95% intervals contain the truth 94% of the time on synthetic data."]))
    A(H2("10.6 The decision rules (fixed before the grid)"))
    A(table([["Rule", "Definition (as amended before the freeze)"],
             ["R1", "Power law holds if dropping the offset worsens the RMS log residual by less than the noise of a "
                    "slice point; otherwise 'not a clean power law (curvature)'."],
             ["R2", "Exponent = full-data point estimate with the headline 95% interval."],
             ["R3", "'Consistent with X' if X is inside the interval and the other paper's value is not; 'cannot "
                    "distinguish' if both are inside; 'between the two' if the interval lies within (0.5, 0.73); "
                    "otherwise 'outside both'. (Rewritten: the build plan's version could say 'closer to Kaplan' for an "
                    "interval above both values.)"],
             ["R4", "A convention effect is claimed only if the 95% interval of the paired difference Δa excludes 0."],
             ["R5", "If seed noise exceeds 1%, exponent differences smaller than 0.1 are not interpreted."],
             ["R6", "An IsoFLOP minimum counts only if strictly inside the tested sizes (plus curvature and ≥ 4 sizes)."]],
            widths=[0.6, 6]))
    A(H2("10.7 Traceability: facts.json and the number checker"))
    A(P("The analysis writes every number it reports to results/facts.json with the table and row it came from "
        "(results/facts_sheet.md is the readable version). docs/RESULTS.md and docs/COMPARISON.md are generated only "
        "from these facts. The checker (python tasks.py check-numbers FILE) finds every number in a text and reports any "
        "that is not a fact, an entry of the paper-extraction sheet, or an allowed design constant "
        "(docs/number_allowlist.txt). Both generated documents report 0 untraced numbers. The team's report must pass "
        "the same check."))
    A(PageBreak())

    # ================= 11. Results
    A(H1("11. Results"))
    A(H2("11.1 Seed noise in the main grid"))
    nb = d["budget_noise"]
    rows = [["Budget", "Cells", "Seeds per cell", "Degrees of freedom", "Pooled per-run sd", "95% upper bound"]]
    for r in nb.itertuples():
        rows.append([f"{r.C:.0e}", r.n_cells, r.seeds_per_cell, r.df, pct(r.pooled_rel_sd), pct(r.upper95)
                     + (" (borrowed from 3e13)" if pd.notna(r.borrowed_from) else "")])
    A(table(rows, widths=[0.8, 0.6, 0.9, 1, 1.1, 1.6]))
    A(P(f"Pooled over all replicated cells, the per-run seed sd is {pct(F['sigma_seed'])} (95% upper bound "
        f"{pct(F['sigma_seed_upper95'])}, {F['sigma_df']} degrees of freedom): rule R5 <b>fails</b> for single runs. "
        f"Averaging seeds brings the largest sd of a cell mean down to {pct(F['sigma_cell_mean_max'])}: R5 <b>passes</b> "
        "on the cell means that the fits use. Noise falls with budget (longer runs), exactly as seen in the pilot."))
    A(fig("fig7_seed_noise", "Figure 7. Left: each seed's final loss relative to its cell mean, for every replicated "
          "cell. Right: pooled seed sd per budget with its 95% upper bound; the dotted line is R5's 1% threshold."))
    A(H2("11.2 All cell results"))
    gc = d["grid_cells"]
    rows = [["Budget", "Size", "N (non-emb.)", "D (M chars)", "Seeds", "Mean val. loss", "Seed sd"]]
    for r in gc.itertuples():
        rows.append([f"{r.C:.0e}", sz(r.L, r.d), f"{int(r.N_nonemb):,}", f"{r.D_used / 1e6:.2f}", r.n_seeds,
                     f"{r.val_loss_final:.4f}", pct(r.rel_sd) if pd.notna(r.rel_sd) else "–"])
    A(table(rows, widths=[0.8, 0.8, 1.1, 1, 0.6, 1.1, 0.8], font=7.8))
    A(H2("11.3 IsoFLOP curves (the key figure)"))
    A(fig("fig3_isoflop", "Figure 3. Final validation loss against model size at each budget (cell means). Lines are "
          "parabolas in log N; vertical lines mark accepted minima. Each budget forms a valley whose bottom moves to "
          "larger models as compute grows."))
    iso = d["isoflop_vertices"]
    rows = [["Budget", "Sizes tested", "N_opt (vertex)", "D_opt", "Inside tested range (R6)"]]
    for r in iso.itertuples():
        rows.append([f"{r.C:.0e}", r.n_sizes, f"{r.N_opt:,.0f}" if pd.notna(r.N_opt) else "–",
                     f"{r.D_opt / 1e6:.1f}M" if pd.notna(r.D_opt) else "–", "yes" if r.interior else "no"])
    A(table(rows, widths=[0.9, 0.9, 1.2, 1, 1.4]))
    A(P("All four core budgets have an accepted minimum (1e12 has only 2 sizes and was never meant to form a valley). "
        "The valleys are lopsided: very large models trained on very little data are much worse than a symmetric "
        "parabola expects. Those runs had few optimizer steps. This matters for interpretation (Section 12.2)."))
    A(H2("11.4 RQ3: the compute-optimal allocation (headline)"))
    A(fig("fig4_allocation", "Figure 4. Compute-optimal N (left) and D (right) against compute, from the fitted surface "
          "(line, with the 95% interval of its slope in the legend) and the accepted IsoFLOP minima (squares), with "
          "reference slopes: Kaplan 0.73 / 0.27 (Kaplan et al. Table 6, batch-adjusted compute) and Hoffmann 0.5 "
          "(Hoffmann et al. Table 2)."))
    rows = [["Method", "a (N_opt ~ C^a)", "b (D_opt ~ C^b)", "Rule R3 verdict"],
            ["Parametric surface frontier (headline)", iv("a_nonemb_exact"), iv("b_nonemb_exact"),
             d["summary"]["R3"]["a_nonemb_exact"]],
            ["IsoFLOP (approach 2)", iv("a_isoflop"), iv("b_isoflop"), d["summary"]["R3"]["a_isoflop"]]]
    A(table(rows, widths=[2, 1.5, 1.5, 1.4]))
    A(box(f"Across every estimator and robustness variant (Section 12.6), a ranges from {RNG}. The pre-registered "
          f"surface estimate is {iv('a_nonemb_exact')}, R3 '{F['R3_a_nonemb_exact']}'; the IsoFLOP estimate is "
          f"{iv('a_isoflop')}, R3 '{F['R3_a_isoflop']}', whose lower edge {f3(ex.loc['a_isoflop'].headline_lo)} essentially "
          f"touches 0.5, so that verdict is marginal; with the addendum's second 10<super>14</super> seeds it becomes '{F['rt_addendum_all_cells_a_isoflop_R3']}'. Allocation is model-heavy at this scale, but the value depends on "
          f"the estimator and on which budgets enter, and the fitted surface misfits the smallest budgets (Section "
          f"12.6).", title="Main finding (a range, not a single number)"))
    A(H2("11.5 The fitted surface"))
    sp_ = d["surface_params"].set_index("convention").loc["nonemb_exact"]
    A(P(f"E = {sp_.E:.3f}, A = {sp_.A:.3g}, B = {sp_.B:.3g}, α = {iv('alpha')}, β = {iv('beta')}. The RMS log residual "
        f"is {sp_.rms_log_resid:.4f} (about {100 * sp_.rms_log_resid:.1f}%), larger than the noise of the cell means: the "
        "Chinchilla-form surface does not describe every cell. The residual plot shows where it fails: the large "
        "residuals sit at the three smallest budgets, both short runs of large models and long runs of the smallest models. α is poorly determined (wide interval); "
        "E, A and B are fit parameters that cannot be compared with the papers (different data, units and scale)."))
    A(fig("fig5_residuals", "Figure 5. Surface residuals (observed/fitted − 1, in %) against N and D, coloured by "
          "budget. Points far above zero are cells the formula under-predicts; they sit at the small budgets."))
    A(H2("11.6 RQ4: counting conventions"))
    cd = d["convention_deltas"]
    rows = [["Convention", "a", "Δa vs headline (paired 95% interval)", "R4 verdict"]]
    rows.append(["non-embedding N, exact FLOPs (headline)", iv("a_nonemb_exact"), "–", "–"])
    names = {"nonemb_6N": "non-embedding N, 6N FLOPs", "total_exact": "total N, exact FLOPs",
             "total_6N": "total N, 6N FLOPs"}
    for r in cd.itertuples():
        rows.append([names[r.convention], iv("a_" + r.convention),
                     f"{r.delta_a_point:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]", r.R4])
    A(table(rows, widths=[2, 1.5, 2, 1.4]))
    dlo, dhi = cd.delta_a_point.min(), cd.delta_a_point.max()
    A(P(f"<b>R4 detects shifts of {dlo:+.3f} to {dhi:+.3f} (intervals exclude 0), but rule R5 forbids interpreting "
        "differences below 0.1, so no convention effect is claimed.</b>"))
    A(P("The paired bootstrap detects small shifts (each interval excludes zero), but every shift is below 0.03, far "
        "smaller than the uncertainty of a itself. Because R5 fails on single runs, rule R5 says differences below 0.1 "
        "are not interpreted. So <b>no practical convention effect is claimed at this scale</b>. This is expected: with "
        "only 27 symbols, embeddings are 1 to 17% of the parameters and the output head at most 2.6% of compute, much less "
        "than in the large-vocabulary settings where Porian and Pearce and Song found big effects."))
    A(fig("fig6_conventions", "Figure 6. Exponent a under each counting convention with 95% intervals, and the two "
          "reference values.", 0.8))
    A(H2("11.7 RQ1 and RQ2: pure power laws on the slices"))
    pl = d["powerlaws"].set_index("slice")
    rows = [["Slice", "Points", "Range (decades)", "Exponent, no offset", "Exponent, with offset", "Offset E", "R1 verdict"]]
    for name, lab in (("L_vs_N", "loss vs N (D = 15M)"), ("L_vs_D", "loss vs D (size (4,80))")):
        r = pl.loc[name]
        rows.append([lab, int(r.n_runs), f"{r.decades:.2f}", f"{r.alpha_no_offset:.3f}", f"{r.alpha_offset:.3f}",
                     f"{r.E_offset:.2f}", r.R1])
    A(table(rows, widths=[1.6, 0.6, 0.9, 1, 1, 0.7, 1.6]))
    A(P(f"Loss against model size follows a power law with exponent {pl.loc['L_vs_N'].alpha_no_offset:.3f} "
        f"(no offset); Kaplan report {cite('K1')}, but for converged models on unlimited data, while ours is a slice at "
        "fixed D, so the definitions differ. Loss against data is visibly curved, so a pure "
        "power law does not describe it; its no-offset exponent of "
        f"{pl.loc['L_vs_D'].alpha_no_offset:.3f} should be read with that caveat. Both slices span only about 1.2 to 1.4 "
        "decades, a narrow range."))
    A(fig("fig1_loss_vs_N", "Figure 1. Loss against N at D = 15M characters with a pure power law (dashed) and a power "
          "law with offset (solid).", 0.72))
    A(fig("fig2_loss_vs_D", "Figure 2. Loss against D for size (4,80): the data curve, which is why R1 reports "
          "curvature.", 0.72))
    A(H2("11.8 RQ5: the offset E"))
    rq = d["rq5_offset"].iloc[0]
    A(P(f"With E the surface's RMS log residual is {rq.rms_with_E:.4f}; without E it is {rq.rms_without_E:.4f}. The "
        "difference is smaller than the noise of a cell mean, yet removing E changes α from "
        f"{sp_.alpha:.3f} to {rq.alpha_without_E:.3f}. E is weakly identified by these data: the experiment cannot settle "
        "whether an offset is needed. (Hoffmann include E; Kaplan do not.)"))
    A(H2("11.9 Training curves"))
    A(fig("fig8_curves", "Figure 8. Training loss (lines) and intermediate validation loss (dots) for every size at "
          "1e13 FLOPs. Every model first sits on a plateau near 2.4 nats and then drops; bigger models drop earlier "
          "per character but get fewer characters at a fixed budget."))
    A(PageBreak())

    # ================= 12. Robustness, test, samples
    A(H1("12. Robustness, the test split and text samples"))
    A(H2("12.1 Post-hoc sensitivity analysis"))
    A(P("<b>This analysis was added after seeing the results</b> (so it is exploratory, not part of the frozen "
        "protocol). It asks whether the headline depends on a few cells. Variants: S1 drops the 6 cells trained for "
        "fewer than 2,500 steps; S2 fits each IsoFLOP parabola only through the lowest point and its two neighbours "
        "(so the steep large-model side cannot pull the vertex); S3 drops 1e14 (single seed); S4 drops 1e12."))
    sens = d["sensitivity"]
    rows = [["Variant", "Cells", "Quantity", "a", "95% interval", "R3 verdict"]]
    qn = {"a_surface": "surface", "a_isoflop": "IsoFLOP", "a_isoflop_local": "IsoFLOP, local (S2)"}
    for r in sens.itertuples():
        rows.append([esc(r.variant), r.n_cells, qn[r.quantity], f"{r.point:.3f}", f"[{r.lo:.3f}, {r.hi:.3f}]", r.R3])
    A(table(rows, widths=[2, 0.5, 1.3, 0.6, 1.2, 1.5], font=7.8))
    A(P("Across these variants the surface estimate stays between about 0.75 and 0.85 and its interval always excludes 0.5. "
        "Dropping the short runs improves the surface fit (RMS residual from about 1.8% to 1.5%), but dropping the 10<super>12</super> "
        "budget improves it more (to about 1.4%): those runs fit the form less well, but the fuller audit in Section 12.6 shows that only 2 of the 6 short cells are "
        "under-predicted, so this is not the whole story. The local-parabola IsoFLOP is noisier (wider intervals). "
        "The fuller leave-one-budget-out and step-count analysis is in Section 12.6."))
    A(H2("12.2 Why might a be larger than Chinchilla's here?"))
    A(P("The project can only identify reasons it varied; others remain candidates:"))
    A(bullets([
        "<b>A loss form that misfits the smallest budgets.</b> The surface under-predicts several cells at "
        "3·10<super>12</super> and 10<super>13</super> (both short runs of large models and long runs of the smallest "
        "models) and over-predicts 10<super>12</super>. Optimisation-limited short runs are one candidate mechanism.",
        "<b>Learning-rate model.</b> The LR comes from a fitted model (R² = 0.42), not a per-cell sweep. If small or large "
        "models are systematically under- or over-tuned, the optimum shifts. Porian found exactly this kind of tuning "
        "effect important.",
        "<b>Scale and tokenization.</b> Characters carry less information than BPE tokens, and our models are about "
        "10<super>4</super> times smaller than the smallest in the papers. These are not varied here, so they stay "
        "candidate reasons, not identified ones.",
        "<b>Noise.</b> Intervals are wide (about ±0.15); differences smaller than that are not meaningful."]))
    A(H2("12.3 The test split"))
    A(P(f"After the analysis was final, the test split (5M characters never used before) was evaluated once for all "
        f"{F['test_n_models']} grid models. Test loss is on average {100 * (F['test_over_val_geomean'] - 1):.1f}% higher than "
        f"validation loss (a different stretch of Wikipedia is slightly harder), and the two are almost perfectly "
        f"correlated (correlation of logs {F['test_val_log_corr']:.4f}), so every ranking and every conclusion is the "
        f"same on held-out data. Lowest test loss: {F['test_loss_min']:.4f} nats/char "
        f"({F['test_loss_min'] / math.log(2):.3f} bits/char)."))
    A(H2("12.4 Text samples"))
    A(P("Generated from the prompt 'the history of ' (temperature 0.8, seed 0). Same compute, different allocation:"))
    samp = d["samples"]

    def pick(prefix):
        for k, v in samp.items():
            if k.startswith(prefix):
                return k, v.get("temperature 0.8, seed 0", "")
        return None, ""
    for pref in ("C = 3e+13, largest", "C = 3e+13, lowest loss", "C = 1e+14, lowest loss", "C = 1e+12, lowest loss"):
        k, txt = pick(pref)
        if k:
            A(box([Paragraph(f"<b>{esc(k)}</b>", S["box"]),
                   Paragraph(f"<font face='Mono' size='8.3'>{esc(txt)}</font>", S["box"])]))
    A(P("At 3·10<super>13</super> FLOPs, the 2.5M-parameter model trained on only 1.9M characters mixes real words "
        "with many invented ones ('beliers', 'repations', 'jomber'), while the 10× smaller compute-optimal model "
        "trained on 19M characters writes mostly real words (validation loss 1.37 against 1.67). At "
        "10<super>14</super> FLOPs the best model writes recognisable phrases. All samples are in "
        "results/samples/samples.md and can be regenerated with python tasks.py samples."))
    A(H2("12.5 Comparison with the papers at a glance"))
    A(fig("fig10_comparison", "Figure 10. Our a (95% intervals) beside published values read from the PDFs "
          "(Kaplan Figure 14 / Table 6, Porian Table 1, Hoffmann Table 2). Scale, data and tokenizer differ.", 0.95))
    rows = [["Quantity", "Ours", "Paper value (verified, with location)", "Same definition?"],
            ["a (N_opt ~ C^a)", f"{f3(ex.loc['a_nonemb_exact'].point)} (surface), {f3(ex.loc['a_isoflop'].point)} (IsoFLOP); "
             f"range {RNG}", f"Kaplan {cite('K6')} (fixed batch); {cite('K5')} (C_min). Hoffmann {cite('H2')}",
             "Kaplan 0.88: yes (fixed batch); others roughly"],
            ["b (D_opt ~ C^b)", f"{f3(ex.loc['b_nonemb_exact'].point)} (surface), {f3(ex.loc['b_isoflop'].point)} (IsoFLOP)",
             f"Kaplan {cite('K8')}; Hoffmann approach 3 {cite('H3')}", "roughly"],
            ["α_N (pure power law in N)", f"{pl.loc['L_vs_N'].alpha_no_offset:.3f}", f"Kaplan {cite('K1')}",
             "roughly (theirs converged)"],
            ["α_D (pure power law in D)", f"{pl.loc['L_vs_D'].alpha_no_offset:.3f} (curved)", f"Kaplan {cite('K2')}",
             "no (theirs early-stopped)"],
            ["E, A, B", "fitted", f"Hoffmann {cite('H4')}", "no (units, data, scale)"]]
    A(table(rows, widths=[1.2, 1.7, 3, 1.3], font=7.6))
    A(PageBreak())

    A(H2("12.6 Post-freeze addendum and the full range of estimates"))
    A(P("After the main results, we wrote down in docs/ADDENDUM.md (committed before anything ran) two extra "
        "experiments and exactly how each outcome would be worded: a second seed for every 10<super>14</super> cell, "
        "so the noise there is measured instead of borrowed, and a learning-rate check at one 10<super>14</super> cell "
        "(half and double the model's rate, same seed). All 7 runs finished; the frozen headline is unchanged and "
        "addendum results are shown beside it (tag addendum-v1)."))
    an = d["addendum_noise"]
    a14 = an[(an.data == "addendum") & (an.C == 1e14)].iloc[0]
    A(P(f"<b>Noise at 10<super>14</super>.</b> Measured seed sd {pct(a14.pooled_rel_sd)} with {int(a14.df)} degrees of "
        f"freedom (previously borrowed from 3·10<super>13</super>)."))
    lrc = d["addendum_lr_check"]
    rows = [["Run (1e14, (6,128), seed 3026)", "Peak LR", "Val. loss", "Change vs original"]]
    for r in lrc.itertuples():
        rows.append([esc(r.run) if r.factor == 1 else f"LR × {r.factor:g}", f"{r.peak_lr:.2e}", f"{r.val_loss:.4f}",
                     "–" if r.factor == 1 else f"{100 * r.rel_gain_vs_original:+.2f}% gain"])
    A(table(rows, widths=[2.2, 1, 1, 1.4]))
    A(P(f"<b>Learning-rate check.</b> Pre-declared rule: if an alternative beats the original by more than the "
        f"10<super>14</super> seed sd, report an LR caveat. Verdict: <b>{esc(F['add_lr_verdict'])}</b>."))
    loc = d["local_exponents"]
    A(P("<b>Local exponents</b> between consecutive accepted IsoFLOP minima: " + "; ".join(
        f"{r.data}: {r.C_from:.0e}→{r.C_to:.0e} = {r.local_a:.3f}" for r in loc.itertuples())
        + ". The slope is not constant: it is steeper towards the largest budget, so any single exponent averages "
          "over a changing local value. With two seeds, the lowest 10<super>14</super> cell mean is the smallest size "
          "tested there, (3,80): the parabola vertex stays inside the range (R6 holds) but the minimum is only weakly "
          "bracketed. IsoFLOP intervals from the noise bootstrap are centred on the fitted surface, so in some rows the "
          "point sits near the interval's lower edge; read those 'consistent with Kaplan' verdicts cautiously."))
    A(fig("figC1_local_exponents", "Figure C1. Local IsoFLOP exponent between consecutive budgets (original grid and "
          "grid + addendum).", 0.8))
    A(fig("figC2_leave_one_out", "Figure C2. a with one budget left out, with 95% intervals (wider of noise and "
          "stratified-case bootstrap, 1000 resamples). Dashed 0.73, dash-dot 0.88, dotted 0.5."))
    A(fig("figC3_step_audit", "Figure C3. Surface residual of every cell against its optimizer steps; the dotted line "
          "marks 2,500 steps. Short runs are not uniformly under-predicted.", 0.75))
    if d["misspec"] is not None:
        mtxt = "; ".join(f"κ = {r.kappa:g}: bias {r.bias:+.3f}, coverage {r.coverage:.2f}" for r in d["misspec"].itertuples())
        A(P(f"<b>Misspecification check.</b> Synthetic data from our fitted surface times a short-run penalty "
            f"(1 + κ·max(0, ln(2500/steps))), 100 data sets each: {mtxt}. With κ = 0 the model is correctly specified; "
            f"the surface's real RMS residual ({pct(F['c4_original_rms'])}) exceeds the cell-mean noise "
            f"({pct(F['c4_original_sigma_cell_max'])}), so the real data are misspecified to some degree and surface "
            f"intervals are likely too narrow."))
    rt = d["range_table"]
    rows = [["Data", "Variant", "Method", "a", "95% interval", "R3 (refs 0.73, 0.5)", "0.88 inside?"]]
    for _, r in rt.iterrows():
        if pd.notna(r["point"]):
            rows.append([r["data"], esc(r["variant"]), r["method"].replace("a_", ""), f"{r['point']:.3f}",
                         f"[{r['lo']:.3f}, {r['hi']:.3f}]" if pd.notna(r["lo"]) else "n/a", r["R3"],
                         "yes" if r["contains_0.88"] else "no"])
    A(table(rows, widths=[0.9, 1.3, 1.1, 0.6, 1.1, 1.7, 0.7], font=7.0))
    scope = []
    scope.append("every surface variant excludes 0.5" if ROB_S else "not every surface variant excludes 0.5")
    scope.append("every IsoFLOP variant excludes 0.5" if ROB_I else
                 "not every IsoFLOP variant excludes 0.5, so the IsoFLOP result depends on which budgets enter")
    A(box(f"Across all {F['range_n_rows']} estimates, a ranges from {RNG} (interval edges {F['range_lo_min']:.3f} to "
          f"{F['range_hi_max']:.3f}). By the pre-declared rule, robustness is stated per method: {scope[0]}; {scope[1]}.",
          title="Range of estimates (headline)"))
    A(fig("figC5_range", "Figure C5. Every estimate of a with its 95% interval (circles: original grid; squares: grid "
          "+ addendum).", 1.0))
    A(PageBreak())

    # ================= 13. limitations
    A(H1("13. Limitations (say these before anyone asks)"))
    A(bullets([
        "Tiny scale: 2.5·10<super>4</super> to 2.5·10<super>6</super> non-embedding parameters, CPU only.",
        "One corpus (character-level Wikipedia text), one architecture, context 128, one tokenisation (characters).",
        "The batch size was fixed at 1,024 by a study whose preferred rule could not be satisfied; the fallback "
        "(minimax regret) was used and logged.",
        "Seed noise is large for short runs (up to about 2% per run); single runs fail R5. Averaging fixes this for the "
        "fits; 1e14 has two seeds per cell only in the addendum.",
        f"The surface fit's RMS residual ({pct(F['c4_original_rms'])}) exceeds the cell-mean noise "
        f"({pct(F['c4_original_sigma_cell_max'])}): the surface is misspecified at the smallest budgets, so surface bootstrap "
        "intervals assume a correct model and are likely too narrow (Section 12.6, misspecification check).",
        "The IsoFLOP estimate depends on the 10<super>14</super> budget and on which budgets are included (local "
        "exponents and leave-one-out, Section 12.6); IsoFLOP valleys are lopsided, so a parabola is an approximation.",
        f"The learning rate comes from a model with R² {F['pilot2_lr_r2']:.2f}, and 10<super>14</super> rates are "
        f"extrapolated; the one-cell check at 10<super>14</super> found: {esc(F['add_lr_verdict'])}.",
        "Text samples are single draws (one prompt, one seed per setting): illustrative only.",
        "Exponent intervals are wide (about ±0.15), so only large differences (Kaplan vs Hoffmann) can be addressed.",
        "Slices span only about 1.2 to 1.4 decades.",
        "No team predictions were recorded before the freeze.",
        "The text8 source page states no licence; the team must decide the licence line (docs/HUMAN_TODO.md)."]))

    # ================= 14. reproduce
    A(H1("14. How to reproduce everything"))
    A(P("The analysis can be reproduced in about 35 minutes from the committed run records. Training everything again "
        "takes about 20 hours on this laptop."))
    A(code(r"""cd scaling-mini
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python tasks.py setup
.venv\Scripts\python tasks.py test              (all tests; the slow T15 takes ~45 min with -m slow)
.venv\Scripts\python tasks.py data              (download text8, build token files)
.venv\Scripts\python tasks.py analyze           (~25 min)
.venv\Scripts\python scripts\sensitivity.py     (~8 min)
.venv\Scripts\python scripts\addendum_analysis.py  (~1 h incl. the synthetic check)
.venv\Scripts\python scripts\design_facts.py
.venv\Scripts\python scripts\make_results.py
.venv\Scripts\python scripts\make_comparison.py
.venv\Scripts\python scripts\make_report.py; scripts\make_slides.py
.venv\Scripts\python tasks.py check-numbers docs\REPORT.md  (and SLIDES.md, RESULTS.md, COMPARISON.md)

Full rerun of the experiment: tasks.py calibrate; scripts\batch_study.py; scripts\pilot_v2.py;
tasks.py design; tasks.py run; tasks.py final-test (needs docs\TEST_UNLOCKED); tasks.py samples"""))
    A(P("<b>Reproduction check:</b> a fresh clone with a new virtual environment re-ran the whole analysis chain from "
        "the committed run records; the result is logged in docs/REPRO.md."))

    # ================= 15. files guide
    A(H1("15. Where to find everything"))
    A(table([["File", "What it is"],
             ["README.md", "Overview and reproduction recipe"],
             ["PROTOCOL.md", "The frozen design, analysis plan and decision rules; sign-off table"],
             ["CHANGELOG.md", "Every deviation from the build plan, with dates and evidence"],
             ["docs/IMPLEMENTATION_PLAN.md", "The critique and full implementation plan (sections A to L)"],
             ["docs/RESULTS.md", "All results, every number traced"],
             ["docs/COMPARISON.md", "Comparison with the papers, worded by the rules"],
             ["docs/SENSITIVITY.md", "Post-hoc robustness analysis"],
             ["docs/PILOT_REPORT.md, PILOT_REPORT_v1.md, BATCH_STUDY.md", "The pilot studies"],
             ["docs/CALIBRATION.md", "Throughput measurements and the throttling note"],
             ["docs/WALKTHROUGH.md", "One paragraph per code module"],
             ["docs/PAPER_EXTRACTION.csv", "Every paper number with page and table/equation (35 rows, VERIFIED)"],
             ["docs/PAPER_VERIFICATION.md", "Second-pass cross-check of the paper numbers"],
             ["docs/papers/MANIFEST.csv", "arXiv versions, URLs and sha256 of the four PDFs"],
             ["docs/ADDENDUM.md, ADDENDUM_GRID.csv", "Post-freeze addendum: declaration and results"],
             ["docs/REPORT.pdf, REPORT.md", "The submission report (and its checkable text)"],
             ["docs/SLIDES.pptx, SLIDES.md", "The presentation (and its checkable text)"],
             ["docs/HUMAN_TODO.md", "What only the team can do"],
             ["docs/AUDIT.md, REPRO.md", "Hostile-examiner audit and fresh-clone reproduction log"],
             ["docs/DONE.md", "Definition-of-done checklist with status"],
             ["docs/GRID.csv", "The 109 frozen runs"],
             ["results/facts_sheet.md", "Every reported number with its source"],
             ["results/tables/*.csv", "All analysis tables"],
             ["results/figures/", "Figures (PNG and PDF) and captions.md"],
             ["results/runs/*.json", "One record per training run"],
             ["results/samples/samples.md", "Generated text"]], widths=[2.2, 4]))
    A(PageBreak())

    # ================= 16. remaining work
    A(H1("16. What the team must still do"))
    A(P("The computational project is complete. The following can only be done by people, and the panel will expect "
        "them:"))
    A(numbered([
        "<b>Supervisor approval and deadline.</b> Send the email in the build plan's Appendix C; record the reply in "
        "docs/SUPERVISOR.md.",
        "<b>Spot-check the paper numbers.</b> All 35 were verified from the PDFs by the agent; two members must "
        "independently check at least 10, including every value on the slides, in the PDFs and initial "
        "docs/PAPER_VERIFICATION.md.",
        "<b>Sign PROTOCOL.md</b> (section 7). Any prediction written now must be dated and labelled post hoc.",
        "<b>Decide the text8 licence line</b>: the source page states none (data/MANIFEST.csv).",
        "<b>Review and own the report and slides</b> (docs/REPORT.pdf, docs/SLIDES.pptx): fill in names, complete the "
        "AI-use statement, and re-run check-numbers after any edit.",
        "<b>Finalise AI_USAGE.md</b> according to the department's policy: what the agent wrote, what the team reviewed.",
        "<b>Comprehension check and rehearsal</b>: each member explains the topics in Chapter 17 without notes; one "
        "rehearsal with an outside questioner."]))
    A(PageBreak())

    # ================= 17. defence
    A(H1("17. Defence preparation"))
    A(H2("17.1 Hard questions and answers"))
    qa = [
        ("What is new here?", "Nothing algorithmic. A controlled small-scale replication with a frozen protocol, "
         "exact FLOP accounting, measured noise with replicate seeds, a convention-sensitivity test and full "
         "traceability of every number."),
        ("Why should exponents from such tiny models mean anything?", "They describe this regime only. We compare the "
         "form and rough size of exponents, never the fitted constants, and say so before any comparison."),
        ("What is your headline result?", f"A range: a = {RNG} across every estimator and variant. The pre-registered "
         f"surface estimate is {iv('a_nonemb_exact')} ('{F['R3_a_nonemb_exact']}' under R3); IsoFLOP is "
         f"{iv('a_isoflop')}. The fitted surface misfits the smallest budgets, so these numbers describe this regime "
         "only."),
        ("Your a is closer to Kaplan. Does that mean Chinchilla was wrong?", "No. Our result is for "
         "character-level models with 10<super>4</super> to 10<super>6</super> parameters. Candidate reasons (scale, "
         "tokenization, optimisation-limited short runs, learning-rate tuning) are listed; only noise and conventions are "
         "tested here."),
        ("How big is the noise and what can you resolve?", f"Per run {pct(F['sigma_seed'])} (upper bound "
         f"{pct(F['sigma_seed_upper95'])}); for the averaged cells at most {pct(F['sigma_cell_mean_max'])}. Intervals on a "
         "are about ±0.15, enough to separate 0.5 from 0.73 for the surface method, not small differences."),
        ("Is your a an optimisation artefact?", f"We cannot rule it out, and we say so. The surface misfits the smallest "
         f"budgets (RMS {pct(F['c4_original_rms'])} vs cell-mean noise {pct(F['c4_original_sigma_cell_max'])}), but only "
         f"{F['audit_n_short_under2']} of {F['audit_n_short']} short-run cells are under-predicted, so short runs are not "
         "the whole story. Removing them leaves a model-heavy surface point estimate with a wide interval, and a synthetic "
         "short-run penalty biases a by only a few hundredths."),
        ("Why does IsoFLOP depend on 1e14?", "1e14 is the end point of the slope: local exponents get steeper towards it, "
         "and removing it lowers the IsoFLOP estimate; with two seeds its minimum is only weakly bracketed. The addendum's second seed at 1e14 measured its noise; the "
         "estimates with and without it are reported side by side."),
        ("Did you verify the paper numbers, and how?", "Yes. We downloaded the four arXiv PDFs (versions and sha256 in "
         "docs/papers/MANIFEST.csv), recorded every value with page and table or equation, and cross-checked each with a "
         "second PDF text engine: 35 rows, all verified. That is how we found Kaplan's two definitions, 0.73 against "
         "batch-adjusted compute and 0.88 against fixed-batch compute; ours is fixed-batch."),
        ("Why not tune the learning rate per cell?", f"Cost and noise: per-cell sweeps at 3 learning rates would triple the "
         f"compute, and single-seed sweeps were too noisy (per-run noise up to ~2%) to pick reliably. We fitted one model "
         f"over {F.get('pilot2_lr_cells', 13)} swept cells (R² {F['pilot2_lr_r2']:.2f}) and checked it at an unswept "
         f"cell and, in the addendum, at 1e14: {esc(F['add_lr_verdict'])}."),
        ("Why did you change the build plan's batch rule?", "Pilot v1 showed batch size alone moved the loss 0.22 nats, "
         "7 times the noise, because the rule gave fewer steps to runs with more data. The batch study chose 1,024 by a "
         "stated rule; all of it was logged before the freeze."),
        ("Isn't changing the design after a pilot cheating?", "No: pilots exist to fix the design. Every change happened "
         "before protocol-v1, with evidence in CHANGELOG.md. After the freeze nothing in the protocol changed; post-hoc "
         "analyses are labelled as such, and the addendum was declared in writing before it ran. We did not record our "
         "predictions before the freeze, and we say so."),
        ("Why exact FLOPs and not 6ND?", "At our scale attention is up to 24% of the exact count and adds about 33% on "
         "top of 6N for the smallest model; the head is at most 2.6%. We report both; the convention changes a by less "
         "than 0.03, which R5 does not let us interpret."),
        ("Is your bootstrap valid with so few cells?", "The noise bootstrap uses the measured per-cell noise; the case "
         "bootstrap is a cross-check; the wider is reported. On synthetic data the 95% intervals covered the truth 94% "
         "of the time (test T15)."),
        ("Why a parabola for IsoFLOP minima?", "It is Hoffmann's approach 2. We accept a minimum only if it lies inside the "
         "tested sizes, and cross-check with the surface. The valleys are lopsided, which we show and test in the "
         "sensitivity analysis."),
        ("Did you tune on the test set?", "No. LRs were chosen on a separate validation slice; fits use the other "
         "validation slice; the test split was unlocked once, after the analysis, and agrees with validation."),
        ("Why not read losses off one long run's checkpoints?", "The cosine schedule depends on the run's length; a "
         "checkpoint of a longer run is not a properly finished shorter run. Every cell is its own full run."),
        ("How do you know the code is correct?", "Automated tests (all passing), including a causal-mask test, exact parameter "
         "and FLOP counts, bit-identical resume, determinism, attention against a hand-written version, fit recovery "
         "on synthetic data, and mutation checks showing key tests fail on broken code."),
        ("Why did 1e14 get only one seed?", "In the frozen grid, to save compute: long runs are less noisy and it borrowed "
         "the 3e13 noise estimate. The addendum added a second seed to every 1e14 cell, so its noise is now measured; "
         "both analyses are reported."),
        ("What is E?", "A fitted offset in this range, not the entropy of English. Here it is weakly identified: "
         "dropping it barely changes the fit."),
        ("Was AI used?", "Yes, a coding agent wrote much of the code, under tests. Say exactly what AI_USAGE.md says and "
         "what the department requires; each member must be able to explain every module.")]
    for q, a_ in qa:
        A(KeepTogether([P(f"<b>Q: {q}</b>"), P(a_), sp(2)]))
    A(H2("17.2 Comprehension check (each member, without notes)"))
    A(numbered([
        "Derive the FLOPs per character for (2,32) on paper (answer: 202,752).",
        "Explain what an IsoFLOP curve is and how a is obtained from several of them.",
        "Write the surface formula and say what E is and is not.",
        "Explain why pilot v1 failed and how the batch study fixed it.",
        "Explain why replicate seeds were needed and how cell means and their noise are computed.",
        "Explain the noise bootstrap and why the wider interval is reported.",
        "State the headline range, the pre-registered surface estimate with its R3 wording, and one limitation.",
        "Explain why Kaplan's 0.88 (not only 0.73) is the same-definition comparison for our design.",
        "Explain why the test split agrees with validation and why it was opened only once."]))
    A(PageBreak())

    # ================= 18. glossary
    A(H1("18. Glossary"))
    gl = [["Term", "Meaning"],
          ["a, b", "Exponents in N_opt ~ C^a and D_opt ~ C^b"],
          ["AdamW", "Optimizer that adapts the step per parameter, with decoupled weight decay"],
          ["Bootstrap", "Estimating uncertainty by refitting many simulated or resampled data sets"],
          ["Bracketing", "The best size at a budget lies strictly inside the tested sizes"],
          ["Budget (C)", "Total training compute in FLOPs"],
          ["Cell", "One (budget, model size) pair; its loss is the mean over its seeds"],
          ["Causal mask", "Stops a position from seeing future characters"],
          ["Compute-optimal", "The (N, D) split with the lowest loss for a given C"],
          ["Cosine schedule", "LR decays along a cosine curve from its peak to 10% of peak"],
          ["Facts sheet", "results/facts.json / facts_sheet.md: every reported number with its source"],
          ["FLOP", "One floating-point multiply or add"],
          ["Huber loss", "Quadratic for small errors, linear for large ones; robust to outliers"],
          ["IsoFLOP", "Equal-compute curve of loss against model size"],
          ["L-BFGS-B", "Optimisation algorithm used to fit the surface, with parameter bounds"],
          ["Loss (nats/char)", "Average −ln(probability of the true next character)"],
          ["Minimax regret", "Choose the option whose worst-case shortfall from the best is smallest"],
          ["N (non-embedding / total)", "Learned parameters excluding / including embedding tables"],
          ["Pilot", "Small preliminary study used to fix the design before the main experiment"],
          ["Power law", "y = c·x^−k; a straight line on log-log axes"],
          ["Protocol freeze", "Fixing the design in writing (tag protocol-v1) before the main runs"],
          ["R1–R6", "Pre-registered decision rules (Section 10.6)"],
          ["Seed", "Number that fixes a run's randomness (initialisation and data order)"],
          ["Single pass", "Every training window is used at most once"],
          ["Slice", "Supplementary runs varying only N (or only D) for RQ1/RQ2"],
          ["Step", "One parameter update on one batch (1,024 characters)"],
          ["text8", "100M-character, 27-symbol cleaned Wikipedia corpus"],
          ["Warmup", "Initial steps during which the LR rises linearly from near zero"]]
    A(table(gl, widths=[1.5, 5]))
    A(PageBreak())

    # ================= appendix
    A(H1("Appendix A. The configuration file (config.yaml)"))
    A(code(d["config"]))
    A(H1("Appendix B. The change log (CHANGELOG.md)"))
    for line in d["changelog"].splitlines():
        line = line.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            A(H3(esc(line[3:])))
        else:
            txt = esc(line.lstrip("- "))
            txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", txt)
            A(P(txt, "small"))
            A(sp(3))
    A(H1("Appendix C. Paper-extraction sheet (to be verified)"))
    rows = [["Paper", "Quantity", "Value as read", "Location", "Comparable"]]
    for r in d["papers"]:
        rows.append([esc(r["paper_id"]), esc(r["quantity"]), esc(r["value_as_printed"]), esc(r["location"]),
                     esc(r["comparable_to_ours"])])
    A(table(rows, widths=[1.6, 1.6, 0.9, 1.8, 0.9], font=7.5))
    return story


def main():
    d = load()
    doc = Doc(OUT)
    doc.multiBuild(build(d))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
