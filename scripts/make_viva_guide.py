"""Build docs/VIVA_GUIDE.pdf: the project explained from scratch for a team member preparing for the viva.

Ground truth is the four project PDFs (FINAL_REPORT, REPORT, PROJECT_BRIEF, Project_Walkthrough) and the repository.
Every number in the guide is either read from the repository's result files (results/facts.json,
results/tables/*.csv, docs/GRID.csv, config.yaml) or recomputed here with the arithmetic shown. Each recomputation is
compared with the value printed in the documents; the comparison table is printed in the last section, and the
build fails if any check fails.

    python scripts/make_viva_guide.py
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, ListFlowable,  # noqa: E402
                                ListItem, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402
from scipy.stats import chi2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "VIVA_GUIDE.pdf"
TAB = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"

# ------------------------------------------------------------------ fonts, colours, styles
FD = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Serif", str(FD / "cambria.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Serif-B", str(FD / "cambriab.ttf")))
pdfmetrics.registerFont(TTFont("Serif-I", str(FD / "cambriai.ttf")))
pdfmetrics.registerFont(TTFont("Serif-BI", str(FD / "cambriaz.ttf")))
pdfmetrics.registerFont(TTFont("Sans", str(FD / "calibri.ttf")))
pdfmetrics.registerFont(TTFont("Sans-B", str(FD / "calibrib.ttf")))
pdfmetrics.registerFont(TTFont("Sans-I", str(FD / "calibrii.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FD / "consola.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-B")

INK = colors.HexColor("#1f2a33")
ACC = colors.HexColor("#0e5e6f")
PALE = colors.HexColor("#e9f2f3")
WORK = colors.HexColor("#fbf6ea")
WARN = colors.HexColor("#fbecea")
RULE = colors.HexColor("#c4d2d6")
GREY = colors.HexColor("#5b6670")
HX = {"ink": "#1f2a33", "acc": "#0e5e6f", "kap": "#b0413e", "hof": "#2e6fa7", "amb": "#c77d18", "grey": "#8a949c",
      "pale": "#e9f2f3", "light": "#f3f5f6"}

S = {
    "title": ParagraphStyle("title", fontName="Sans-B", fontSize=27, leading=32, textColor=ACC),
    "subtitle": ParagraphStyle("subtitle", fontName="Serif", fontSize=13, leading=18, textColor=INK),
    "h1": ParagraphStyle("h1", fontName="Sans-B", fontSize=17, leading=21, textColor=ACC, spaceBefore=4,
                         spaceAfter=5, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=12.2, leading=15.5, textColor=INK, spaceBefore=9,
                         spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", fontName="Serif", fontSize=10, leading=14.2, textColor=INK, spaceAfter=5),
    "purpose": ParagraphStyle("purpose", fontName="Serif-I", fontSize=9.8, leading=13.2, textColor=GREY,
                              spaceAfter=7),
    "eq": ParagraphStyle("eq", fontName="Serif", fontSize=10.5, leading=15, textColor=INK, alignment=TA_CENTER,
                         spaceBefore=2, spaceAfter=6),
    "box": ParagraphStyle("box", fontName="Serif", fontSize=9.5, leading=13.4, textColor=INK, spaceAfter=2),
    "boxh": ParagraphStyle("boxh", fontName="Sans-B", fontSize=9.6, leading=12.5, textColor=ACC, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=8.4, leading=10.6, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Sans-B", fontSize=8.6, leading=10.6, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Sans-I", fontSize=8.8, leading=11.2, textColor=GREY, spaceBefore=2,
                          spaceAfter=9),
    "toc1": ParagraphStyle("toc1", fontName="Sans-B", fontSize=10.5, leading=14.5),
    "toc2": ParagraphStyle("toc2", fontName="Sans", fontSize=9.4, leading=12, leftIndent=16),
    "small": ParagraphStyle("small", fontName="Serif", fontSize=8.6, leading=11, textColor=INK),
    "h2x": ParagraphStyle("h2x", fontName="Sans-B", fontSize=12.2, leading=15.5, textColor=INK, spaceBefore=9,
                          spaceAfter=3, keepWithNext=1),
    "q": ParagraphStyle("q", fontName="Sans-B", fontSize=10, leading=13, textColor=ACC, spaceBefore=5, spaceAfter=1,
                        keepWithNext=1),
}
WIDTH = A4[0] - 4.2 * cm - 12

C = '<font name="Sans-B" size="7.6" color="#1e7b34">[Confirmed]</font>'
I = '<font name="Sans-B" size="7.6" color="#b35c00">[Inference]</font>'  # noqa: E741
U = '<font name="Sans-B" size="7.6" color="#6b6b6b">[Unknown]</font>'


def src(s: str) -> str:
    return f'<font name="Sans" size="8" color="#5b6670">({s})</font>'


def code(s: str) -> str:
    return f'<font name="Mono" size="8.6">{s}</font>'


# ------------------------------------------------------------------ data and arithmetic checks
CHECKS: list[tuple[str, str, str, bool]] = []


def check(what: str, ours, doc, tol=0.0005, fmt="{}"):
    """Record a recomputation against the value printed in the documents or stored in the repository."""
    ok = (ours == doc) if isinstance(doc, (str, bool)) else abs(float(ours) - float(doc)) <= tol * max(1.0, abs(float(doc)))
    show = (lambda v: ("yes" if v else "no") if isinstance(v, bool) else fmt.format(v))
    CHECKS.append((what.replace("e+", "e"), show(ours), show(doc), ok))
    return ours


def load():
    F = {k: v["value"] for k, v in json.loads((ROOT / "results" / "facts.json").read_text(encoding="utf-8"))["facts"].items()}
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    T = {n: pd.read_csv(TAB / f"{n}.csv") for n in ("grid_cells", "exponents", "range_table", "isoflop_vertices",
                                                    "frontier", "runs", "misspec", "convention_deltas")}
    grid = pd.read_csv(ROOT / "docs" / "GRID.csv")
    return F, cfg, T, grid


def nparams(L, d, V=27, ctx=128):
    nonemb = L * (12 * d * d + 2 * d) + d
    emb = (V + ctx) * d
    return nonemb, emb, nonemb + emb


def fpt(L, d, V=27, ctx=128):
    n = nparams(L, d, V, ctx)[0]
    return 3 * (2 * n + 2 * L * ctx * d + 2 * V * d)


def g(x, nd=3):
    return f"{x:.{nd}f}"


def pc(x, nd=2):
    return f"{100 * x:.{nd}f}%"


def sg(x, nd=3):
    """Number with a typographic minus sign."""
    return f"{x:.{nd}f}".replace("-", "\u2212")


def sci(x, nd=2):
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.{nd}f}·10<super>{e}</super>"


def cn(x):
    return f"{int(round(x)):,}"


def E(x):
    m, e = f"{x:.0e}".split("e")
    e = int(e)
    return f"10<super>{e}</super>" if m == "1" else f"{m}·10<super>{e}</super>"


# ------------------------------------------------------------------ flowable helpers
class _G(list):
    pass


def P(t, st="p"):
    return Paragraph(t, S[st])


def H1(num, title, purpose):
    return _G([CondPageBreak(9 * cm), Paragraph(f"{num}. {title}", S["h1"]), Paragraph(purpose, S["purpose"])])


def H2(t):
    return Paragraph(t, S["h2"])


def EQ(t):
    return Paragraph(t, S["eq"])


def bullets(items, st="p"):
    return ListFlowable([ListItem(Paragraph(t, S[st]), leftIndent=12, value="•") for t in items],
                        bulletType="bullet", leftIndent=13, bulletFontName="Serif", bulletFontSize=9)


def box(items, title=None, color=WORK, keep=True):
    inner = [Paragraph(title, S["boxh"])] if title else []
    for it in ([items] if isinstance(items, str) else items):
        inner.append(Paragraph(it, S["box"]) if isinstance(it, str) else it)
    t = Table([[inner]], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), color), ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return KeepTogether([t, Spacer(1, 7)]) if keep else _G([t, Spacer(1, 7)])


def table(rows, widths=None, font=8.4, header=True, align_right=()):
    cs = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font * 1.27)
    cr = ParagraphStyle("cr", parent=cs, alignment=2)
    hs = ParagraphStyle("h", parent=S["cellh"], fontSize=font, leading=font * 1.27)
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), hs if header and i == 0 else (cr if j in align_right else cs))
                     for j, c in enumerate(r)])
    ws = widths or [1] * len(rows[0])
    ws = [w * WIDTH / sum(ws) for w in ws]
    t = Table(data, colWidths=ws, repeatRows=1 if header else 0)
    st = [("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
          ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), ACC))
    t.setStyle(TableStyle(st))
    return KeepTogether([t, Spacer(1, 7)]) if len(rows) <= 26 else _G([t, Spacer(1, 7)])


def figure(path, caption, frac=1.0):
    iw, ih = ImageReader(str(path)).getSize()
    w = WIDTH * frac
    return KeepTogether([Image(str(path), width=w, height=w * ih / iw), Paragraph(caption, S["cap"])])


def sp(h=5):
    return Spacer(1, h)


# ------------------------------------------------------------------ diagrams
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.edgecolor": "#55606a",
                     "axes.labelcolor": HX["ink"], "xtick.color": "#3c464f", "ytick.color": "#3c464f",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
                     "mathtext.fontset": "cm"})


def _box(ax, x, y, w, h, title, sub, fc, ec=HX["acc"], tc=HX["acc"]):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=10.5, weight="bold", color=tc)
    ax.text(x + w / 2, y + h * 0.33, sub, ha="center", va="center", fontsize=8.8, color=HX["ink"], linespacing=1.15)


def _arrow(ax, a, b, color=HX["acc"], style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.1,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_pipeline(p, F):
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, gap = 0.17, 0.27, 0.0375
    nl = "\n"
    top = [("text8", f"{F['design_corpus_chars'] / 1e6:.0f}M characters,{nl}27 symbols"),
           ("Splits", f"90M / 5M / 5M,{nl}contiguous"), ("8 model sizes", f"N = L(12d² + 2d){nl}+ d"),
           ("Exact FLOPs", f"f = 3(2N + 2Lnd{nl}+ 2Vd)"),
           ("Grid", f"{F['design_cells']} cells,{nl}{F['design_grid_runs']} runs")]
    bot = [("Train", f"AdamW,{nl}single pass"), ("Cell means", f"geometric mean{nl}of seeds"),
           ("Fit a", f"IsoFLOP and{nl}surface"), ("Bootstraps", f"noise and case,{nl}95% intervals"),
           ("Rules R1–R6", f"verdicts and{nl}the range")]
    ys = (0.6, 0.1)
    for i, (t, s) in enumerate(top):
        x = 0.02 + i * (w + gap)
        _box(ax, x, ys[0], w, h, t, s, HX["pale"])
        if i < 4:
            _arrow(ax, (x + w, ys[0] + h / 2), (x + w + gap, ys[0] + h / 2))
    for i, (t, s) in enumerate(bot):
        x = 0.02 + (4 - i) * (w + gap)
        _box(ax, x, ys[1], w, h, t, s, "#fbf6ea" if i < 2 else HX["pale"])
        if i < 4:
            _arrow(ax, (x, ys[1] + h / 2), (x - gap, ys[1] + h / 2))
    xr = 0.02 + 4 * (w + gap) + w / 2
    _arrow(ax, (xr, ys[0]), (xr, ys[1] + h))
    ax.plot([0.012, 0.012 + 4 * (w + gap) + w + 0.016], [0.935, 0.935], color=HX["grey"], lw=0.8, ls="--")
    ax.text(0.012, 0.965, "design phase: written, tested and frozen (tag protocol-v1) before the grid was trained",
            fontsize=8.6, color=HX["grey"], style="italic")
    ax.text(0.012, 0.035, "experiment and analysis phases: bottom row runs right to left", fontsize=8.6,
            color=HX["grey"], style="italic")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def fig_block(p):
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    cx, w, h = 0.40, 0.52, 0.068
    rows = [(0.93, "128 characters (indices 0–26)", "", "#ffffff"),
            (0.82, "token embedding + position embedding", "(27 + 128) × d parameters", "#fbf6ea"),
            (0.68, "LayerNorm", "d weights", HX["pale"]),
            (0.585, "causal self-attention", "Q, K, V, output: 4d²; heads of size 16", HX["pale"]),
            (0.455, "LayerNorm", "d weights", HX["pale"]),
            (0.36, "MLP  d → 4d → d, GELU", "8d²", HX["pale"]),
            (0.215, "final LayerNorm", "d weights", "#fbf6ea"),
            (0.11, "output = token embedding, reused", "27 scores per position (tied: 0 new weights)", "#fbf6ea"),
            (0.0, "softmax → −ln p(next char) = loss", "", "#ffffff")]
    for y, t, s, fc in rows:
        ax.add_patch(FancyBboxPatch((cx - w / 2, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    fc=fc, ec=HX["acc"], lw=1))
        ax.text(cx, y + h * (0.62 if s else 0.5), t, ha="center", va="center", fontsize=9.6, weight="bold",
                color=HX["ink"])
        if s:
            ax.text(cx, y + h * 0.24, s, ha="center", va="center", fontsize=8, color="#3c464f")
    for a, b in zip(rows[:-1], rows[1:]):
        ax.add_patch(FancyArrowPatch((cx, a[0]), (cx, b[0] + h), arrowstyle="-|>", mutation_scale=9,
                                     color=HX["acc"], lw=1))
    # residual paths
    for y0, y1, lab in ((0.775, 0.665, "+"), (0.55, 0.44, "+")):
        xs = cx + w / 2 + 0.035
        ax.plot([cx + w / 2, xs, xs], [y0 + 0.02, y0 + 0.02, y1 - 0.105], color=HX["amb"], lw=1.2)
        ax.add_patch(FancyArrowPatch((xs, y1 - 0.105), (cx + w / 2, y1 - 0.105), arrowstyle="-|>", mutation_scale=9,
                                     color=HX["amb"], lw=1.2))
        ax.text(xs + 0.012, y1 - 0.05, "residual\nx + sublayer(LN(x))", fontsize=8.6, color=HX["amb"], va="center")
    ax.add_patch(FancyBboxPatch((cx - w / 2 - 0.035, 0.345), w + 0.07, 0.425, boxstyle="round,pad=0.004",
                                fc="none", ec=HX["grey"], lw=1, ls="--"))
    ax.text(cx - w / 2 - 0.05, 0.56, "one block,\nrepeated L times\n\n12d² + 2d\nparameters", ha="right",
            va="center", fontsize=8.8, color=HX["ink"])
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def fig_grid(p, cells, budgets, sizes, seeds):
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_ylim(-0.6, len(budgets) - 0.4)
    ax.invert_yaxis()
    shade = {6: "#0e5e6f", 4: "#3f8794", 2: "#7fb0b8", 1: "#bcd7db"}
    for i, C in enumerate(budgets):
        for j, (L, d) in enumerate(sizes):
            D = C / fpt(L, d)
            ok = 1e6 <= D <= 90e6
            fc = shade[seeds[C]] if ok else "#f1f2f3"
            ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fc=fc, ec="white", lw=1.5))
            tc = "white" if ok and seeds[C] >= 4 else HX["ink"]
            if ok:
                ax.text(j, i - 0.1, f"{D / 1e6:.1f}M", ha="center", va="center", fontsize=9.4, weight="bold", color=tc)
                ax.text(j, i + 0.2, f"{seeds[C]} seed{'s' if seeds[C] > 1 else ''}", ha="center", va="center",
                        fontsize=7.8, color=tc)
            else:
                ax.text(j, i - 0.1, f"{D / 1e6:.2f}M" if D < 1e6 else f"{D / 1e6:.0f}M", ha="center",
                        va="center", fontsize=8.4, color="#9aa3aa")
                ax.text(j, i + 0.2, "> 90M" if D > 90e6 else "< 1M", ha="center", va="center", fontsize=7.6,
                        color="#9aa3aa")
    ax.set_xticks(range(len(sizes)), [f"({L},{d})" for L, d in sizes])
    ax.set_yticks(range(len(budgets)), [f"{C:.0e}".replace("e+", "e") for C in budgets])
    ax.set_xlabel("model size (layers L, width d), smallest to largest")
    ax.set_ylabel("budget C (FLOPs)")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    j = sizes.index([3, 80])
    ax.annotate("added after the pilot", xy=(j, -0.45), xytext=(j + 0.9, -0.95), fontsize=8, color=HX["amb"],
                arrowprops=dict(arrowstyle="-", color=HX["amb"], lw=0.8), annotation_clip=False)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def parabola(N, L):
    c2, c1, c0 = np.polyfit(np.log(N), L, 2)
    return c0, c1, c2


def fig_valley(p, gc, iv, a_iso):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    t = gc[gc.C == 3e13].sort_values("N_nonemb")
    N, L = t.N_nonemb.to_numpy(float), t.val_loss_final.to_numpy(float)
    c0, c1, c2 = parabola(N, L)
    xs = np.linspace(np.log(N.min()) - 0.15, np.log(N.max()) + 0.15, 200)
    ax.plot(np.exp(xs), c0 + c1 * xs + c2 * xs ** 2, color=HX["acc"], lw=1.6, label="parabola in ln N")
    ax.scatter(N, L, s=30, color=HX["ink"], zorder=3, label="cell means, 3·10¹³ FLOPs")
    nv = math.exp(-c1 / (2 * c2))
    ax.axvline(nv, color=HX["amb"], lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_ylim(L.min() - 0.055, L.max() + 0.03)
    yb = L.min() - 0.045
    ax.text(nv * 1.06, yb, f"vertex N = {nv:,.0f}", color=HX["amb"], fontsize=9.5, va="bottom")
    ax.set_xlabel("non-embedding parameters N (log scale)")
    ax.set_ylabel("final validation loss (nats/char)")
    ax.text(N.min(), yb, "small model,\nlots of data", fontsize=9, color=HX["grey"], va="bottom")
    ax.text(N.max(), yb, "big model,\nlittle data", fontsize=9, color=HX["grey"], ha="right", va="bottom")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("one IsoFLOP valley", fontsize=10.5, color=HX["ink"], loc="left")
    ax = axs[1]
    v = iv[iv.interior].sort_values("C")
    ax.scatter(v.C, v.N_opt, s=36, color=HX["amb"], zorder=3, label="accepted vertices (R6)")
    k = np.polyfit(np.log(v.C), np.log(v.N_opt), 1)
    cs = np.geomspace(2.4e12, 1.25e14, 50)
    ax.plot(cs, np.exp(np.polyval(k, np.log(cs))), color=HX["acc"], lw=1.5, label=f"least-squares slope a = {a_iso:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("compute C (FLOPs)")
    ax.set_ylabel("N_opt")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("vertices against compute", fontsize=10.5, color=HX["ink"], loc="left")
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return c0, c1, c2, nv, t


def fig_pilot(p, F):
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    xs = [4096, 8192, 16384]
    ys = [F["pilot1_loss_tps4096"], F["pilot1_loss_tps8192"], F["pilot1_loss_tps16384"]]
    sd2 = 2 * F["pilot1_noise"] * F["pilot1_loss_tps8192"]
    ax.errorbar(xs, ys, yerr=[sd2] * 3, fmt="o", color=HX["kap"], ecolor="#d9a3a1", capsize=4, ms=6, lw=1.2)
    for x, y, lab in zip(xs, ys, ("S steps", "S/2 steps", "S/4 steps")):
        ax.text(x * 1.06, y, f"{y:.3f}  ({lab})", va="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, ["4,096", "8,192", "16,384"])
    ax.set_xlim(3000, 30000)
    ax.set_xlabel("characters per optimiser step (same model, same data)")
    ax.set_ylabel("validation loss")
    ax.text(3150, max(ys) - 0.01, "bars: ±2 seed sd", fontsize=8.4, color=HX["grey"], va="top")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def fig_r3(p, F):
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    rows = [("surface, original (headline)", F["a_nonemb_exact"], F["a_nonemb_exact_lo"], F["a_nonemb_exact_hi"],
             F["R3_a_nonemb_exact"]),
            ("IsoFLOP, original", F["a_isoflop"], F["a_isoflop_lo"], F["a_isoflop_hi"], F["R3_a_isoflop"]),
            ("IsoFLOP, grid + addendum", F["rt_addendum_all_cells_a_isoflop"], F["rt_addendum_all_cells_a_isoflop_lo"],
             F["rt_addendum_all_cells_a_isoflop_hi"], F["rt_addendum_all_cells_a_isoflop_R3"]),
            ("surface, runs ≥ 2,500 steps", F["rt_original_steps_ge_2500_a_surface"],
             F["rt_original_steps_ge_2500_a_surface_lo"], F["rt_original_steps_ge_2500_a_surface_hi"],
             F["rt_original_steps_ge_2500_a_surface_R3"])]
    for x, lab, col, ls in ((0.5, "0.5 Hoffmann", HX["hof"], "-"), (0.73, "0.73 Kaplan (R3)", HX["kap"], "-"),
                            (0.88, "0.88 Kaplan, fixed batch", HX["kap"], ":")):
        ax.axvline(x, color=col, lw=1.3, ls=ls)
        right = x > 0.8
        ax.text(x + (0.006 if right else -0.006), 1.02, lab, color=col, fontsize=9, ha="left" if right else "right",
                transform=ax.get_xaxis_transform())
    for i, (lab, pt, lo, hi, verdict) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=HX["acc"], lw=3, solid_capstyle="butt")
        ax.plot(pt, y, "o", color="white", mec=HX["acc"], mew=1.8, ms=7)
        ax.text(1.01, y, verdict, va="center", fontsize=9.5, color=HX["ink"], style="italic",
                transform=ax.get_yaxis_transform())
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([len(rows) - 1 - i for i in range(len(rows))], [r[0] for r in rows], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("allocation exponent a (bar = 95% interval, circle = point estimate)")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def fig_boot(p, T):
    bn = np.load(TAB / "bootstrap_noise_draws.npy")
    bc = np.load(TAB / "bootstrap_case_draws.npy")
    ex = T["exponents"].set_index("quantity")
    names = list(ex.index)
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.9))
    for ax, q, title in zip(axs, ("a_nonemb_exact", "a_isoflop"), ("surface frontier a", "IsoFLOP a")):
        i = names.index(q)
        for arr, col, lab in ((bn[:, i], HX["acc"], "noise bootstrap"), (bc[:, i], HX["amb"], "case bootstrap")):
            a = arr[np.isfinite(arr)]
            ax.hist(a, bins=np.linspace(0.2, 1.25, 64), color=col, alpha=0.45, label=lab)
            lo, hi = np.percentile(a, [2.5, 97.5])
            for v in (lo, hi):
                ax.axvline(v, color=col, lw=1.1, ls="--")
        ax.axvline(ex.loc[q, "point"], color=HX["ink"], lw=1.6)
        ax.axvline(0.5, color=HX["hof"], lw=1, ls=":")
        ax.set_title(f"{title}: point {ex.loc[q, 'point']:.3f}", fontsize=10.5, loc="left")
        ax.set_xlabel("a in each resample")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def fig_range(p, rt):
    t = rt[rt.point.notna()].copy()
    t["lab"] = t.data + ", " + t.variant
    t = t.sort_values("point").reset_index(drop=True)
    colmap = {"a_surface": HX["acc"], "a_isoflop": HX["amb"], "a_isoflop_local": "#7a6aa8"}
    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    for i, r in t.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color=colmap[r.method], lw=1.6, alpha=0.85)
        ax.plot(r.point, i, "o", color=colmap[r.method], ms=4.5)
    for x, col, ls in ((0.5, HX["hof"], "-"), (0.73, HX["kap"], "-"), (0.88, HX["kap"], ":")):
        ax.axvline(x, color=col, lw=1.1, ls=ls)
    ax.set_yticks(range(len(t)), t.lab, fontsize=7.8)
    ax.set_xlabel("a (95% interval); blue 0.5, red 0.73, dotted red 0.88")
    for m, lab in (("a_surface", "surface"), ("a_isoflop", "IsoFLOP"), ("a_isoflop_local", "IsoFLOP, local")):
        ax.plot([], [], color=colmap[m], lw=2, label=lab)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlim(0.18, 1.25)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return t


# ------------------------------------------------------------------ document
class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=2.0 * cm,
                         bottomMargin=1.8 * cm, title="Scaling Laws in Miniature: a guide for the viva",
                         author="scaling-mini project")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self.decorate)])

    def decorate(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont("Sans", 8)
        canv.setFillColor(GREY)
        canv.drawString(2.1 * cm, A4[1] - 1.25 * cm, "Scaling Laws in Miniature · a guide for the viva")
        canv.drawRightString(A4[0] - 2.1 * cm, A4[1] - 1.25 * cm, f"{doc.page}")
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.5)
        canv.line(2.1 * cm, A4[1] - 1.4 * cm, A4[0] - 2.1 * cm, A4[1] - 1.4 * cm)
        canv.restoreState()

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ("h1", "h2"):
            text = fl.getPlainText()
            lvl = 0 if fl.style.name == "h1" else 1
            key = f"k{id(fl)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=lvl, closed=lvl > 0)
            if lvl == 0:
                self.notify("TOCEntry", (lvl, text, self.page, key))


def flatten(story):
    out = []
    for x in story:
        if isinstance(x, _G):
            out += flatten(x)
        else:
            out.append(x)
    return out


def build(tmp: Path):
    F, cfg, T, grid = load()
    gc, rt, ex, iv = T["grid_cells"], T["range_table"], T["exponents"].set_index("quantity"), T["isoflop_vertices"]
    sizes = cfg["model"]["sizes"]
    budgets = sorted(cfg["grid"]["budgets_supplementary"] + cfg["grid"]["budgets_core"])
    seeds = {float(c): int(k) for c, k in cfg["seeds"]["grid_seeds"]}
    V, ctx, tps = F["design_vocab"], F["design_ctx"], F["design_tps"]

    # ---------------- recomputations (each checked against the documents or the result files)
    n232, e232, t232 = nparams(2, 32)
    check("N_nonemb (2,32) = L(12d²+2d)+d", n232, F["design_N_min"], 0, "{:,}")
    check("N_nonemb (8,160)", nparams(8, 160)[0], F["design_N_max"], 0, "{:,}")
    for L, d in sizes:
        k = f"size_{L}x{d}"
        n, e, t = nparams(L, d)
        check(f"Table 3.2 row ({L},{d}): N, N_emb, N_total, FLOPs/char",
              f"{n:,} / {e:,} / {t:,} / {fpt(L, d):,}",
              f"{F[k + '_N_nonemb']:,} / {F[k + '_N_emb']:,} / {F[k + '_N_total']:,} / {F[k + '_fpt']:,}")
    f232 = check("FLOPs per character (2,32)", fpt(2, 32), F["design_fpt_2x32"], 0, "{:,}")
    w2, a2, h2 = 3 * 2 * n232, 3 * 2 * 2 * ctx * 32, 3 * 2 * V * 32
    check("attention share of f (2,32)", a2 / f232, F["design_attn_share_2x32"], 1e-9, "{:.4f}")
    check("attention relative to 6N (2,32)", a2 / (6 * n232), F["design_attn_over_6N_2x32"], 1e-9, "{:.4f}")
    check("output-head share of f (2,32)", h2 / f232, F["design_head_share_2x32"], 1e-9, "{:.4f}")
    # feasibility and cells
    feas = {C: [(L, d) for L, d in sizes if 1e6 <= C / fpt(L, d) <= 90e6] for C in budgets}
    for Cb in budgets:
        check(f"feasible sizes at {Cb:.0e}", len(feas[Cb]), F[f"bn_{Cb:.0e}".replace("e+", "e") + "_cells"], 0)
    n_cells = check("cells in the grid", sum(len(v) for v in feas.values()), F["design_cells"], 0)
    n_runs = check("grid runs = Σ cells × seeds", sum(len(feas[C]) * seeds[C] for C in budgets), F["design_grid_runs"], 0)
    slice_pts = 5 + 5   # five sizes at 15M; (4,80) at five more D values; (4,80) at 15M shared
    check("slice runs = (5 + 5 unique points) × 2 seeds", slice_pts * 2, F["design_slice_runs"], 0)
    for Cb in budgets:
        for L, d in feas[Cb]:
            S_ = int(Cb / fpt(L, d) // tps)
            row = gc[(gc.C == Cb) & (gc.L == L) & (gc.d == d)].iloc[0]
            if not (S_ * tps == row.D_used):
                check(f"D_used ({L},{d}) at {Cb:.0e}", S_ * tps, int(row.D_used), 0)
    matched = sum(1 for Cb in budgets for L, d in feas[Cb]
                  if int(Cb / fpt(L, d) // tps) * tps == int(gc[(gc.C == Cb) & (gc.L == L) & (gc.d == d)].D_used.iloc[0]))
    check("cells whose ⌊C/f/1,024⌋ × 1,024 equals D_used in grid_cells.csv", matched, F["design_cells"], 0)
    D1 = 1e12 / f232
    S1 = int(D1 // tps)
    check("steps for (2,32) at 10¹² (Table A.1)", S1, 4816, 0)
    # noise arithmetic
    dfs = {C: len(feas[C]) * (seeds[C] - 1) for C in budgets}
    check("pooled degrees of freedom 10+25+21+7", sum(dfs.values()), F["sigma_df"], 0)
    check("largest sd of a cell mean = sd(3e12)/√6", F["noise_sd_3e+12"] / math.sqrt(6), F["sigma_cell_mean_max"], 1e-9,
          "{:.5f}")
    check("1e14 seed sd borrowed from 3e13 (original grid)", F["noise_sd_1e+14"], F["noise_sd_3e+13"], 0, "{:.5f}")
    up5 = F["add_sd_1e14"] * math.sqrt(5 / chi2.ppf(0.025, 5))
    # IsoFLOP slope
    v = iv[iv.interior].sort_values("C")
    a_iso = float(np.polyfit(np.log(v.C), np.log(v.N_opt), 1)[0])
    check("IsoFLOP a = LS slope of ln N_opt on ln C (4 budgets)", a_iso, F["a_isoflop"], 1e-9, "{:.4f}")
    loc = [math.log(v.N_opt.iloc[i + 1] / v.N_opt.iloc[i]) / math.log(v.C.iloc[i + 1] / v.C.iloc[i]) for i in range(3)]
    for x, k in zip(loc, ("c1_original_3e+12_1e+13", "c1_original_1e+13_3e+13", "c1_original_3e+13_1e+14")):
        check(f"local exponent {k[12:].replace('_', ' to ')}", x, F[k], 1e-9, "{:.3f}")
    # surface closed form
    al, be = F["alpha"], F["beta"]
    a_cf, b_cf = be / (al + be), al / (al + be)
    check("β/(α+β) = a under 6N (nonemb)", a_cf, F["a_nonemb_6N"], 2e-3, "{:.4f}")
    check("α/(α+β) = b under 6N (nonemb)", b_cf, F["b_nonemb_6N"], 2e-3, "{:.4f}")
    chin = 0.28 / (0.34 + 0.28)
    chin_lo, chin_hi = 0.275 / (0.345 + 0.275), 0.285 / (0.335 + 0.285)
    lad_N = np.array([nparams(L, d)[0] for L, d in sizes], float)
    lad_f = np.array([fpt(L, d) for L, d in sizes], float)
    kslope = float(np.polyfit(np.log(lad_N), np.log(lad_f / lad_N), 1)[0])
    b_pred = 1 - (1 + kslope) * F["a_nonemb_exact"]
    check("b ≈ 1 − (1+k)a with k = slope of ln(f/N) on ln N", b_pred, F["b_nonemb_exact"], 0.02, "{:.3f}")
    # bootstrap intervals and widths
    wn_s = ex.loc["a_nonemb_exact", "noise_hi"] - ex.loc["a_nonemb_exact", "noise_lo"]
    wc_s = ex.loc["a_nonemb_exact", "case_hi"] - ex.loc["a_nonemb_exact", "case_lo"]
    wn_i = ex.loc["a_isoflop", "noise_hi"] - ex.loc["a_isoflop", "noise_lo"]
    wc_i = ex.loc["a_isoflop", "case_hi"] - ex.loc["a_isoflop", "case_lo"]
    check("headline surface interval = case bootstrap (wider)", ex.loc["a_nonemb_exact", "headline_interval"], "case")
    check("headline IsoFLOP interval = case bootstrap (wider)", ex.loc["a_isoflop", "headline_interval"], "case")
    check("every cell's bootstrap sd = RMS floor (max σ_cell < RMS)", bool(gc.sigma_cell.max() < F["rms_log_resid_headline"]),
          True)
    # range table counts
    r35 = rt[rt.point.notna()]
    n_ex = int((~r35["contains_0.5"]).sum())
    check("estimates with a point (REPORT Table 1 rows)", len(r35), F["range_n_rows"], 0)
    check("intervals excluding 0.5 (of 35)", n_ex, F["range_n_excl_05"], 0)
    check("point-estimate range: min", r35.point.min(), F["range_a_min"], 1e-9, "{:.3f}")
    check("point-estimate range: max", r35.point.max(), F["range_a_max"], 1e-9, "{:.3f}")
    kinds = T["runs"].kind.value_counts()
    check("all run records (runs.csv)", int(kinds.sum()), F["design_runs_total"], 0)
    frozen = T["runs"][T["runs"].kind.isin(["grid", "slice"])]
    check("frozen runs stamped with one git commit (FR p. 18)", int(frozen.git_commit.nunique()), 1, 0)
    # training worked examples
    lr_c = (F["pilot2_lr_c0"], F["pilot2_lr_c1"], F["pilot2_lr_c2"])
    g3 = grid[(grid.kind == "grid") & (grid.C == 3e12) & (grid.L == 2) & (grid.d == 32)].iloc[0]
    eta = math.exp(lr_c[0] + lr_c[1] * math.log(n232) + lr_c[2] * math.log(g3.D_used))
    check("peak LR (2,32) at 3·10¹² from Eq. 3.6", eta, g3.peak_lr, 1e-6, "{:.5f}")
    Sg = int(g3.steps)
    w_ex = min(max(math.ceil(t232 / tps), max(10, math.ceil(0.01 * Sg))), math.floor(0.2 * Sg))
    check("warmup (2,32) at 3·10¹² from Eq. 3.4", w_ex, int(g3.warmup), 0)
    g8 = grid[(grid.kind == "grid") & (grid.C == 3e13) & (grid.L == 8) & (grid.d == 160)].iloc[0]
    t8160 = nparams(8, 160)[2]
    w8 = min(max(math.ceil(t8160 / tps), max(10, math.ceil(0.01 * g8.steps))), math.floor(0.2 * g8.steps))
    check("warmup (8,160) at 3·10¹³ from Eq. 3.4", w8, int(g8.warmup), 0)
    two_sd = 2 * F["pilot1_noise"] * F["pilot1_loss_tps8192"]
    eff = max(abs(F["pilot1_loss_tps4096"] - F["pilot1_loss_tps8192"]), abs(F["pilot1_loss_tps16384"] - F["pilot1_loss_tps8192"]))
    check("pilot batch effect / 2 sd", eff / two_sd, F["pilot1_batch_ratio_to_2sd"], 1e-6, "{:.2f}")
    regrets = {b: F[f"batch_regret_{b}"] for b in (512, 1024, 2048, 4096)}
    check("minimax batch = argmin worst-case regret", min(regrets, key=regrets.get), F["batch_chosen"], 0)
    check("bits per char = nats / ln 2", F["val_loss_min"] / math.log(2), F["val_bpc_min"], 1e-9, "{:.3f}")
    fr = T["frontier"]
    surf_inside = bool(fr.N_opt.min() > lad_N.min() and fr.N_opt.max() < lad_N.max())
    check("surface N_opt at every core budget lies inside the 8-size ladder", surf_inside, True)
    ms = T["misspec"]
    check("coverage test: 94 of 100 synthetic sets", int(round(ms.coverage.iloc[0] * ms.n_sets.iloc[0])), 94, 0)
    bad = [c for c in CHECKS if not c[3]]
    if bad:
        raise SystemExit("arithmetic checks failed:\n" + "\n".join(map(str, bad)))

    # ---------------- figures
    figp = {n: tmp / f"{n}.png" for n in ("pipeline", "block", "grid", "valley", "pilot", "r3", "boot", "range")}
    fig_pipeline(figp["pipeline"], F)
    fig_block(figp["block"])
    fig_grid(figp["grid"], gc, budgets, sizes, seeds)
    c0, c1, c2, nv, t313 = fig_valley(figp["valley"], gc, iv, F["a_isoflop"])
    check("3·10¹³ vertex exp(−c1/2c2) equals Table 4.2", nv, F["iso_3e13_N_opt"], 1e-6, "{:,.0f}")
    fig_pilot(figp["pilot"], F)
    fig_r3(figp["r3"], F)
    fig_boot(figp["boot"], T)
    r_sorted = fig_range(figp["range"], rt)

    st = []
    A = st.append

    # ================================================================ cover
    A(Spacer(1, 3.2 * cm))
    A(P("Scaling Laws in Miniature", "title"))
    A(sp(4))
    A(P("Compute-optimal allocation in small character-level transformers, explained from scratch for the viva",
        "subtitle"))
    A(sp(18))
    A(P("Prepared for Student 1, one of the three authors. It assumes programming and DSA, and no machine-"
        "learning theory beyond what a neural network is. Every step of the project is explained in the order it was "
        "done, each formula is worked through with the project's own numbers, and the last sections list the weak "
        "points, likely viva questions and the problems found in the documents."))
    A(sp(10))
    A(box([f"{C} stated in the project documents or read directly from a repository file (the file or function "
           "is named). Numbers tagged this way were recomputed where possible; Section 17 lists every recomputation "
           "and its match.",
           f"{I} reasoned from confirmed facts by this guide; not stated in the documents.",
           f"{U} not in the documents or the repository.",
           "Standard background (what a softmax is, what a FLOP is) is textbook material and is not tagged. Every "
           "statement about this project is.",
           "<b>Sources.</b> FR = FINAL_REPORT.pdf (printed page numbers: roman for the front matter, then 'Page | n'). "
           "RP = REPORT.pdf, the 10-page technical report with all 35 estimates. BR = PROJECT_BRIEF.pdf. WT = "
           "Project_Walkthrough.pdf (PDF page numbers). Code paths are relative to the scaling-mini repository."],
          title="How to read the tags", color=PALE))
    A(PageBreak())
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    toc.dotsMinLevel = 0
    A(P("Contents", "h2x"))
    A(toc)
    A(PageBreak())

    # ================================================================ 1
    A(H1(1, "The question and why it matters",
         "What this step is for: it defines the one number the project measures, the exponent a, and why two famous "
         "papers disagree about its value."))
    A(H2("1.1 Loss, in nats"))
    A(P("A character-level language model reads text one character at a time and, at each position, outputs a "
        "probability for each of the 27 possible next characters. Training adjusts its weights so the probability of "
        "the character that actually comes next goes up. The <b>loss</b> is the average of −ln p over the characters "
        "that actually follow. The natural logarithm gives units of <b>nats</b>; dividing by ln 2 converts to bits."
        f" {C} {src('FR p. 1')}"))
    lnv = math.log(27)
    A(box([f"Guessing uniformly over 27 symbols gives p = 1/27 and a loss of ln 27 = {lnv:.3f} nats.",
           f"Our best validation loss is {F['val_loss_min']:.4f} nats {src('FR p. 6')}. Then e<super>−{F['val_loss_min']:.4f}"
           f"</super> = {math.exp(-F['val_loss_min']):.3f} is the geometric-mean probability given to the right "
           f"character, and e<super>{F['val_loss_min']:.4f}</super> = {math.exp(F['val_loss_min']):.2f} (the "
           f"<i>perplexity</i>) means the model is as unsure as a fair choice among about {math.exp(F['val_loss_min']):.1f} "
           "characters, down from 27.",
           f"In bits: {F['val_loss_min']:.4f} / ln 2 = {F['val_bpc_min']:.3f} bits per character, the value the report "
           f"prints {src('FR p. 6')}. A loss difference of 0.01 nats is a ratio of e<super>0.01</super> = 1.010 in "
           "perplexity, about 1%. That is why the report states noise and misfit in percent of the loss."],
          title="Worked example"))
    A(H2("1.2 Compute: where C ≈ 6ND comes from"))
    A(P("A <b>FLOP</b> is one floating-point addition or multiplication. In the forward pass every weight w takes part in "
        "one multiply-add per token (y += w·x), which is 2 FLOPs, so a model with N weights costs about 2N FLOPs per "
        "token. The backward pass needs two more matrix products of the same size per layer: one for the gradient "
        "with respect to the layer's input (to pass the error backwards) and one for the gradient with respect to its "
        "weights (to update them). That is 4N. Training therefore costs about 6N FLOPs per token, and on D tokens"))
    A(EQ("C ≈ 2N (forward) + 4N (backward) = 6N per token,   so   C ≈ 6ND."))
    A(P(f"This is the approximation used by Kaplan et al. {src('FR p. 1')}. Section 4 shows that it is too crude for "
        f"our tiny models. {C}"))
    A(box(f"For the smallest model, N = {n232:,}: 6N = {6 * n232:,} FLOPs per character. With C = 10<super>12</super>, "
          f"6ND = C gives D = 10<super>12</super> / {6 * n232:,} = {1e12 / (6 * n232) / 1e6:.2f} million characters. "
          f"Exact counting (Section 4) gives {D1 / 1e6:.2f} million, because the true cost per character is higher.",
          title="Worked example"))
    A(H2("1.3 The trade-off and the exponent a"))
    A(P("With C fixed, N·D is fixed: a bigger model must read less text. Too small a model cannot use the data; too big "
        "a model sees too little of it. One split gives the lowest loss. Call it N<sub>opt</sub>(C) and "
        "D<sub>opt</sub>(C). Scaling studies summarise how the best split moves as the budget grows with two "
        f"exponents {src('FR p. 1, Eq. 1.1')}:"))
    A(EQ("N<sub>opt</sub> ∝ C<super>a</super>,     D<sub>opt</sub> ∝ C<super>b</super>,     a + b = 1 when C = 6ND"))
    A(P("The last identity follows because N<sub>opt</sub>·D<sub>opt</sub> = C/6 grows exactly like C. So a alone "
        "says how extra compute should be shared: a = 0.5 means grow model and data equally; a near 1 means put almost "
        "all of it into the model."))
    rows = [["a", "b = 1 − a", "10× compute: model grows", "data grows", "100× compute: model", "data"]]
    for a in (0.5, 0.73, 0.83, 0.88):
        rows.append([f"{a:.2f}", f"{1 - a:.2f}", f"{10 ** a:.2f}×", f"{10 ** (1 - a):.2f}×", f"{100 ** a:.1f}×",
                     f"{100 ** (1 - a):.2f}×"])
    A(table(rows, [0.7, 0.9, 1.6, 1.0, 1.4, 0.9], align_right=(2, 3, 4, 5)))
    A(P("Read the second row as: under Kaplan's 0.73, ten times the compute should buy a model 5.37 times larger "
        "trained on 1.86 times more data. Under Chinchilla's 0.5, both grow 3.16 times. Over 100× the plans differ by a "
        "factor of almost three in model size. 0.83 is roughly our headline; 0.88 is Kaplan's fixed-batch value "
        "(next section)."))
    A(H2("1.4 The disagreement this project tests"))
    A(bullets([
        f"<b>Kaplan et al. 2020</b> report a = 0.73 against batch-adjusted compute C<sub>min</sub>, and 0.88 when the "
        f"same optimal points are fitted against the compute their fixed batch actually spent. Most extra compute should "
        f"go into the model. {C} {src('FR p. 1, p. 4')}",
        f"<b>Hoffmann et al. 2022 (Chinchilla)</b> estimate a three ways and get 0.50, 0.49 and 0.46: grow both "
        f"equally. {C} {src('FR p. 5, Table 2.1')}",
        f"<b>Porian et al. 2024</b> reproduce Kaplan's setup (0.864 on OpenWebText2) and remove the gap in four steps: "
        f"counting the last layer's compute (0.699), fixing warmup (0.603), matching cosine decay to run length (0.574), "
        f"tuning the optimiser per size (0.518). {C} {src('FR p. 6, Table 2.2')}",
        f"<b>Pearce and Song 2024</b> attribute much of the gap to counting non-embedding rather than total parameters "
        f"at small scale. {C} {src('FR p. 6')}"]))
    A(H2("1.5 How the project answers it"))
    A(P(f"The project measures a for small character-level models under fully recorded conditions, and asks how much "
        f"the answer depends on the choices made. It does not try to decide which paper is right at large scale. {C} "
        f"{src('FR p. 1, p. 3')} Figure 1 is the whole pipeline; Sections 2 to 13 follow it box by box."))
    A(figure(figp["pipeline"], "Figure 1. The pipeline. Top row: the design, frozen before the main runs. Bottom row "
             "(right to left): training, fitting and the decision rules.", 1.0))

    # ================================================================ 2
    A(H1(2, "The data",
         "What this step is for: it fixes what text every model reads, and guarantees that no character is read twice "
         "and that evaluation text is never trained on."))
    A(P(f"<b>text8</b> is the first 10<super>8</super> bytes of an English Wikipedia dump from 2006-03-03, cleaned to "
        f"lower-case letters a–z and the space (digits spelled out), so it has exactly 27 symbols. Each character is "
        f"stored as one byte holding its index 0–26. {C} {src('FR p. 8–9, Table 3.1')}"))
    A(table([["Split", "Positions", "Characters", "Used for"],
             ["train", "0 to 90M", f"{F['design_train_chars']:,}", "training; each run reads its share once"],
             ["validation", "90M to 95M", f"{F['design_val_chars']:,}",
              "final loss of every run (first 2M); learning-rate selection (2M to 3M, disjoint)"],
             ["test", "95M to 100M", f"{F['design_test_chars']:,}", "evaluated once, after the analysis was final"]],
            [0.8, 0.9, 0.9, 3.4]))
    A(P(f"The splits are contiguous blocks, and the vocabulary comes from the training split alone {C} "
        f"{src('FR p. 9')}. A random split of sentences would put neighbouring sentences of the same article into "
        f"different splits, so validation text would be partly predictable from training text; contiguous blocks keep "
        f"that leakage to the two boundaries. {I}"))
    A(H2("2.1 Windows and the single pass"))
    A(P(f"Training cuts the text into non-overlapping windows of 128 characters (plus the next character as the last "
        f"target), so one window gives 128 predictions. A step uses 1,024 characters, which is 8 windows. Each run "
        f"shuffles all window start positions with a seeded random permutation and takes the first S × 1,024 / 128 of "
        f"them, so no window is used twice, and a run that asks for more windows than exist stops with an error "
        f"{C} {src('FR p. 9, p. 13 Alg. 3.1; code: data.py run_windows')}."))
    A(P(f"Why no repeated data: a scaling law in D is about how much <i>new</i> text a model sees. Re-reading text has "
        f"less value than fresh text, so repetition would mix the effect of D with the number of epochs. {I} This is "
        f"where the upper limit of 90M characters per cell comes from (Section 5). {C} {src('FR p. 11')}"))
    big = feas[3e13][0]
    A(box(f"The largest data request is size ({big[0]},{big[1]}) at 3·10<super>13</super>: D = 3·10<super>13</super> / "
          f"{fpt(*big):,} = {3e13 / fpt(*big) / 1e6:.2f}M characters, {3e13 / fpt(*big) / 90e6:.0%} of the training split. "
          f"Size (2,32) at the same budget would need 3·10<super>13</super> / {f232:,} = {3e13 / f232 / 1e6:.1f}M, which "
          "does not exist without repetition, so that cell is not run.", title="Worked example"))

    # ================================================================ 3
    A(H1(3, "The model",
         "What this step is for: it defines the network that is trained in eight sizes, and gives the parameter count N "
         "that every scaling law is written in."))
    A(figure(figp["block"], "Figure 2. The model: a pre-LayerNorm decoder-only transformer. Each box gives its "
             "parameter count; the dashed block repeats L times.", 0.86))
    A(bullets([
        f"<b>Embeddings.</b> A table of 27 × d numbers turns each character into a vector of width d; a second table "
        f"of 128 × d learned numbers encodes the position. They are added. {C} {src('FR p. 9')}",
        f"<b>Causal self-attention.</b> Each position forms a query, a key and a value (three d × d matrices). A "
        f"position's output is a weighted average of the values at itself and earlier positions, with weights from how "
        f"well its query matches their keys. 'Causal' means it may not look ahead: the model predicts the next "
        f"character, so seeing it would be cheating. Heads of size 16 split d into d/16 parallel attentions; an output "
        f"matrix (d × d) mixes them. That is 4d² weights. {C} {src('FR p. 9, Listing 3.1')}",
        f"<b>MLP.</b> Two matrices, d → 4d and 4d → d, with a GELU non-linearity between: 8d² weights. {C}",
        f"<b>LayerNorm.</b> Rescales each vector to mean 0 and variance 1, then multiplies by d learned weights (no "
        f"bias). Pre-LN places it before each sub-layer: two per block, plus one at the end. {C}",
        f"<b>Residual connections.</b> Each sub-layer adds its output to its input, x ← x + sublayer(LN(x)), so "
        f"information and gradients can pass straight through. {C}",
        f"<b>Tied weights.</b> The output layer reuses the token-embedding table to turn the final vector into 27 "
        f"scores, so it adds no parameters. No biases, no dropout. {C} {src('FR p. 9')}"]))
    A(H2("3.1 Deriving N by hand"))
    A(P("Per block: 4d² (attention) + 8d² (MLP) + 2d (two LayerNorms) = 12d² + 2d. With L blocks and the final "
        f"LayerNorm {src('FR p. 9, Eq. 3.1')}:"))
    A(EQ("N = L (12d² + 2d) + d        (non-embedding parameters)"))
    A(box([f"(2,32): 12 × 32² = 12,288; plus 2 × 32 = 64; per block 12,352; two blocks 24,704; plus 32 gives "
           f"<b>{n232:,}</b>. Embeddings: (27 + 128) × 32 = {e232:,}. Total {t232:,}.",
           f"(8,160): 12 × 160² = 307,200; plus 320 = 307,520; eight blocks 2,460,160; plus 160 gives "
           f"<b>{nparams(8, 160)[0]:,}</b>. These are the smallest and largest N in every document {src('FR p. v; BR')}."],
          title="Worked example"))
    rows = [["Size (L,d)", "Heads d/16", "N non-emb.", "N emb.", "N total", "emb. share of total"]]
    for L, d in sizes:
        n, e, t = nparams(L, d)
        rows.append([f"({L},{d})", f"{d // 16}", f"{n:,}", f"{e:,}", f"{t:,}", pc(e / t, 1)])
    A(table(rows, [1, 0.9, 1.1, 0.9, 1.1, 1.2], align_right=(1, 2, 3, 4, 5)))
    A(P(f"Every row matches FR Table 3.2 {src('FR p. 10')} (Section 17). Kaplan count non-embedding parameters; "
        f"Hoffmann count total parameters {C} {src('RP p. 1–2')}. The last column is the quantity behind Pearce and "
        f"Song's argument: here the embeddings are at most {pc(e232 / t232, 1)} of the model and about 1% for the "
        f"largest, because V = 27 is tiny. So the counting convention should matter little at this scale. {I}"))

    # ================================================================ 4
    A(H1(4, "Exact FLOP accounting",
         "What this step is for: the budget C defines every cell, so the cost of one training character must be "
         "counted correctly for each model size."))
    A(P("Three parts of the forward pass cost FLOPs per token. The weights cost 2N (Section 1.2). Attention scores "
        "(query · key over d dimensions for each of n<sub>ctx</sub> earlier positions) and the weighted sum of values "
        "cost 2·n<sub>ctx</sub>·d each per layer; the causal mask means a position sees on average half the context, "
        "so together 2·n<sub>ctx</sub>·d per layer, which is Kaplan's form. The output layer maps d numbers to V "
        "scores: 2·V·d. The backward pass costs about twice the forward, hence the factor 3:"))
    A(EQ("f(L, d) = 3 · ( 2N + 2·L·n<sub>ctx</sub>·d + 2·V·d )    FLOPs per character,   D = C / f"))
    A(P(f"{C} {src('FR p. 10–11, Eqs. 3.2–3.3; code: flops.py fpt')} LayerNorm, softmax and GELU are not counted, so "
        f"'exact' is a convention; the matrix terms were checked against PyTorch's FLOP counter {C} {src('FR p. 11')}."))
    A(box([f"2N = 2 × {n232:,} = {2 * n232:,}.   2·L·n<sub>ctx</sub>·d = 2 × 2 × 128 × 32 = {2 * 2 * 128 * 32:,}.   "
           f"2·V·d = 2 × 27 × 32 = {2 * 27 * 32:,}.",
           f"Sum {2 * n232 + 2 * 2 * 128 * 32 + 2 * 27 * 32:,}; × 3 = <b>{f232:,}</b> FLOPs per character, as printed "
           f"{src('FR p. 10–11')}.",
           f"Shares: weights {w2:,} ({pc(w2 / f232, 1)}), attention {a2:,} ({pc(a2 / f232, 1)}), output head {h2:,} "
           f"({pc(h2 / f232, 1)}). 6N = {6 * n232:,}, so attention adds {a2:,} / {6 * n232:,} = {pc(a2 / (6 * n232), 1)} "
           f"on top of 6N: the report's 24% and 33% {src('FR p. 11')}.",
           f"At C = 10<super>12</super>: D = 10<super>12</super> / {f232:,} = {D1:,.0f} characters; ⌊D / 1,024⌋ = "
           f"{S1:,} steps, so the run reads {S1 * tps:,} characters (Table A.1: 4.93M, 4,816 steps).",
           f"Counted with 6N instead, that same run would be credited with {6 * n232:,} × {S1 * tps:,} = "
           f"{sci(6 * n232 * S1 * tps)} FLOPs, {1 - 6 * n232 / f232:.1%} less than it really used."],
          title="Worked example: the (2,32) model"))
    A(H2("4.1 Why 6N is inadequate here"))
    A(P("Divide the attention term by 6N and use N ≈ 12Ld²:"))
    A(EQ("attention / 6N = 3·2·L·n<sub>ctx</sub>·d / (6N) ≈ n<sub>ctx</sub> / (12 d)"))
    rows = [["Size", "weights", "attention", "head", "n<sub>ctx</sub>/(12d)", "f / 6N"]]
    for L, d in sizes:
        k = f"design_comp_{L}x{d}"
        rows.append([f"({L},{d})", pc(F[k + "_weights"], 1), pc(F[k + "_attention"], 1), pc(F[k + "_head"], 1),
                     f"{128 / (12 * d):.3f}", f"{fpt(L, d) / (6 * nparams(L, d)[0]):.3f}"])
    A(table(rows, [1, 1, 1, 1, 1.1, 0.9], align_right=(1, 2, 3, 4, 5)))
    A(P(f"With d = 32 and n<sub>ctx</sub> = 128 the attention term is a third of 6N; at d = 160 it is under 7%. Large "
        f"models have d in the thousands, so for them the term is negligible and 6N is fine. {I} The error is not a "
        f"constant factor: 6N under-counts small models more than large ones, which changes the compute each size is "
        f"charged and can tilt the fitted frontier. {I} In this project the effect on a turned out small: 0.824 with "
        f"6N against 0.832 exact (Section 12). {C} {src('FR p. 22, Table 4.4')}"))

    # ================================================================ 5
    A(H1(5, "The experimental grid",
         "What this step is for: it decides which (budget, model size) pairs are trained and how many times, which "
         "fixes what the fits can and cannot see."))
    A(P(f"Five budgets (10<super>12</super>, 3·10<super>12</super>, 10<super>13</super>, 3·10<super>13</super>, "
        f"10<super>14</super> FLOPs) are crossed with the eight sizes. Each pair is a <b>cell</b>. A cell is feasible "
        f"when D = C/f lies between 1M characters (enough optimiser steps) and 90M (the training split, no repetition). "
        f"{C} {src('FR p. 11')}"))
    A(figure(figp["grid"], "Figure 3. The grid. Each square gives D = C/f in millions of characters; shaded squares "
             "are the 26 feasible cells, darker meaning more seeds. Grey squares fail the 1M–90M window.", 1.0))
    A(box([f"Feasible sizes per budget: {', '.join(f'{len(feas[C])} at {C:.0e}'.replace('e+', 'e') for C in budgets)}"
           f" → {n_cells} cells {src('FR p. 11; Table 4.1')}.",
           f"Two boundary cases: (3,64) at 10<super>14</super> needs 10<super>14</super> / {fpt(3, 64):,} = "
           f"{1e14 / fpt(3, 64) / 1e6:.2f}M > 90M; (4,112) at 3·10<super>12</super> gets 3·10<super>12</super> / "
           f"{fpt(4, 112):,} = {3e12 / fpt(4, 112) / 1e6:.3f}M &lt; 1M.",
           f"Seeds per cell 6, 6, 4, 2, 1 (short runs are noisier, Section 7): 2×6 + 5×6 + 7×4 + 7×2 + 5×1 = 12 + 30 + "
           f"28 + 14 + 5 = <b>{n_runs}</b> runs {src('FR p. 11; config.yaml seeds.grid_seeds')}.",
           f"Slices (RQ1, RQ2): five sizes at 15M characters, and size (4,80) at 1.5, 3, 6, 12 and 24M. The point "
           f"(4,80) at 15M belongs to both, so there are 5 + 5 = 10 distinct points × 2 seeds = <b>20</b> runs "
           f"{src('code: grid.py SLICE_D, SLICE_DS, design_grid')}. The report's '5 sizes … six amounts of data … two "
           f"seeds per point (20 runs)' is correct only with that shared point; 5×2 + 6×2 would be 22 (Section 15, g2).",
           f"Totals: {F['design_grid_runs']} + {F['design_slice_runs']} = {F['design_total_frozen_runs']} frozen runs; "
           f"plus {F['design_addendum_runs']} addendum runs; {F['design_runs_total']} run records in all, including "
           f"pilots and studies {src('FR p. 18; results/tables/runs.csv')}."], title="Worked arithmetic"))
    A(table([["Kind of run", *kinds.index.tolist()], ["Records", *[str(x) for x in kinds.tolist()]]],
            [1.4] + [1] * len(kinds), font=8.2))
    A(P(f"<b>Core and supplementary budgets.</b> The configuration lists 3·10<super>12</super> to 10<super>14</super> "
        f"as core and 10<super>12</super> as supplementary {C} {src('config.yaml grid; RP p. 2')}. The surface is fitted "
        f"to all 26 cells, but the slope a is measured over the four core budgets only, and IsoFLOP cannot use "
        f"10<super>12</super> (two sizes) {C} {src('PROTOCOL.md §2; code: analysis.py analyze, C_list = core')}. This "
        f"is the root of issue (a) in Section 15. Runs range from {F['design_steps_min']:,} to "
        f"{F['design_steps_max']:,} optimiser steps {C}."))

    # ================================================================ 6
    A(H1(6, "Training procedure",
         "What this step is for: every run is trained the same way, so that differences in loss come from N and D "
         "rather than from the recipe."))
    A(table([["Setting", "Value", "Plain meaning"],
             ["Optimiser", "AdamW, β1 0.9, β2 0.99", "Adam (per-weight adaptive step sizes from running averages of "
              "the gradient and its square) with weight decay applied separately from the gradient step"],
             ["Weight decay", "0.1, on 2-D block matrices only", "pulls weights towards zero; embeddings and LayerNorm "
              "weights are exempt"],
             ["Clipping", "global gradient norm 1.0", "caps the size of any single update"],
             ["Batch", "1,024 characters per step (8 windows)", "the same for every run (Section 7 says why)"],
             ["Steps", "S = ⌊D / 1,024⌋", "set by the cell's data"],
             ["Schedule", "linear warmup, then cosine to 10% of peak", "ends exactly at the run's own last step"],
             ["Initialisation", "N(0, 0.02²); residual projections × 1/√(2L)", "keeps deep residual sums stable"],
             ["Hardware", "fp32 on CPU, 5 processes × 2 threads", "10 physical cores"]],
            [0.9, 1.6, 2.9]))
    A(P(f"{C} {src('FR p. 12, Table 3.3; facts env_physical_cores')}"))
    A(H2("6.1 Warmup and cosine decay"))
    A(EQ("w = clamp( ⌈N<sub>total</sub>/B⌉,  max(10, ⌈0.01·S⌉),  ⌊0.2·S⌋ )"))
    A(EQ("η(s) = η · [ 0.1 + 0.9 · ½ (1 + cos( π (s − w) / (S − 1 − w) )) ]   for s ≥ w"))
    A(P(f"Warmup follows Porian et al.: roughly as many characters as the model has parameters, with a floor and a "
        f"cap {C} {src('FR p. 12–13, Eqs. 3.4–3.5')}. At s = w the bracket is 1 (peak); at s = S − 1 it is 0.1; half "
        f"way it is 0.1 + 0.9 × 0.5 = 0.55."))
    A(box([f"(2,32) at 3·10<super>12</super>: S = {Sg:,}. ⌈{t232:,}/1,024⌉ = {math.ceil(t232 / tps)}; floor "
           f"max(10, ⌈{0.01 * Sg:.2f}⌉) = {max(10, math.ceil(0.01 * Sg))}; cap ⌊{0.2 * Sg:.1f}⌋ = {math.floor(0.2 * Sg)}. "
           f"The floor binds: w = <b>{w_ex}</b>, as in docs/GRID.csv.",
           f"(8,160) at 3·10<super>13</super>: S = {int(g8.steps):,}. ⌈{t8160:,}/1,024⌉ = {math.ceil(t8160 / tps):,}, but the "
           f"cap ⌊{0.2 * g8.steps:.1f}⌋ = {math.floor(0.2 * g8.steps)} binds: w = <b>{w8}</b>.",
           f"The report says the floor was added 'because the rule on its own gave the smallest model only two warmup "
           f"steps' {src('FR p. 12')}. That was true under the original plan's 16,384 characters per step "
           f"(29,696/16,384 → 2) {src('docs/IMPLEMENTATION_PLAN.md W2; CHANGELOG 2026-10-21')}; with the final 1,024 the "
           f"unfloored rule gives {math.ceil(t232 / tps)} steps (Section 15, g3)."], title="Worked example"))
    A(H2("6.2 The learning-rate model and its weakness"))
    A(EQ("ln η = 3.250 − 0.346 ln N − 0.282 ln D      (fitted on sweeps at 13 cells, R² = 0.42)"))
    A(P(f"{C} {src('FR p. 13, Eq. 3.6; code: grid.py design_grid lr(), N = N_nonemb, D = D_used')} Larger models and "
        f"longer runs get smaller peak rates: doubling N multiplies η by 2<super>−0.346</super> = {2 ** lr_c[1]:.3f}; "
        f"doubling D by 2<super>−0.282</super> = {2 ** lr_c[2]:.3f}."))
    A(box(f"(2,32) at 3·10<super>12</super>, D = {int(g3.D_used):,}: ln η = 3.2503 − 0.34632 × ln {n232:,} "
          f"({math.log(n232):.4f}) − 0.28179 × ln D ({math.log(g3.D_used):.4f}) = {sg(math.log(eta), 4)}, so η = "
          f"<b>{eta:.5f}</b>, the peak rate in docs/GRID.csv ({g3.peak_lr:.5f}).", title="Worked example"))
    A(P(f"<b>What R² = 0.42 means.</b> Across the 13 sweep cells, the formula explains 42% of the variation in the "
        f"log of the best learning rate. The protocol records that a cell can be about 1.5× off its own sweep optimum, "
        f"which the noisy sweeps could not resolve {C} {src('PROTOCOL.md §4')}. The danger is systematic error: if "
        f"the formula gave large models relatively worse rates than small ones, large models would look worse than "
        f"they are, and the fitted optimum would move. Which way that would push a here is not known {U}. Porian et al. found "
        f"that tuning per size lowered a from 0.574 to 0.518 {C} {src('FR p. 6')}. The rates at 10<super>14</super> are "
        f"extrapolated beyond the sweeps; a post-freeze check at one 10<super>14</super> cell found half the rate "
        f"1.99% worse and double the rate 0.91% worse, so the rate used was the best of the three there {C} "
        f"{src('FR p. 21; RP p. 7')}. One cell cannot show the absence of a size-dependent bias. {I}"))
    A(P(f"Each run also stops as diverged if the loss is not finite or its moving average exceeds twice its minimum, "
        f"saves a checkpoint every 10% (a resumed run is bit-identical, test T9), and writes its record atomically "
        f"{C} {src('FR p. 13, Alg. 3.1; p. 17, Table 3.6')}. No run diverged {C} {src('FR p. 18')}."))

    # ================================================================ 7
    A(H1(7, "The pilot studies",
         "What this step is for: small trial experiments, run before the design was frozen, that found a flaw in the "
         "original plan and set the batch size, the learning rates and the number of seeds."))
    A(H2("7.1 The batch-size artefact"))
    A(P(f"The original plan set the batch size from the data size. Pilot runs then had only {F['pilot1_steps_min']} to "
        f"{F['pilot1_steps_max']:,} optimiser steps {C} {src('FR p. 13')}. At one cell the same model on the same "
        f"data reached:"))
    A(figure(figp["pilot"], "Figure 4. Pilot finding (values from docs/pilot/lr_table_v1.json). Doubling the batch "
             "with the data fixed halves the number of optimiser steps.", 0.72))
    A(box([f"Effect: the largest deviation from the 8,192 baseline is {F['pilot1_loss_tps16384']:.3f} − "
           f"{F['pilot1_loss_tps8192']:.3f} = {eff:.3f} nats; the full span is {F['pilot1_batch_span']:.3f}.",
           f"Noise: seed sd {pc(F['pilot1_noise'])} of the loss, so 2 sd = 2 × {F['pilot1_noise']:.5f} × "
           f"{F['pilot1_loss_tps8192']:.3f} = {two_sd:.4f} nats. Ratio {eff:.4f} / {two_sd:.4f} = "
           f"<b>{eff / two_sd:.1f}</b>, the report's 7.3 {src('FR p. 13; RP p. 2')}."], title="Worked example"))
    A(P(f"<b>Why the loss tracked steps.</b> With D fixed, a 4× larger batch means 4× fewer weight updates. These runs "
        f"were so short that the models had not finished learning from the data they saw, so the loss reflected how "
        f"many updates they got. {I} If the batch grows with D, the number of steps stays roughly constant across "
        f"cells, so more data cannot show up as lower loss, and a fitted law would describe the optimiser rather than "
        f"N and D {C} {src('FR p. 13, p. 25')}."))
    A(H2("7.2 The minimax batch choice"))
    rg = [["Characters per step", "512", "1,024", "2,048", "4,096"],
          ["Worst-case shortfall from the best batch", *[pc(regrets[b]) for b in (512, 1024, 2048, 4096)]]]
    A(table(rg, [2.6, 1, 1, 1, 1], align_right=(1, 2, 3, 4)))
    A(P(f"A study trained three cells at four batch sizes with three learning rates each. No batch was best at every "
        f"cell, so the fallback rule fixed in advance applied: choose the batch whose worst case is least bad (minimax "
        f"regret). That is 1,024, worst case 1.19% {C} {src('FR p. 14; facts batch_regret_*')}."))
    A(H2("7.3 Seed noise, and why (3,80) was added"))
    A(P(f"A second pilot fitted the learning-rate model and measured seed-to-seed noise of {pc(F['pilot2_noise'])} per "
        f"run (95% upper bound {pc(F['pilot2_noise_upper'])}), largest for short runs: {pc(F['pilot2_noise_3e12'])} at "
        f"3·10<super>12</super>, {pc(F['pilot2_noise_1e13'])} at 10<super>13</super>, {pc(F['pilot2_noise_3e13'])} at "
        f"3·10<super>13</super> {C} {src('FR p. 14; facts pilot2_noise_*')}. Small transformers sit on a plateau before "
        f"they start learning, and some seeds leave it later; this is why short cells got more seeds {C}."))
    A(P(f"At 10<super>14</super> the smallest feasible size is set by the 90M limit: (3,64) would need "
        f"{1e14 / fpt(3, 64) / 1e6:.1f}M. Without (3,80) the 10<super>14</super> row would start at (4,80). The pilot's "
        f"extrapolated optimum fell at that edge, so (3,80) was added to give the parabola a point below the minimum "
        f"{C} {src('FR p. 14')}. With the addendum's second seeds, (3,80) itself became the lowest 10<super>14</super> "
        f"cell mean: the minimum is again at the smallest size that can be tested there {C} {src('RP p. 6')}."))

    # ================================================================ 8
    A(H1(8, "Fitting a: the IsoFLOP method",
         "What this step is for: the first of two ways to get a. Fix the compute, find the best model size, and see "
         "how that best size moves with compute."))
    A(figure(figp["valley"], "Figure 5. Left: the 3·10¹³ valley from the seven cell means, with the parabola in ln N. "
             "Right: the four accepted vertices and the least-squares line through them.", 1.0))
    A(P(f"At each budget, fit a parabola to loss against x = ln N and take its lowest point {C} "
        f"{src('FR p. 15, Eq. 3.8; code: fits.py isoflop_vertex')}:"))
    A(EQ("L = c<sub>0</sub> + c<sub>1</sub> x + c<sub>2</sub> x²,     x* = −c<sub>1</sub> / (2c<sub>2</sub>),     "
         "N<sub>opt</sub> = e<super>x*</super>"))
    pts = ", ".join(f"{int(r.N_nonemb):,} → {r.val_loss_final:.4f}" for r in t313.itertuples())
    A(box([f"Cell means at 3·10<super>13</super> (N → loss): {pts}.",
           f"Least squares gives c<sub>0</sub> = {c0:.4f}, c<sub>1</sub> = {sg(c1, 5)}, c<sub>2</sub> = {c2:.6f}. "
           f"x* = −({sg(c1, 5)}) / (2 × {c2:.6f}) = {-c1 / (2 * c2):.4f}, N<sub>opt</sub> = e<super>{-c1 / (2 * c2):.4f}"
           f"</super> = <b>{nv:,.0f}</b>, Table 4.2's value {src('FR p. 19')}."], title="Worked example"))
    A(P(f"<b>Rule R6.</b> A vertex counts only if c<sub>2</sub> > 0 (a valley, not a hill), at least four sizes were "
        f"tested, and the vertex lies strictly inside the tested sizes. A vertex outside is an extrapolation of the "
        f"parabola, not a measured minimum. All four core budgets pass {C} {src('FR p. 15, Alg. 3.2; p. 19')}."))
    A(P(f"<b>Why 10<super>12</super> is excluded.</b> Only (2,32) and (2,48) are feasible there. Two points do not "
        f"determine a parabola (it needs three, and four to leave any check of fit), so the budget is 'no (only two "
        f"sizes)' in Table 4.2 {C} {src('FR p. 19')}."))
    A(P(f"<b>The slope.</b> Fit ln N<sub>opt</sub> = a ln C + k over the accepted budgets. From Table 4.2's minima "
        f"(53,021; 104,905; 209,143; 540,902 at 3·10<super>12</super>, 10<super>13</super>, 3·10<super>13</super>, "
        f"10<super>14</super>) least squares gives a = <b>{a_iso:.3f}</b>. The slopes between neighbouring budgets are "
        f"{loc[0]:.3f}, {loc[1]:.3f} and {loc[2]:.3f}: the valley moves faster towards 10<super>14</super> {C} "
        f"{src('FR p. 21; recomputed, Section 17')}. D<sub>opt</sub> is read off by interpolating along that budget's "
        f"own (ln N, ln D) points {C} {src('code: fits.py isoflop_exponent')}."))
    A(P(f"<b>Caveats.</b> The valleys are lopsided: very large models on little data do worse than a symmetric parabola "
        f"predicts {C} {src('FR p. 19')}. At 10<super>14</super> the five single-seed cell means are 1.3019, 1.3227, "
        f"1.3042, 1.2996 and 1.3523 from (3,80) to (8,160) {C} {src('FR p. 29, Table A.1')}: not a clean valley, with "
        f"three values within 0.005 nats. That vertex is weakly determined, and it carries the steepest local slope. "
        f"{I} With a second seed per 10<super>14</super> cell, the last local slope falls from {loc[2]:.3f} to "
        f"{F['c1_addendum_3e+13_1e+14']:.3f} and a from {F['a_isoflop']:.3f} to {F['rt_addendum_all_cells_a_isoflop']:.3f} "
        f"{C} {src('RP p. 4, p. 6')}."))

    # ================================================================ 9
    A(H1(9, "Fitting a: the parametric surface",
         "What this step is for: the second way to get a, and the pre-registered headline. Fit one formula to all "
         "cells at once, then find its best model size at each budget."))
    A(EQ("L(N, D) = E + A / N<super>α</super> + B / D<super>β</super>"))
    A(P(f"E is the loss no model reaches, A/N<super>α</super> the penalty for a finite model, B/D<super>β</super> the "
        f"penalty for finite data {C} {src('FR p. 5, Eq. 2.1')}. Fitted to our 26 cell means: E = {F['E']:.3f}, A = "
        f"{F['surface_nonemb_exact_A']:.3f}, B = {F['surface_nonemb_exact_B']:,.0f}, α = {al:.3f}, β = {be:.3f} {C} "
        f"{src('results/tables/surface_params.csv; α also FR p. 23')}."))
    A(H2("9.1 How the fit is done"))
    A(P(f"Minimise the sum over cells of Huber<sub>δ</sub>(ln L̂ − ln L) with δ = 10<super>−3</super>, using L-BFGS-B "
        f"from 60 random starting points, because the objective has several local minima {C} "
        f"{src('FR p. 14, Eq. 3.7; code: fits.py fit_parametric')}. Huber loss is r²/2 for |r| ≤ δ and δ(|r| − δ/2) "
        f"beyond, so large residuals count linearly instead of quadratically and one bad cell cannot dominate. Our "
        f"residuals have RMS {pc(F['rms_log_resid_headline'])} = 0.018, eighteen times δ, so almost every cell sits in "
        f"the linear part: in effect a least-absolute-deviation fit in log space. {I} L-BFGS-B is a quasi-Newton "
        f"optimiser that accepts bounds; a fit with a parameter at its bound is flagged and not reported {C} "
        f"{src('FR p. 14')}; none was {C} {src('results/tables/summary.json at_bound')}."))
    A(H2("9.2 The optimum under C = 6ND gives a = β/(α + β)"))
    A(P("Substitute D = C/(6N) and set the derivative in N to zero:"))
    A(EQ("L(N) = E + A N<super>−α</super> + B (C/6)<super>−β</super> N<super>β</super>"))
    A(EQ("dL/dN = −αA N<super>−α−1</super> + βB (C/6)<super>−β</super> N<super>β−1</super> = 0   ⇒   "
         "N<super>α+β</super> = (αA / βB) (C/6)<super>β</super>"))
    A(EQ("N<sub>opt</sub> = G · (C/6)<super>β/(α+β)</super>,   G = (αA/βB)<super>1/(α+β)</super>   ⇒   "
         "a = β/(α+β),   b = α/(α+β)"))
    A(box([f"Chinchilla's printed constants α = 0.34, β = 0.28 {src('FR p. 5')}: a = 0.28 / 0.62 = {chin:.4f}. Table 2 "
           f"prints 0.46. Rounding α and β to two decimals hides up to ±0.005 in each; across that range β/(α+β) runs "
           f"from {chin_lo:.3f} to {chin_hi:.3f}, which overlaps the values that print as 0.46 (0.455 to 0.465), so "
           f"the gap can come from rounding alone. {I} The project's test T13 checks that the code's "
           f"frontier recovers 0.4516 ± 0.005 from these constants {C} {src('docs/IMPLEMENTATION_PLAN.md, C8')}.",
           f"Ours: β/(α+β) = {be:.4f} / {al + be:.4f} = <b>{a_cf:.4f}</b>, and α/(α+β) = {b_cf:.4f}. These equal the "
           f"code's estimates under the 6N convention, a = {F['a_nonemb_6N']:.4f} and b = {F['b_nonemb_6N']:.4f}, "
           f"which also sum to 1 {C} {src('facts a_nonemb_6N, b_nonemb_6N; recomputed')}."], title="Worked example"))
    A(H2("9.3 What the code actually does (exact FLOPs)"))
    A(P(f"The headline does not use C = 6ND. For each core budget the code evaluates the fitted surface at 4,000 "
        f"log-spaced model sizes from 10<super>3</super> to 10<super>9</super>, sets D = C/f(N) for each, and takes the "
        f"size with the lowest predicted loss. f(N) is the exact FLOPs per character, interpolated in log–log space "
        f"between the eight real sizes (linear extrapolation outside them) {C} "
        f"{src('code: fits.py frontier, loglog_interp; analysis.py fpt_fn')}. The slopes of ln N<sub>opt</sub> and ln "
        f"D<sub>opt</sub> against ln C give a = {F['a_nonemb_exact']:.3f} and b = {F['b_nonemb_exact']:.3f} {C}. So "
        f"β/(α+β) is only an approximation of what the code does; here it is off by "
        f"{F['a_nonemb_exact'] - a_cf:.3f}. The four optima ({fr.N_opt.min():,.0f} to {fr.N_opt.max():,.0f}) all lie "
        f"inside the tested sizes, so no extrapolation of f is involved {C} {src('results/tables/frontier.csv')}."))
    A(P(f"<b>Why a + b = {F['a_nonemb_exact'] + F['b_nonemb_exact']:.3f}, not 1.</b> Cost per parameter falls with "
        f"size: f/N is {fpt(2, 32) / n232:.2f} for (2,32) and {fpt(8, 160) / nparams(8, 160)[0]:.2f} for (8,160). Over the "
        f"ladder f ∝ N<super>1+k</super> with k = {sg(kslope, 4)} (log–log slope of f/N). Then D = C/f gives "
        f"b ≈ 1 − (1 + k) a = 1 − {1 + kslope:.4f} × {F['a_nonemb_exact']:.3f} = {b_pred:.3f}, against the code's "
        f"{F['b_nonemb_exact']:.3f}. {I}"))
    A(P(f"<b>The four conventions.</b> The surface is fitted on N and D only; compute never enters the fit. The "
        f"conventions change (i) which N column is fitted (non-embedding or total) and (ii) which f is used in the "
        f"constraint (exact or 6N). That is why the non-embedding fits under 'exact' and '6N' have identical E, A, B, α, β "
        f"and differ only through the frontier {C} {src('facts surface_nonemb_exact_* = surface_nonemb_6N_*')}."))

    # ================================================================ 10
    A(H1(10, "Uncertainty",
         "What this step is for: a point estimate of a is not enough. The intervals say which values of a the data "
         "cannot rule out, and the rules in Section 11 read them."))
    A(P("A <b>bootstrap</b> builds many alternative datasets that the experiment could plausibly have produced, refits "
        "everything on each, and takes the middle 95% of the resulting estimates (the 2.5th and 97.5th percentiles) as "
        "the interval. The project uses two kinds and reports the wider."))
    A(H2("10.1 The noise bootstrap"))
    A(P(f"Each resample replaces every cell's loss with the fitted surface's prediction times e<super>ε</super>, ε drawn "
        f"from a normal distribution with sd s<sub>i</sub> = max(σ<sub>i</sub>, RMS residual of the surface), then refits "
        f"the surface under all four conventions and the IsoFLOP parabolas; 2,000 resamples {C} "
        f"{src('FR p. 15, Alg. 3.3; code: analysis.py analyze, fits.py bootstrap')}. In the code σ<sub>i</sub> is the "
        f"budget's pooled per-run sd divided by √(seeds in the cell) {C} {src('code: analysis.py, sigma_cell')}."))
    A(box([f"Largest σ<sub>i</sub>: 3·10<super>12</super>, {pc(F['noise_sd_3e+12'])} / √6 = {pc(F['sigma_cell_mean_max'])}. "
           f"At 10<super>14</super> (one seed, sd borrowed from 3·10<super>13</super>): {pc(F['noise_sd_1e+14'])} / √1 = "
           f"{pc(F['noise_sd_1e+14'])}.",
           f"The floor is the surface's RMS log residual, {pc(F['rms_log_resid_headline'])}. Every σ<sub>i</sub> is below "
           f"it, so <b>every cell is perturbed by the same {pc(F['rms_log_resid_headline'])}</b>, about "
           f"{F['rms_log_resid_headline'] / F['sigma_cell_mean_max']:.1f} times the largest measured noise of a cell "
           f"mean. {I} The report's 'perturbs each cell by its own measured noise level' {src('FR p. 15')} does not "
           f"describe what happens with these numbers (Section 15, g4)."], title="Worked example"))
    A(P(f"The resamples are centred on the fitted surface, not on the data {C} "
        f"{src('code: analysis.py, center = predict(headline, …)')}. The noise bootstrap therefore answers: if the "
        f"surface were exactly right and the noise were 1.83%, how much would a vary? {I}"))
    A(H2("10.2 The case bootstrap"))
    A(P(f"The second bootstrap resamples, with replacement and within each budget, the rows of the data the fits use. "
        f"In the code those rows are the 26 cell means, not individual runs {C} "
        f"{src('code: analysis.py analyze, both = cell means; fits.py bootstrap case_strat')}; the protocol, the report "
        f"and the walkthrough say 'runs' {src('PROTOCOL.md §2.5; FR p. 15; WT p. 29')} (Section 15, g1). Duplicated cells "
        f"reduce the number of distinct sizes, so some resamples cannot be fitted: {pc(F['case_degenerate_frac'], 1)} "
        f"were degenerate, and the IsoFLOP case bootstrap accepts a budget with three sizes instead of four {C} "
        f"{src('summary.json; code: analysis.py stat_case iso_min_sizes=3')}."))
    A(H2("10.3 Which interval is reported"))
    A(table([["Estimate", "Point", "Noise bootstrap", "width", "Case bootstrap", "width", "Reported"],
             ["surface a", g(F["a_nonemb_exact"]), f"[{ex.loc['a_nonemb_exact', 'noise_lo']:.3f}, "
              f"{ex.loc['a_nonemb_exact', 'noise_hi']:.3f}]", g(wn_s), f"[{ex.loc['a_nonemb_exact', 'case_lo']:.3f}, "
              f"{ex.loc['a_nonemb_exact', 'case_hi']:.3f}]", g(wc_s), "case"],
             ["IsoFLOP a", g(F["a_isoflop"]), f"[{ex.loc['a_isoflop', 'noise_lo']:.3f}, {ex.loc['a_isoflop', 'noise_hi']:.3f}]",
              g(wn_i), f"[{ex.loc['a_isoflop', 'case_lo']:.3f}, {ex.loc['a_isoflop', 'case_hi']:.3f}]", g(wc_i), "case"]],
            [1, 0.7, 1.3, 0.6, 1.3, 0.6, 0.8], align_right=(1, 3, 5)))
    A(P(f"{C} {src('results/tables/exponents.csv')} The rule is fixed in advance: the wider interval, unless more "
        f"than half of the case resamples are degenerate {C} {src('PROTOCOL.md §2.5')}. Reporting the wider is the "
        f"conservative choice when neither bootstrap is clearly right {I}. For IsoFLOP the case interval wins by only "
        f"{wc_i - wn_i:.3f}; had the noise interval been used, its lower edge would be {ex.loc['a_isoflop', 'noise_lo']:.3f} "
        f"and the point would sit near the bottom of it, because those resamples are pulled towards the surface "
        f"(Section 15, e)."))
    A(figure(figp["boot"], "Figure 6. The 2,000 bootstrap estimates of a from each method (results/tables/"
             "bootstrap_*_draws.npy). Dashed lines: 2.5th and 97.5th percentiles. Solid: point estimate. Dotted: 0.5. "
             "The noise-bootstrap IsoFLOP draws sit to the right of the IsoFLOP point because they are generated "
             "from the surface.", 1.0))
    A(H2("10.4 Paired differences"))
    A(P(f"Inside each noise resample all four conventions are refitted to the same perturbed data, so the difference "
        f"Δa between two conventions is computed draw by draw. Noise common to both cancels, and the intervals of Δa "
        f"come out about ±0.01 wide even though each a has an interval about 0.3 wide {C} "
        f"{src('FR p. 15; code: analysis.py conv_rows')}. This is the basis of rule R4 (Section 11)."))
    A(H2("10.5 The coverage test, and why misfit makes intervals too narrow"))
    A(P(f"On {int(ms.n_sets.iloc[0])} synthetic datasets drawn from the fitted surface (so the true a = "
        f"{F['a_nonemb_exact']:.3f} is known), the noise-bootstrap interval contained the truth in "
        f"{int(round(ms.coverage.iloc[0] * ms.n_sets.iloc[0]))} cases: 94% coverage {C} "
        f"{src('FR p. 15; results/tables/misspec.csv')}. With 100 datasets the sampling error of a coverage estimate "
        f"is √(0.95 × 0.05 / 100) = 2.2 points, so 94% is consistent with the nominal 95% {I}. Adding a short-run "
        f"penalty to the synthetic data biased a upwards by at most {F['c4_kappa0.09_bias']:.3f} and kept coverage "
        f"between 0.93 and 0.95 {C} {src('RP p. 6')}."))
    A(P(f"That test only covers data generated by the same formula. The real data are not: the RMS residual "
        f"({pc(F['rms_log_resid_headline'])}) is more than twice the largest noise of a cell mean "
        f"({pc(F['sigma_cell_mean_max'])}), and the residuals are organised by budget, −1.87% at 10<super>12</super>, "
        f"+2.30% at 3·10<super>12</super>, +1.14% at 10<super>13</super>, near zero above {C} {src('FR p. 21')}. A "
        f"bootstrap that regenerates data from the fitted formula makes every replicate well-specified, so its spread "
        f"reflects noise but not the doubt about the formula itself; and independent noise at the RMS level does not "
        f"reproduce errors that move together within a budget {I}. Hence the report's conclusion that the surface "
        f"intervals are probably too narrow, and its choice of the range across methods as the headline {C} "
        f"{src('FR p. 21–22')}."))

    # ================================================================ 11
    A(H1(11, "Pre-registration and the rules R1–R6",
         "What this step is for: the design, the analysis and the wording of every verdict were written down and "
         "frozen before the main results existed, so they could not be tuned to the results."))
    A(P(f"PROTOCOL.md fixed the grid, the fits, the bootstraps and six decision rules, and was tagged protocol-v1 in "
        f"git before the 109 frozen runs; the rules had been amended during planning and the amended form is the one "
        f"frozen {C} {src('FR p. 8, p. 16; PROTOCOL.md §3')}. Every later change is a dated post-freeze entry in "
        f"CHANGELOG.md {C}."))
    A(table([["Rule", "What it says", "Applied here"],
             ["R1", "A slice is a power law if dropping the offset worsens the RMS fit by less than the noise of a slice "
              "point", f"L vs N: holds (exponent {F['L_vs_N_alpha_no_offset']:.3f} over {F['L_vs_N_decades']:.2f} "
              f"decades). L vs D: 'not a clean power law (curvature)'"],
             ["R2", "Report the full-data point estimate with the headline interval", "every row of Table 4.3"],
             ["R3", "'Consistent with X' if X's value is inside the interval and the other is not; 'cannot "
              "distinguish' if both; 'between the two' if inside (0.5, 0.73); otherwise 'outside both'",
              f"surface [{F['a_nonemb_exact_lo']:.3f}, {F['a_nonemb_exact_hi']:.3f}]: consistent with Kaplan. IsoFLOP "
              f"[{F['a_isoflop_lo']:.3f}, {F['a_isoflop_hi']:.3f}]: consistent with Kaplan, {F['a_isoflop_lo'] - 0.5:.3f} "
              f"above 0.5"],
             ["R4", "A convention effect is claimed only if the 95% interval of the paired Δa excludes 0",
              "all three excluded 0: 'convention effect detected'"],
             ["R5", "If seed noise exceeds 1% (per-run upper bound, and the sd of cell means), differences in exponents "
              "below 0.1 are not interpreted", f"per-run {pc(F['sigma_seed'])} (upper {pc(F['sigma_seed_upper95'])}): fails;"
              f" cell means {pc(F['sigma_cell_mean_max'])}: passes"],
             ["R6", "An IsoFLOP vertex counts only if strictly inside the tested sizes", "4 of 5 budgets accepted"]],
            [0.45, 2.6, 2.4]))
    A(P(f"{C} {src('FR p. 16, Table 3.4; PROTOCOL.md §3; summary.json R5_pass, R5_pass_on_cell_means')}"))
    A(figure(figp["r3"], "Figure 7. Rule R3 read off four intervals. The verdict depends only on which of 0.5 and "
             "0.73 lie inside the bar.", 0.96))
    A(H2("11.1 What pre-registration does and does not protect against"))
    A(bullets([
        f"<b>It protects against</b> choosing, after seeing results, the estimator, the subset of cells, the interval "
        f"method or the wording that gives the most striking answer. With this many reasonable choices (Section 12 has "
        f"35 estimates) that risk is real. {I}",
        f"<b>It does not protect against</b> a wrong model form (the surface misfits; Section 10.5), bugs (that is what "
        f"the tests are for), or rules that were poorly chosen. Example: R3 uses 0.73 as Kaplan's value, but Kaplan's "
        f"like-for-like value for a fixed-batch design like ours is 0.88 {C} {src('FR p. 4')}. The IsoFLOP interval "
        f"[{F['a_isoflop_lo']:.3f}, {F['a_isoflop_hi']:.3f}] contains 0.73 but not 0.88 {C} "
        f"{src('RP p. 4, Table 1 last column')}. Read with 0.88, it would contain neither reference value. {I}",
        f"<b>It does not cover</b> the post-freeze addendum; that was declared in writing before it was run, which is "
        f"the next best thing, and its results are shown beside the frozen ones {C} {src('FR p. 18; RP p. 3')}.",
        f"<b>No predictions were recorded</b> before the freeze {C} {src('PROTOCOL.md §5; RP p. 3, p. 8; FR p. 28')}. "
        f"So nobody can say whether the result surprised the team, and nothing about it can be called a confirmed "
        f"prediction. {I}"]))

    # ================================================================ 12
    A(H1(12, "Results walkthrough",
         "What this step is for: how to read each table and figure of the report, what each one supports, and what "
         "it does not."))
    A(figure(FIGS / "fig3_isoflop.png", "Figure 8 (= FR Figure 4.1). Cell means against N at each budget with the "
             "IsoFLOP parabolas; vertical lines mark minima accepted under R6.", 0.74))
    rows = [["Report item", "How to read it", "Supports", "Does not support"],
            ["Table 4.1 seed noise (p. 18)", "sd of the loss between seeds of the same cell, pooled per budget",
             f"noise falls with budget; per-run {pc(F['sigma_seed'])}, so R5 fails", "anything about 10¹⁴ before the "
             "addendum (sd borrowed)"],
            ["Fig. 4.1, Table 4.2 (p. 19)", "each valley's bottom is that budget's best size",
             "N<sub>opt</sub> grows with C at every step", "a precise 10¹⁴ minimum (flat, single seeds)"],
            ["Table 4.3 (p. 20)", "point estimate and 95% interval; R3 verdict",
             f"surface {F['a_nonemb_exact']:.3f}: consistent with Kaplan; 0.5 excluded",
             "'Kaplan is right'; the IsoFLOP verdict (flips with the addendum)"],
            ["Fig. 4.2 (p. 20)", "slopes of N<sub>opt</sub> and D<sub>opt</sub> against C", "model-heavy allocation",
             "an extrapolation to large C"],
            ["Fig. 4.3 (p. 21); RP Table 1", "35 estimates, every variant", f"range {F['range_a_min']:.3f}–"
             f"{F['range_a_max']:.3f}; all points above 0.5", f"'every interval excludes 0.5' ({n_ex} of 35 do)"],
            ["Fig. 4.4 (p. 22)", "surface residual per cell against steps", "misfit is organised by budget",
             "'misfit = short runs only'"],
            ["Table 4.4 (p. 22)", "Δa per convention, paired", "small detectable shifts (≤ 0.031)",
             "convention explaining the gap to 0.5"],
            ["Fig. 4.5 (p. 23)", "slices: L against N at 15M, L against D for (4,80)", "a power law in N (R1)",
             "a clean power law in D"],
            ["Table 4.5 (p. 24)", "one text sample per model", "an illustration of what the losses mean",
             "any measurement (single draws)"],
            ["Table 4.6, Fig. 4.6 (p. 24–25)", "our values beside the papers', with definitions", "0.88 inside our "
             "headline interval", "comparing absolute losses or E, A, B"],
            ["Table A.1 (p. 29)", "every cell's mean loss, D, steps, seeds", "all inputs to the fits", "—"]]
    A(table(rows, [1.25, 1.6, 1.55, 1.6], font=8.1))
    A(figure(figp["range"], "Figure 9. All 35 estimates of a sorted by point estimate (from results/tables/"
             "range_table.csv; the three rows without a point estimate are left out, as in RP Table 1).", 0.84))
    A(box([f"<b>Supported.</b> At {F['design_N_min']:,}–{F['design_N_max']:,} non-embedding parameters on character-"
           f"level text8, every estimate of a lies between {F['range_a_min']:.3f} and {F['range_a_max']:.3f}, above "
           f"0.5; the pre-registered estimate {F['a_nonemb_exact']:.3f} [{F['a_nonemb_exact_lo']:.3f}, "
           f"{F['a_nonemb_exact_hi']:.3f}] is 'consistent with Kaplan' under R3 and contains 0.88 {C} "
           f"{src('FR p. 25, p. 27')}.",
           f"<b>Not supported.</b> That Kaplan's allocation holds for large models; that Chinchilla is wrong at its "
           f"scale; any explanation of why a is large here, because none of the candidate causes was varied {C} "
           f"{src('FR p. 25; RP p. 7–8')}."], title="The result in two sentences", color=PALE))

    # ================================================================ 13
    A(H1(13, "Verification and reproducibility",
         "What this step is for: the evidence that the code does what the report says, that the numbers in the "
         "documents come from the results, and that someone else could regenerate them."))
    A(table([["Test", "What it checks"],
             ["T1, T2", "splits are disjoint, vocabulary from training data only; a run never repeats a window"],
             ["T3, T11", "changing future characters leaves earlier predictions unchanged (causality); attention equals a "
              "hand-written version"],
             ["T6, T7", "parameter and FLOP counts equal the hand-derived values (Sections 3 and 4)"],
             ["T8", "learning rate at warmup end, mid-run and last step equals hand-computed values"],
             ["T9, T10", "a run stopped half-way and resumed is bit-identical; the same seed gives the same curve"],
             ["T12–T15", "fits recover known exponents from synthetic data; bootstrap intervals cover the truth"],
             ["T16", "every planned run has exactly one finished record"]], [0.7, 4.3]))
    A(P(f"{C} {src('FR p. 17, Table 3.6')} For the most important tests the team also checked that they fail on a "
        f"deliberately broken version of the code, for example with the causal mask removed {C} {src('FR p. 17')}: a "
        f"test that cannot fail proves nothing. The suite was rerun for this guide: 96 passed, 1 slow test deselected "
        f"{C} {src('.venv pytest, run on the day this guide was built')}."))
    A(P(f"<b>Number checker.</b> The analysis writes every reported number to results/facts.json with the table, row "
        f"and column it came from; scripts/check_numbers.py rejects any document containing a number not traceable to "
        f"that file, the verified paper sheet or the reference list; the report passes {C} {src('FR p. 17')}. "
        f"<b>Paper values.</b> All 35 values compared with were read from the PDFs with page and table, and cross-"
        f"checked with a second PDF text engine {C} {src('RP p. 9–10; BR')}."))
    A(P(f"<b>Fresh-clone rebuild.</b> The repository was cloned into an empty folder, a new environment installed, and "
        f"the analysis rerun: 92 tests passed; 23 of 24 result tables were byte-identical; the 24th, runs.csv, differed "
        f"because the committed copy was stale (it lacked the 7 addendum rows) and feeds no fit; it was replaced, and "
        f"all 452 facts then matched {C} {src('docs/REPRO.md')}. The training runs were not repeated; their JSON records "
        f"were inputs {C} {src('docs/REPRO.md')}. So the rebuild shows the analysis is reproducible from the records, "
        f"not that retraining would give the same records; runs are seeded (T10), which makes that likely on the same "
        f"software but untested here {I}."))

    # ================================================================ 14
    A(H1(14, "Weaknesses and likely viva questions",
         "What this step is for: the points an examiner is most likely to press, and an honest answer to each that "
         "stays within what the data show."))
    A(H2("14.1 Weaknesses, most serious first"))
    A(bullets([
        f"The surface misfits the smallest budgets (RMS {pc(F['rms_log_resid_headline'])} against noise "
        f"{pc(F['sigma_cell_mean_max'])}), so its intervals are probably too narrow {C}.",
        f"The answer depends on the estimator: surface {F['a_nonemb_exact']:.3f}, IsoFLOP {F['a_isoflop']:.3f}, range "
        f"{F['range_a_min']:.3f}–{F['range_a_max']:.3f}; {35 - n_ex} of 35 intervals include 0.5 {C}.",
        f"IsoFLOP is fragile at 10<super>14</super>: single seeds, a flat valley, a verdict that flips with one extra "
        f"seed, and a two-seed minimum at the smallest testable size {C} {src('RP p. 4, p. 6')}.",
        f"The slope comes from four core budgets spanning log<sub>10</sub>(10<super>14</super>/3·10<super>12</super>) = "
        f"{math.log10(1e14 / 3e12):.2f} decades; leaving one budget out moves the surface estimate by up to "
        f"{max(F['loo_original_a_surface_max'] - F['a_nonemb_exact'], F['a_nonemb_exact'] - F['loo_original_a_surface_min']):.3f} "
        f"(range {F['loo_original_a_surface_min']:.3f}–{F['loo_original_a_surface_max']:.3f}) {C} {src('FR p. 21')}.",
        f"Learning rates come from a formula with R² = 0.42 and are extrapolated at 10<super>14</super> {C}.",
        f"R3's Kaplan reference is 0.73, while the like-for-like value for our fixed batch is 0.88 {C}/{I} (Section 11.1).",
        f"Scale: four orders of magnitude below the papers, one corpus, characters, context 128, CPU {C} {src('FR p. 25, p. 27')}.",
        f"No predictions recorded before the freeze; the batch size came from a fallback rule {C} {src('FR p. 28')}."]))
    A(H2("14.2 Questions and model answers"))
    qa = [
        ("Why not just use 6N like everyone else?",
         f"Because at our size attention costs a third as much as the weights: f/6N is {fpt(2, 32) / (6 * n232):.2f} for "
         f"the smallest model and {fpt(8, 160) / (6 * nparams(8, 160)[0]):.2f} for the largest. The ratio is about "
         f"n<sub>ctx</sub>/(12d), negligible for big d. We report both: a = {F['a_nonemb_exact']:.3f} exact, "
         f"{F['a_nonemb_6N']:.3f} with 6N."),
        ("So was Kaplan right?",
         "We can't say, and the report doesn't claim it. At our scale the pre-registered estimate is consistent with "
         "Kaplan's value under our rule, every estimate is above 0.5, but intervals are wide, the value depends on the "
         "method, and Porian et al. show procedure can move a by 0.35 at large scale."),
        ("Why is your a larger than Chinchilla's?",
         "We don't know; we varied none of the candidate causes. Candidates the report lists: a loss formula that misfits "
         "the smallest budgets, a learning-rate model that explains 42% of the variation, a scale ten thousand times "
         "smaller, character tokens. Counting conventions moved a by at most 0.031, so they are not the explanation."),
        ("Why two estimators, and why do they disagree?",
         "IsoFLOP uses only the cells at each budget and a local parabola; the surface uses all 26 cells and one global "
         "formula. When the formula misfits, they can differ. Reporting both, and the range across 35 variants, shows "
         "how much the answer depends on that choice."),
        ("What does [0.636, 0.958] mean?",
         "Across resampled datasets, 95% of refits gave a between those values. It is a statement about the procedure's "
         "variability, and because the surface misfits, it is probably too narrow."),
        ("R4 says 'convention effect detected'. Why do you say there is no effect?",
         f"Both rules were fixed in advance. R4 is a necessary condition: the paired interval excludes zero, so a shift "
         f"is detectable. R5 says differences below 0.1 are not interpreted when noise exceeds 1%. The shifts are "
         f"{sg(F['delta_a_point_total_exact'])} to {sg(F['delta_a_point_nonemb_6N'])}: real but small, about a tenth of "
         f"the gap between our {F['a_nonemb_exact']:.3f} and 0.5. Say 'small, detectable, too small to explain the gap'."),
        ("Why is 10¹² not used for IsoFLOP?",
         "Only two sizes fit the 1M–90M window there; a parabola needs at least three points and our rule needs four. "
         "It still enters the surface fit."),
        ("Why geometric means over seeds?",
         "Noise is roughly proportional to the loss, and the fits work on log loss; the geometric mean is the mean in "
         "log space, so it matches the fitting scale. (This reason is the guide's inference; the report states only "
         "that the geometric mean is used.)"),
        ("How do you know the code is right?",
         "Unit tests against hand-derived values (parameter and FLOP counts, learning-rate schedule), a causality test, "
         "bit-identical resume, fits that recover known exponents, and checks that key tests fail on broken code. A "
         "fresh clone reproduced every analysis table."),
        ("What was the most important thing the pilot found?",
         "That tying batch size to data size makes the loss track the number of optimiser steps: one cell moved 0.22 "
         "nats, 7.3 times the noise, from the batch alone. A scaling law fitted to those runs would have described the "
         "optimiser."),
        ("Why character-level text8?",
         "It is small, clean, has a 27-symbol vocabulary that makes embeddings a tiny share of the model, and is "
         "affordable on a CPU. The cost is that characters carry less information than word pieces, so absolute losses "
         "cannot be compared with the papers."),
        ("What would you do with a GPU?",
         "Models one to two orders of magnitude larger, learning rate and batch tuned per size, a word-piece tokeniser "
         "and a second corpus, and Hoffmann's first approach, to see whether a moves towards 0.5."),
        ("Did you use AI tools?",
         "Answer with the same account the team gave the guide. The repository's AI_USAGE.md lists which files a coding "
         "agent produced. Be ready to explain any part of the code or analysis you are asked about; this guide exists "
         "for that.")]
    for q, a in qa:
        A(KeepTogether([P(q, "q"), P(a)]))

    # ================================================================ 15
    A(H1(15, "Issues found in the documents",
         "What this step is for: problems an examiner could find, each checked against the documents and the code, "
         "with the evidence and a suggested fix."))

    def issue(tag, title, body, verdict):
        A(box(body + [f"<b>Verdict.</b> {verdict}"], title=f"({tag}) {title}", color=WARN, keep=False))

    issue("a", "Budget range: 3·10¹² or 10¹²?",
          [f"BR says '26 combinations of compute budget (3e12 to 1e14 FLOPs) and model size, run as 89 runs'. FR says "
           f"'26 combinations of compute budget (10<super>12</super> to 10<super>14</super> FLOPs)' {src('FR p. v, p. 11')}. "
           f"RP separates core budgets 3·10<super>12</super>–10<super>14</super> from a supplementary 10<super>12</super> "
           f"{src('RP p. 2')}. {C}",
           f"Arithmetic: the 26 cells include 2 at 10<super>12</super> with 6 seeds each. From 3·10<super>12</super> to "
           f"10<super>14</super> there are 26 − 2 = 24 cells and 89 − 12 = 77 runs.",
           f"What the code does: the surface is fitted to all 26 cells; the slope a is taken over the four core budgets; "
           f"IsoFLOP cannot use 10<super>12</super> {C} {src('code: analysis.py analyze')}."],
          "BR is inconsistent: its budget range describes 24 cells, its cell and run counts describe 26. Fix BR to "
          "'10¹² to 10¹⁴' (or '24 combinations, 77 runs, plus a supplementary 10¹² budget'). FR and RP are consistent "
          "with the code.")
    issue("b", "R4 detects a convention effect; R5 is used to set it aside",
          [f"FR Table 4.4 marks all three conventions 'convention effect detected' and then claims 'no practical effect' "
           f"under R5 {src('FR p. 22')}; RP: 'no convention effect is claimed' {src('RP p. 7')}. {C}",
           f"The logic: R4 is worded 'only if', a necessary condition, not a sufficient one. R5 is a separate, also "
           f"pre-registered materiality rule. Applying both as written is not post hoc. {I}",
           f"Weak points. (1) R5's threshold comes from unpaired noise, but Δa is paired: the common noise cancels, which "
           f"is why its interval is ±0.01 wide; using a 0.1 threshold on a paired quantity throws that precision away. "
           f"(2) R5 is 'evaluated on the pooled per-run seed sd and on the sd of cell means'; the fits use cell means, "
           f"whose sd ({pc(F['sigma_cell_mean_max'])}) passes the 1% test {C} {src('PROTOCOL.md §3; summary.json')}. "
           f"Treating the per-run failure as decisive is one reading of an ambiguous rule. {I}",
           f"The conclusion survives on magnitude alone: the largest shift, {abs(F['delta_a_point_total_exact']):.3f}, is "
           f"{abs(F['delta_a_point_total_exact']) / (F['a_nonemb_exact'] - 0.5):.0%} of the gap {F['a_nonemb_exact']:.3f} − "
           f"0.5 = {F['a_nonemb_exact'] - 0.5:.3f}. {I}"],
          "Defensible if worded as 'a small but detectable shift of −0.031 to −0.008, far too small to explain the gap to "
          "0.5'. 'No convention effect' and 'ruled out' (FR p. 25) overstate what R4 found.")
    issue("c", "'Noise in single runs' listed as ruled out",
          [f"FR: 'Two explanations can be ruled out: the counting convention …, and noise in single runs, which the "
           f"replicate seeds and the bootstraps account for' {src('FR p. 25')}. {C}",
           f"In the frozen analysis every 10<super>14</super> cell had one seed and borrowed its noise from "
           f"3·10<super>13</super> ({pc(F['noise_sd_3e+13'])}) {C} {src('code: analysis.py budget_noise; facts')}. The "
           f"addendum measured {pc(F['add_sd_1e14'])} with 5 degrees of freedom (95% upper bound "
           f"{F['add_sd_1e14']:.4f} × √(5 / χ²<sub>0.025,5</sub>) = {pc(up5)}, computed here; FR Table 4.1 prints '–').",
           f"With the second seeds: surface {F['a_nonemb_exact']:.3f} → {F['rt_addendum_all_cells_a_surface']:.3f} "
           f"(verdict unchanged); IsoFLOP {F['a_isoflop']:.3f} → {F['rt_addendum_all_cells_a_isoflop']:.3f} and "
           f"'consistent with Kaplan' → 'cannot distinguish'; the last local slope {loc[2]:.3f} → "
           f"{F['c1_addendum_3e+13_1e+14']:.3f}; the 10<super>14</super> minimum moved to (3,80) {C} {src('RP p. 4, p. 6')}.",
           f"The noise bootstrap perturbs every cell by {pc(F['rms_log_resid_headline'])}, more than any measured cell "
           f"noise, so single-run noise is inside the surface intervals {I}."],
          "Supported for the surface estimate: one extra seed per 10¹⁴ cell moved it by 0.016. Not supported for "
          "IsoFLOP, whose verdict changed. Reword to 'single-run noise does not explain the large surface estimate; the "
          "IsoFLOP estimate is sensitive to it'.")
    issue("d", "How many of the 35 intervals exclude 0.5?",
          [f"FR: '23 of the 35 intervals exclude 0.5' {src('FR p. 20')}. Counted from RP Table 1 {src('RP p. 4–5')} and "
           f"from results/tables/range_table.csv: {n_ex} of {len(r35)}. {C}",
           "By method: " + "; ".join(f"{m.replace('a_', '')} {int((~r35[r35.method == m]['contains_0.5']).sum())} of "
                                     f"{int((r35.method == m).sum())}" for m in ("a_surface", "a_isoflop", "a_isoflop_local"))
           + ".",
           f"The range table has {len(rt)} rows; {len(rt) - len(r35)} (local IsoFLOP, grid + addendum, without one of "
           f"3·10<super>12</super>, 10<super>13</super>, 3·10<super>13</super>) have no point estimate and are left out of "
           f"the 35. FR's description of the variants (3 methods × 6 subsets × 2 datasets, plus 2) implies 38 and does "
           f"not mention the 3. {C}"],
          "23 of 35 is correct. Add one sentence saying three variants were not estimable.")
    iso_noise_rows = rt[(rt.method == "a_isoflop") & (rt.interval == "noise")]
    pos = ((iso_noise_rows.point - iso_noise_rows.lo) / (iso_noise_rows.hi - iso_noise_rows.lo))
    issue("e", "The IsoFLOP verdict and the surface-centred noise bootstrap",
          [f"The IsoFLOP verdict changes with the addendum seeds: [{F['a_isoflop_lo']:.3f}, {F['a_isoflop_hi']:.3f}] "
           f"'consistent with Kaplan' → [{F['rt_addendum_all_cells_a_isoflop_lo']:.3f}, "
           f"{F['rt_addendum_all_cells_a_isoflop_hi']:.3f}] 'cannot distinguish' {C} {src('FR p. 19–20; RP p. 4')}.",
           f"The noise bootstrap is centred on the fitted surface {C} {src('code: analysis.py center; RP p. 8')}, so its "
           f"IsoFLOP resamples are pulled towards the surface's larger a. The headline IsoFLOP interval is the case "
           f"bootstrap and is not affected {C} {src('exponents.csv')}. But {len(iso_noise_rows)} IsoFLOP variant rows use "
           f"the noise interval, and in them the point sits {pos.min():.0%} to {pos.max():.0%} of the way up from the "
           f"lower edge, e.g. {iso_noise_rows.point.iloc[0]:.3f} [{iso_noise_rows.lo.iloc[0]:.3f}, "
           f"{iso_noise_rows.hi.iloc[0]:.3f}] {C} {src('range_table.csv; RP p. 5')}. Their 'consistent with Kaplan' "
           f"rests on surface-centred intervals.",
           f"RP lists this as a limitation {src('RP p. 8')}; FR does not mention it."],
          "Confirmed. Add RP's limitation to FR §5.3. In the viva, describe the IsoFLOP verdict as marginal, and as "
          "'cannot distinguish' once the addendum seeds are included.")
    issue("f", "AI-use statement",
          [f"RP Appendix C is an unfilled template: '[TEAM: complete according to the department's policy before "
           f"submission …] Draft: a coding agent (Claude Code) wrote the code, ran the experiments and drafted this "
           f"report under the team's direction …' {src('RP p. 10')}. RP p. 1 and BR still read '[Team member names]'. {C}",
           f"FR contains no AI-use statement; the CHANGELOG records that it was removed because the team had already "
           f"disclosed AI use to the professor {C} {src('CHANGELOG.md 2026-11-12, 2026-11-24')}. FR's declaration states "
           f"that the work 'is original and has been done by us' {src('FR p. iii')}. AI_USAGE.md lists the files the agent "
           f"produced {C}.",
           f"The department's AI-use policy is not in the documents {U}."],
          "The team must make sure that whatever is submitted or circulated carries an accurate statement under the "
          "department's policy, consistent with what was disclosed. Do not circulate RP or BR with the placeholders.")
    issue("g", "Other inconsistencies",
          [f"<b>g1.</b> The case bootstrap resamples cell means within each budget {src('code: analysis.py, fits.py')}; "
           f"PROTOCOL.md §2.5, FR p. 15 and WT p. 29 say it resamples runs. {C}",
           f"<b>g2.</b> 'Five sizes … six amounts of data … two seeds per point (20 runs)' {src('FR p. 11')} needs the "
           f"shared (4,80) point at 15M, which is not mentioned (Section 5). {C}",
           f"<b>g3.</b> 'The rule on its own gave the smallest model only two warmup steps' {src('FR p. 12')} holds for "
           f"the original 16,384-character batch, not the final 1,024 ({math.ceil(t232 / tps)} steps). {C}",
           f"<b>g4.</b> 'Perturbs each cell by its own measured noise level' {src('FR p. 15')}: in the code the noise is "
           f"the budget's pooled sd / √seeds, floored at the {pc(F['rms_log_resid_headline'])} misfit, and the floor binds "
           f"for all 26 cells. {C}",
           f"<b>g5.</b> RP p. 6, in the leave-one-budget-out paragraph: 'Not every surface variant excludes 0.5'. All 10 "
           f"leave-one-out surface intervals exclude 0.5; only the two 'steps ≥ 2,500' surface variants include it. {C}",
           f"<b>g6.</b> RP p. 8: 'A fresh-clone re-run reproduced every table byte for byte.' REPRO.md: 23 of 24 tables "
           f"identical at first; runs.csv was stale and replaced; training not rerun. {C}",
           f"<b>g7.</b> FR p. v gives '24,736 to 2,460,320 parameters' without saying non-embedding (total: "
           f"{t232:,} to {nparams(8, 160)[2]:,}). {C}",
           f"<b>g8.</b> FR Table 4.1 leaves the 10<super>14</super> upper bound as '–'; with 5 degrees of freedom it is "
           f"{pc(up5)} (computed here). Minor. {I}",
           f"Checked and consistent across the four documents: 89 grid and 20 slice runs, 109 frozen, 7 addendum, 257 "
           f"in all; N and FLOPs for every size; 0.596–0.911; 0.832 [0.636, 0.958]; 0.659 [0.502, 0.869]; local "
           f"exponents; 2.6% test gap; 35 verified paper values. {C}"],
          "None of these changes a result; g1, g3 and g4 are descriptions that do not match the code and are the ones "
          "an examiner reading the code would find.")

    # ================================================================ 16
    A(PageBreak())
    A(H1(16, "Glossary and cheat sheet",
         "What this step is for: definitions to look up, and one page of numbers to know by heart."))
    gl = [["Term", "Meaning in this project"],
          ["nat", "unit of loss with the natural log; 1 nat = 1/ln 2 = 1.443 bits"],
          ["cell", "one (budget, model size) pair; 26 of them"],
          ["cell mean", "geometric mean of a cell's final validation losses over its seeds"],
          ["non-embedding N", "parameters excluding the token and position tables; L(12d² + 2d) + d"],
          ["FLOPs per character f", "3(2N + 2·L·n<sub>ctx</sub>·d + 2·V·d)"],
          ["a, b", "slopes of ln N<sub>opt</sub> and ln D<sub>opt</sub> against ln C"],
          ["IsoFLOP", "fix C, vary N, take the parabola's vertex"],
          ["surface", "L = E + A/N<super>α</super> + B/D<super>β</super> fitted to all cells"],
          ["frontier", "the surface's best (N, D) at each budget"],
          ["Huber loss", "squared for small residuals, linear for large; δ = 10⁻³"],
          ["L-BFGS-B", "quasi-Newton optimiser with bounds; 60 random starts"],
          ["noise bootstrap", "resample by adding noise to the surface's predictions"],
          ["case bootstrap", "resample cells with replacement within each budget"],
          ["paired Δa", "difference between conventions computed within each resample"],
          ["coverage", "how often a 95% interval contains the truth on synthetic data"],
          ["R1–R6", "pre-registered decision rules (Section 11)"],
          ["pre-registration", "design, analysis and rules frozen before data (tag protocol-v1)"],
          ["addendum", "7 post-freeze runs, declared before running"],
          ["slice", "fixed D (L vs N) or fixed size (L vs D) for RQ1 and RQ2"],
          ["minimax regret", "choose the option whose worst-case shortfall is smallest"],
          ["warmup", "steps over which the learning rate rises linearly to its peak"],
          ["single pass", "no training window is used twice in a run"]]
    A(table(gl, [1.3, 4.2], font=8.2))
    A(CondPageBreak(14 * cm))
    A(P("Cheat sheet", "h2x"))
    cs = [["Item", "Value", "Source"],
          ["Corpus, symbols, splits", "text8; 27; 90M / 5M / 5M contiguous", "FR p. 9"],
          ["Sizes", f"8, from (2,32) N = {F['design_N_min']:,} to (8,160) N = {F['design_N_max']:,}", "FR Table 3.2"],
          ["Context, batch", "128 characters; 1,024 characters per step", "FR Table 3.3"],
          ["f for (2,32)", f"{F['design_fpt_2x32']:,}; attention 24% of f, +33% over 6N; head 2.6%", "FR p. 11"],
          ["Budgets", "10¹², 3·10¹², 10¹³, 3·10¹³, 10¹⁴ (first one supplementary)", "FR p. 11; RP p. 2"],
          ["Feasible D", "1M to 90M characters", "FR p. 11"],
          ["Cells; seeds", "26 = 2+5+7+7+5; seeds 6, 6, 4, 2, 1", "FR p. 11, Table 4.1"],
          ["Runs", "89 grid + 20 slice = 109 frozen; +7 addendum; 257 records", "FR p. 18"],
          ["LR model", "ln η = 3.250 − 0.346 ln N − 0.282 ln D; R² 0.42; 13 cells", "FR Eq. 3.6"],
          ["Pilot batch artefact", "1.637 / 1.774 / 1.996 nats; 0.22 nats = 7.3× 2 sd", "FR p. 13"],
          ["Batch choice", "1,024 by minimax regret, worst case 1.19%", "FR p. 14"],
          ["Seed noise", f"per run {pc(F['sigma_seed'])} (upper {pc(F['sigma_seed_upper95'])}, 63 df); cell mean ≤ "
                         f"{pc(F['sigma_cell_mean_max'])}; 10¹⁴ {pc(F['add_sd_1e14'])}", "FR p. 18"],
          ["Headline (surface)", f"a = {F['a_nonemb_exact']:.3f} [{F['a_nonemb_exact_lo']:.3f}, "
                                 f"{F['a_nonemb_exact_hi']:.3f}]; b = {F['b_nonemb_exact']:.3f}; consistent with Kaplan",
           "FR Table 4.3"],
          ["IsoFLOP", f"a = {F['a_isoflop']:.3f} [{F['a_isoflop_lo']:.3f}, {F['a_isoflop_hi']:.3f}]; with addendum "
                      f"{F['rt_addendum_all_cells_a_isoflop']:.3f}, cannot distinguish", "FR Table 4.3"],
          ["IsoFLOP minima", "53,021; 104,905; 209,143; 540,902", "FR Table 4.2"],
          ["Local exponents", f"{loc[0]:.3f}, {loc[1]:.3f}, {loc[2]:.3f}", "FR p. 21"],
          ["Range", f"{F['range_a_min']:.3f}–{F['range_a_max']:.3f} over 35 estimates; {n_ex} exclude 0.5", "FR p. 20"],
          ["Surface fit", f"α {al:.3f}, β {be:.3f}, E {F['E']:.3f}; RMS {pc(F['rms_log_resid_headline'])}", "FR p. 21, 23"],
          ["Conventions", "Δa −0.031 to −0.008 (R4 detected; R5 not interpreted)", "FR Table 4.4"],
          ["Power laws", "L vs N exponent 0.068 (power law); L vs D curved", "FR p. 23"],
          ["Test split", "2.6% above validation; correlation 0.9999", "FR p. 23"],
          ["LR check at 10¹⁴", "×0.5: 1.99% worse; ×2: 0.91% worse", "FR p. 21"],
          ["Papers", "Kaplan 0.73 / 0.88; Hoffmann 0.50, 0.49, 0.46; Porian 0.864 → 0.518", "FR Ch. 2"],
          ["Coverage", "94% on 100 synthetic datasets", "FR p. 15"]]
    A(table(cs, [1.35, 3.3, 0.95], font=8.3))

    # ================================================================ 17
    A(H1(17, "Verification log",
         "What this step is for: every number this guide recomputed, compared with the value in the documents or the "
         "result files, and what could not be verified."))
    rows = [["Recomputed quantity", "This guide", "Documents / files", "Match"]]
    rows += [[w, o, d, "yes" if ok else "NO"] for w, o, d, ok in CHECKS]
    A(table(rows, [2.6, 1.55, 1.55, 0.45], font=7.6))
    A(P(f"All {len(CHECKS)} checks match; the build stops if any fails. The {len(frozen)} frozen runs all carry "
        f"commit {frozen.git_commit.iloc[0][:7]}, which descends from the protocol-v1 tag (checked with git merge-base). "
        f"Figures were regenerated from the result files when this PDF was built, and every page was rendered to an "
        f"image and inspected."))
    A(KeepTogether([H2("Not verified"), bullets([
        "Values taken from the four papers were not re-read from the papers for this guide; they are as printed in FR "
        "and RP, which record page and table, and the project verified them against the PDFs (RP p. 10).",
        "The department's AI-use policy and the wording of what the team disclosed to the guide.",
        "Which way an imperfect learning-rate model biases a (Section 6.2).",
        "Whether retraining from scratch reproduces the run records exactly (the fresh-clone check reran the analysis "
        "only).",
        "The claim that the matrix FLOP terms agree with PyTorch's FLOP counter (FR p. 11) was not rerun."])]))
    return flatten(st)


def main():
    with tempfile.TemporaryDirectory() as td:
        story = build(Path(td))
        doc = Doc(OUT)
        doc.multiBuild(story)
    print(f"wrote {OUT} ({len(CHECKS)} arithmetic checks, all matched)")


if __name__ == "__main__":
    main()
