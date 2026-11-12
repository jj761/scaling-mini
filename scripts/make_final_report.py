"""Final project report in the BIT Mesra template: docs/FINAL_REPORT.docx (editable) and docs/FINAL_REPORT.pdf,
plus docs/FINAL_REPORT.md (the same text, for `python tasks.py check-numbers docs/FINAL_REPORT.md`).

Every number comes from results/facts.json, docs/PAPER_EXTRACTION.csv or docs/REFERENCES.csv. Citations are numbered
in order of first appearance. Page numbers in the contents and the lists of figures and tables are read back from a
first rendering (Word, via COM) and written in on a second pass. Placeholders the team must fill in (names, roll
numbers, guide, dates) are highlighted in yellow.

    python scripts/make_final_report.py            (needs Node.js with docx in slides/, and Microsoft Word)
"""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from make_comparison import load_sheet  # noqa: E402

T, FIG, DOCS = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "docs"
DOCX, PDF, MD = DOCS / "FINAL_REPORT.docx", DOCS / "FINAL_REPORT.pdf", DOCS / "FINAL_REPORT.md"
TITLE = "Scaling Laws in Miniature: Compute-Optimal Allocation in Small Character-Level Transformers"
TEAM = json.loads((DOCS / "TEAM.json").read_text(encoding="utf-8"))      # names, roll numbers, guide: fill in once


class Report:
    def __init__(self):
        self.F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
        self.S = load_sheet()
        self.R = {r["key"]: r for r in csv.DictReader((DOCS / "REFERENCES.csv").open(encoding="utf-8"))}
        self.order: list[str] = []
        self.cover, self.front, self.body = [], [], []
        self.cur = self.body
        self.toc, self.lof, self.lot = [], [], []
        self.chapter = 0
        self.nfig = self.ntab = self.neq = self.nalg = 0

    # ---- citations and labels
    def c(self, *keys) -> str:
        nums = []
        for k in keys:
            if k not in self.R:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

    def loc(self, rid: str) -> str:
        r = self.S[rid]
        if r["status"] not in ("VERIFIED", "CORRECTED"):
            raise ValueError(rid)
        return f"p. {r['page']}, {r['table_eq_fig']}"

    def val(self, rid: str) -> str:
        return self.S[rid]["value_as_printed"]

    # ---- blocks
    def add(self, **b):
        self.cur.append(b)

    def p(self, text, **o):
        self.add(t="p", text=text, **o)

    def chap(self, title):
        self.chapter += 1
        self.nfig = self.ntab = self.neq = self.nalg = 0
        self.add(t="chapter", num=self.chapter, title=title.upper())
        self.toc.append({"level": 0, "text": f"CHAPTER {self.chapter}  {title.upper()}", "find": f"CHAPTER {self.chapter}",
                         "first_line": True, "region": "body"})

    def h2(self, text):
        self.add(t="h2", text=text)
        self.toc.append({"level": 1, "text": text, "find": text, "region": "body"})

    def h3(self, text):
        self.add(t="h3", text=text)
        self.toc.append({"level": 2, "text": text, "find": text, "region": "body"})

    def fig_label(self):
        self.nfig += 1
        return f"Figure {self.chapter}.{self.nfig}"

    def tab_label(self, prefix=None):
        self.ntab += 1
        return f"Table {prefix or self.chapter}.{self.ntab}"

    def eq_label(self):
        self.neq += 1
        return f"({self.chapter}.{self.neq})"

    def alg_label(self):
        self.nalg += 1
        return f"Algorithm {self.chapter}.{self.nalg}"

    def figure(self, label, name, caption, width_cm=15.0):
        cap = f"{label} {caption}"
        self.add(t="figure", path=str(FIG / f"{name}.png"), width_cm=width_cm, caption=cap)
        self.lof.append({"text": cap, "find": re.sub(r"<[^>]+>", "", cap)[:60]})

    def figure2(self, label, names, caption, width_cm=7.6):
        cap = f"{label} {caption}"
        self.add(t="figure2", paths=[str(FIG / f"{n}.png") for n in names], width_cm=width_cm, caption=cap)
        self.lof.append({"text": cap, "find": re.sub(r"<[^>]+>", "", cap)[:60]})

    def table(self, label, caption, rows, widths, font=10.5, align=None):
        cap = f"{label} {caption}"
        self.add(t="table", caption=cap, rows=[[str(x) for x in r] for r in rows], widths=widths, font=font, align=align)
        self.lot.append({"text": cap, "find": re.sub(r"<[^>]+>", "", cap)[:60]})

    def eq(self, label, text, keep=False):
        self.add(t="equation", text=text, num=label, keepNext=keep)


def iv(F, q, nd=3):
    return f"{F[q]:.{nd}f} [{F[q + '_lo']:.{nd}f}, {F[q + '_hi']:.{nd}f}]"


def content() -> Report:
    r = Report()
    F, c, loc, val = r.F, r.c, r.loc, r.val
    pc = lambda k, nd=2: f"{100 * F[k]:.{nd}f}%"  # noqa: E731
    rng = f"{F['range_a_min']:.3f} to {F['range_a_max']:.3f}"
    E = lambda x: f"10<sup>{x}</sup>"  # noqa: E731
    cfg_sizes = [(2, 32), (2, 48), (3, 64), (3, 80), (4, 80), (4, 112), (6, 128), (8, 160)]

    # =====================================================================================================  COVER
    G, ST = TEAM["guide"], TEAM["students"]
    who = ", ".join(f"{x['name']} ({x['roll']})" for x in ST)
    r.cur = r.cover
    r.add(t="spacer", h=500)
    r.p(f"<b>{TITLE}</b>", align="center", size=36, line=360, after=360)
    for t, o in (("A Report", {}), ("Submitted in partial fulfilment of the requirements for the", {}),
                 ("award of the Degree of", {"after": 200})):
        r.p(f"<i>{t}</i>", align="center", size=26, after=o.get("after", 0))
    r.p("<b><i>Bachelor of Technology</i></b>", align="center", size=28, after=160)
    r.p("<i>in</i>", align="center", size=26, after=160)
    r.p("<b><i>Computer Science and Engineering</i></b>", align="center", size=28, after=160)
    r.p("<i>By</i>", align="center", size=26, after=240)
    for st in TEAM["students"]:
        r.p(f"{st['name']}  ({st['roll']})", align="center", size=26, after=60)
    r.p("<i>Under the guidance of</i>", align="center", size=24, before=200, after=40)
    r.p(f"{G['name']}, {G['designation']}", align="center", size=26, after=200)
    r.add(t="logo", path=str(DOCS / "assets" / "bit_mesra_logo.png"), width_cm=3.4)
    r.add(t="spacer", h=500)
    r.p("<b>Birla Institute of Technology, Mesra</b>", align="center", size=28, after=80)
    r.p("<b>Ranchi, Jharkhand-835215</b>", align="center", size=28, after=0)

    # =====================================================================================================  FRONT
    r.cur = r.front
    r.add(t="page_title", text="APPROVAL OF THE GUIDE", before=900)
    r.p(f"Recommended that the B. Tech. Minor Project titled <b>{TITLE}</b> submitted by <b>{who}</b> is approved by me for submission. This should be accepted as fulfilling the partial requirements "
        "for the award of the Degree of Bachelor of Technology in <b>Computer Science and Engineering</b>. To the best of my "
        "knowledge, the report represents work carried out by the students in the <b>Department of Computer Science and "
        "Engineering, Birla Institute of Technology, Mesra</b>, and the content of this report does not form a basis for the "
        "award of any previous degree to anyone else.")
    r.add(t="signature", space=2600, widths=[0.4, 0.6], rightAlign="right",
          left=["<b>Date:</b>"], right=[G["name"], G["designation"],
                                        "Department of Computer Science and Engineering", "Birla Institute of Technology, Mesra"])
    r.add(t="pagebreak")
    r.add(t="page_title", text="DECLARATION CERTIFICATE", before=600)
    r.p("We certify that")
    r.add(t="numbered", style="alpha", items=[
        "The work contained in the report is original and has been done by us under the general supervision of our supervisor.",
        "The work has not been submitted to any other Institute for any other degree or diploma.",
        "We have followed the guidelines provided by the Institute in writing the report.",
        "We have conformed to the norms and guidelines given in the Ethical Code of Conduct of the Institute.",
        "Whenever we have used materials (data, theoretical analysis, and text) from other sources, we have given due credit "
        "to them by citing them in the text of the report and giving their details in the references.",
        "Whenever we have quoted written materials from other sources, we have put them under quotation marks and given due "
        "credit to the sources by citing them and giving required details in the references."])
    r.add(t="signature", space=1500, widths=[0.4, 0.6], left=["<b>Date:</b>"],
          right=[f"{x['name']} ({x['roll']})" for x in ST] + ["Department of Computer Science and Engineering",
                                                             "Birla Institute of Technology, Mesra"])
    r.add(t="pagebreak")
    r.add(t="page_title", text="CERTIFICATE OF APPROVAL", before=600)
    r.p(f"This is to certify that the work embodied in this Minor Project Report entitled “<b>{TITLE}</b>”, is carried out "
        f"by <b>{who}</b> and has been approved for the degree of Bachelor of Technology in "
        "Computer Science and Engineering of Birla Institute of Technology, Mesra, Ranchi.")
    r.add(t="spacer", h=700)
    r.p("<b>Date:</b>", align="left", after=200)
    r.p("<b>Place:</b>", align="left")
    r.add(t="signature", space=2200, widths=[0.5, 0.5], rightAlign="left",
          left=["(Chairman)", "Head of the Department", "Dept. of Comp. Sc. & Engg."],
          right=["(Panel Coordinator)", "Examiner", "Dept. of Comp. Sc. & Engg."])

    r.add(t="pagebreak")
    r.add(t="page_title", text="ABSTRACT", before=200)
    abstract = (
        f"Training a language model under a fixed compute budget means dividing that budget between the size of the model "
        f"and the amount of text it reads. Two influential studies disagree on how this division should change as the "
        f"budget grows: one finds that the best model size grows almost as fast as compute, the other that model size and "
        f"data should grow equally. This project measures the same quantity, the allocation exponent a in N<sub>opt</sub> ∝ "
        f"C<sup>a</sup>, at a scale that a laptop CPU can afford. We implemented a GPT-style character-level language model "
        f"in PyTorch and trained {F['design_grid_runs']} models in {F['design_cells']} combinations of compute budget "
        f"(10<sup>12</sup> to 10<sup>14</sup> FLOPs) and model size ({F['design_N_min']:,} to {F['design_N_max']:,} "
        f"parameters) on the text8 corpus, and fitted the loss-surface and IsoFLOP methods of the literature. "
        f"The design and decision rules were frozen before the main experiment, compute was counted exactly including "
        f"attention, every reported number is traced to a result file, and the analysis was reproduced from a fresh copy of "
        f"the code. Across all {F['range_n_rows']} estimates, a lies between {F['range_a_min']:.3f} and "
        f"{F['range_a_max']:.3f}, always above the 0.5 of the equal-split rule. The pre-registered estimate is "
        f"{F['a_nonemb_exact']:.3f} with a 95% interval from {F['a_nonemb_exact_lo']:.3f} to {F['a_nonemb_exact_hi']:.3f}, "
        f"which includes both values reported by the first study and excludes 0.5. The estimate depends on the fitting "
        f"method, and the fitted loss surface misfits the smallest budgets, so the result is reported as a range. The "
        f"findings describe small character-level models and do not settle the question for large models.")
    r.p(abstract)
    r.abstract_words = len(re.sub(r"<[^>]+>", "", abstract).split())

    r.add(t="pagebreak")
    r.add(t="page_title", text="ACKNOWLEDGEMENT", before=200)
    r.p(f"We thank our guide, {G['name']}, {G['designation']}, Department of Computer Science and Engineering, for "
        "guidance throughout this project and for pushing us to question our own results before trusting them. We are "
        f"grateful to {TEAM['head_of_department']}, Head of the Department of Computer Science and Engineering, and "
        "to the faculty members of the department for their support and for the facilities made available to us.")
    r.p("We also thank our classmates, whose questions in discussions improved the design of the experiments, and our "
        "families for their encouragement during the project.")
    r.add(t="signature", space=1200, widths=[0.4, 0.6], left=["<b>Date:</b>"],
          right=["(Signature)"] + [f"{x['name']}, {x['roll']}" for x in ST])

    r.add(t="pagebreak")
    r.add(t="list_title", text="CONTENTS")
    r.add(t="toc", entries="__TOC__")
    r.add(t="pagebreak")
    r.add(t="list_title", text="LIST OF FIGURES")
    r.add(t="toc", entries="__LOF__")
    r.add(t="pagebreak")
    r.add(t="list_title", text="LIST OF TABLES")
    r.add(t="toc", entries="__LOT__")

    # =====================================================================================================  BODY
    r.cur = r.body
    # ----------------------------------------------------------------------------------- Chapter 1
    r.chap("Introduction")
    r.h2("1.1 Background")
    r.p("A language model assigns a probability to every possible next symbol of a text, given the symbols that come before "
        "it. Its quality is measured by the cross-entropy loss: the average of −ln p over the symbols that actually come "
        "next, expressed in nats. A lower loss means better prediction. Over the past decade, researchers have found that "
        f"this loss falls in a regular way as models get larger, read more text, or are trained with more compute "
        f"{c('hestness', 'kaplan')}. The relationship is close to a power law, which appears as a straight line when both "
        "axes are drawn on a logarithmic scale. Such regularities are called scaling laws.")
    r.p("Scaling laws matter because training a large model is expensive. If the law is known, a series of small training "
        "runs can predict how a much larger run will behave and, more usefully, how a fixed compute budget should be spent "
        "before the large run is started.")
    r.h2("1.2 Problem Statement")
    r.p(f"Training a transformer with N parameters on D tokens costs approximately C ≈ 6ND floating-point operations (FLOPs) "
        f"{c('kaplan')}. For a fixed budget C there is a trade-off: a larger model must be trained on fewer tokens, and one "
        "split gives the lowest loss. Writing the best split as N<sub>opt</sub>(C) and D<sub>opt</sub>(C), scaling studies "
        "summarise how it changes with the budget by two exponents:")
    r.eq(r.eq_label(), "N<sub>opt</sub> ∝ C<sup>a</sup>,     D<sub>opt</sub> ∝ C<sup>b</sup>,     a + b ≈ 1")
    r.p(f"Kaplan et al. {c('kaplan')} report a = {val('K5')} when compute is adjusted for batch size and {val('K6')} against "
        f"the compute actually spent with their fixed batch size, and conclude that additional compute should go mostly into "
        f"larger models. Hoffmann et al. {c('hoffmann')} estimate the exponent with three independent methods and obtain "
        f"values between 0.46 and 0.50: model size and data should grow at the same rate. The two answers lead to very "
        f"different training plans for the same budget.")
    r.p("<b>Problem.</b> Measure the allocation exponent a under controlled, fully recorded conditions, determine which of the "
        "published values the measurements are consistent with, and establish how much the answer depends on choices made "
        "in the experiment and the analysis.")
    r.h2("1.3 Motivation")
    r.p(f"Later studies found that much of the disagreement comes from how the experiments were run and counted: whether the "
        f"compute of the output layer is included, how long the learning-rate warmup lasts, whether the optimiser is tuned "
        f"separately for each model size, and whether embedding parameters are counted {c('porian', 'pearce')}. An exponent is "
        "therefore only as trustworthy as the procedure that produced it.")
    r.p("A small experiment can afford what large studies usually cannot: repeating every cell with several random seeds, "
        "recording every run, and refitting the result under different counting conventions and fitting methods. This makes "
        "it possible to see how fragile an allocation exponent is, which is useful to anyone who reads a scaling-law result. "
        "Building the full pipeline, from data preparation and model code to curve fitting and statistical inference, is "
        "also a demanding exercise in machine-learning engineering and experimental design.")
    r.h2("1.4 Objectives")
    r.add(t="numbered", items=[
        "Implement a GPT-style character-level language model and a training pipeline that runs on a laptop CPU, with "
        "automated tests for each component.",
        "Design a compute-controlled experiment over compute budgets and model sizes, with exact compute accounting, and "
        "freeze the design and the decision rules before the main runs.",
        "Measure the compute-optimal allocation exponents a and b with two methods, the loss-surface frontier and IsoFLOP "
        "minima, and quantify their uncertainty.",
        "Test whether counting conventions (non-embedding or total parameters; 6N or exact FLOPs) change the result.",
        "Compare the results with published values checked against the original papers, stating which comparisons use the "
        "same definitions.",
        "Make every reported number traceable to a result file and the full analysis reproducible from a fresh copy of the "
        "code."])
    r.h2("1.5 Research Questions")
    t_rq = r.tab_label()
    r.p(f"The objectives are made precise as five research questions ({t_rq}).")
    r.table(t_rq, "Research questions and how each is answered", [
        ["ID", "Question", "How it is answered"],
        ["RQ1", "Does loss fall as a power law in model size N when data is fixed?",
         "Five model sizes trained on the same 15M characters; power-law fit"],
        ["RQ2", "Does loss fall as a power law in data D when the model is fixed?",
         "Size (4,80) trained on six amounts of data; power-law fit"],
        ["RQ3", "How do N<sub>opt</sub> and D<sub>opt</sub> grow with compute C?",
         "Loss-surface frontier and IsoFLOP minima give a and b (main question)"],
        ["RQ4", "Do counting conventions change a?", "Refit under four conventions; paired bootstrap of the differences"],
        ["RQ5", "Does an irreducible-loss offset E matter at this scale?", "Fit the surface with and without E"]],
        widths=[0.6, 3.2, 3.6])
    r.h2("1.6 Scope of the Work")
    r.p(f"The study covers decoder-only transformers with {F['design_N_min']:,} to {F['design_N_max']:,} non-embedding "
        f"parameters, trained once over their share of the character-level text8 corpus, with compute budgets from "
        f"{E(12)} to {E(14)} FLOPs, on a single laptop CPU. It does not study large models, word-piece tokenisation or other "
        "corpora, and it does not claim to decide which published exponent holds at large scale. Differences from the papers "
        "are reported as results, together with the reasons that this experiment can and cannot identify.")
    r.h2("1.7 Organisation of the Report")
    r.p("Chapter 2 reviews the scaling-law literature and the points on which it disagrees. Chapter 3 describes the dataset, "
        "the model, the compute accounting, the experimental design, the training procedure, the fitting methods and the "
        "statistical decision rules, together with the tools used. Chapter 4 presents and discusses the results, including "
        "robustness checks and a comparison with the published values. Chapter 5 summarises the findings, the limitations and "
        "the directions for future work.")

    # ----------------------------------------------------------------------------------- Chapter 2
    r.chap("Literature Review")
    r.h2("2.1 Empirical Scaling Studies")
    r.p(f"Hestness et al. {c('hestness')} measured how generalisation error falls as training sets grow in four domains: "
        "machine translation, language modelling, image processing and speech recognition. They found power-law scaling "
        "throughout, and observed that improvements to the model shifted the error curve without appearing to change its "
        "exponent. They also reported that the model size required grows sublinearly with the size of the data. This "
        "established the empirical basis on which later language-model scaling laws were built.")
    r.h2("2.2 Scaling Laws for Neural Language Models")
    r.p(f"Kaplan et al. {c('kaplan')} trained transformer language models over a wide range ({val('K10')}; {loc('K10')}) and "
        f"fitted power laws for the loss against parameters, data and compute. For models limited only by their size the "
        f"loss falls with the non-embedding parameter count with exponent α<sub>N</sub> = {val('K1')}, and for models limited "
        f"only by data with α<sub>D</sub> = {val('K2')} ({loc('K1')}). They estimate compute from the forward cost per token, "
        f"{val('K9')} ({loc('K9')}), which includes the attention context term but not the output layer. Their models were "
        f"trained with a {val('K11')} ({loc('K11')}).")
    r.p(f"For the allocation question they report that the optimal model size grows as C<sub>min</sub><sup>{val('K5')}</sup> "
        f"({loc('K5')}), where C<sub>min</sub> is compute adjusted for the batch size. Fitting the same optimal points against "
        f"the compute actually spent with a fixed batch gives {val('K6')} ({loc('K6')}). Both values are printed in the paper. "
        "Because this project also trains with a fixed batch, 0.88 is the like-for-like reference for our measurements, "
        "whereas 0.73 is the value that is usually quoted.")
    r.h2("2.3 Compute-Optimal Training")
    t_h, t_p, t_pos = r.tab_label(), r.tab_label(), r.tab_label()
    r.p(f"Hoffmann et al. {c('hoffmann')} trained {val('H7')} ({loc('H7')}) and concluded that model size and the number of "
        f"training tokens should be scaled equally. They estimated the allocation in three independent ways ({t_h}). The "
        "third approach fits a parametric loss surface to all runs at once:")
    e_surf = r.eq_label()
    r.eq(e_surf, "L(N, D) = E + A / N<sup>α</sup> + B / D<sup>β</sup>")
    r.p(f"Here E is the loss that no model reaches, A/N<sup>α</sup> the penalty for a finite model and B/D<sup>β</sup> the "
        f"penalty for finite data. Their fitted constants are {val('H4')} ({loc('H4')}), obtained with a {val('H5')} "
        f"({loc('H5')}). They count {val('H8')} ({loc('H8')}). They also report on learning-rate schedules: "
        f"{val('H9')} ({loc('H9')}).")
    r.table(t_h, "The three estimation approaches of Hoffmann et al. (values as printed, 10th to 90th percentile)", [
        ["Approach", "Idea", "Reported result", "Location"],
        ["1. Training-curve minima", "Lowest loss reached by any run at each compute level", val("H1"), loc("H1")],
        ["2. IsoFLOP profiles", "Fix compute, vary model size, take the minimum of a parabola", val("H2"), loc("H2")],
        ["3. Parametric surface", f"Fit Equation {e_surf} and minimise it at fixed compute", val("H3"), loc("H3")]],
        widths=[1.7, 2.6, 2.5, 1.2], font=10)
    r.h2("2.4 Explaining the Disagreement")
    r.p(f"Porian et al. {c('porian')} reproduced Kaplan's procedure and then removed the gap to Hoffmann's result one "
        f"correction at a time ({t_p}). Counting the compute of the last layer, correcting the warmup length, matching "
        "the cosine decay to the run length and tuning the optimiser for each model size each lowered the exponent, until "
        "it agreed with the Chinchilla value.")
    r.table(t_p, f"The step-by-step corrections of Porian et al. ({loc('P2')})", [
        ["Step", "Change to the training procedure", "Exponent a (OpenWebText2; RefinedWeb)"],
        ["0", "Reproduce Kaplan's setup", val("P2")],
        ["1", "Count the compute of the last (output) layer", val("P3")],
        ["2", "Correct the warmup length", val("P4")],
        ["3", "Cosine decay matched to the run length", val("P5")],
        ["4", "Tune the optimiser for each model size", val("P6")]],
        widths=[0.6, 3.3, 4.2], font=10)
    r.p(f"Pearce and Song {c('pearce')} argue that {val('S1')} ({loc('S1')}). In their simulation the two conventions give "
        f"{val('S3')} ({loc('S3')}), and they recommend that future studies {val('S2')} ({loc('S2')}).")
    r.p(f"Besiroglu et al. {c('besiroglu')} attempted to replicate Hoffmann's third approach from data reconstructed from the "
        "published plots. They found the reported estimates inconsistent with the first two approaches and the reported "
        "confidence intervals implausibly narrow, while their own re-derivation agreed with approaches 1 and 2. We observed "
        f"the same symptom while extracting values for this project: in Hoffmann's Table 2 the approach-3 point estimate "
        f"for a lies outside its own printed interval ({val('H3').split(';')[0]}).")
    r.h2("2.5 Transformer Language Models")
    r.p(f"The transformer {c('vaswani')} replaced recurrence with attention, which lets every position of a sequence combine "
        "information from other positions in a single step. A decoder-only language model restricts each position to the "
        "positions before it (causal attention), so it can be trained to predict the next symbol at every position at once. "
        f"Al-Rfou et al. {c('alrfou')} showed that a deep (64-layer) transformer with a fixed context reaches 1.13 bits per "
        "character on text8, the corpus used in this project. Our models are far smaller and each reads at most 90 million "
        f"characters once, so our best validation loss, {F['val_loss_min']:.4f} nats ({F['val_bpc_min']:.3f} bits) per "
        "character, is not comparable with that result; the aim here is the scaling relationship, not the best possible "
        f"model. We train with AdamW, which decouples weight decay from the gradient step {c('adamw')}, implemented in "
        f"PyTorch {c('pytorch')}.")
    r.h2("2.6 Research Gap")
    r.p("The published studies differ in scale, data, counting conventions and fitting methods, and the later papers show that "
        f"these choices move the exponent by amounts comparable to the disagreement itself ({t_pos}). What is missing for a "
        "reader who wants to understand such results is a small, fully recorded experiment in which each of these choices can "
        "be varied and its effect measured, with uncertainty intervals, and in which every comparison with a paper states "
        "whether the definitions match. This project provides such an experiment. It also borrows two practices that are "
        f"common in other empirical sciences but rare in scaling-law work: resampling-based uncertainty {c('efron')} and "
        f"pre-registration of the design and decision rules before the data are collected {c('nosek')}.")
    r.table(t_pos, "Positioning of this work among the reviewed studies", [
        ["Study", "Scale studied", "Allocation methods", "Reported a"],
        [f"Kaplan et al. {c('kaplan')}", val("K10"), "Optimal points from training curves",
         f"{val('K5')} (batch-adjusted); {val('K6')} (fixed batch)"],
        [f"Hoffmann et al. {c('hoffmann')}", val("H7"), "Curve minima, IsoFLOP, parametric surface", "0.50, 0.49, 0.46"],
        [f"Porian et al. {c('porian')}", val("P12"), "Kaplan-style procedure, corrected step by step", "0.864 to 0.518 (OWT2)"],
        [f"Pearce and Song {c('pearce')}", "Simulation from a Chinchilla fit", "Two parameter-counting conventions", val("S3")],
        ["This work", f"{F['design_N_min']:,} to {F['design_N_max']:,} non-embedding parameters; text8 characters; one CPU",
         "IsoFLOP and parametric surface, four conventions, bootstraps", rng]],
        widths=[1.5, 2.6, 2.2, 1.9], font=9.5)

    # ----------------------------------------------------------------------------------- Chapter 3
    r.chap("Methodology")
    t_ds, t_sz, t_set, t_rules, t_tools, t_tests = (r.tab_label() for _ in range(6))
    e_N, e_f, e_D, e_w, e_cos, e_lr, e_hub, e_par = (r.eq_label() for _ in range(8))
    a_run, a_iso, a_boot = r.alg_label(), r.alg_label(), r.alg_label()
    r.h2("3.1 Overview of the Approach")
    fl = r.fig_label()
    r.p(f"The work was organised in three phases ({fl}). In the design phase we prepared the data, implemented and tested "
        "the model and its compute accounting, and ran pilot studies to choose the training settings; the phase ended by "
        "freezing the design and the decision rules in writing (git tag protocol-v1). In the experiment phase every planned "
        "run was trained and recorded. In the analysis phase we fitted the scaling laws, estimated uncertainty, applied the "
        "frozen decision rules and verified the results, the paper values and the reproducibility of the whole chain.")
    r.figure(fl, "figR1_methodology", "Methodology: the three phases of the project and the steps within each.", 15.5)
    r.h2("3.2 Dataset Description")
    r.p(f"We use text8 {c('text8')}: the first 10<sup>8</sup> bytes of a cleaned English Wikipedia dump of 2006-03-03. Cleaning "
        "lower-cases the text and keeps only the letters a to z and the space; digits are spelled out as words. The corpus "
        "therefore contains exactly 27 distinct symbols. The text begins:")
    r.p("<i>anarchism originated as a term of abuse first used against early working class radicals including the diggers of "
        "the english revolution and the sans culottes of the french revolution ...</i>", align="left")
    r.p("Each character is stored as one byte holding its index (0 to 26), in one binary file per split. The splits are "
        "contiguous blocks of the file, so no sentence is shared between them, and the vocabulary is built from the "
        f"training split alone. {t_ds} summarises the dataset and how each part is used.")
    r.table(t_ds, "Description of the dataset (text8) and its use", [
        ["Property", "Value", "Use in this project"],
        ["Source", "First 10<sup>8</sup> bytes of cleaned English Wikipedia (dump of 2006-03-03)", "Downloaded and checked against the source page's MD5"],
        ["Size", f"{F['design_corpus_chars']:,} characters", "One byte per character"],
        ["Vocabulary", f"{F['design_vocab']} symbols: a to z and space", "Model input and output size V"],
        ["Training split", f"positions 0 to 90M ({F['design_train_chars']:,} characters)", "Training; each run reads its share once"],
        ["Validation split", f"positions 90M to 95M ({F['design_val_chars']:,} characters)",
         "Final loss of every run (first 2M characters); learning-rate selection (characters 2M to 3M)"],
        ["Test split", f"positions 95M to 100M ({F['design_test_chars']:,} characters)", "Evaluated once, after the analysis was final"],
        ["Integrity", "SHA-256 of every split recorded", "Verified by python tasks.py data --verify"]],
        widths=[1.4, 3.3, 3.3], font=10)
    r.p(f"Training reads <i>windows</i> of {F['design_ctx']} consecutive characters plus the next character as the final "
        "target. The training text is cut into non-overlapping windows; each run draws a seeded random permutation of the "
        "windows and takes exactly as many as it needs. No window is used twice within a run (a single pass), and asking for "
        "more windows than exist raises an error, so data can never be repeated silently.")
    r.h2("3.3 Model Architecture")
    fa = r.fig_label()
    r.p(f"The model ({fa}) is a pre-LayerNorm decoder-only transformer {c('vaswani')}. Characters are mapped to vectors "
        f"of width d by a token embedding and added to a learned position embedding. The sequence then passes through L "
        f"identical blocks, each consisting of causal self-attention with heads of dimension {F['cfg_head_dim']} and a "
        f"two-layer MLP of width {F['cfg_mlp_ratio']}d with GELU activation, each preceded by a LayerNorm and wrapped in a "
        "residual connection. A final LayerNorm is followed by the output layer, which reuses the token embedding (tied "
        "weights) to produce 27 scores. There are no bias terms and no dropout. The number of non-embedding parameters is")
    r.eq(e_N, "N = L (12d<sup>2</sup> + 2d) + d")
    r.p("where 12d<sup>2</sup> counts the attention and MLP weight matrices of a block, 2d its two LayerNorms, and the final d "
        f"the last LayerNorm. {t_sz} lists the eight model sizes.")
    r.figure(fa, "figR2_architecture", "Architecture of the GPT-style character-level model.", 9.5)
    rows = [["Size (L, d)", "Heads", "N (non-embedding)", "N (embedding)", "N (total)", "FLOPs per character"]]
    for L, d in cfg_sizes:
        k = f"size_{L}x{d}"
        rows.append([f"({L},{d})", F[k + "_heads"], f"{F[k + '_N_nonemb']:,}", f"{F[k + '_N_emb']:,}", f"{F[k + '_N_total']:,}",
                     f"{F[k + '_fpt']:,}"])
    r.table(t_sz, "The eight model sizes, their parameter counts and their training cost per character", rows,
            widths=[1.2, 0.8, 1.6, 1.4, 1.4, 1.7], font=10, align=["center"] + ["right"] * 5)
    r.h2("3.4 Compute Accounting")
    r.p(f"The usual estimate of training compute, 6N FLOPs per token, ignores attention and the output layer. At our scale "
        f"these terms are not negligible, so we count the training FLOPs per character as")
    r.eq(e_f, "f(L, d) = 3 · (2N + 2·L·n<sub>ctx</sub>·d + 2·V·d)")
    r.p(f"The first term counts one multiplication and one addition per weight in the forward pass; the second is the "
        f"attention over the context of n<sub>ctx</sub> = {F['design_ctx']} positions, halved on average by the causal mask, "
        f"in the form used by Kaplan et al. ({loc('K9')}); the third is the output layer with V = {F['design_vocab']}; and the "
        f"factor 3 accounts for the backward pass. For the smallest model, (2,32), this gives {F['design_fpt_2x32']:,} FLOPs "
        f"per character, of which attention is {pc('design_attn_share_2x32', 0)}: {pc('design_attn_over_6N_2x32', 0)} more "
        f"than the 6N estimate. The output layer is at most {pc('design_head_share_2x32', 1)}, because the vocabulary is tiny. "
        "LayerNorm, softmax and GELU are not counted, so 'exact' is a convention, checked against PyTorch's own FLOP counter "
        "for the matrix terms. For a budget C, a model of size (L, d) is trained on")
    r.eq(e_D, "D = C / f(L, d)")
    r.p("characters, rounded down to whole optimiser steps.")
    r.h2("3.5 Experimental Design")
    fg = r.fig_label()
    r.p(f"The experiment crosses five compute budgets, 10<sup>12</sup>, 3·10<sup>12</sup>, 10<sup>13</sup>, 3·10<sup>13</sup> "
        f"and 10<sup>14</sup> FLOPs, with the eight model sizes ({fg}). A combination is a <i>cell</i>. It is feasible "
        f"when Equation {e_D} gives between {F['cfg_D_min_M']} million characters (enough optimiser steps) and "
        f"{F['design_D_max_M']} million (the size of the training split, so that no text is repeated), which leaves "
        f"{F['design_cells']} cells. Pilot measurements showed that short runs are noisy, so cells were repeated with more "
        f"random seeds where runs are short: 6 seeds at the two smallest budgets, 4 at 10<sup>13</sup>, 2 at "
        f"3·10<sup>13</sup> and 1 at 10<sup>14</sup>, giving {F['design_grid_runs']} runs. Each cell's loss is the geometric "
        f"mean over its seeds. Two supporting <i>slices</i> answer RQ1 and RQ2: five sizes trained on the same 15 million "
        f"characters, and size (4,80) trained on six amounts of data, each with two seeds ({F['design_slice_runs']} runs).")
    r.figure(fg, "figR3_grid", "The experimental grid: each feasible cell with its training data and number of seeds, and the "
             "interpolated position of the IsoFLOP optimum at each budget.", 15.5)
    r.h2("3.6 Training Procedure")
    r.p(f"{t_set} lists the training settings, which are the same for every run except for the data size, the number of steps "
        "and the learning rate, which are set by the formulas below.")
    r.table(t_set, "Training settings (config.yaml, frozen at protocol-v1)", [
        ["Setting", "Value"],
        ["Optimiser", f"AdamW {c('adamw')}, β<sub>1</sub> = {F['cfg_beta1']}, β<sub>2</sub> = {F['cfg_beta2']}"],
        ["Weight decay", f"{F['cfg_weight_decay']} on two-dimensional block weight matrices only"],
        ["Gradient clipping", f"global norm {F['cfg_grad_clip']}"],
        ["Batch", f"{F['design_tps']} characters per optimiser step ({F['design_tps'] // F['design_ctx']} windows of {F['design_ctx']})"],
        ["Steps", "D / characters per step, rounded down"],
        ["Learning-rate schedule", "linear warmup, then cosine decay to 10% of the peak at the run's own last step"],
        ["Initialisation", f"normal with standard deviation {F['cfg_init_std']}; residual projections scaled by 1/√(2L)"],
        ["Precision and hardware", f"32-bit floating point on CPU; {F['calib_k']} processes × {F['calib_t']} threads"],
        ["Checkpoints and evaluation", f"state saved every 10% of steps; {F['cfg_n_interim']} intermediate validation points; final loss on 2M validation characters"]],
        widths=[2.2, 5.8], font=10)
    r.p("The warmup lasts roughly as many characters as the model has parameters, a rule taken from Porian et al. "
        f"({loc('P8')}), with a floor added because the raw rule gave only two warmup steps to the smallest model:")
    r.eq(e_w, "w = clamp(⌈N<sub>total</sub> / B⌉,  max(10, ⌈0.01·S⌉),  ⌊0.2·S⌋)")
    r.p("where B is the number of characters per step and S the number of steps. After warmup the learning rate follows a "
        "cosine curve from its peak η to a tenth of the peak at the last step s = S − 1:")
    r.eq(e_cos, "η(s) = η · [0.1 + 0.9 · ½ (1 + cos(π (s − w) / (S − 1 − w)))]")
    r.p(f"The peak learning rate of each run comes from a model fitted to learning-rate sweeps at "
        f"{F['pilot2_lr_cells']} cells in the pilot (R<sup>2</sup> = {F['pilot2_lr_r2']:.2f}):")
    r.eq(e_lr, f"ln η = {F['pilot2_lr_c0']:.3f} − {abs(F['pilot2_lr_c1']):.3f} ln N − {abs(F['pilot2_lr_c2']):.3f} ln D")
    r.p(f"Larger models and longer runs therefore get smaller learning rates. {a_run} summarises one run.")
    r.add(t="algorithm", title=f"{a_run} One training run", io=[
        "<b>Input:</b> run specification: size (L, d), budget C, data D, steps S, warmup w, peak learning rate η, two seeds",
        "<b>Output:</b> run record (JSON) with final validation loss, learning curves, parameter counts, FLOPs and git commit"],
        steps=[{"text": "Acquire an exclusive lock for the run; skip it if a finished record already exists."},
               {"text": "Set the number of CPU threads, then load PyTorch; initialise the model with the initialisation seed."},
               {"text": "Draw a random permutation of the training windows with the data seed and keep the first S × B / 128."},
               {"text": "<b>for</b> s = 0 to S − 1 <b>do</b>"},
               {"text": f"set the learning rate η(s) by Equation {e_cos}; take the next batch of windows", "depth": 1},
               {"text": "compute the loss, back-propagate, clip the gradient norm to 1, take an AdamW step", "depth": 1},
               {"text": "stop as diverged if the loss is not finite or its moving average exceeds twice its minimum", "depth": 1},
               {"text": "every 10% of the steps, save a checkpoint (a restarted run resumes bit-for-bit)", "depth": 1},
               {"text": "Evaluate the final loss on validation characters 0 to 2M."},
               {"text": "Write the record to a temporary file, rename it into place, release the lock."}])
    r.h2("3.7 Pilot Studies and Design Decisions")
    fp = r.fig_label()
    r.p(f"The original build plan set the batch size from the data size. The first pilot showed that this distorted the "
        f"results: runs had only {F['pilot1_steps_min']} to {F['pilot1_steps_max']:,} optimiser steps, and at one cell the batch "
        f"size alone moved the loss by {F['pilot1_batch_effect']:.2f} nats, {F['pilot1_batch_ratio_to_2sd']:.1f} times the "
        f"two-standard-deviation seed noise ({fp}). The loss was tracking the number of optimiser steps rather than the "
        "model size and data, so a scaling law fitted to such runs would have measured an artefact of the batch rule.")
    r.figure(fp, "figR4_pilot_batch", "Pilot finding: the same model trained on the same data reaches different losses depending "
             "only on the number of characters per optimiser step.", 10.5)
    r.p(f"A dedicated batch-size study then trained three cells at four batch sizes, each with three learning rates. No single "
        f"batch size was best everywhere, so the fallback rule fixed in advance was applied: choose the batch whose worst-case "
        f"shortfall from the best is smallest. This selected {F['batch_chosen']} characters per step (worst-case shortfall "
        f"{pc('batch_regret_1024')}). A second pilot fitted the learning-rate model of Equation {e_lr} and measured the seed noise "
        f"at {pc('pilot2_noise')} per run (95% upper bound {pc('pilot2_noise_upper')}), largest for short runs: small "
        "transformers first stay on a plateau and then start learning, and some seeds leave the plateau later than others. "
        "This is why short cells received more seeds. Finally, the pilot's extrapolated optimum at the largest budget fell at "
        "the edge of the feasible sizes, so the size (3,80) was added. All of these changes were made, and logged, before the "
        "design was frozen.")
    r.h2("3.8 Fitting the Scaling Laws")
    r.p(f"<b>Parametric surface.</b> Equation {e_surf} is fitted to the {F['design_cells']} cell means as Hoffmann et al. did "
        f"({loc('H5')}): we minimise the Huber loss of the difference between the logarithms of the predicted and observed "
        f"losses, with δ = 10<sup>−3</sup>, using L-BFGS-B started from {F['design_n_starts']} random points, because the "
        "objective has several local minima:")
    r.eq(e_hub, "min<sub>E,A,B,α,β</sub>  Σ<sub>cells</sub> Huber<sub>δ</sub>( ln L̂(N<sub>i</sub>, D<sub>i</sub>) − ln L<sub>i</sub> )")
    r.p("For each budget C the fitted surface is then minimised over N subject to f(N)·D = C, which gives N<sub>opt</sub>(C) "
        "and D<sub>opt</sub>(C); straight lines fitted to their logarithms against ln C give a and b. A fit whose parameters "
        "touch their bounds, or whose optimum lands on the edge of the search range, is flagged and not reported.")
    r.p("<b>IsoFLOP minima.</b> At each budget the losses of the tested sizes form a valley. A parabola in ln N is fitted to it,")
    r.eq(e_par, "L = c<sub>0</sub> + c<sub>1</sub> ln N + c<sub>2</sub> (ln N)<sup>2</sup>,     N<sub>opt</sub> = exp(−c<sub>1</sub> / 2c<sub>2</sub>)")
    r.p(f"and the slope of ln N<sub>opt</sub> against ln C across budgets is a ({a_iso}).")
    r.add(t="algorithm", title=f"{a_iso} IsoFLOP estimate of the allocation exponent", io=[
        "<b>Input:</b> cell means L(C, N) for every feasible cell", "<b>Output:</b> exponent a, or 'not estimable'"],
        steps=[{"text": "<b>for</b> each budget C <b>do</b>"},
               {"text": f"fit the parabola of Equation {e_par} to the cells of budget C", "depth": 1},
               {"text": "accept its vertex only if c<sub>2</sub> > 0, at least 4 sizes were tested, and the vertex lies "
                        "strictly inside the tested sizes (rule R6)", "depth": 1},
               {"text": "If fewer than 3 budgets are accepted, return 'not estimable'."},
               {"text": "Fit ln N<sub>opt</sub> = a ln C + k by least squares over the accepted budgets; return a."}])
    r.h2("3.9 Uncertainty and Decision Rules")
    r.p(f"Each exponent is reported with a 95% interval from two bootstraps {c('efron')}. The <i>noise bootstrap</i> "
        f"({a_boot}) perturbs each cell at its own measured noise level and refits everything; the same perturbed data "
        f"are used for all four counting conventions, so differences between conventions are estimated in pairs. The "
        f"<i>case bootstrap</i> resamples runs within each budget. The reported interval is the wider of the two. On "
        f"synthetic data generated from a known surface, the noise-bootstrap intervals contained the true exponent 94% of the "
        "time.")
    r.add(t="algorithm", title=f"{a_boot} Noise bootstrap", io=[
        "<b>Input:</b> cell means L<sub>i</sub>, fitted surface L̂, per-cell noise σ<sub>i</sub>, number of resamples B",
        "<b>Output:</b> 95% interval for each exponent"],
        steps=[{"text": "Set s<sub>i</sub> = max(σ<sub>i</sub>, RMS log residual of the surface fit)."},
               {"text": "<b>for</b> b = 1 to B <b>do</b>"},
               {"text": "draw ε<sub>i</sub> ~ Normal(0, s<sub>i</sub><sup>2</sup>) and set L<sub>i</sub><sup>(b)</sup> = "
                        "L̂<sub>i</sub> · exp(ε<sub>i</sub>)", "depth": 1},
               {"text": "refit the surface and the IsoFLOP parabolas; record a and b under every convention", "depth": 1},
               {"text": "Return the 2.5th and 97.5th percentiles of each recorded exponent."}])
    r.p(f"The verdicts are worded by rules that were written down before the main experiment {c('nosek')} ({t_rules}). The "
        "most important is R3: it compares an interval with Kaplan's 0.73 and Hoffmann's 0.5 and allows only four "
        "statements.")
    r.table(t_rules, "Pre-registered decision rules (PROTOCOL.md, tag protocol-v1)", [
        ["Rule", "Statement"],
        ["R1", "A slice follows a power law if dropping the offset worsens the fit by less than the noise of a slice point"],
        ["R2", "An exponent is reported as the full-data point estimate with the headline 95% interval"],
        ["R3", "'Consistent with Kaplan' if 0.73 is inside the interval and 0.5 is not (and the reverse for Hoffmann); "
               "'cannot distinguish' if both are inside; 'between the two' or 'outside both' otherwise"],
        ["R4", "A counting-convention effect is claimed only if the 95% interval of the paired difference excludes 0"],
        ["R5", "If seed noise exceeds 1%, exponent differences smaller than 0.1 are not interpreted"],
        ["R6", "An IsoFLOP minimum counts only if it lies strictly inside the tested sizes"]],
        widths=[0.7, 7.3], font=10)
    r.h2("3.10 Implementation and Tools")
    r.p(f"{t_tools} lists the tools and techniques used. The code is organised as a small library (data, model, compute "
        "accounting, schedule, training, parallel runner, fitting, analysis, figures) with one command-line entry point.")
    r.table(t_tools, "Tools and techniques used", [
        ["Category", "Tool or technique", "Used for"],
        ["Language and libraries", "Python 3.13; PyTorch 2.14 (CPU) " + c("pytorch") + "; NumPy, SciPy, pandas, Matplotlib",
         "Model and training; fitting, analysis and figures"],
        ["Model", "Decoder-only transformer " + c("vaswani") + "; AdamW " + c("adamw") + "; cosine schedule", "Language modelling"],
        ["Fitting", "Huber loss with L-BFGS-B, multi-start; least squares in log space", "Loss surface, IsoFLOP parabolas"],
        ["Statistics", "Noise and stratified case bootstraps " + c("efron") + "; paired differences", "95% intervals"],
        ["Experimental design", "Pre-registration " + c("nosek") + "; replicate seeds; declared addendum", "Protecting the analysis from hindsight"],
        ["Engineering", "Process pool with lock files; atomic writes; checkpoints", "Unattended, resumable runs on one laptop"],
        ["Quality", "pytest test suite; number checker; git tags", "Correctness, traceability, reproducibility"],
        ["Documents", "python-generated Word and slide files", "Report and presentation built from the result files"],
        ["AI assistance", "Claude Code (coding assistant)", "Drafting code and documents under the tests; see Appendix C"]],
        widths=[1.7, 3.6, 2.7], font=10)
    r.p(f"Listing 3.1 shows the function that implements Equation {e_f}; the training cost of every run, and therefore every "
        "compute budget, depends on it. Its values are checked by hand-computed tests.")
    flops_src = (ROOT / "src" / "scalemini" / "flops.py").read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(flops_src) if l.startswith("def n_params"))
    i1 = next(i for i, l in enumerate(flops_src) if l.startswith("def run_flops"))
    r.add(t="code", caption="Listing 3.1 Parameter and FLOP counting (src/scalemini/flops.py)",
          lines=flops_src[i0:i0 + max(k for k, l in enumerate(flops_src[i0:i1]) if l.strip()) + 1])
    r.p(f"Correctness was established by automated tests written before or with each component ({t_tests}). For the most "
        "important tests we also checked that they fail on a deliberately broken version of the code, for example with the "
        "causal mask removed.")
    r.table(t_tests, "Selected automated tests", [
        ["Test", "What it checks"],
        ["T1, T2", "Splits are disjoint and the vocabulary comes from training data only; a run never repeats a window"],
        ["T3, T11", "Changing future characters leaves earlier predictions unchanged; attention equals a hand-written version"],
        ["T6, T7", f"Parameter and FLOP counts equal the hand-derived values, including Equation {e_f}"],
        ["T8", "The learning rate at warmup end, mid-run and the last step equals hand-computed values"],
        ["T9, T10", "A run stopped half-way and resumed gives bit-identical parameters; the same seed gives the same curve"],
        ["T12 to T15", "The fits recover known exponents from synthetic data; bootstrap intervals cover the truth"],
        ["T16", "Every planned run has exactly one finished record"]],
        widths=[1.4, 6.6], font=10)
    r.p("Every number the analysis reports is written to a facts file with the table, row and column it came from, and a "
        "checker rejects any document that contains a number that cannot be traced to that file, to the verified sheet of "
        "paper values or to the verified reference list. This report passes that check.")

    # ----------------------------------------------------------------------------------- Chapter 4
    r.chap("Experimental Results and Discussion")
    t_noise, t_iso, t_alloc, t_conv, t_samp, t_cmp = (r.tab_label() for _ in range(6))
    r.h2("4.1 Experiments Completed")
    r.p(f"All {F['design_total_frozen_runs']} frozen runs ({F['design_grid_runs']} grid runs and {F['design_slice_runs']} "
        f"slice runs) finished without divergence or failure, and every record carries the same git commit, which descends "
        f"from the frozen design. After the main results, {F['add_runs_done']} further runs were declared in writing and then "
        f"run (the <i>addendum</i>): a second seed for each 10<sup>14</sup> cell, so that its noise is measured rather than "
        f"borrowed, and a learning-rate check at one 10<sup>14</sup> cell. Including the pilots and studies, "
        f"{F['design_runs_total']} models were trained on one laptop with {F['env_physical_cores']} CPU cores.")
    r.h2("4.2 Seed Noise")
    rows = [["Budget (FLOPs)", "Cells", "Seeds per cell", "Degrees of freedom", "Seed sd per run", "95% upper bound"]]
    for C in ("1e12", "3e12", "1e13", "3e13"):
        rows.append([C, F[f"bn_{C}_cells"], F[f"bn_{C}_seeds"], F[f"bn_{C}_df"], pc(f"noise_sd_{C.replace('e', 'e+')}"),
                     pc(f"bn_{C}_upper95")])
    rows.append(["1e14 (addendum)", F["bn_1e14_cells"], 2, F["add_df_1e14"], pc("add_sd_1e14"), "–"])
    r.table(t_noise, "Seed-to-seed noise of the final validation loss by budget", rows,
            widths=[1.6, 0.8, 1.2, 1.4, 1.5, 1.5], font=10, align=["left"] + ["center"] * 5)
    r.p(f"Pooled over all replicated cells, the loss of a single run varies by {pc('sigma_seed')} between seeds (95% upper "
        f"bound {pc('sigma_seed_upper95')}, {F['sigma_df']} degrees of freedom). This exceeds the 1% threshold of rule R5, so "
        "exponent differences below 0.1 are not interpreted. Averaging the seeds of a cell brings the largest standard "
        f"deviation of a cell mean down to {pc('sigma_cell_mean_max')}. Noise falls as the budget grows, because longer runs "
        f"leave the initial plateau reliably ({t_noise}).")
    r.h2("4.3 IsoFLOP Profiles")
    fi = r.fig_label()
    r.p(f"{fi} is the central result of the experiment. At each budget, the loss first falls as the model grows, because "
        "a small model cannot use the data well, and then rises again, because a large model receives too little data. The "
        "minimum of each valley is that budget's compute-optimal model size, and it moves to larger models as compute grows "
        f"({t_iso}).")
    r.figure(fi, "fig3_isoflop", "Final validation loss against model size at each budget (cell means), with the fitted "
             "IsoFLOP parabolas; vertical lines mark minima accepted under rule R6.", 13.5)
    rows = [["Budget (FLOPs)", "Sizes tested", "N<sub>opt</sub> (parameters)", "D<sub>opt</sub> (million characters)", "Inside tested range"]]
    for C in ("1e12", "3e12", "1e13", "3e13", "1e14"):
        if f"iso_{C}_N_opt" in F:
            rows.append([C, F[f"iso_{C}_n_sizes"], f"{F[f'iso_{C}_N_opt']:,.0f}", f"{F[f'iso_{C}_D_opt_M']:.1f}", "yes"])
        else:
            rows.append([C, F[f"iso_{C}_n_sizes"], "–", "–", "no (only two sizes)"])
    r.table(t_iso, "IsoFLOP minima by budget", rows, widths=[1.6, 1.2, 1.8, 2.0, 1.6], font=10,
            align=["left", "center", "right", "right", "center"])
    r.p("The valleys are lopsided: very large models trained on very little data lose more than a symmetric parabola predicts. "
        "This is one reason the IsoFLOP estimate is treated as an approximation and is cross-checked against the surface.")
    r.h2("4.4 Compute-Optimal Allocation")
    fa2 = r.fig_label()
    r.p(f"{t_alloc} gives the pre-registered estimates. The surface frontier gives a = {iv(F, 'a_nonemb_exact')}. Under rule "
        f"R3 this is <b>{F['R3_a_nonemb_exact']}</b>: Kaplan's 0.73 lies inside the interval and Hoffmann's 0.5 does not. "
        f"The interval also contains Kaplan's fixed-batch value 0.88, which is the like-for-like reference for our design. "
        f"The IsoFLOP minima give {iv(F, 'a_isoflop')}, also <b>{F['R3_a_isoflop']}</b>, but only marginally, since the lower "
        f"edge of the interval is {F['a_isoflop_lo']:.3f}. With the addendum's second seeds at 10<sup>14</sup>, the IsoFLOP "
        f"verdict becomes '{F['rt_addendum_all_cells_a_isoflop_R3']}'. {fa2} shows the fitted relationships.")
    r.table(t_alloc, "Compute-optimal allocation exponents (95% intervals)", [
        ["Estimate", "a (N<sub>opt</sub> ∝ C<sup>a</sup>)", "b (D<sub>opt</sub> ∝ C<sup>b</sup>)", "Rule R3 verdict"],
        ["Surface frontier (pre-registered headline)", iv(F, "a_nonemb_exact"), iv(F, "b_nonemb_exact"), F["R3_a_nonemb_exact"]],
        ["IsoFLOP minima", iv(F, "a_isoflop"), iv(F, "b_isoflop"), F["R3_a_isoflop"] + " (marginal)"],
        ["Surface, grid + addendum", f"{F['rt_addendum_all_cells_a_surface']:.3f} [{F['rt_addendum_all_cells_a_surface_lo']:.3f}, "
         f"{F['rt_addendum_all_cells_a_surface_hi']:.3f}]", "–", F["rt_addendum_all_cells_a_surface_R3"]],
        ["IsoFLOP, grid + addendum", f"{F['rt_addendum_all_cells_a_isoflop']:.3f} [{F['rt_addendum_all_cells_a_isoflop_lo']:.3f}, "
         f"{F['rt_addendum_all_cells_a_isoflop_hi']:.3f}]", "–", F["rt_addendum_all_cells_a_isoflop_R3"]]],
        widths=[2.6, 1.9, 1.9, 1.8], font=10)
    r.figure(fa2, "fig4_allocation", "Compute-optimal model size (left) and data (right) against compute: surface frontier "
             "(line) and accepted IsoFLOP minima (squares), with reference slopes from Kaplan et al. and Hoffmann et al.", 15)
    r.h2("4.5 Robustness of the Exponent")
    fr = r.fig_label()
    loc_ex = pd.read_csv(T / "local_exponents.csv")
    orig = loc_ex[loc_ex.data == "original"]
    r.p(f"A single exponent hides how much it depends on choices in the analysis. We therefore computed {F['range_n_rows']} "
        f"estimates: three methods (surface, IsoFLOP, and IsoFLOP with a local three-point parabola), each on all cells, with "
        f"each budget left out in turn, and without the runs shorter than 2,500 steps, for the original grid and for the grid "
        f"with the addendum. Every point estimate lies from {rng}, and every one is above 0.5 ({fr}); the interval edges "
        f"range from {F['range_lo_min']:.3f} to {F['range_hi_max']:.3f}. {F['range_n_excl_05']} of the "
        f"{F['range_n_with_interval']} intervals exclude 0.5 and the rest include it, so the statement 'the exponent exceeds "
        "0.5' holds for every point estimate but not for every interval.")
    r.figure(fr, "figR5_range_compact", "Every estimate of the allocation exponent with its 95% interval, grouped by method "
             "(the full list is in docs/RESULTS.md).", 13)
    r.p("The slope is not constant across budgets. The local exponents between consecutive IsoFLOP minima are "
        + ", ".join(f"{row.local_a:.3f}" for row in orig.itertuples())
        + f" from the smallest to the largest pair of budgets, so the slope steepens towards 10<sup>14</sup>. Leaving one "
        f"budget out, the surface estimate ranges from {F['loo_original_a_surface_min']:.3f} to "
        f"{F['loo_original_a_surface_max']:.3f} and the IsoFLOP estimate from {F['loo_original_a_isoflop_min']:.3f} to "
        f"{F['loo_original_a_isoflop_max']:.3f}. The surface method gives the higher values throughout. The learning-rate "
        f"check at 10<sup>14</sup> found that half the rate was {-100 * F['add_lr_x0.5_gain']:.2f}% worse and double the rate "
        f"{-100 * F['add_lr_x2_gain']:.2f}% worse than the rate used, so there is {F['add_lr_verdict']}.")
    r.h2("4.6 Where the Fitted Surface Fails")
    fs_ = r.fig_label()
    r.p(f"The root-mean-square log residual of the surface fit is {pc('c4_original_rms')}, larger than the largest standard "
        f"deviation of a cell mean ({pc('c4_original_sigma_cell_max')}), so the formula does not describe every cell within "
        f"its noise. The misfit is organised by budget: the mean residual is {100 * F['audit_resid_mean_1e12']:+.2f}% at "
        f"10<sup>12</sup>, {100 * F['audit_resid_mean_3e12']:+.2f}% at 3·10<sup>12</sup> and "
        f"{100 * F['audit_resid_mean_1e13']:+.2f}% at 10<sup>13</sup>, and close to zero at the larger budgets. It is not "
        f"confined to short runs ({fs_}): of the {F['audit_n_short']} cells trained for fewer than 2,500 steps, only "
        f"{F['audit_n_short_under2']} are under-predicted by more than 2%, and the largest residuals include small models "
        f"trained for {F['audit_top1_steps']:,} and {F['audit_top3_steps']:,} steps. Optimisation-limited short runs are "
        "therefore one candidate explanation, not an established finding. In synthetic data with a short-run penalty added "
        f"to our fitted surface, the penalty biased a upward by at most {F['c4_kappa0.09_bias']:.3f} and left the coverage of "
        f"the intervals at {F['c4_kappa0.09_coverage']:.2f} or more. Because the real misfit is larger than the noise, the "
        "surface intervals are probably too narrow, which is why the range across methods is the headline result.")
    r.figure(fs_, "figC3_step_audit", "Surface-fit residual of every cell against its number of optimiser steps; the dotted "
             "line marks 2,500 steps.", 11.5)
    r.h2("4.7 Counting Conventions")
    convs = (("nonemb_6N", "Non-embedding N, 6N FLOPs"), ("total_exact", "Total N, exact FLOPs"), ("total_6N", "Total N, 6N FLOPs"))
    rows = [["Convention", "a [95% interval]", "Paired difference Δa [95%]", "Rule R4"],
            ["Non-embedding N, exact FLOPs (headline)", iv(F, "a_nonemb_exact"), "–", "–"]]
    for k, name in convs:
        rows.append([name, iv(F, "a_" + k), f"{F['delta_a_point_' + k]:+.3f} [{F['delta_lo_' + k]:+.3f}, "
                     f"{F['delta_hi_' + k]:+.3f}]", F["R4_" + k]])
    r.table(t_conv, "The allocation exponent under four counting conventions (RQ4)", rows,
            widths=[2.6, 1.9, 2.1, 1.6], font=10)
    lo, hi = min(F["delta_a_point_" + k] for k, _ in convs), max(F["delta_a_point_" + k] for k, _ in convs)
    r.p(f"The paired bootstrap detects small shifts of {lo:+.3f} to {hi:+.3f} ({t_conv}), but they are far below the 0.1 "
        "that rule R5 allows us to interpret, so no practical convention effect is claimed. This agrees with the explanation "
        "of Pearce and Song and of Porian et al.: with only 27 symbols, the embedding tables and the output layer that the "
        "conventions treat differently are a small part of our models.")
    r.h2("4.8 Power Laws in Model Size and Data")
    fpl = r.fig_label()
    r.p(f"With the data fixed at 15 million characters, the loss falls with model size as a power law with exponent "
        f"{F['L_vs_N_alpha_no_offset']:.3f} over {F['L_vs_N_decades']:.2f} decades (R1: {F['L_vs_N_R1']}). Kaplan et al. "
        f"report {val('K1')} for models trained to convergence on unlimited data ({loc('K1')}), a different definition. With "
        f"the model fixed at (4,80), the loss against data bends visibly (R1: {F['L_vs_D_R1']}); its no-offset exponent of "
        f"{F['L_vs_D_alpha_no_offset']:.3f} should be read with that caveat ({fpl}). For RQ5, removing the offset E "
        f"changes the RMS residual of the surface only from {F['rq5_rms_with_E']:.4f} to {F['rq5_rms_without_E']:.4f}, less "
        f"than the noise, yet moves α from {F['alpha']:.3f} to {F['rq5_alpha_without_E']:.3f}: E is weakly identified by "
        "these data.")
    r.figure2(fpl, ["fig1_loss_vs_N", "fig2_loss_vs_D"], "Loss against model size at 15 million characters (left) and against "
              "data for size (4,80) (right), with power-law fits without (dashed) and with (solid) an offset.", 7.7)
    r.h2("4.9 Held-out Test Split and Generated Text")
    r.p(f"After the analysis was final, the test split, which had never been used for any decision, was evaluated once for "
        f"all {F['test_n_models']} grid models. Test loss is on average {100 * (F['test_over_val_geomean'] - 1):.1f}% higher "
        f"than validation loss, and the logarithms of the two correlate at {F['test_val_log_corr']:.4f}, so every ranking and "
        "conclusion is the same on held-out text.")
    samp = (ROOT / "results/samples/samples.md").read_text(encoding="utf-8").splitlines()

    def sample(prefix):
        for i, l in enumerate(samp):
            if l.startswith("## " + prefix):
                for j in range(i, min(i + 30, len(samp))):
                    if samp[j].startswith("temperature 0.8, seed 0"):
                        return samp[j + 2][2:][:230]
        return ""
    r.table(t_samp, "Text generated at the same compute (3·10<sup>13</sup> FLOPs) from the prompt 'the history of '", [
        ["Model", "Cell-mean validation loss", "Generated text (temperature 0.8, first characters)"],
        [f"Largest, (8,160), {F['cell_3e13_8x160_D_M']:.1f}M characters", f"{F['cell_3e13_8x160_loss']:.4f}",
         sample("C = 3e+13, largest")],
        [f"Compute-optimal, (3,80), {F['cell_3e13_3x80_D_M']:.1f}M characters", f"{F['cell_3e13_3x80_loss']:.4f}",
         sample("C = 3e+13, lowest loss")]],
        widths=[1.8, 1.3, 4.9], font=9.5)
    r.p(f"{t_samp} illustrates what the losses mean. At the same compute, the oversized model trained on little text mixes real "
        "words with invented ones, while the compute-optimal model writes mostly real words. Both are single samples and "
        "only illustrate the difference.")
    r.h2("4.10 Comparison with Published Results")
    fc = r.fig_label()
    r.p(f"{fc} places our estimates beside the published values, all read from the original papers with their locations "
        f"({t_cmp}). The comparison that uses the same definition as ours is Kaplan's fixed-batch value 0.88, which lies "
        "inside our headline interval. Hoffmann's values use total parameters; our total-parameter convention moves a by less "
        "than 0.03. Absolute losses and the fitted constants E, A and B are not comparable, because the data, the "
        "tokenisation and the scale differ.")
    r.figure(fc, "fig10_comparison", "Our allocation exponents (95% intervals) beside published values read from the papers; "
             "scale, data and tokenisation differ.", 14)
    rows = [["Source", "Definition", "a", "Same definition as ours?"]]
    for rid, src, dfn in (("K5", f"Kaplan et al. {c('kaplan')}", "non-embedding N; batch-adjusted compute"),
                          ("K6", f"Kaplan et al. {c('kaplan')}", "non-embedding N; fixed-batch compute"),
                          ("H2", f"Hoffmann et al. {c('hoffmann')}", "IsoFLOP; total parameters"),
                          ("H3", f"Hoffmann et al. {c('hoffmann')}", "parametric surface; total parameters"),
                          ("P2", f"Porian et al. {c('porian')}", "Kaplan's procedure reproduced"),
                          ("P6", f"Porian et al. {c('porian')}", "after all corrections")):
        rows.append([f"{src}, {loc(rid)}", dfn, r.S[rid]["value_as_printed"].split(";")[0], r.S[rid]["same_definition_as_ours"]])
    rows.append(["This work (surface)", "non-embedding N; exact fixed-batch compute", iv(F, "a_nonemb_exact"), "–"])
    rows.append(["This work (IsoFLOP)", "non-embedding N; exact fixed-batch compute", iv(F, "a_isoflop"), "–"])
    r.table(t_cmp, "Allocation exponents compared, with the definition each uses", rows,
            widths=[2.6, 2.3, 2.0, 1.2], font=9.5)
    r.h2("4.11 Discussion")
    r.p(f"The experiment supports one conclusion firmly: at {F['design_N_min']:,} to {F['design_N_max']:,} parameters on "
        "character-level text, the compute-optimal model size grows faster with compute than the equal-split rule implies. "
        "Every estimate is above 0.5, and the pre-registered estimate is consistent with Kaplan's value under the rule fixed "
        "in advance. It does not support the stronger statement that Kaplan's allocation is correct and Hoffmann's wrong. "
        "The value of a depends on the estimator and on which budgets are included, several intervals include 0.5, and the "
        "fitted surface misfits the smallest budgets.")
    r.p("Several explanations for a larger exponent at this scale are possible, but this experiment varied none of them, so "
        "they remain candidates: the loss form does not fit the smallest budgets; the learning-rate model explains only "
        f"part of the variation in the best learning rate (R<sup>2</sup> = {F['pilot2_lr_r2']:.2f}), whereas Porian et al. show "
        "that per-size tuning lowers the exponent; our models are roughly ten thousand times smaller than those in the papers; "
        "and characters carry less information than word pieces. The experiment does rule out two explanations: the "
        "counting convention (Section 4.7), and noise in single runs, which the replicate seeds and the bootstraps account for.")
    r.p("The project also produced a methodological finding that is easy to overlook: the batch-size rule of the original plan "
        "would have produced a scaling law of the optimiser rather than of the model (Section 3.7). The same kind of hidden "
        "procedural effect is what Porian et al. found at large scale, and it is the strongest argument for running pilot "
        "studies and freezing the design before the main experiment.")

    # ----------------------------------------------------------------------------------- Chapter 5
    r.chap("Conclusion and Future Work")
    r.h2("5.1 Summary of the Work")
    r.p(f"We built a complete, tested pipeline for scaling-law experiments on a laptop CPU, from data preparation and a "
        f"from-scratch GPT implementation with exact compute accounting to curve fitting, bootstrap inference and automatic "
        f"verification of every reported number. Using it, we trained {F['design_runs_total']} models and measured the "
        f"compute-optimal allocation of small character-level transformers under a design frozen before the main experiment.")
    r.h2("5.2 Key Findings")
    r.add(t="numbered", items=[
        f"The compute-optimal model size grows with compute with an exponent a from {rng} across all {F['range_n_rows']} "
        f"estimates; every point estimate exceeds the equal-split value of 0.5.",
        f"The pre-registered estimate, {iv(F, 'a_nonemb_exact')}, is {F['R3_a_nonemb_exact']} under rule R3, and its interval "
        "also contains Kaplan's fixed-batch value 0.88.",
        "The IsoFLOP estimate is lower and less certain, and its verdict depends on the replicate seeds at the largest budget.",
        "Counting conventions change a by less than 0.03, too little to interpret here.",
        "The fitted loss surface misfits the smallest budgets, so its intervals are probably too narrow.",
        "A batch-size rule that ties batch size to data size can masquerade as a scaling law; the pilot caught it."])
    r.h2("5.3 Limitations")
    r.add(t="bullets", items=[
        f"Scale: {F['design_N_min']:,} to {F['design_N_max']:,} parameters, one corpus, one architecture, context "
        f"{F['design_ctx']}, character tokens, CPU only.",
        "Exponent intervals are wide, and the estimate depends on the method and on the budgets included.",
        "The learning rate comes from a fitted model, and the rates at the largest budget are extrapolated, although a check at "
        "one cell found no sign that they are wrong.",
        "The batch size was fixed by a fallback rule because the preferred rule could not be satisfied.",
        "The team recorded the design and the decision rules in advance, but not its expected results."])
    r.h2("5.4 Future Scope")
    r.add(t="bullets", items=[
        "Repeat the experiment on a GPU with models one to two orders of magnitude larger, to see whether the exponent moves "
        "towards 0.5 as Porian et al. and Pearce and Song predict.",
        "Tune the learning rate and batch size separately for each model size, the correction that Porian et al. found to "
        "matter most.",
        "Replace characters with a word-piece tokeniser and add a second corpus, to separate the effect of tokenisation from "
        "that of scale.",
        "Add Hoffmann's first approach (several training lengths per model size) and alternative loss forms that fit the "
        "smallest budgets better.",
        "Release the pipeline as a teaching tool: its tests, pre-registration and number checker apply to any small empirical "
        "machine-learning study."])

    # ----------------------------------------------------------------------------------- Appendices, then references
    r.add(t="back_title", text="APPENDIX A  ACCEPTED / COMMUNICATED PAPERS")
    r.toc.append({"level": 0, "text": "APPENDIX A  ACCEPTED / COMMUNICATED PAPERS", "find": "APPENDIX A", "first_line": True,
                  "region": "body"})
    r.p("No paper based on this work has been accepted or communicated so far.")
    r.add(t="back_title", text="APPENDIX B  RESULTS OF EVERY CELL")
    r.toc.append({"level": 0, "text": "APPENDIX B  RESULTS OF EVERY CELL", "find": "APPENDIX B", "first_line": True,
                  "region": "body"})
    r.chapter = "B"
    r.ntab = 0
    rows = [["Budget (FLOPs)", "Size (L, d)", "D (million chars)", "Steps", "Seeds", "Mean validation loss", "Seed sd"]]
    gc = pd.read_csv(T / "grid_cells.csv")
    for g in gc.itertuples():
        k = f"cell_{g.C:.0e}_{g.L}x{g.d}".replace("+", "")
        rows.append([f"{g.C:.0e}".replace("e+", "e"), f"({g.L},{g.d})", f"{F[k + '_D_M']:.2f}", f"{F[k + '_steps']:,}",
                     F[k + "_seeds"], f"{F[k + '_loss']:.4f}", pc(k + "_sd") if k + "_sd" in F else "–"])
    r.table(r.tab_label("B"), "Final validation loss of every cell of the main grid (geometric mean over seeds)", rows,
            widths=[1.3, 1.1, 1.3, 1.0, 0.8, 1.6, 1.0], font=9.5, align=["left", "center", "right", "right", "center", "right", "right"])
    r.add(t="back_title", text="APPENDIX C  REPRODUCIBILITY AND USE OF AI TOOLS")
    r.toc.append({"level": 0, "text": "APPENDIX C  REPRODUCIBILITY AND USE OF AI TOOLS", "find": "APPENDIX C",
                  "first_line": True, "region": "body"})
    r.p("All code, run records, tables and figures are kept in the project repository (git tags protocol-v1, results-v1, "
        "addendum-v1 and submission). From a fresh clone with a new Python environment, the commands python tasks.py setup, "
        "tasks.py data, tasks.py test and tasks.py analyze, followed by the analysis and document scripts listed in the "
        "repository's README, regenerate every table; a fresh-clone run reproduced every fit table byte for byte "
        "(docs/REPRO.md). The paper values quoted in this report are recorded with their page and table in "
        "docs/PAPER_EXTRACTION.csv, and the references with the records used to check them in docs/REFERENCES.csv.")
    r.p("<b>Use of AI tools.</b> " + TEAM["ai_statement"])
    r.add(t="back_title", text="REFERENCES")
    r.toc.append({"level": 0, "text": "REFERENCES", "find": "REFERENCES", "first_line": True, "region": "body"})
    r.add(t="refs", items=[r.R[k]["formatted"] for k in r.order])
    unused = set(r.R) - set(r.order)
    if unused:
        raise SystemExit(f"references never cited: {sorted(unused)}")
    return r


# ------------------------------------------------------------------------------------------------- output
def md_text(b) -> list[str]:
    strip = lambda s: re.sub(r"</?(?:b|i)>", "", s).replace("<sub>", "_").replace("</sub>", "").replace("<sup>", "^").replace("</sup>", "").replace("[[", "").replace("]]", "")  # noqa: E731
    t = b["t"]
    if t == "p":
        return [strip(b["text"]), ""]
    if t in ("page_title", "list_title", "back_title"):
        return [f"# {b['text']}", ""]
    if t == "chapter":
        return [f"# CHAPTER {b['num']} {b['title']}", ""]
    if t == "h2":
        return [f"## {b['text']}", ""]
    if t == "h3":
        return [f"### {b['text']}", ""]
    if t in ("bullets", "numbered"):
        return [f"- {strip(x)}" for x in b["items"]] + [""]
    if t in ("figure", "figure2", "code"):
        return [strip(b["caption"]), ""]
    if t == "table":
        return [strip(b["caption"])] + ["| " + " | ".join(strip(x) for x in row) + " |" for row in b["rows"]] + [""]
    if t == "equation":
        return [strip(b["text"]) + " " + b["num"], ""]
    if t == "algorithm":
        return [strip(b["title"])] + [strip(x) for x in b.get("io", [])] + [f"{i + 1}. {strip(s['text'])}" for i, s in enumerate(b["steps"])] + [""]
    if t == "signature":
        return [strip(x) for x in b["left"] + b["right"]] + [""]
    if t == "refs":
        return [f"{i + 1}. {x}" for i, x in enumerate(b["items"])] + [""]
    return []


ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]


def word_to_pdf(docx: Path, pdf: Path) -> None:
    pdf.unlink(missing_ok=True)
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx}', $false, $true); $d.ExportAsFixedFormat('{pdf}', 17); $d.Close(0); $w.Quit()")
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='Stop'; " + ps],
                         capture_output=True, text=True)
    if not pdf.exists():
        raise SystemExit(f"Word export failed: {res.stderr.strip()[:500]}")


def page_texts(pdf: Path) -> list[str]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    return [" ".join(doc[i].get_textpage().get_text_range().split()) for i in range(len(doc))]


def first_line(pdf: Path) -> list[str]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    out = []
    for i in range(len(doc)):
        lines = [l.strip() for l in doc[i].get_textpage().get_text_range().splitlines() if l.strip()]
        lines = [l for l in lines if not re.fullmatch(r"[ivxlc]+|Page \| \d+", l)]      # footers come first
        out.append(lines[0] if lines else "")
    return out


def locate(r: Report, pdf: Path) -> dict:
    texts, firsts = page_texts(pdf), first_line(pdf)
    body0 = next(i for i, t in enumerate(texts) if re.search(r"Page \| 1(?!\d)", t))
    norm = lambda s: " ".join(re.sub(r"<[^>]+>|\[\[|\]\]", "", s).replace("—", "-").split())  # noqa: E731
    pages = {}

    def find(text, start, end, first=False):
        key = norm(text)
        for i in range(start, end):
            if (first and firsts[i].startswith(key)) or (not first and key in texts[i]):
                return i
        raise SystemExit(f"could not locate {text!r} on pages {start + 1}-{end}")
    for name in ("ABSTRACT", "ACKNOWLEDGEMENT", "LIST OF FIGURES", "LIST OF TABLES"):
        pages[name] = ROMAN[find(name, 1, body0, first=True)]
    for e in r.toc:
        pages[e["text"]] = str(find(e["find"], body0, len(texts), first=e.get("first_line", False)) - body0 + 1)
    for e in r.lof + r.lot:
        pages[e["text"]] = str(find(e["find"], body0, len(texts)) - body0 + 1)
    pages["_body0"], pages["_n"] = body0, len(texts)
    ref_page = find("REFERENCES", body0, len(texts), first=True)
    pages["_body_pages_to_refs"] = ref_page - body0
    return pages


def assemble(r: Report, pages: dict | None) -> dict:
    pg = (lambda k: pages[k]) if pages else (lambda k: "00")
    toc = [{"level": 0, "text": n, "page": pg(n)} for n in ("ABSTRACT", "ACKNOWLEDGEMENT", "LIST OF FIGURES", "LIST OF TABLES")]
    toc += [{"level": e["level"], "text": e["text"], "page": pg(e["text"])} for e in r.toc]
    lof = [{"level": 1, "text": e["text"], "page": pg(e["text"])} for e in r.lof]
    lot = [{"level": 1, "text": e["text"], "page": pg(e["text"])} for e in r.lot]
    front = []
    for b in r.front:
        if b["t"] == "toc":
            b = dict(b, entries={"__TOC__": toc, "__LOF__": lof, "__LOT__": lot}[b["entries"]])
        front.append(b)
    return {"meta": {"title": TITLE, "author": "[Team]", "subject": "B.Tech minor project report"},
            "cover": r.cover, "front": front, "body": r.body}


def strip_dir_entries(path: Path) -> None:
    """Rewrite an Office zip without folder entries (some online viewers refuse files that have them)."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist() if not i.filename.endswith("/")]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, data in items:
            z.writestr(i, data)


def build(r: Report, pages, tmp: Path) -> None:
    cj = tmp / "report_content.json"
    cj.write_text(json.dumps(assemble(r, pages), ensure_ascii=False), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "slides" / "build_report.js"), str(cj), str(DOCX)], check=True, cwd=ROOT / "slides",
                   capture_output=True)
    strip_dir_entries(DOCX)
    word_to_pdf(DOCX, PDF)


def main() -> None:
    r = content()
    if r.abstract_words > 250:
        raise SystemExit(f"abstract has {r.abstract_words} words (limit 250)")
    md = []
    for part in (r.cover, r.front, r.body):
        for b in part:
            md += md_text(b)
    text = "\n".join(md) + "\n"
    for x in TEAM["students"]:
        for v in (x["name"], x["roll"]):
            text = text.replace(v.replace("[[", "").replace("]]", ""), "TEAM")
    for v in (TEAM["guide"]["name"], TEAM["guide"]["designation"], TEAM["head_of_department"]):
        text = text.replace(v.replace("[[", "").replace("]]", ""), "TEAM")
    MD.write_text(text, encoding="utf-8")
    tmp = ROOT / "slides"
    build(r, None, tmp)                       # pass 1: page numbers unknown
    pages = locate(r, PDF)
    build(r, pages, tmp)                      # pass 2: write the page numbers in
    again = locate(r, PDF)
    changed = [k for k in pages if not k.startswith("_") and pages[k] != again[k]]
    if changed:
        build(r, again, tmp)
        pages = locate(r, PDF)
    (tmp / "report_content.json").unlink(missing_ok=True)
    print(f"wrote {DOCX.name}, {PDF.name}, {MD.name}: {pages['_n']} pages, body to references "
          f"{pages['_body_pages_to_refs']} pages, abstract {r.abstract_words} words, {len(r.order)} references")


if __name__ == "__main__":
    main()
