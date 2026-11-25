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
        f"Under a fixed compute budget, training a language model means splitting the budget between model size and the "
        f"amount of training text. Two widely cited studies disagree on how the split should change as the budget grows: "
        f"one finds that the best model size grows almost as fast as compute, the other that model size and data should "
        f"grow equally. We measured the quantity in dispute, the allocation exponent a in N<sub>opt</sub> ∝ C<sup>a</sup>, "
        f"at a scale a laptop CPU can handle. We wrote a GPT-style character-level model in PyTorch, trained "
        f"{F['design_grid_runs']} models on the text8 corpus across {F['design_cells']} combinations of compute budget "
        f"(10<sup>12</sup> to 10<sup>14</sup> FLOPs) and model size ({F['design_N_min']:,} to {F['design_N_max']:,} "
        f"parameters), and fitted the loss-surface and IsoFLOP methods from the literature. We fixed the design and decision "
        f"rules before the main experiment, counted compute exactly (attention included), traced every reported number to a "
        f"result file, and reran the analysis from a fresh copy of the code. The {F['range_n_rows']} estimates of a range "
        f"from {F['range_a_min']:.3f} to {F['range_a_max']:.3f}, all above the 0.5 of the equal-split rule. The "
        f"pre-registered estimate is {F['a_nonemb_exact']:.3f} (95% interval {F['a_nonemb_exact_lo']:.3f} to "
        f"{F['a_nonemb_exact_hi']:.3f}), which contains both values reported by the first study and excludes 0.5. Because "
        f"the estimate depends on the fitting method and the fitted surface misfits the smallest budgets, we report the "
        f"result as a range. It applies to small character-level models and does not settle the question for large ones.")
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
    # The lists of figures and tables were removed at the team's request (2026-11-25).

    # =====================================================================================================  BODY
    r.cur = r.body
    # ----------------------------------------------------------------------------------- Chapter 1
    r.chap("Introduction")
    r.h2("1.1 Background")
    r.p("Given the symbols of a text so far, a language model assigns a probability to each symbol that could come next. "
        "We measure its quality with the cross-entropy loss, the average of −ln p over the symbols that actually follow, in "
        "nats; lower is better. Over the past decade, researchers have found that this loss falls in a regular way as models "
        f"get larger, read more text or use more training compute {c('hestness', 'kaplan')}. The relationship is close to a "
        "power law, so it shows up as a straight line when both axes are logarithmic. These regularities are called "
        "scaling laws.")
    r.p("They are useful because large models are expensive to train. Once the law is known, a series of small runs can "
        "predict how a much larger run will behave and, more usefully, how to spend a fixed compute budget before the large "
        "run starts.")
    r.h2("1.2 Problem Statement")
    r.p(f"Training a transformer with N parameters on D tokens takes about C ≈ 6ND floating-point operations (FLOPs) "
        f"{c('kaplan')}. With C fixed, a larger model has to be trained on fewer tokens, and one particular split gives the "
        "lowest loss. If the best split is written N<sub>opt</sub>(C) and D<sub>opt</sub>(C), scaling studies describe how "
        "it moves with the budget using two exponents:")
    r.eq(r.eq_label(), "N<sub>opt</sub> ∝ C<sup>a</sup>,     D<sub>opt</sub> ∝ C<sup>b</sup>,     a + b ≈ 1")
    r.p(f"Kaplan et al. {c('kaplan')} report a = {val('K5')} when compute is adjusted for batch size, and {val('K6')} when "
        f"it is measured against the compute their fixed batch size actually used. They conclude that most extra compute "
        f"should go into larger models. Hoffmann et al. {c('hoffmann')} estimate the exponent with three independent "
        f"methods, get values between 0.46 and 0.50, and conclude that model size and data should grow at the same rate. "
        f"For the same budget, the two answers give very different training plans.")
    r.p("<b>Problem.</b> Measure the allocation exponent a under controlled conditions with every run recorded, find out "
        "which of the published values the measurements agree with, and work out how much the answer depends on choices "
        "made in the experiment and in the analysis.")
    r.h2("1.3 Motivation")
    r.p(f"Later studies found that much of the disagreement comes from how the experiments were run and counted: whether the "
        f"compute of the output layer is included, how long the learning-rate warmup lasts, whether the optimiser is tuned "
        f"separately for each model size, and whether embedding parameters are counted {c('porian', 'pearce')}. An exponent "
        "therefore cannot be judged without knowing the procedure behind it.")
    r.p("A small experiment can do things that large studies usually cannot afford. It can repeat every cell with several "
        "random seeds, keep a record of every run, and refit the result under different counting conventions and fitting "
        "methods. That shows how much an allocation exponent moves when these choices change, which is worth knowing when "
        "reading any scaling-law result. Building the full pipeline, from data preparation and model code to curve fitting "
        "and statistical inference, was also substantial practice in machine-learning engineering and experimental design.")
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
    r.p(f"{t_rq} turns the objectives into five research questions.")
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
        f"parameters, each trained for a single pass over its share of the character-level text8 corpus, at compute budgets "
        f"from {E(12)} to {E(14)} FLOPs, all on one laptop CPU. Large models, word-piece tokenisation and other corpora are "
        "outside its scope, and it makes no claim about which published exponent holds at large scale. Where our results "
        "differ from the papers, we report the difference as a result and say which possible causes this experiment can "
        "test and which it cannot.")
    r.h2("1.7 Organisation of the Report")
    r.p("Chapter 2 reviews the scaling-law literature and the points on which it disagrees. Chapter 3 describes the dataset, "
        "the model, the compute accounting, the experimental design, the training procedure, the fitting methods and the "
        "statistical decision rules, together with the tools used. Chapter 4 presents and discusses the results, including "
        "robustness checks and a comparison with the published values. Chapter 5 summarises the findings, the limitations and "
        "the directions for future work.")

    # ----------------------------------------------------------------------------------- Chapter 2
    r.chap("Literature Review")
    r.h2("2.1 Empirical Scaling Studies")
    r.p(f"Hestness et al. {c('hestness')} measured how generalisation error falls as the training set grows in four "
        "domains: machine translation, language modelling, image processing and speech recognition. The error followed a "
        "power law in every domain. Better models shifted the error curve but did not seem to change its exponent, and the "
        "model size needed grew sublinearly with the amount of data. Later scaling laws for language models start from "
        "these measurements.")
    r.h2("2.2 Scaling Laws for Neural Language Models")
    r.p(f"Kaplan et al. {c('kaplan')} trained transformer language models over a wide range, with model sizes from “768 to "
        f"1.5 billion non-embedding parameters” and datasets from “22 million to 23 billion tokens” ({loc('K10')}), and "
        f"fitted power laws relating the loss to parameters, data and compute. When size is the only limit, the loss falls "
        f"with the non-embedding parameter count with exponent α<sub>N</sub> = {val('K1')}; when data is the only limit, the "
        f"exponent is α<sub>D</sub> = {val('K2')} ({loc('K1')}). Compute is estimated from the forward cost per token, "
        f"{val('K9')} ({loc('K9')}), which includes the attention context term but leaves out the output layer. The models "
        f"were trained with “a 3000 step linear warmup followed by a cosine decay to zero” and a batch size of “512 "
        f"sequences of 1024 tokens” ({loc('K11')}).")
    r.p(f"On allocation, they report that the optimal model size grows as C<sub>min</sub><sup>{val('K5')}</sup> "
        f"({loc('K5')}), where C<sub>min</sub> is compute adjusted for batch size. Fitted against the compute actually spent "
        f"with a fixed batch, the same optimal points give {val('K6')} ({loc('K6')}). The paper prints both values. The one "
        "usually quoted is 0.73, but because we also train with a fixed batch, 0.88 is the like-for-like comparison for our "
        "measurements.")
    r.h2("2.3 Compute-Optimal Training")
    t_h, t_p, t_pos = r.tab_label(), r.tab_label(), r.tab_label()
    r.p(f"Hoffmann et al. {c('hoffmann')} trained over 400 language models “ranging from 70 million to over 16 billion "
        f"parameters on 5 to 500 billion tokens” ({loc('H7')}) and concluded that “model size and the number of training "
        f"tokens should be scaled in equal proportions”. They estimated the allocation in three independent ways "
        f"({t_h}); the third fits a parametric loss surface to all runs at once:")
    e_surf = r.eq_label()
    r.eq(e_surf, "L(N, D) = E + A / N<sup>α</sup> + B / D<sup>β</sup>")
    r.p(f"Here E is the loss no model can reach, A/N<sup>α</sup> is the penalty for a finite model and B/D<sup>β</sup> the "
        f"penalty for finite data. The fitted constants are {val('H4')} ({loc('H4')}), obtained with a {val('H5')} "
        f"({loc('H5')}). For compute, the paper counts {val('H8')} ({loc('H8')}). On learning-rate schedules it reports: "
        f"{val('H9')} ({loc('H9')}).")
    r.table(t_h, "The three estimation approaches of Hoffmann et al. (values as printed, 10th to 90th percentile)", [
        ["Approach", "Idea", "Reported result", "Location"],
        ["1. Training-curve minima", "Lowest loss reached by any run at each compute level", val("H1"), loc("H1")],
        ["2. IsoFLOP profiles", "Fix compute, vary model size, take the minimum of a parabola", val("H2"), loc("H2")],
        ["3. Parametric surface", f"Fit Equation {e_surf} and minimise it at fixed compute", val("H3"), loc("H3")]],
        widths=[1.7, 2.6, 2.5, 1.2], font=10)
    r.h2("2.4 Explaining the Disagreement")
    r.p(f"Porian et al. {c('porian')} reproduced Kaplan's procedure and then closed the gap to Hoffmann's result one "
        f"correction at a time ({t_p}). Four changes each lowered the exponent: counting the compute of the last layer, "
        "fixing the warmup length, matching the cosine decay to the run length and tuning the optimiser for each model "
        "size. After all four, the exponent agreed with the Chinchilla value.")
    r.table(t_p, f"The step-by-step corrections of Porian et al. ({loc('P2')})", [
        ["Step", "Change to the training procedure", "Exponent a (OpenWebText2; RefinedWeb)"],
        ["0", "Reproduce Kaplan's setup", val("P2")],
        ["1", "Count the compute of the last (output) layer", val("P3")],
        ["2", "Correct the warmup length", val("P4")],
        ["3", "Cosine decay matched to the run length", val("P5")],
        ["4", "Tune the optimiser for each model size", val("P6")]],
        widths=[0.6, 3.3, 4.2], font=10)
    r.p(f"Pearce and Song {c('pearce')} argue that much of the Kaplan-Chinchilla discrepancy comes from Kaplan “counting "
        f"non-embedding rather than total parameters”, together with an analysis done at small scale ({loc('S1')}). In "
        f"their simulation the two conventions give {val('S3')} ({loc('S3')}), and they recommend that the scaling community "
        f"“measures total parameters and total compute, and uses an offset in the compute-loss relationship” ({loc('S2')}).")
    r.p(f"Besiroglu et al. {c('besiroglu')} tried to replicate Hoffmann's third approach using data reconstructed from the "
        "published plots. In their analysis the reported estimates did not agree with the first two approaches and the "
        "confidence intervals were implausibly narrow, while their own re-derivation matched approaches 1 and 2. We ran "
        f"into a related problem while extracting values for this project: in Hoffmann's Table 2, the approach-3 point "
        f"estimate for a lies outside its own printed interval ({val('H3').split(';')[0]}).")
    r.h2("2.5 Transformer Language Models")
    r.p(f"The transformer {c('vaswani')} replaced recurrence with attention, so each position in a sequence can draw on "
        "information from other positions in one step. In a decoder-only language model each position can attend only to "
        "earlier ones (causal attention), which lets the model learn to predict the next symbol at every position in "
        f"parallel. Al-Rfou et al. {c('alrfou')} reached 1.13 bits per character on text8, the corpus we use, with a deep "
        "(64-layer) transformer and a fixed context. Our models are much smaller and each reads at most 90 million "
        f"characters, once. Our best validation loss, {F['val_loss_min']:.4f} nats ({F['val_bpc_min']:.3f} bits) per "
        "character, is therefore not comparable with theirs. This project is about the scaling relationship, and we made "
        f"no attempt to build the strongest model. For training we use AdamW, which decouples weight decay from the "
        f"gradient step {c('adamw')}, as implemented in PyTorch {c('pytorch')}.")
    r.h2("2.6 Research Gap")
    r.p("The published studies differ in scale, data, counting conventions and fitting methods, and the later papers show that "
        f"these choices can move the exponent about as much as the disagreement itself ({t_pos}). The studies reviewed here "
        "do not include a small, fully recorded experiment in which each of these choices is varied and its effect measured "
        "with uncertainty intervals, and in which every comparison with a paper says whether the definitions match. This "
        "project sets out to be one. We also use two practices that are common in other empirical sciences but rare in "
        f"scaling-law work: resampling-based uncertainty {c('efron')} and pre-registering the design and decision rules "
        f"before collecting data {c('nosek')}.")
    r.table(t_pos, "Positioning of this work among the reviewed studies", [
        ["Study", "Scale studied", "Allocation methods", "Reported a"],
        [f"Kaplan et al. {c('kaplan')}", "768 to 1.5B non-embedding parameters; 22M to 23B tokens",
         "Optimal points from training curves",
         f"{val('K5')} (batch-adjusted); {val('K6')} (fixed batch)"],
        [f"Hoffmann et al. {c('hoffmann')}", "over 400 models; 70M to over 16B parameters; 5B to 500B tokens",
         "Curve minima, IsoFLOP, parametric surface", "0.50, 0.49, 0.46"],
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
    r.p(f"The work had three phases ({fl}). First, in the design phase, we prepared the data, wrote and tested the model and "
        "its compute accounting, and ran pilot studies to choose the training settings. This phase ended when we froze the "
        "design and the decision rules in writing (git tag protocol-v1). Next, in the experiment phase, we trained and "
        "recorded every planned run. Finally, in the analysis phase, we fitted the scaling laws, estimated uncertainty and "
        "applied the frozen decision rules. We also checked the results and the values taken from the papers, and confirmed "
        "that the whole chain could be reproduced.")
    r.figure(fl, "figR1_methodology", "Methodology: the three phases of the project and the steps within each.", 15.5)
    r.h2("3.2 Dataset Description")
    r.p(f"We use text8 {c('text8')}, the first 10<sup>8</sup> bytes of an English Wikipedia dump from 2006-03-03 after "
        "cleaning. The cleaning lower-cases the text, spells digits out as words and keeps only the letters a to z and the "
        "space, so the corpus has exactly 27 distinct symbols. It begins:")
    r.p("<i>anarchism originated as a term of abuse first used against early working class radicals including the diggers of "
        "the english revolution and the sans culottes of the french revolution ...</i>", align="left")
    r.p("We store each character as one byte holding its index (0 to 26), with one binary file per split. Each split is a "
        "contiguous block of the file, so no sentence appears in two splits, and the vocabulary comes from the training "
        f"split alone. {t_ds} summarises the dataset and what each part is used for.")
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
    r.p(f"Training uses <i>windows</i> of {F['design_ctx']} consecutive characters, plus the next character as the final "
        "target. We cut the training text into non-overlapping windows. Each run shuffles them with a seeded random "
        "permutation and takes exactly as many as it needs. No window is used twice in a run, so each run is a single pass "
        "over its data, and a run that asks for more windows than exist stops with an error. Data therefore cannot be "
        "repeated without our noticing.")
    r.h2("3.3 Model Architecture")
    fa = r.fig_label()
    r.p(f"The model ({fa}) is a pre-LayerNorm decoder-only transformer {c('vaswani')}. A token embedding maps each "
        f"character to a vector of width d, and a learned position embedding is added to it. The sequence then goes through "
        f"L identical blocks. Each block has causal self-attention with heads of dimension {F['cfg_head_dim']} and a "
        f"two-layer MLP of width {F['cfg_mlp_ratio']}d with GELU activation; both sub-layers come after a LayerNorm and sit "
        "inside a residual connection. After a final LayerNorm, the output layer reuses the token embedding (tied weights) "
        "to produce 27 scores. The model has no bias terms and no dropout. Its number of non-embedding parameters is")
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
        f"those terms are too large to ignore, so we count the training FLOPs per character as")
    r.eq(e_f, "f(L, d) = 3 · (2N + 2·L·n<sub>ctx</sub>·d + 2·V·d)")
    r.p(f"The first term counts one multiplication and one addition per weight in the forward pass. The second is attention "
        f"over a context of n<sub>ctx</sub> = {F['design_ctx']} positions, halved on average by the causal mask, in the form "
        f"Kaplan et al. use ({loc('K9')}). The third is the output layer with V = {F['design_vocab']}, and the factor 3 covers "
        f"the backward pass. For the smallest model, (2,32), this comes to {F['design_fpt_2x32']:,} FLOPs per character. "
        f"Attention makes up {pc('design_attn_share_2x32', 0)} of that, adding {pc('design_attn_over_6N_2x32', 0)} on top "
        f"of the 6N estimate. Because the vocabulary is tiny, the output layer is at most {pc('design_head_share_2x32', 1)}. "
        "We do not count LayerNorm, softmax or GELU, so 'exact' is a convention; we checked the matrix terms against "
        "PyTorch's own FLOP counter. For a budget C, a model of size (L, d) is trained on")
    r.eq(e_D, "D = C / f(L, d)")
    r.p("characters, rounded down to whole optimiser steps.")
    r.h2("3.5 Experimental Design")
    fg = r.fig_label()
    r.p(f"The experiment crosses five compute budgets, 10<sup>12</sup>, 3·10<sup>12</sup>, 10<sup>13</sup>, 3·10<sup>13</sup> "
        f"and 10<sup>14</sup> FLOPs, with the eight model sizes ({fg}). We call each combination a <i>cell</i>. A cell is "
        f"feasible when Equation {e_D} gives at least {F['cfg_D_min_M']} million characters, so that the run has enough "
        f"optimiser steps, and at most {F['design_D_max_M']} million, the size of the training split, so that no text is "
        f"repeated. That leaves {F['design_cells']} cells. The pilots showed that short runs are noisy, so cells with short "
        f"runs got more random seeds: 6 at the two smallest budgets, 4 at 10<sup>13</sup>, 2 at 3·10<sup>13</sup> and 1 at "
        f"10<sup>14</sup>, for {F['design_grid_runs']} runs in total. A cell's loss is the geometric mean over its seeds. "
        f"Two smaller experiments, the <i>slices</i>, answer RQ1 and RQ2. One trains five sizes on the same 15 million "
        f"characters; the other trains size (4,80) on six amounts of data. Both use two seeds per point "
        f"({F['design_slice_runs']} runs).")
    r.figure(fg, "figR3_grid", "The experimental grid: each feasible cell with its training data and number of seeds, and the "
             "interpolated position of the IsoFLOP optimum at each budget.", 15.5)
    r.h2("3.6 Training Procedure")
    r.p(f"{t_set} lists the training settings. They are the same for every run, apart from the data size, the number of "
        "steps and the learning rate, which come from the formulas below.")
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
    r.p(f"Following Porian et al. ({loc('P8')}), the warmup lasts roughly as many characters as the model has parameters. "
        "We added a floor, because the rule on its own gave the smallest model only two warmup steps:")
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
    r.p(f"Our original build plan set the batch size from the data size. The first pilot showed that this distorted the "
        f"results. Runs had only {F['pilot1_steps_min']} to {F['pilot1_steps_max']:,} optimiser steps, and at one cell changing "
        f"the batch size alone moved the loss by {F['pilot1_batch_effect']:.2f} nats, {F['pilot1_batch_ratio_to_2sd']:.1f} "
        f"times the two-standard-deviation seed noise ({fp}). The loss was following the number of optimiser steps more "
        "closely than the model size or the data, so a scaling law fitted to these runs would mostly have measured an "
        "artefact of the batch rule.")
    r.figure(fp, "figR4_pilot_batch", "Pilot finding: the same model trained on the same data reaches different losses depending "
             "only on the number of characters per optimiser step.", 10.5)
    r.p(f"We then ran a separate batch-size study, training three cells at four batch sizes with three learning rates each. "
        f"No batch size was best at every cell, so we used the fallback rule we had fixed in advance: pick the batch whose "
        f"worst-case shortfall from the best is smallest. That gave {F['batch_chosen']} characters per step, with a "
        f"worst-case shortfall of {pc('batch_regret_1024')}. A second pilot fitted the learning-rate model of Equation {e_lr} "
        f"and measured the seed noise at {pc('pilot2_noise')} per run (95% upper bound {pc('pilot2_noise_upper')}). The noise "
        "was largest for short runs. Small transformers sit on a plateau for a while before they start learning, and some "
        "seeds leave it later than others, which is why short cells got more seeds. Finally, at the largest budget the "
        "pilot's extrapolated optimum fell at the edge of the feasible sizes, so we added the size (3,80). We made and "
        "logged all of these changes before freezing the design.")
    r.h2("3.8 Fitting the Scaling Laws")
    r.p(f"<b>Parametric surface.</b> We fit Equation {e_surf} to the {F['design_cells']} cell means the way Hoffmann et al. "
        f"did ({loc('H5')}), minimising the Huber loss of the difference between the log predicted and log observed losses, "
        f"with δ = 10<sup>−3</sup>. The objective has several local minima, so L-BFGS-B is started from "
        f"{F['design_n_starts']} random points:")
    r.eq(e_hub, "min<sub>E,A,B,α,β</sub>  Σ<sub>cells</sub> Huber<sub>δ</sub>( ln L̂(N<sub>i</sub>, D<sub>i</sub>) − ln L<sub>i</sub> )")
    r.p("For each budget C we then minimise the fitted surface over N subject to f(N)·D = C, which gives N<sub>opt</sub>(C) "
        "and D<sub>opt</sub>(C). Straight lines through their logarithms against ln C give a and b. If a fit's parameters "
        "touch their bounds or its optimum lands on the edge of the search range, we flag the fit and do not report it.")
    r.p("<b>IsoFLOP minima.</b> At each budget the losses of the tested sizes form a valley, and we fit a parabola in ln N "
        "to it,")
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
    r.p(f"Every exponent comes with a 95% interval from two bootstraps {c('efron')}. The <i>noise bootstrap</i> "
        f"({a_boot}) perturbs each cell by its own measured noise level and refits everything. All four counting conventions "
        f"use the same perturbed data, so the differences between conventions are estimated in pairs. The <i>case "
        f"bootstrap</i> resamples runs within each budget. We report whichever of the two intervals is wider. On synthetic "
        f"data generated from a known surface, the noise-bootstrap intervals contained the true exponent 94% of the time.")
    r.add(t="algorithm", title=f"{a_boot} Noise bootstrap", io=[
        "<b>Input:</b> cell means L<sub>i</sub>, fitted surface L̂, per-cell noise σ<sub>i</sub>, number of resamples B",
        "<b>Output:</b> 95% interval for each exponent"],
        steps=[{"text": "Set s<sub>i</sub> = max(σ<sub>i</sub>, RMS log residual of the surface fit)."},
               {"text": "<b>for</b> b = 1 to B <b>do</b>"},
               {"text": "draw ε<sub>i</sub> ~ Normal(0, s<sub>i</sub><sup>2</sup>) and set L<sub>i</sub><sup>(b)</sup> = "
                        "L̂<sub>i</sub> · exp(ε<sub>i</sub>)", "depth": 1},
               {"text": "refit the surface and the IsoFLOP parabolas; record a and b under every convention", "depth": 1},
               {"text": "Return the 2.5th and 97.5th percentiles of each recorded exponent."}])
    r.p(f"The wording of each verdict follows rules we wrote down before the main experiment {c('nosek')} ({t_rules}). The "
        "most important is R3. It compares an interval with Kaplan's 0.73 and Hoffmann's 0.5 and allows only four possible "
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
    r.p(f"{t_tools} lists the tools and techniques we used. The code is a small library (data, model, compute accounting, "
        "schedule, training, parallel runner, fitting, analysis, figures) with a single command-line entry point.")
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
        ["Documents", "python-generated Word and slide files", "Report and presentation built from the result files"]],
        widths=[1.7, 3.6, 2.7], font=10)
    r.p(f"Listing 3.1 shows the function that implements Equation {e_f}. Every run's training cost, and so every compute "
        "budget, depends on it, and tests compare its output with values worked out by hand.")
    flops_src = (ROOT / "src" / "scalemini" / "flops.py").read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(flops_src) if l.startswith("def n_params"))
    i1 = next(i for i, l in enumerate(flops_src) if l.startswith("def run_flops"))
    r.add(t="code", caption="Listing 3.1 Parameter and FLOP counting (src/scalemini/flops.py)",
          lines=flops_src[i0:i0 + max(k for k, l in enumerate(flops_src[i0:i1]) if l.strip()) + 1])
    r.p(f"We checked correctness with automated tests written before or alongside each component ({t_tests}). For the most "
        "important ones we also made sure they fail on a deliberately broken version of the code, for example one with the "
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
    r.p("The analysis writes every number it reports to a facts file, together with the table, row and column it came from. "
        "A checker rejects any document containing a number that cannot be traced to that file, to the verified sheet of "
        "paper values or to the verified reference list. This report passes the check.")

    # ----------------------------------------------------------------------------------- Chapter 4
    r.chap("Experimental Results and Discussion")
    t_noise, t_iso, t_alloc, t_conv, t_samp, t_cmp = (r.tab_label() for _ in range(6))
    r.h2("4.1 Experiments Completed")
    r.p(f"All {F['design_total_frozen_runs']} frozen runs ({F['design_grid_runs']} grid runs and {F['design_slice_runs']} "
        f"slice runs) finished without diverging or failing. Every record carries the same git commit, a descendant of the "
        f"frozen design. After the main results were in, we declared {F['add_runs_done']} more runs in writing and then ran "
        f"them (the <i>addendum</i>). They add a second seed for each 10<sup>14</sup> cell, so that the noise there is "
        f"measured directly instead of borrowed, and a learning-rate check at one 10<sup>14</sup> cell. Counting the pilots "
        f"and studies, we trained {F['design_runs_total']} models on one laptop with {F['env_physical_cores']} CPU cores.")
    r.h2("4.2 Seed Noise")
    rows = [["Budget (FLOPs)", "Cells", "Seeds per cell", "Degrees of freedom", "Seed sd per run", "95% upper bound"]]
    for C in ("1e12", "3e12", "1e13", "3e13"):
        rows.append([C, F[f"bn_{C}_cells"], F[f"bn_{C}_seeds"], F[f"bn_{C}_df"], pc(f"noise_sd_{C.replace('e', 'e+')}"),
                     pc(f"bn_{C}_upper95")])
    rows.append(["1e14 (addendum)", F["bn_1e14_cells"], 2, F["add_df_1e14"], pc("add_sd_1e14"), "–"])
    r.table(t_noise, "Seed-to-seed noise of the final validation loss by budget", rows,
            widths=[1.6, 0.8, 1.2, 1.4, 1.5, 1.5], font=10, align=["left"] + ["center"] * 5)
    r.p(f"Pooled over all replicated cells, a single run's loss varies by {pc('sigma_seed')} from seed to seed (95% upper "
        f"bound {pc('sigma_seed_upper95')}, {F['sigma_df']} degrees of freedom). That is above the 1% threshold in rule R5, "
        "so we do not interpret exponent differences smaller than 0.1. Averaging over a cell's seeds brings the largest "
        f"standard deviation of a cell mean down to {pc('sigma_cell_mean_max')}. The noise shrinks as the budget grows, "
        f"because longer runs reliably get off the initial plateau ({t_noise}).")
    r.h2("4.3 IsoFLOP Profiles")
    fi = r.fig_label()
    r.p(f"{fi} shows the main measurement. At each budget the loss first falls as the model grows, since a small model "
        "cannot make good use of the data, and then rises again, since a large model gets too little data. The bottom of "
        "each valley is the compute-optimal model size for that budget, and it shifts to larger models as compute grows "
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
    r.p("The valleys are lopsided. Very large models trained on very little data do worse than a symmetric parabola "
        "predicts, which is one reason we treat the IsoFLOP estimate as an approximation and cross-check it against the "
        "surface.")
    r.h2("4.4 Compute-Optimal Allocation")
    fa2 = r.fig_label()
    r.p(f"{t_alloc} gives the pre-registered estimates. From the surface frontier, a = {iv(F, 'a_nonemb_exact')}, which rule "
        f"R3 classes as <b>{F['R3_a_nonemb_exact']}</b>: Kaplan's 0.73 is inside the interval and Hoffmann's 0.5 is not. "
        f"The interval also contains 0.88, Kaplan's fixed-batch value and the like-for-like reference for our design. The "
        f"IsoFLOP minima give {iv(F, 'a_isoflop')}. That is also <b>{F['R3_a_isoflop']}</b>, but only just, as the "
        f"interval's lower edge is {F['a_isoflop_lo']:.3f}. Adding the addendum's second seeds at 10<sup>14</sup> changes "
        f"the IsoFLOP verdict to '{F['rt_addendum_all_cells_a_isoflop_R3']}'. {fa2} shows the fitted relationships.")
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
    r.p(f"To see how much the exponent depends on choices in the analysis, we computed {F['range_n_rows']} estimates. We "
        f"used three methods (surface, IsoFLOP, and IsoFLOP with a local three-point parabola) and ran each on all cells, "
        f"with each budget left out in turn, and without the runs shorter than 2,500 steps, for both the original grid and "
        f"the grid with the addendum. The point estimates run from {rng}, all above 0.5 ({fr}), and the interval edges range "
        f"from {F['range_lo_min']:.3f} to {F['range_hi_max']:.3f}. {F['range_n_excl_05']} of the "
        f"{F['range_n_with_interval']} intervals exclude 0.5 and the rest include it. Every point estimate puts the exponent "
        "above 0.5, then, but not every interval does.")
    r.figure(fr, "figR5_range_compact", "Every estimate of the allocation exponent with its 95% interval, grouped by method "
             "(the full list is in docs/RESULTS.md).", 13)
    r.p("The slope also changes across budgets. Between consecutive IsoFLOP minima, from the smallest pair of budgets to the "
        "largest, the local exponents are "
        + ", ".join(f"{row.local_a:.3f}" for row in orig.itertuples())
        + f", so the slope gets steeper towards 10<sup>14</sup>. With one budget left out, the surface estimate ranges from "
        f"{F['loo_original_a_surface_min']:.3f} to {F['loo_original_a_surface_max']:.3f} and the IsoFLOP estimate from "
        f"{F['loo_original_a_isoflop_min']:.3f} to {F['loo_original_a_isoflop_max']:.3f}; the surface method gives the "
        f"higher values throughout. In the learning-rate check at 10<sup>14</sup>, half the rate was "
        f"{-100 * F['add_lr_x0.5_gain']:.2f}% worse than the rate used and double the rate was "
        f"{-100 * F['add_lr_x2_gain']:.2f}% worse, so there is {F['add_lr_verdict']}.")
    r.h2("4.6 Where the Fitted Surface Fails")
    fs_ = r.fig_label()
    r.p(f"The surface fit has a root-mean-square log residual of {pc('c4_original_rms')}. That is larger than the largest "
        f"standard deviation of a cell mean ({pc('c4_original_sigma_cell_max')}), so the formula does not fit every cell to "
        f"within its noise. The misfit follows the budget: the mean residual is {100 * F['audit_resid_mean_1e12']:+.2f}% at "
        f"10<sup>12</sup>, {100 * F['audit_resid_mean_3e12']:+.2f}% at 3·10<sup>12</sup> and "
        f"{100 * F['audit_resid_mean_1e13']:+.2f}% at 10<sup>13</sup>, and close to zero at the larger budgets. Short runs "
        f"do not account for all of it ({fs_}). Of the {F['audit_n_short']} cells trained for fewer than 2,500 steps, only "
        f"{F['audit_n_short_under2']} are under-predicted by more than 2%, and the largest residuals include small models "
        f"trained for {F['audit_top1_steps']:,} and {F['audit_top3_steps']:,} steps. Short runs held back by optimisation "
        "are therefore only a candidate explanation. On synthetic data, adding a short-run penalty to our fitted surface "
        f"pushed a up by at most {F['c4_kappa0.09_bias']:.3f} and kept the coverage of the intervals at "
        f"{F['c4_kappa0.09_coverage']:.2f} or more. Since the real misfit is larger than the noise, the surface intervals "
        "are probably too narrow, and this is why we give the range across methods as the headline result.")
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
    r.p(f"The paired bootstrap picks up small shifts of {lo:+.3f} to {hi:+.3f} ({t_conv}). These are far below the 0.1 that "
        "rule R5 lets us interpret, so we claim no practical effect of the convention. This fits the explanation given by "
        "Pearce and Song and by Porian et al. With only 27 symbols, the embedding tables and the output layer, which are the "
        "parts the conventions treat differently, make up a small share of our models.")
    r.h2("4.8 Power Laws in Model Size and Data")
    fpl = r.fig_label()
    r.p(f"With the data fixed at 15 million characters, the loss falls with model size as a power law with exponent "
        f"{F['L_vs_N_alpha_no_offset']:.3f} over {F['L_vs_N_decades']:.2f} decades (R1: {F['L_vs_N_R1']}). Kaplan et al. "
        f"report {val('K1')} ({loc('K1')}), but for models trained to convergence on unlimited data, which is a different "
        f"definition. With the model fixed at (4,80), the curve of loss against data bends visibly (R1: {F['L_vs_D_R1']}), "
        f"so its no-offset exponent of {F['L_vs_D_alpha_no_offset']:.3f} should be read with that in mind ({fpl}). On RQ5, "
        f"dropping the offset E changes the surface's RMS residual only from {F['rq5_rms_with_E']:.4f} to "
        f"{F['rq5_rms_without_E']:.4f}, which is less than the noise, but it moves α from {F['alpha']:.3f} to "
        f"{F['rq5_alpha_without_E']:.3f}. These data pin down E only weakly.")
    r.figure2(fpl, ["fig1_loss_vs_N", "fig2_loss_vs_D"], "Loss against model size at 15 million characters (left) and against "
              "data for size (4,80) (right), with power-law fits without (dashed) and with (solid) an offset.", 7.7)
    r.h2("4.9 Held-out Test Split and Generated Text")
    r.p(f"Once the analysis was final, we evaluated all {F['test_n_models']} grid models once on the test split, which had "
        f"not been used for any decision. Test loss is on average {100 * (F['test_over_val_geomean'] - 1):.1f}% higher than "
        f"validation loss, and the logarithms of the two correlate at {F['test_val_log_corr']:.4f}, so the rankings and "
        "conclusions all hold on held-out text.")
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
    r.p(f"{t_samp} gives a feel for what the losses mean. At the same compute, the oversized model trained on little text "
        "mixes real words with made-up ones, while the compute-optimal model writes mostly real words. Each is a single "
        "sample, so the table is only an illustration.")
    r.h2("4.10 Comparison with Published Results")
    fc = r.fig_label()
    r.p(f"{fc} puts our estimates next to the published values, each read from the original paper and given with its "
        f"location ({t_cmp}). The value defined the same way as ours is Kaplan's fixed-batch 0.88, and it falls inside our "
        "headline interval. Hoffmann's values use total parameters; switching to our total-parameter convention moves a by "
        "less than 0.03. Absolute losses and the fitted constants E, A and B cannot be compared, because the data, the "
        "tokenisation and the scale are all different.")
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
    r.add(t="pagebreak")                      # 4.11 starts on its own page (team's request, 2026-11-25)
    r.h2("4.11 Discussion")
    r.p(f"One conclusion is well supported. For character-level models with {F['design_N_min']:,} to "
        f"{F['design_N_max']:,} parameters, the compute-optimal model size grows faster with compute than the equal-split "
        "rule implies: every estimate is above 0.5, and under the rule fixed in advance the pre-registered estimate is "
        "consistent with Kaplan's value. The results do not show that Kaplan's allocation is right and Hoffmann's wrong. "
        "The value of a depends on the estimator and on which budgets are included, several intervals include 0.5, and the "
        "fitted surface misfits the smallest budgets.")
    r.p("There are several possible reasons for the larger exponent at this scale, but the experiment varied none of them, "
        "so they remain candidates. The loss form does not fit the smallest budgets. The learning-rate model explains only "
        f"part of the variation in the best learning rate (R<sup>2</sup> = {F['pilot2_lr_r2']:.2f}), and Porian et al. show "
        "that tuning for each size lowers the exponent. Our models are roughly ten thousand times smaller than those in the "
        "papers, and characters carry less information than word pieces. Two explanations can be ruled out: the counting "
        "convention (Section 4.7), and noise in single runs, which the replicate seeds and the bootstraps account for.")
    r.p("The pilot also turned up a problem in the method itself. Had we kept the batch-size rule of the original plan, the "
        "fitted scaling law would have described the optimiser and not the model (Section 3.7). Porian et al. found the "
        "same kind of hidden procedural effect at large scale. For us it was the clearest reason to run pilot studies and "
        "freeze the design before the main experiment.")

    # ----------------------------------------------------------------------------------- Chapter 5
    r.chap("Conclusion and Future Work")
    r.h2("5.1 Summary of the Work")
    r.p(f"We built and tested a full pipeline for scaling-law experiments on a laptop CPU. It covers data preparation, a GPT "
        f"implementation written from scratch with exact compute accounting, curve fitting, bootstrap inference and "
        f"automatic checking of every reported number. With it we trained {F['design_runs_total']} models and measured the "
        f"compute-optimal allocation of small character-level transformers, using a design frozen before the main "
        f"experiment.")
    r.h2("5.2 Main Findings")
    r.add(t="numbered", items=[
        f"Across all {F['range_n_rows']} estimates, the exponent a for compute-optimal model size lies in the range {rng}, "
        f"and every point estimate is above the equal-split value of 0.5.",
        f"The pre-registered estimate, {iv(F, 'a_nonemb_exact')}, is {F['R3_a_nonemb_exact']} under rule R3, and its interval "
        "also contains Kaplan's fixed-batch value 0.88.",
        "The IsoFLOP estimate is lower and less certain, and its verdict depends on the replicate seeds at the largest budget.",
        "Counting conventions change a by less than 0.03, too little to interpret here.",
        "The fitted loss surface misfits the smallest budgets, so its intervals are probably too narrow.",
        "Tying batch size to data size can produce something that looks like a scaling law; the pilot caught this."])
    r.h2("5.3 Limitations")
    r.add(t="bullets", items=[
        f"Scale: {F['design_N_min']:,} to {F['design_N_max']:,} parameters, one corpus, one architecture, context "
        f"{F['design_ctx']}, character tokens, CPU only.",
        "Exponent intervals are wide, and the estimate depends on the method and on the budgets included.",
        "The learning rate comes from a fitted model, and the rates at the largest budget are extrapolated, although a check at "
        "one cell found no sign that they are wrong.",
        "The batch size was fixed by a fallback rule because the preferred rule could not be satisfied.",
        "We recorded the design and the decision rules in advance, but not the results we expected."])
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

    # ----------------------------------------------------------------------------------- Appendix, then references
    r.add(t="back_title", text="APPENDIX A  RESULTS OF EVERY CELL")
    r.toc.append({"level": 0, "text": "APPENDIX A  RESULTS OF EVERY CELL", "find": "APPENDIX A", "first_line": True,
                  "region": "body"})
    r.chapter = "A"
    r.ntab = 0
    rows = [["Budget (FLOPs)", "Size (L, d)", "D (million chars)", "Steps", "Seeds", "Mean validation loss", "Seed sd"]]
    gc = pd.read_csv(T / "grid_cells.csv")
    for g in gc.itertuples():
        k = f"cell_{g.C:.0e}_{g.L}x{g.d}".replace("+", "")
        rows.append([f"{g.C:.0e}".replace("e+", "e"), f"({g.L},{g.d})", f"{F[k + '_D_M']:.2f}", f"{F[k + '_steps']:,}",
                     F[k + "_seeds"], f"{F[k + '_loss']:.4f}", pc(k + "_sd") if k + "_sd" in F else "–"])
    r.table(r.tab_label("A"), "Final validation loss of every cell of the main grid (geometric mean over seeds)", rows,
            widths=[1.3, 1.1, 1.3, 1.0, 0.8, 1.6, 1.0], font=9.5, align=["left", "center", "right", "right", "center", "right", "right"])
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


FRONT_TOC = ("ABSTRACT", "ACKNOWLEDGEMENT")   # front-matter pages listed in the contents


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
    for name in FRONT_TOC:
        pages[name] = ROMAN[find(name, 1, body0, first=True)]
    for e in r.toc:
        pages[e["text"]] = str(find(e["find"], body0, len(texts), first=e.get("first_line", False)) - body0 + 1)
    pages["_body0"], pages["_n"] = body0, len(texts)
    ref_page = find("REFERENCES", body0, len(texts), first=True)
    pages["_body_pages_to_refs"] = ref_page - body0
    return pages


def assemble(r: Report, pages: dict | None) -> dict:
    pg = (lambda k: pages[k]) if pages else (lambda k: "00")
    toc = [{"level": 0, "text": n, "page": pg(n)} for n in FRONT_TOC]
    toc += [{"level": e["level"], "text": e["text"], "page": pg(e["text"])} for e in r.toc]
    front = []
    for b in r.front:
        if b["t"] == "toc":
            b = dict(b, entries=toc)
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
