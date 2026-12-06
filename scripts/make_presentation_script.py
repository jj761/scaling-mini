"""Build docs/PRESENTATION_SCRIPT.pdf (A5, for reading on a phone) and docs/PRESENTATION_SCRIPT.md: the spoken script
for the 15-slide final presentation, split between the three speakers, with timing, what to point at, key numbers and
likely questions for every slide.

Every number is taken from the final report (docs/FINAL_REPORT.pdf), which traces to results/facts.json. Check the
markdown twin with:  python tasks.py check-numbers docs/PRESENTATION_SCRIPT.md

    python scripts/make_presentation_script.py
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A5
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "docs" / "PRESENTATION_SCRIPT.pdf"
MD = ROOT / "docs" / "PRESENTATION_SCRIPT.md"

FD = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Serif", str(FD / "cambria.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Serif-B", str(FD / "cambriab.ttf")))
pdfmetrics.registerFont(TTFont("Serif-I", str(FD / "cambriai.ttf")))
pdfmetrics.registerFont(TTFont("Serif-BI", str(FD / "cambriaz.ttf")))
pdfmetrics.registerFont(TTFont("Sans", str(FD / "calibri.ttf")))
pdfmetrics.registerFont(TTFont("Sans-B", str(FD / "calibrib.ttf")))
pdfmetrics.registerFont(TTFont("Sans-I", str(FD / "calibrii.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-B")

INK, GREY, RULE = colors.HexColor("#1f2a33"), colors.HexColor("#5b6670"), colors.HexColor("#c9d3d7")
OPT_BG = "#fbefc4"
SPK = {"S1": colors.HexColor("#0e5e6f"), "S2": colors.HexColor("#8a4b0f"), "S3": colors.HexColor("#3f4f9a")}
FULL = {"S1": "Speaker 1", "S2": "Speaker 2", "S3": "Speaker 3"}

S = {
    "title": ParagraphStyle("title", fontName="Sans-B", fontSize=20, leading=24, textColor=SPK["S1"]),
    "sub": ParagraphStyle("sub", fontName="Serif", fontSize=11, leading=15, textColor=INK, spaceAfter=6),
    "h": ParagraphStyle("h", fontName="Sans-B", fontSize=13.5, leading=17, textColor=colors.white),
    "meta": ParagraphStyle("meta", fontName="Sans", fontSize=9.2, leading=12, textColor=colors.white),
    "say": ParagraphStyle("say", fontName="Serif", fontSize=11.2, leading=15.8, textColor=INK, spaceAfter=7),
    "lab": ParagraphStyle("lab", fontName="Sans-B", fontSize=9.4, leading=12, textColor=GREY, spaceBefore=3,
                          spaceAfter=2),
    "small": ParagraphStyle("small", fontName="Serif", fontSize=9.6, leading=12.8, textColor=INK, spaceAfter=2),
    "q": ParagraphStyle("q", fontName="Sans-B", fontSize=9.8, leading=12.6, textColor=INK, spaceBefore=3),
    "a": ParagraphStyle("a", fontName="Serif", fontSize=9.6, leading=12.6, textColor=INK, spaceAfter=3),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=13, leading=16, textColor=INK, spaceBefore=6, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=9.4, leading=12, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Sans-B", fontSize=9.4, leading=12, textColor=colors.white),
}
W = A5[0] - 2.6 * cm - 12
NORMAL_WPM, FAST_WPM = 150, 175

# ------------------------------------------------------------------------------------------------ the script
# {{...}} is a stage direction: grey, not spoken, not timed.  ⟦...⟧ is optional text: highlighted; drop it if the
# talk is running long (the timings show the script with and without it).
SLIDES = [
    dict(n=1, title="Title", who="S1", say=[
        "Good morning, respected professors. We are [names], and our minor "
        "project, under the guidance of Dr. Vandana Bhattacharjee, is called <b>Scaling Laws in Miniature: "
        "compute-optimal allocation in small character-level transformers</b>.",
        "In one line: we measured how a fixed training budget should be split between the size of a model and the "
        "amount of text it reads, using small GPT models that we built and trained ourselves on a laptop CPU."],
        key=["Speakers: speaker 1 slides 1–5, speaker 2 6–10, speaker 3 11–15"], asked=[]),
    dict(n=2, title="Motivation", who="S1", say=[
        "Let me start with the problem. A language model reads text and predicts the next character. We score it with "
        "the <b>loss</b>: the average of minus the log of the probability it gave to the correct next character, "
        "measured in nats. Lower is better. ⟦Guessing at random among our 27 symbols gives about 3.3 nats; our best "
        "model reaches 1.30.⟧",
        "Training costs <b>compute</b>, counted in floating-point operations, or FLOPs. For a transformer with N "
        "parameters trained on D tokens, the cost is roughly <b>6 × N × D</b>⟦: about 2N per token for the forward "
        "pass and 4N for the backward pass⟧. So if the budget C is fixed, N times D is fixed: a bigger model must read less "
        "text.",
        "{{Point at the curve.}} Too small a model cannot absorb the data; too big a model sees too little of it. "
        "Somewhere in between is one split with the lowest loss: the <b>compute-optimal</b> model size.",
        "As the budget grows, the best model size grows as C to the power <b>a</b>, and the best amount of data as C "
        "to the power <b>b</b>. If compute grows ten times, the best model grows ten to the power a times. ⟦With a "
        "equal to 0.5, model and data each grow about 3.2 times; with a equal to 0.83, the model grows about 6.8 times "
        "and the data only about 1.5 times.⟧ That one exponent decides how a training budget should be spent, and "
        "<b>our whole project measures it</b>."],
        key=["Random guessing: ln 27 = 3.30 nats; our best: 1.2996 nats (1.875 bits per character)",
             "C ≈ 6ND: 2N forward + 4N backward per token",
             "10× compute: a = 0.5 → model ×3.16, data ×3.16; a = 0.83 → model ×6.76, data ×1.48"],
        asked=[("Why is the backward pass 4N?",
                "Each layer needs two more matrix products of the same size: one for the gradient with respect to its "
                "input, to pass the error back, and one for the gradient with respect to its weights, to update them."),
               ("What does 'compute-optimal' mean?",
                "The model size that gives the lowest loss for a given compute budget.")]),
    dict(n=3, title="Background", who="S1", say=[
        "Two landmark papers disagree on this exponent. <b>Kaplan and colleagues, 2020</b>, trained models up to 1.5 "
        "billion non-embedding parameters. They report a equal to <b>0.73</b> against batch-adjusted compute, and "
        "<b>0.88</b> against the compute their fixed batch size actually used, which is exactly how our experiment is "
        "set up. ⟦Their advice: put most extra compute into model size.⟧",
        "<b>Hoffmann and colleagues, 2022</b>, the Chinchilla paper, trained over 400 models up to more than 16 "
        "billion parameters and estimated a three ways: <b>0.50, 0.49 and 0.46</b>. Their advice: grow model and data "
        "equally. ⟦While extracting these values, we noticed that the third estimate, 0.46, lies outside its own "
        "printed interval.⟧",
        "{{Point at the staircase.}} Later work explains much of the gap. <b>Porian and colleagues, 2024</b>, "
        "reproduced Kaplan's setup at 0.864, then applied four corrections one at a time: counting the output layer's "
        "compute, 0.699; fixing the warmup, 0.603; matching the cosine decay to each run's length, 0.574; and tuning "
        "the optimiser for each model size, <b>0.518</b>, essentially Chinchilla's value. <b>Pearce and Song</b> "
        "showed that counting non-embedding instead of total parameters at small scale turns 0.51 into a local 0.78.",
        "The takeaway: <b>an exponent cannot be judged without knowing exactly how it was measured and counted.</b>"],
        key=["Kaplan: 0.73 (batch-adjusted), 0.88 (fixed batch, like ours)",
             "Hoffmann: 0.50, 0.49, 0.46; 0.46 lies outside its own interval (0.454, 0.455)",
             "Porian (OpenWebText2): 0.864 → 0.699 → 0.603 → 0.574 → 0.518",
             "Pearce & Song: 0.51 with total parameters, local 0.78 with non-embedding"],
        asked=[("What is batch-adjusted compute?",
                "Kaplan's C<sub>min</sub>: the compute a run would need at an ideal batch size. We use a fixed batch, "
                "so his fixed-batch value, 0.88, is the like-for-like comparison."),
               ("Who found that 0.46 lies outside its interval?",
                "We noticed it in Hoffmann's Table 2 while extracting values. Besiroglu et al. separately found the "
                "approach-3 intervals implausibly narrow.")]),
    dict(n=4, title="Objectives", who="S1", say=[
        "This leads to our research gap. Among the studies we reviewed, none is a <b>small, fully recorded "
        "experiment</b> that varies these choices, measures their effect with uncertainty, and checks that definitions "
        "match before comparing. ⟦Being small is what makes this possible: we can repeat runs with different seeds, "
        "keep every run, and refit under different choices, which large studies cannot afford.⟧",
        "So we set out to measure a ourselves, with every choice recorded. Our six objectives: build and test our own "
        "GPT-style model and pipeline on a laptop CPU; design a compute-controlled experiment and freeze it before the "
        "main runs; measure a and b two independent ways, with uncertainty; test counting conventions; compare with "
        "published values only where definitions match; and make every number traceable and reproducible.",
        "{{Point at the highlighted RQ3 row.}} These give five research questions. <b>RQ3 is the main one</b>: how do "
        "the best model size and the best amount of data grow with compute? ⟦RQ1 and RQ2 ask whether loss follows a "
        "power law in model size and in data, RQ4 whether counting conventions change a, and RQ5 whether the "
        "irreducible loss, the floor no model can get below, matters at our scale.⟧"],
        key=["Say 'among the studies we reviewed', not 'no one has ever'",
             "RQ3 = main question; RQ1/RQ2 = power laws; RQ4 = conventions; RQ5 = offset E"],
        asked=[("How do you know nobody did this?",
                "We don't claim that; among the studies we reviewed, none does all of it. The point is that a small "
                "study can afford repetition and full records that large ones cannot.")]),
    dict(n=5, title="Methodology", who="S1", say=[
        "Here is our pipeline in eight steps. {{Move left to right.}} We take the text8 corpus, build a GPT in eight "
        "sizes, and cross them with five compute budgets, which leaves 26 usable cells. my colleague will detail these "
        "steps.",
        "{{Point at the green pilot box.}} Step four, the <b>pilot study</b>, changed our design. Our first plan set "
        "the batch size from the data size. In the pilot, with the model and data fixed, changing only the batch size "
        "moved the loss from 1.637 to 1.996 nats. The 0.22-nat deviation is <b>7.3 times the two-standard-deviation "
        "seed noise</b>. A bigger batch means fewer weight updates, and in these short runs⟦, only 289 to 3,010 "
        "optimiser steps,⟧ the loss followed the number of updates, not model size or data. A law fitted to that would "
        "describe the optimiser, not the model: <b>a fake scaling law</b>.",
        "So we ran a separate batch study: three cells, four batch sizes, three learning rates each. No batch won "
        "everywhere, so a fallback rule fixed in advance, minimax regret, chose the batch with the least-bad worst "
        "case: <b>1,024 characters per step</b>, never more than 1.19% worse than the best. ⟦The pilots also gave us "
        "our learning-rate formula and showed that short runs are noisier, so they get more seeds.⟧",
        "Only then did we <b>freeze</b> the design and six decision rules, tagged protocol-v1 in git, before the main "
        "runs. Then we trained 89 grid runs and 20 slice runs, estimated a two ways with bootstrap intervals, and "
        "worded every verdict using the frozen rules. My colleague will now take you through the details."],
        key=["Pilot: 1.637 / 1.774 / 1.996 nats at 4,096 / 8,192 / 16,384 characters per step",
             "0.22 nats = 7.3× the 2-sd seed noise; pilot runs had 289 to 3,010 steps",
             "Batch study: 3 cells × 4 batches × 3 learning rates; 1,024 chosen, worst case 1.19%",
             "Frozen at git tag protocol-v1; then 89 grid + 20 slice runs"],
        asked=[("Why freeze the design before the main runs?",
                "So we could not choose the method, the cells or the wording after seeing which gives the nicest "
                "answer. Every later change is logged with a date."),
               ("Why 1,024 and not the best batch?",
                "No batch was best at every cell. 1,024 had the smallest worst case, under a rule we fixed before the "
                "study.")]),
    dict(n=6, title="Tools and techniques", who="S2", say=[
        "Thank you. Everything runs in <b>Python 3.13 and PyTorch 2.14</b> on one laptop CPU with 10 cores⟦, with "
        "NumPy, SciPy and pandas for the analysis⟧. Training uses <b>AdamW</b> with beta-one 0.9 and beta-two 0.99, "
        "weight decay 0.1 and gradient clipping at 1.0; a linear warmup, then cosine decay to 10% of the peak at each "
        "run's own last step⟦; 1,024 characters per step, in 32-bit floating point⟧. The peak learning rate comes from a "
        "formula fitted on 13 pilot cells. Its R-squared is only 0.42, and we report that as a limitation.",
        "{{Point at the right panel.}} We estimate a in two ways. <b>Method one</b> is the parametric loss surface "
        "from Chinchilla's third approach: L equals E plus A over N to the alpha plus B over D to the beta, where E is "
        "the irreducible loss. We fit it with a Huber loss and 60 random starts, then at each budget find the model "
        "size with the lowest predicted loss. <b>Method two</b> is IsoFLOP: at each budget, fit a parabola to loss "
        "against log N and take its lowest point. In both, <b>a is the slope of the log of the best N against the log "
        "of C</b>."],
        key=["AdamW β₁ 0.9, β₂ 0.99, weight decay 0.1, clip 1.0; cosine to 10%", "LR formula: 13 cells, R² = 0.42",
             "Surface: Huber δ = 10⁻³, L-BFGS-B, 60 random starts"],
        asked=[("Why a Huber loss?",
                "It is squared for small errors and linear for large ones, so one badly fitting cell cannot dominate "
                "the fit. Hoffmann et al. used the same choice."),
               ("Why 60 random starts?",
                "The fitting objective has several local minima, so one start can get stuck.")]),
    dict(n=7, title="Data and model", who="S2", say=[
        "A closer look at the data and the model. <b>text8</b> is the first 10<super>8</super> characters of cleaned "
        "English Wikipedia, only a to z and space, so 27 symbols. It is split into continuous blocks of 90, 5 and 5 million characters for training, validation "
        "and test, ⟦checked with SHA-256 hashes,⟧ and the test split was used <b>exactly once</b>, after the analysis was "
        "final. Each run reads each 128-character window <b>at most once</b>, so more data always means new text.",
        "{{Point at the diagram.}} The model is a <b>pre-LayerNorm decoder-only transformer</b> written from scratch: "
        "character and position embeddings, then L identical blocks. Each block has causal self-attention, so a "
        "position only sees earlier characters, with heads of size 16, and an MLP four times wider with GELU, each "
        "behind a LayerNorm and inside a residual connection. The output layer reuses the input embedding. Each block "
        "has 12 d-squared plus 2 d parameters, so <b>N equals L times 12 d-squared plus 2 d, plus d</b>: from 24,736 "
        "for 2 layers of width 32 to 2,460,320 for 8 layers of width 160. These are non-embedding counts, Kaplan's "
        "convention."],
        key=["Context 128 characters; head size 16; MLP 4d with GELU; tied output; no bias, no dropout",
             "N = L(12d² + 2d) + d: 4d² attention + 8d² MLP + 2d LayerNorms per block",
             "(2,32): 24,736 · (8,160): 2,460,320"],
        asked=[("Why a contiguous split and not a random one?",
                "Neighbouring sentences from one article would land in different splits and leak information. "
                "Continuous blocks keep the splits apart."),
               ("Why no repeated data?",
                "Repeated text is worth less than new text, so repetition would mix 'more data' with 'more passes over "
                "the same data'.")]),
    dict(n=8, title="Compute grid", who="S2", say=[
        "How do we count compute? The usual 6N rule ignores attention and the output layer. We count FLOPs per "
        "character <b>exactly</b>: three times the sum of 2N for the weights, 2 times layers times context times width "
        "for attention, and 2 times vocabulary times width for the output layer; the factor three covers forward and "
        "backward. For the smallest model this is <b>202,752 FLOPs per character</b>, and attention alone adds "
        "<b>33%</b> on top of 6N. That share shrinks as models get wider, so 6N would treat model sizes unequally.",
        "A budget C then fixes the data: <b>D equals C divided by the cost per character</b>. We keep a cell only if D "
        "is at least 1 million characters, enough optimiser steps, and at most 90 million, the training split, so no "
        "text repeats. {{Point at the grid.}} That leaves <b>26 of the 40 combinations</b>. The numbers in the grid are "
        "seeds per cell, 6, 6, 4, 2 and 1 from the smallest budget up, because short runs are noisier: 89 grid runs. "
        "⟦A cell's loss is the geometric mean over its seeds. Another 20 slice runs answer RQ1 and RQ2.⟧"],
        key=["f = 3 · (2N + 2·L·n<sub>ctx</sub>·d + 2·V·d); n<sub>ctx</sub> = 128, V = 27",
             "(2,32): f = 202,752; attention 24% of f, +33% over 6N; output layer at most 2.6%",
             "Cells per budget 2 + 5 + 7 + 7 + 5 = 26; runs 2·6 + 5·6 + 7·4 + 7·2 + 5·1 = 89"],
        asked=[("Why the geometric mean over seeds?",
                "Noise is roughly proportional to the loss, and the fits work on the log of the loss; the geometric "
                "mean is the average on that log scale."),
               ("What does 6N give instead of exact?",
                "a = 0.824 instead of 0.832: a small change here, but 6N under-counts the smallest model's compute "
                "by about a quarter.")]),
    dict(n=9, title="IsoFLOP results", who="S2", say=[
        "Now the results. {{Trace one curve with your hand.}} Each curve is one compute budget. As the model grows, "
        "the loss first falls, because a small model cannot use its data, then rises, because a big model gets too "
        "little data. The bottom of each valley is the best model size for that budget, and it <b>moves to the right "
        "as compute grows</b>: from 53,021 parameters at 3·10<super>12</super> FLOPs, to 104,905, to 209,143, to "
        "<b>540,902</b> at 10<super>14</super>. ⟦At the smallest budget only two sizes are feasible, so its minimum "
        "cannot be estimated.⟧",
        "Two pre-set rules matter here. <b>Rule R6</b>: a minimum counts only if it lies strictly inside the sizes we "
        "tested; otherwise it is an extrapolation. All four core budgets pass. <b>Rule R5</b>: seed-to-seed noise is "
        "1.66% per run, above 1%, so we do not interpret differences in a smaller than 0.1. ⟦The valleys are also "
        "lopsided: oversized models do worse than a parabola predicts, which is why we cross-check this method with the "
        "loss surface.⟧"],
        key=["Best N: 53,021 (3·10¹²) → 104,905 (10¹³) → 209,143 (3·10¹³) → 540,902 (10¹⁴)",
             "Best D: 7.5M → 13.2M → 20.8M → 27.8M characters",
             "Seed noise 1.66% per run (upper bound 2.01%); cell mean at most 0.85%"],
        asked=[("Why is 10¹² not used here?",
                "Only two model sizes fit the 1M–90M window there; a parabola needs at least three points and our rule "
                "needs four. It still enters the surface fit."),
               ("What is a nat?",
                "The unit of loss when the natural log is used; 1 nat is about 1.44 bits.")]),
    dict(n=10, title="Headline result", who="S2", say=[
        "This is our headline. The pre-registered surface estimate is <b>a = 0.832, with a 95% interval from 0.636 "
        "to 0.958</b>, and b = 0.213. Under rule R3, which we fixed before the experiment, Kaplan's 0.73 is inside the "
        "interval and Chinchilla's 0.5 is outside, so the verdict is <b>'consistent with Kaplan'</b>. The interval also "
        "contains 0.88, Kaplan's value under the same fixed-batch definition we use.",
        "The IsoFLOP method gives <b>0.659, interval 0.502 to 0.869</b>: also 'consistent with Kaplan', but only just, "
        "since the lower edge is 0.002 above 0.5. After the main results we declared seven extra runs in writing, "
        "before running them, including a second seed for every cell at the largest budget. With those, the surface "
        "barely moves, to 0.816, but the IsoFLOP verdict becomes 'cannot distinguish'. So the surface result is "
        "robust, and IsoFLOP is weaker.",
        "⟦The intervals come from two bootstraps, a noise bootstrap and a case bootstrap, each refitting on 2,000 "
        "resampled datasets, and we always report the wider of the two.⟧ My colleague will now show how robust this "
        "result is."],
        key=["Surface: a = 0.832 [0.636, 0.958]; b = 0.213 [0.099, 0.398]",
             "IsoFLOP: a = 0.659 [0.502, 0.869]; b = 0.376",
             "With addendum: surface 0.816 [0.632, 0.959]; IsoFLOP 0.631 [0.440, 0.838], cannot distinguish",
             "R3: 'consistent with X' = X's value inside the interval, the other value outside"],
        asked=[("So Kaplan was right?",
                "No. At our scale the pre-registered estimate is consistent with Kaplan under our rule, but the result "
                "depends on the method, 12 intervals include 0.5, and nothing here says anything about large models."),
               ("What does the 95% interval mean?",
                "Across resampled datasets, 95% of refits gave a between those values. Because the formula misfits the "
                "smallest budgets, it is probably too narrow.")]),
    dict(n=11, title="A range, not one number", who="S3", say=[
        "Thank you. One number would overstate our certainty, so we report a <b>range</b>. We computed 35 estimates, "
        "varying the method, which cells are used, and the seeds: three methods, each budget left out in turn, short "
        "runs removed. <b>Every point estimate lies between 0.596 and "
        "0.911, all above 0.5.</b> But only 23 of the 35 intervals exclude 0.5; 12 include it.",
        "⟦{{Point at the local slopes.}} The slope is not constant: between neighbouring budgets it is 0.567, 0.628 "
        "and 0.789, getting steeper towards the largest budget.⟧ {{Point at the residuals.}} And this is where the "
        "fitted formula fails. Its typical error is <b>1.83%</b>, more than twice the 0.85% noise of a cell average, "
        "and the error follows the budget: about minus 1.9% at 10<super>12</super>, plus 2.3% at 3·10<super>12</super>, "
        "plus 1.1% at 10<super>13</super>, and close to zero above. When the formula itself is imperfect, its "
        "bootstrap intervals are too narrow. That is why our headline is the range across methods, not a single "
        "interval."],
        key=["35 estimates: 0.596 to 0.911; 23 of 35 intervals exclude 0.5",
             "Leave one budget out: surface 0.749–0.911, IsoFLOP 0.596–0.714",
             "Local slopes 0.567, 0.628, 0.789", "Surface RMS residual 1.83% vs cell-mean noise 0.85%",
             "Mean residual −1.87% (10¹²), +2.30% (3·10¹²), +1.14% (10¹³)"],
        asked=[("Is the misfit just from short runs?",
                "Only partly. Of the 6 cells with fewer than 2,500 steps, only 2 are under-predicted by more than 2%, "
                "and some of the largest errors are long runs of small models.")]),
    dict(n=12, title="The other questions", who="S3", say=[
        "The other research questions. <b>RQ1, yes</b>: with the data fixed at 15 million characters, the loss falls "
        "as a power law in model size, with exponent 0.068 over 1.39 decades. Kaplan reports 0.076, but for models "
        "trained to convergence, so it is not a like-for-like comparison. <b>RQ2, not clean</b>: the loss-versus-data "
        "curve bends, so it is not a clean power law.",
        "<b>RQ4, negligible</b>: switching between non-embedding and total parameters, or between 6N and exact FLOPs, "
        "changes a by only 0.008 to 0.031. That is detectable in paired comparisons, but far too small to explain the "
        "gap to 0.5, because with 27 symbols the embeddings are a tiny share of each model. <b>RQ5, weak</b>: dropping "
        "the irreducible-loss term barely changes the fit, but moves alpha from 0.189 to 0.056, so our data pin it down "
        "only weakly. On the held-out test text, the loss is 2.6% higher than on validation, with a log correlation "
        "of 0.9999, so every ranking holds on unseen text.",
        "⟦{{Point at the text samples.}} To make the loss concrete: at the same compute, the oversized model writes "
        "'the history of the pold has than to beliers', while the compute-optimal model writes mostly real words.⟧"],
        key=["RQ1: exponent 0.068 over 1.39 decades (Kaplan 0.076 at convergence)",
             "RQ2: no-offset exponent 0.143, but curved",
             "RQ4: Δa −0.031 to −0.008; a = 0.832 / 0.824 / 0.801 / 0.805",
             "RQ5: RMS 0.0183 → 0.0203; α 0.189 → 0.056", "Test: +2.6% vs validation; log correlation 0.9999",
             "Samples at 3·10¹³: (8,160) loss 1.6726 vs (3,80) loss 1.3544"],
        asked=[("The table says 'convention effect detected'. Is there an effect or not?",
                "A small one: the paired test detects it, but it is −0.031 to −0.008, about a tenth of the gap between "
                "0.832 and 0.5, and our pre-set rule R5 says not to interpret differences below 0.1.")]),
    dict(n=13, title="Discussion", who="S3", say=[
        "{{Point at the chart.}} Next to the published values, both our estimates sit above all the Chinchilla-style "
        "values, and our surface interval contains <b>0.88</b>, Kaplan's value under the same compute definition as "
        "ours.",
        "What does that mean? <b>Not that Kaplan was right.</b> We had already built in three of Porian's four "
        "corrections: exact compute including the output layer, his warmup rule, and cosine decay matched to each run. "
        "We also tested Pearce and Song's counting explanation directly. And a is still above 0.5. So at our scale, "
        "procedure alone does not explain the large exponent. The candidates are scale, since our models are "
        "roughly ten thousand times smaller; characters instead of word pieces; "
        "the one correction we applied only partly, per-size tuning of the optimiser; and the formula's misfit at small "
        "budgets. We varied none of these, so they remain candidates. ⟦And we compare only exponents, never absolute "
        "losses, because the data and tokenisation differ.⟧"],
        key=["Porian corrections we applied: output-layer compute, warmup rule, matched cosine; partly: per-size tuning",
             "Our models: about 10,000× smaller than the papers'"],
        asked=[("Then what is your contribution?",
                "A careful, fully recorded small-scale measurement showing how much a depends on method and setup, a "
                "check that the counting explanation cannot account for our result, and a pilot that caught a "
                "procedural artefact before it could distort the law.")]),
    dict(n=14, title="Conclusion and future work", who="S3", say=[
        "To conclude. <b>What we found</b>: across 35 estimates, a lies between 0.596 and 0.911, all above 0.5. The "
        "pre-registered estimate, 0.832, is consistent with Kaplan and contains the like-for-like 0.88. Counting "
        "conventions move a by less than 0.03. And a batch rule tied to data size can fake a scaling law; our pilot "
        "caught that before the main experiment.",
        "<b>What it does not show</b>: that Kaplan is right and Chinchilla is wrong. The value depends on the method, "
        "12 intervals include 0.5, the formula misfits the smallest budgets, the learning rate is not tuned per size, "
        "and this is one corpus, characters, a context of 128, on a CPU.",
        "<b>Next steps</b>: repeat the experiment at 10 to 100 times the scale on a GPU, to see whether a falls "
        "towards 0.5; tune the learning rate and batch size for each model size; use a word-piece tokeniser and a "
        "second corpus; ⟦add Chinchilla's first approach; and release the pipeline as a teaching tool.⟧ In total, 257 "
        "models trained on one laptop, with every number in our report traceable to a result file. Thank you."],
        key=["Found: 0.596–0.911; 0.832 [0.636, 0.958]; conventions under 0.03; pilot caught the artefact",
             "Not shown: Kaplan right / Chinchilla wrong", "257 models · 1 laptop · 10 CPU cores"],
        asked=[("What would change your conclusion?",
                "A larger, per-size-tuned replication whose exponent falls towards 0.5 would point to scale or tuning "
                "as the cause of our large a.")]),
    dict(n=15, title="References", who="S3", say=[
        "These are our references. Every value we quoted from a paper was checked against the original PDF, with its "
        "page and table. No images were taken from external sources: every chart and diagram was drawn by us from our "
        "own result files. We would be happy to take your questions."],
        key=["13 references; every paper value verified with page and table"], asked=[]),
]

PANEL = [
    ("Why did you use a CPU?", "It is the hardware we had. The budgets were chosen so the whole grid could finish on "
                               "one laptop; that scale is also the project's main limitation."),
    ("Did you write the model yourselves?", "The model, training loop and analysis are in our repository, with tests "
                                            "for each part. Answer any AI-use question with the same account the team "
                                            "gave the guide."),
    ("How do you know the code is correct?", "Tests compare parameter and FLOP counts with hand-worked values, check "
                                             "that future characters cannot affect earlier predictions, that a resumed "
                                             "run is bit-identical, and that the fits recover known exponents. Key "
                                             "tests were also shown to fail on deliberately broken code."),
    ("Is the analysis reproducible?", "Yes: a fresh copy of the code reran the analysis and reproduced the result "
                                      "tables. Retraining was not repeated."),
    ("Why is your loss worse than published text8 results?", "Al-Rfou et al. reached 1.13 bits per character with a "
                                                             "64-layer model. Ours are tiny and read at most 90M "
                                                             "characters once; the project is about how loss scales, "
                                                             "not about the lowest loss."),
    ("Why did you not tune the learning rate per size?", "Compute. Per-size sweeps multiply the cost; we used a fitted "
                                                         "formula instead and list it as a limitation and future work."),
]

FIXES = [
    "Slide 3: the citation after '0.46 lies outside its own interval' is now [3] (Hoffmann's Table 2).",
    "Slide 5: now reads '0.22 nats = 7.3× 2-sd noise', i.e. 7.3 times two standard deviations of seed noise.",
    "Slide 14: now reads \"(Porian's final correction)\"; per-size tuning was the last of Porian's four steps.",
]


# ------------------------------------------------------------------------------------------------ helpers
def drop_stage(text: str) -> str:
    return re.sub(r"\{\{.*?\}\}", "", text)


def drop_optional(text: str) -> str:
    return re.sub(r"⟦.*?⟧", "", text)


def plain(text: str) -> str:
    t = re.sub(r"<super>(.*?)</super>", r"^\1", text)
    t = re.sub(r"<sub>(.*?)</sub>", r"_\1", t)
    return re.sub(r"<[^>]+>", "", t).replace("⟦", "").replace("⟧", "")


def words(text: str, optional: bool = True) -> int:
    t = drop_stage(text)
    if not optional:
        t = drop_optional(t)
    return len(plain(t).split())


def mmss(sec: float) -> str:
    s = int(round(sec / 5.0) * 5)
    return f"{s // 60}:{s % 60:02d}"


def render(text: str) -> str:
    t = re.sub(r"\{\{(.*?)\}\}", r'<font name="Sans-I" color="#7a8690">[\1]</font>', text)
    return re.sub(r"⟦(.*?)⟧", rf'<font backColor="{OPT_BG}">\1</font>', t)


def table(rows, widths, head_color):
    data = [[Paragraph(str(c), S["cellh"] if i == 0 else S["cell"]) for c in r] for i, r in enumerate(rows)]
    ws = [w * W / sum(widths) for w in widths]
    t = Table(data, colWidths=ws)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), head_color), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def boxed(flows, bg):
    t = Table([[flows]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A5, leftMargin=1.3 * cm, rightMargin=1.3 * cm, topMargin=1.4 * cm,
                         bottomMargin=1.2 * cm, title="Presentation script: Scaling Laws in Miniature",
                         author="scaling-mini project")
        self.addPageTemplates([PageTemplate(id="p", frames=[Frame(self.leftMargin, self.bottomMargin, self.width,
                                                                  self.height, id="f")], onPage=self.deco)])

    def deco(self, canv, doc):
        canv.saveState()
        canv.setFont("Sans", 7.5)
        canv.setFillColor(GREY)
        canv.drawString(1.3 * cm, A5[1] - 0.85 * cm, "Scaling Laws in Miniature · presentation script")
        canv.drawRightString(A5[0] - 1.3 * cm, A5[1] - 0.85 * cm, str(doc.page))
        canv.restoreState()


# ------------------------------------------------------------------------------------------------ build
def timing(ws_full, ws_core):
    return (f"fast, all text {mmss(60 * ws_full / FAST_WPM)} · normal, skip highlights "
            f"{mmss(60 * ws_core / NORMAL_WPM)}")


def main():
    for s in SLIDES:
        s["w_full"] = sum(words(p) for p in s["say"])
        s["w_core"] = sum(words(p, optional=False) for p in s["say"])
    by = {}
    for s in SLIDES:
        by.setdefault(s["who"], []).append(s)
    tf, tc = sum(s["w_full"] for s in SLIDES), sum(s["w_core"] for s in SLIDES)

    st = [Paragraph("Presentation script", S["title"]),
          Paragraph("Scaling Laws in Miniature · 15 slides · 3 speakers · end to end", S["sub"])]
    rows = [["Speaker", "Slides", f"Full script, fast ({FAST_WPM} wpm)", f"No highlights, normal ({NORMAL_WPM} wpm)"]]
    for who, ss in by.items():
        wf, wc = sum(x["w_full"] for x in ss), sum(x["w_core"] for x in ss)
        rows.append([FULL[who], f"{ss[0]['n']}–{ss[-1]['n']}", mmss(60 * wf / FAST_WPM), mmss(60 * wc / NORMAL_WPM)])
    rows.append(["<b>Total</b>", "1–15", f"<b>{mmss(60 * tf / FAST_WPM)}</b>", f"<b>{mmss(60 * tc / NORMAL_WPM)}</b>"])
    st += [table(rows, [2.1, 0.8, 1.6, 1.7], SPK["S1"]), Spacer(1, 8), Paragraph("How to use this script", S["h2"])]
    for t in (f'<b>Bold</b> words are the ones to stress. Grey <font name="Sans-I" color="#7a8690">[brackets]</font> '
              "say what to point at; they are not spoken.",
              f'<font backColor="{OPT_BG}">Highlighted lines</font> are optional. If you speak fast, say everything and '
              "you will land near 15 minutes. At a normal pace, skip the highlighted lines.",
              "Under each slide: the numbers to remember and the questions the panel is most likely to ask.",
              "Hand over by name at the end of slides 5 and 10, so the panel knows who is speaking."):
        st.append(Paragraph("• " + t, S["small"]))
    st += [Spacer(1, 6), Paragraph("Corrections already made on the slides", S["h2"])]
    st += [Paragraph("• " + t, S["small"]) for t in FIXES]
    st.append(PageBreak())

    md = ["# Presentation script: Scaling Laws in Miniature", ""]
    for s in SLIDES:
        head = Table([[Paragraph(f"Slide {s['n']} · {s['title']}", S["h"]),
                       Paragraph(f"{FULL[s['who']]}<br/>{timing(s['w_full'], s['w_core'])}", S["meta"])]],
                     colWidths=[W * 0.5, W * 0.5])
        head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SPK[s["who"]]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                                  ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        st += [CondPageBreak(7 * cm), head, Spacer(1, 7)]
        md += [f"## Slide {s['n']}: {s['title']} ({FULL[s['who']]})", ""]
        for p in s["say"]:
            st.append(Paragraph(render(p), S["say"]))
            md += [plain(drop_stage(p)), ""]
        extra = [Paragraph("Numbers to remember", S["lab"])] + [Paragraph("• " + k, S["small"]) for k in s["key"]]
        md += ["Numbers to remember:"] + [f"- {plain(k)}" for k in s["key"]] + [""]
        if s["asked"]:
            extra.append(Paragraph("If the panel asks", S["lab"]))
            for q, a in s["asked"]:
                extra += [Paragraph(q, S["q"]), Paragraph(a, S["a"])]
                md += [f"Q: {plain(q)}", f"A: {plain(a)}", ""]
        st += [KeepTogether([boxed(extra, colors.HexColor("#f1f4f5"))]), Spacer(1, 10)]
    st += [CondPageBreak(9 * cm), Paragraph("Questions any speaker may get", S["h2"])]
    md += ["## Questions any speaker may get", ""]
    for q, a in PANEL:
        st.append(KeepTogether([Paragraph(q, S["q"]), Paragraph(a, S["a"])]))
        md += [f"Q: {plain(q)}", f"A: {plain(a)}", ""]

    Doc(PDF).build(st)
    MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {PDF.name} and {MD.name}: {tf} words full ({mmss(60 * tf / FAST_WPM)} fast, "
          f"{mmss(60 * tf / NORMAL_WPM)} normal); {tc} words without highlights ({mmss(60 * tc / NORMAL_WPM)} normal)")
    for who, ss in by.items():
        wf, wc = sum(x["w_full"] for x in ss), sum(x["w_core"] for x in ss)
        print(f"  {who:9s} full {mmss(60 * wf / FAST_WPM)} fast / core {mmss(60 * wc / NORMAL_WPM)} normal")


if __name__ == "__main__":
    main()
