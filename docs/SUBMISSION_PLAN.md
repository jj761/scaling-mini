# Final submission plan: report and presentation

Final drafts, built from the project's result files, following the department's two documents
("Project Report Template" and "Guidelines for Project Presentation"):

| Deliverable | Files | Rebuild with |
|---|---|---|
| Project report | `docs/FINAL_REPORT.docx` (edit and print), `docs/FINAL_REPORT.pdf` | `python scripts/make_final_report.py` |
| Presentation | `docs/FINAL_PRESENTATION.pptx` (with speaker notes), `docs/FINAL_PRESENTATION.pdf` | `python scripts/make_final_deck.py --pdf` |
| Team details used by both | `docs/TEAM.json` | edit, then rebuild both |

Every number in both documents is traced: `python tasks.py check-numbers docs/FINAL_REPORT.md` and
`docs/FINAL_PRESENTATION.md` both report 0 untraced. Paper values come from `docs/PAPER_EXTRACTION.csv`; every reference
was checked against the PDF, arXiv or Crossref record listed in `docs/REFERENCES.csv`.

## 1. How the report meets the template

| Template requirement | Where it is met |
|---|---|
| A4, margins 2.54 cm on all sides, Times New Roman, 1.5 line spacing, justified body text, no paragraph indent | Whole document |
| Title 18 pt bold; chapter title 18 pt bold italic; section 16 pt bold; subsection 14 pt bold; body 12 pt; captions 12 pt | Cover, every chapter |
| Order: cover, approval of the guide, declaration, certificate of approval, abstract, acknowledgement, contents, list of figures, list of tables | Pages i to viii. The lists of figures and tables were left out at the team's request |
| Abstract at most 250 words, no citations | 250 words, none (checked by the build script) |
| Acknowledgement at most 300 words | About 100 words |
| At most five chapters: Introduction, Literature Review, Methodology, Experimental Results and Discussion, Conclusion | Chapters 1 to 5 |
| Each chapter starts on a new page; "CHAPTER n" heading with a rule | Yes |
| Body at most 30 pages | Chapters 1 to 5 fill pages 1 to 28; Appendix A (results of every cell) and the references follow |
| Equations numbered, not inline | Equations (1.1) to (3.8), numbered on the right |
| Computer-generated figures and tables, own images | All figures drawn from our results; no external images |
| Appendix A: accepted / communicated papers | Left out by the team's decision (no papers); Appendix A holds the per-cell results instead |
| Marking scheme: proper literature review | Chapter 2: six sections, three comparison tables, 13 verified references |
| Marking scheme: algorithm or flow of process | Figure 3.1 (methodology flow), Figure 3.2 (architecture), Algorithms 3.1 to 3.3, Listing 3.1 (code) |
| Marking scheme: proper reporting of results | Chapter 4: eleven sections, every result with its interval and rule-based verdict |
| Marking scheme: well-annotated dataset description | Section 3.2 and Table 3.1 (source, size, vocabulary, splits and their use, integrity) |
| Marking scheme: clear, labelled figures | Ten numbered figures with captions |
| Marking scheme: topic-specific references | 13 references, numbered in order of citation, in the template's style |

Small adaptations, made on purpose:
- The template's approval and certificate pages say "Summer Internship". Here they say "Minor Project", and the "carried
  out in <Organization>" line names the department. The template's "is not form a basis" is corrected to "does not
  form a basis".
- The declaration reads "us" and "our supervisor" for a team. If the department wants one declaration per student,
  copy that page once per student.
- The cover adds an "Under the guidance of" line. Delete it if the department wants the cover exactly as in the template.

## 2. How the presentation meets the guidelines

| Guideline | Where it is met |
|---|---|
| 12 to 15 slides including the title slide | 15 slides (the build script refuses more or fewer) |
| Separate slide: motivation and background | Slide 2 |
| Separate slide: objectives of the work | Slide 3 |
| Methodology, preferably graphical | Slide 4 (flow diagram), slides 5 and 6 |
| Separate slide: tools and techniques used | Slide 7 |
| Results and discussions | Slides 8 to 13 |
| Separate slide: conclusion and future work | Slide 14 |
| Separate slide: references | Slide 15 |
| Images from e-resources cited | None used; slide 15 states that all figures are our own |
| Bullets instead of paragraphs | Every content slide |
| Title slide: project title, students' names and roll numbers, guide's name and affiliation | Slide 1 (from `docs/TEAM.json`) |

Design choices that keep the deck from looking generic:
- every visual is our own data or our own diagram, with no stock images or icons;
- one accent colour and one typeface pairing (Cambria headings, Calibri text);
- each title states the slide's message rather than a topic word;
- at most five bullets per slide.

## 3. What the team must do before submitting

1. **Team details are filled in** (`docs/TEAM.json`: three students with roll numbers, the guide and the Head of the
   Department). To change any of them, edit that file and rebuild:
   ```
   python scripts/make_final_report.py
   python scripts/make_final_deck.py --pdf
   ```
   Anything still in `[[...]]` stays highlighted yellow in the report, so nothing is missed.
2. **AI use** has been discussed with the guide, so by the team's decision the report and slides carry no AI-use
   statement. The repository still records it in `AI_USAGE.md`.
3. **Read the whole report once.** Small wording edits can be made directly in `FINAL_REPORT.docx` in Word.
   - The contents and the lists of figures and tables are typed-in page numbers, filled by the build script. After an
     edit that moves text to another page, rebuild instead, or check those numbers by hand.
   - A rebuild overwrites hand edits. Either make edits in `scripts/make_final_report.py`, or make them in Word last.
4. **Plagiarism check** with iThenticate, as the template requires. Attach the similarity report to the printed copy.
5. **Signatures and dates.** Leave the "Date:" lines for signing on paper, or type the date in Word.
6. **Printing**: two copies, both sides of the paper, blue tape binding with a transparent plastic sheet (template,
   item 8).
7. **Rehearse** with the speaker notes (in PowerPoint: View → Notes). The likely questions and answers are in
   `docs/Project_Walkthrough.pdf`, Chapter 21.

## 4. Presentation plan (about 12 to 15 minutes)

| Slides | Content | Time | Suggested speaker |
|---|---|---|---|
| 1 to 3 | Title, the disagreement between the papers, objectives and research questions | 2.5 min | Student 1 |
| 4 to 7 | Methodology: phases, data and model, grid, fitting and rules, tools | 4 min | Student 2 |
| 8 to 12 | Results: pilot finding, IsoFLOP curves, the exponent, robustness, other questions | 5 min | Student 3 |
| 13 to 15 | What it means, conclusion and future work, references | 2 min | Student 1 |

Points to say clearly, because a panel will test them:
- the result is a **range** (0.596 to 0.911), and the pre-registered estimate is **consistent with Kaplan** under a
  rule written before the experiment;
- it is a measurement of small character-level models, **not** a verdict on the papers;
- the pilot caught a batch-size artefact before it could distort the scaling law.

## 5. Where the final drafts come from

- `scripts/make_report_figures.py` draws the diagrams (methodology, architecture, grid, pilot, range).
- `scripts/make_final_report.py` writes the report text, numbering every figure, table, equation and citation
  automatically.
- `slides/build_report.js` lays it out to the template.
- `scripts/make_final_deck.py` writes the slides, and `slides/build.js` lays them out.

Because everything is generated from the result files and checked, the documents cannot drift out of step with the
results.
