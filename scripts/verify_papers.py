"""Second verification pass for docs/PAPER_EXTRACTION.csv (phase A4).

Pass 1 was read from the PDFs with pypdf text and rendered pages. This pass uses a different text engine
(pdfium) and checks mechanically, for every row, that each numeric token of value_as_printed appears on one of
the row's stated pages; it also lists every other page where the token occurs. It is not independent of
pass 1 in the human sense (same agent); the human spot-check is in docs/HUMAN_TODO.md.

    python scripts/verify_papers.py        # writes docs/PAPER_VERIFICATION.md and fills the pass2 column
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "docs" / "PAPER_EXTRACTION.csv"
PDF = {"P1": "2001.08361", "P2": "2203.15556", "P3": "2406.19146", "P4": "2406.12907"}
TOKEN = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")


def page_texts(arxiv_id: str) -> list[str]:
    doc = pdfium.PdfDocument(str(ROOT / "docs" / "papers" / f"{arxiv_id}.pdf"))
    return [doc[i].get_textpage().get_text_range() for i in range(len(doc))]


def variants(tok: str) -> list[str]:
    """Printed forms of a decimal token; some PDFs lose the decimal point in text extraction."""
    out = [tok]
    a, b = tok.split(".")
    out.append(a + b)                        # 0.50 -> 050
    if a == "0":
        out.append("." + b)                  # 0.50 -> .50
    return out


def occurs(text: str, tok: str) -> bool:
    return any(re.search(rf"(?<![\d]){re.escape(v)}(?![\d])", text) for v in variants(tok))


def main() -> None:
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    cache: dict[str, list[str]] = {}
    report = []
    for r in rows:
        pid = r["paper_id"][:2]
        texts = cache.setdefault(pid, page_texts(PDF[pid]))
        pages = [int(p) for p in re.findall(r"\d+", r["page"])]
        toks = TOKEN.findall(r["value_as_printed"])
        missing, elsewhere = [], {}
        for t in toks:
            on = [i + 1 for i, tx in enumerate(texts) if occurs(tx, t)]
            if not set(on) & set(pages):
                missing.append(t)
            elsewhere[t] = on
        if not toks:
            result = "no numeric token (text claim; checked by reading)"
        elif missing:
            result = "FAIL: " + ", ".join(missing) + " not found on stated pages"
        else:
            result = "pass: all numeric tokens on stated pages"
        r["pass2"] = "pdfium " + result
        report.append((r["id"], r["quantity"], r["value_as_printed"], r["page"], result,
                       "; ".join(f"{t}: p{','.join(map(str, v))}" for t, v in elsewhere.items())))
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fails = [x for x in report if x[4].startswith("FAIL")]
    md = ["# Paper verification: pass 1 vs pass 2", "",
          "Pass 1: values read from the PDFs (pypdf text, with rendered pages checked where the text layer dropped "
          "decimal points; Hoffmann Table 2, Eq. 10 and Kaplan Figure 14 were read from rendered images). "
          "Pass 2: `python scripts/verify_papers.py`, using a different text engine (pdfium), checks that every "
          "numeric token of every row appears on its stated page, and lists all pages where each token occurs.",
          "", "Limitation: both passes were made by the same agent, so pass 2 is a mechanical cross-check, not an "
          "independent human re-extraction. Two team members must still spot-check the values used on slides "
          "(docs/HUMAN_TODO.md).", "",
          f"Rows: {len(report)}. Pass 2 failures: {len(fails)}.", "",
          "Human spot-check (docs/HUMAN_TODO.md item 2): each checker writes initials and date in their column.", "",
          "| id | quantity | value as printed | stated page(s) | pass 2 | pages where each token occurs | checker 1 | checker 2 |",
          "|---|---|---|---|---|---|---|---|"]
    for x in report:
        md.append("| " + " | ".join(str(c).replace("|", "/") for c in x) + " |  |  |")
    (ROOT / "docs" / "PAPER_VERIFICATION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(report)} rows, {len(fails)} pass-2 failures")
    for x in fails:
        print("  ", x[0], x[4])


if __name__ == "__main__":
    main()
