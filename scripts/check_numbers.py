"""C19 number checker: every number in a report must be a facts.json value (at that value's printed
rounding) or appear in docs/number_allowlist.txt (years, section numbers, config constants...).

    python scripts/check_numbers.py REPORT.md [--facts results/facts.json]

Exit code 0 and "0 untraced" when clean; otherwise lists each untraced number with its line.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


def candidates(value) -> set[str]:
    """Printed forms a fact may take: rounded to 1-5 decimals, 2-4 significant figures, percent."""
    out = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return out
    v = float(value)
    for d in range(0, 6):
        out.add(f"{v:.{d}f}")
        out.add(f"{100 * v:.{d}f}%")
        out.add(f"{100 * v:.{d}f}")          # a percentage printed without its sign (chart data labels)
    for s in range(1, 5):
        out.add(f"{v:.{s}g}")
        out.add(f"{v:.{s}e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e"))
    if v == int(v):
        out.add(f"{int(v):,}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--facts", type=Path, default=ROOT / "results" / "facts.json")
    ap.add_argument("--allow", type=Path, default=ROOT / "docs" / "number_allowlist.txt")
    ap.add_argument("--papers", type=Path, default=ROOT / "docs" / "PAPER_EXTRACTION.csv",
                    help="paper values and their locations count as traced (to this sheet)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    facts = json.loads(a.facts.read_text(encoding="utf-8"))["facts"]
    ok = set()
    for f in facts.values():
        ok |= candidates(f["value"])
    allow = set()
    if a.allow.exists():
        for line in a.allow.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                allow.add(line)
    if a.papers.exists():
        import csv
        for row in csv.DictReader(a.papers.open(encoding="utf-8")):
            for col in ("value_as_printed", "location"):
                allow |= {m.group(0) for m in NUM.finditer(row.get(col) or "")}
    bad = []
    size_label = re.compile(r"\(\d+,\s?\d+\)")     # model sizes such as (6,128) are labels, not numbers
    for i, line in enumerate(a.report.read_text(encoding="utf-8").splitlines(), 1):
        line = size_label.sub("(L,d)", line)
        line = re.sub(r"^(#+\s*)(?:[A-Z]\.|\d+(?:\.\d+)*\.?)\s", r"\1", line)   # heading numbers, e.g. '## 4.3 '
        for m in NUM.finditer(line):
            tok = m.group(0).lstrip("+")
            if tok in ok or tok in allow or tok.lstrip("-") in ok or "-" + tok in ok:
                continue
            bad.append((i, tok, line.strip()[:100]))
    for i, tok, ctx in bad:
        print(f"line {i}: {tok!r}  | {ctx}")
    print(f"{len(bad)} untraced")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
