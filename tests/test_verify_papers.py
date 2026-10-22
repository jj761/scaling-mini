"""The paper cross-check finds printed values on their pages and rejects a value that is not printed there."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pdf = ROOT / "docs" / "papers" / "2001.08361.pdf"
pytestmark = pytest.mark.skipif(not pdf.exists(), reason="papers not downloaded")


def test_known_value_found_and_corrupt_value_rejected():
    from verify_papers import occurs, page_texts
    pages = page_texts("2001.08361")
    assert occurs(pages[4 - 1], "0.076")          # Kaplan Eq. 1.1, p. 4
    assert occurs(pages[16 - 1], "0.88")          # Kaplan Figure 14 legend, p. 16
    assert not occurs(pages[4 - 1], "0.077")      # a corrupted value is not printed there


def test_sheet_rows_all_pass():
    import csv
    rows = list(csv.DictReader((ROOT / "docs" / "PAPER_EXTRACTION.csv").open(encoding="utf-8")))
    assert rows and all(r["status"] in ("VERIFIED", "CORRECTED", "NOT_FOUND") for r in rows)
    assert not [r["id"] for r in rows if r["pass2"].startswith("pdfium FAIL")]


def test_r3_reference_values_match_verified_sheet():
    """Rule R3's frozen references (Kaplan 0.73, Hoffmann 0.5) are the verified printed values."""
    from scalemini.analysis import HOFFMANN_A, KAPLAN_A
    from scalemini.plots import paper_points
    pts = paper_points(ROOT / "docs" / "PAPER_EXTRACTION.csv")
    assert pts["K5"][0] == KAPLAN_A          # Kaplan Table 6 / Eq. 6.1, batch-adjusted C_min
    assert pts["H1"][0] == HOFFMANN_A        # Hoffmann Table 2, approach 1
    assert pts["K6"][0] == 0.88              # Kaplan Figure 14, fixed-batch compute


def test_comparison_never_quotes_not_found_rows(tmp_path):
    import csv
    from make_comparison import cite, load_sheet
    rows = list(csv.DictReader((ROOT / "docs" / "PAPER_EXTRACTION.csv").open(encoding="utf-8")))
    rows[0]["status"] = "NOT_FOUND"
    p = tmp_path / "sheet.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with pytest.raises(ValueError, match="NOT_FOUND"):
        cite(load_sheet(p), rows[0]["id"])
