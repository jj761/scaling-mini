"""The number checker treats cross-reference labels, citation brackets and equation numbers as labels, and the
verified reference sheet as a source; it still rejects an invented number next to a label. Runs against a
controlled facts file, an empty allowlist and an empty paper sheet, so no real fact can match by coincidence."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, text, refs="id,formatted,claims_used\n"):
    (tmp_path / "r.md").write_text(text, encoding="utf-8")
    (tmp_path / "facts.json").write_text(json.dumps({"facts": {"a": {"value": 0.832}}}), encoding="utf-8")
    (tmp_path / "allow.txt").write_text("", encoding="utf-8")
    (tmp_path / "papers.csv").write_text("id,value_as_printed,location\n", encoding="utf-8")
    (tmp_path / "refs.csv").write_text(refs, encoding="utf-8")
    args = [sys.executable, str(ROOT / "scripts" / "check_numbers.py"), str(tmp_path / "r.md"),
            "--facts", str(tmp_path / "facts.json"), "--allow", str(tmp_path / "allow.txt"),
            "--papers", str(tmp_path / "papers.csv"), "--refs", str(tmp_path / "refs.csv")]
    return subprocess.run(args, capture_output=True, text=True)


def test_labels_and_citations_are_not_numbers(tmp_path):
    r = run(tmp_path, "As Figure 3.1 and Table 4.2 show (Section 2.3, Chapter 5, Algorithm 3.2, RQ3, R6) [4], [2, 7],\n"
                      "Figures 4.1 to 4.3, a = 0.832\n"
                      "L = E + A/N^alpha + B/D^beta (3.5)\n")
    assert r.returncode == 0, r.stdout


def test_bare_numbers_are_still_checked(tmp_path):
    r = run(tmp_path, "The value 3.1 appears without a label.\n")
    assert r.returncode == 1 and "'3.1'" in r.stdout


def test_invented_number_next_to_a_label_is_caught(tmp_path):
    r = run(tmp_path, "Table 2.1, 0.7312 is our exponent; see Figure 4.1 and 0.66.\n")
    assert r.returncode == 1 and "0.7312" in r.stdout and "0.66" in r.stdout


def test_reference_sheet_traces_bibliographic_numbers(tmp_path):
    text = "Efron, B., 1979. Bootstrap methods. The Annals of Statistics, 7(1), pp.1-26.\n"
    assert run(tmp_path, text).returncode == 1
    refs = 'id,formatted,claims_used\nR1,"Efron, B., 1979. Bootstrap methods. The Annals of Statistics, 7(1), pp.1-26.",\n'
    assert run(tmp_path, text, refs=refs).returncode == 0


def test_thousands_separator_on_a_rounded_value(tmp_path):
    (tmp_path / "f2.json").write_text(json.dumps({"facts": {"n": {"value": 53021.35}}}), encoding="utf-8")
    r = run(tmp_path, "The optimum is 53,021 parameters.\n")
    assert r.returncode == 1                       # the default facts file of run() lacks this value
    args_ok = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_numbers.py"), str(tmp_path / "r.md"),
                              "--facts", str(tmp_path / "f2.json"), "--allow", str(tmp_path / "allow.txt"),
                              "--papers", str(tmp_path / "papers.csv"), "--refs", str(tmp_path / "refs.csv")],
                             capture_output=True, text=True)
    assert args_ok.returncode == 0, args_ok.stdout
