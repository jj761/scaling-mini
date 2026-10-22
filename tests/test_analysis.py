"""C16: the analysis pipeline recovers a known law from fake runs on the real grid design."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fake_runs import LAW, write_fake  # noqa: E402
from scalemini.analysis import CONVENTIONS, analyze, ladder, fpt_fn, r3_verdict, r4_verdict  # noqa: E402
from scalemini.config import load_config  # noqa: E402
from scalemini.fits import frontier_exponent  # noqa: E402


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("fake")
    write_fake(out, noise=0.002, seed=0)
    res = analyze(results=out, B=40, workers=1, pilot_table=out / "pilot_lr_table.json")
    return out, res


def test_recovers_frontier_exponent(result):
    _, res = result
    cfg = load_config()
    lad = ladder(cfg, 27)
    a_true, _ = frontier_exponent(LAW, np.array(cfg.grid.budgets_core), fpt_fn(lad, "nonemb_exact"))
    ex = res["tables"]["exponents"].set_index("quantity")
    assert ex.loc["a_nonemb_exact", "point"] == pytest.approx(a_true, abs=0.02)
    assert ex.loc["a_nonemb_exact", "headline_lo"] <= ex.loc["a_nonemb_exact", "point"] <= \
        ex.loc["a_nonemb_exact", "headline_hi"]


def test_all_outputs_written_and_facts_resolve(result):
    out, res = result
    for name in ("runs", "grid_runs", "grid_cells", "budget_noise", "surface_params", "exponents", "convention_deltas",
                 "isoflop_vertices", "frontier", "powerlaws", "seed_noise", "rq5_offset"):
        assert (out / "tables" / f"{name}.csv").exists(), name
    facts = json.loads((out / "facts.json").read_text())["facts"]
    for f in facts.values():
        assert (ROOT / f["source_file"]).name in {p.name for p in (out / "tables").iterdir()} | {"summary.json"}
    assert "a_nonemb_exact" in facts and "R3_a_nonemb_exact" in facts


def test_fits_use_D_used_and_grid_only(result):
    _, res = result
    g = res["tables"]["grid_runs"]
    assert set(g.kind) == {"grid"} and "D_used" in g.columns
    assert res["summary"]["n_grid_runs"] == 89 and res["summary"]["n_grid_cells"] == 26
    cells = res["tables"]["grid_cells"]
    assert set(cells.n_seeds) == {1, 2, 4, 6}


def test_slice_power_laws_present(result):
    _, res = result
    pl = res["tables"]["powerlaws"].set_index("slice")
    assert set(pl.index) == {"L_vs_N", "L_vs_D"}
    assert pl.loc["L_vs_N", "n_runs"] == 5 and pl.loc["L_vs_D", "n_runs"] == 6     # slice points (cell means)


def test_four_conventions(result):
    _, res = result
    assert set(res["tables"]["surface_params"].convention) == set(CONVENTIONS)
    assert len(res["tables"]["convention_deltas"]) == 3


def test_rule_wording():
    assert r3_verdict(0.40, 0.60) == "consistent with Hoffmann"
    assert r3_verdict(0.65, 0.80) == "consistent with Kaplan"
    assert r3_verdict(0.45, 0.80) == "cannot distinguish"
    assert r3_verdict(0.55, 0.65) == "between the two"
    assert r3_verdict(0.80, 0.95) == "outside both (above Kaplan)"
    assert r3_verdict(0.20, 0.40) == "outside both (below Hoffmann)"
    assert r4_verdict(0.01, 0.05) == "convention effect detected"
    assert r4_verdict(-0.01, 0.05) == "no detectable effect at this scale"


def test_comparison_and_number_checker(result, tmp_path):
    import subprocess
    from make_comparison import main as make_comparison
    out, _ = result
    comp = tmp_path / "COMPARISON.md"
    make_comparison(out / "facts.json", comp)
    text = comp.read_text(encoding="utf-8")
    assert "under rule R3 this is **" in text and "read from the downloaded PDF" in text
    assert "UNVERIFIED" not in text and "†" not in text
    # a report quoting a fact passes the checker; an invented number fails it
    facts = json.loads((out / "facts.json").read_text())["facts"]
    a = facts["a_nonemb_exact"]["value"]
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text(f"We find a = {a:.3f}.", encoding="utf-8")
    bad.write_text(f"We find a = {a:.3f} and b = 0.123456.", encoding="utf-8")
    run = lambda f: subprocess.run([sys.executable, str(ROOT / "scripts" / "check_numbers.py"), str(f),
                                    "--facts", str(out / "facts.json")], capture_output=True, text=True)
    assert run(good).returncode == 0
    r = run(bad)
    assert r.returncode == 1 and "0.123456" in r.stdout


def test_all_figures_render(result):
    from scalemini.plots import make_all
    out, _ = result
    names = make_all(out)
    assert len(names) == 9
    for n in names:
        assert (out / "figures" / f"{n}.png").stat().st_size > 10_000
