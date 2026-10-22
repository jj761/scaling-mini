"""Grid cells match the build plan's 6.7 table (cell set; D within 1% after the LayerNorm correction)."""
import pytest

from scalemini.config import load_config
from scalemini.grid import cells
from scalemini.schedule import tokens_per_step

# Build plan 6.7: (C, (L, d)) -> D in millions of characters
PLAN = {
    (3e12, (2, 32)): 14.87, (3e12, (2, 48)): 7.26, (3e12, (3, 64)): 2.88, (3e12, (4, 80)): 1.43,
    (1e13, (2, 32)): 49.56, (1e13, (2, 48)): 24.20, (1e13, (3, 64)): 9.59, (1e13, (4, 80)): 4.76,
    (1e13, (4, 112)): 2.52, (1e13, (6, 128)): 1.30,
    (3e13, (2, 48)): 72.59, (3e13, (3, 64)): 28.78, (3e13, (4, 80)): 14.27, (3e13, (4, 112)): 7.55,
    (3e13, (6, 128)): 3.90, (3e13, (8, 160)): 1.90,
    (1e14, (4, 80)): 47.58, (1e14, (4, 112)): 25.16, (1e14, (6, 128)): 13.01, (1e14, (8, 160)): 6.35,
    # (3,80) ADDED before the freeze for 1e14 bracketing (CHANGELOG 2026-10-22); not in the build plan
    (3e12, (3, 80)): 1.895, (1e13, (3, 80)): 6.317, (3e13, (3, 80)): 18.95, (1e14, (3, 80)): 63.17,
}


def test_core_cells_match_plan():
    got = {(c["C"], (c["L"], c["d"])): c["D"] / 1e6 for c in cells(load_config(), V=27)}
    assert set(got) == set(PLAN)
    for k, D in got.items():
        assert D == pytest.approx(PLAN[k], rel=0.01), k


@pytest.mark.parametrize("D,expected", [(1e6, 2048), (1.43e6, 2048), (6.35e6, 8192),
                                        (14.87e6, 16384), (90e6, 16384)])
def test_tokens_per_step(D, expected):
    assert tokens_per_step(D) == expected


def test_design_grid_with_lr_model(tmp_path):
    import math
    from scalemini.flops import n_params
    from scalemini.grid import design_grid, read_csv, write_csv
    cfg = load_config()
    table = {"beta2": 0.99, "lr_model": {"c0": 1.0, "c1": -0.4, "c2": -0.1}}
    specs = design_grid(cfg, 27, table)
    grid = [s for s in specs if s.kind == "grid"]
    # cells x seeds: 1e12 2x6, 3e12 5x6, 1e13 7x4, 3e13 7x2, 1e14 5x1
    assert len(grid) == 12 + 30 + 28 + 14 + 5 and sum(s.tier == 1 for s in grid) == 30 + 28 + 14
    assert len([s for s in specs if s.kind == "slice"]) == 20   # (5 sizes at 15M + (4,80) at 5 D) x 2 seeds
    assert len({s.run_id for s in specs}) == len(specs)
    s = grid[0]
    N = n_params(s.L, s.d, 128, 27)["N_nonemb"]
    D = s.C / __import__("scalemini.flops", fromlist=["fpt"]).fpt(s.L, s.d, 128, 27)
    assert s.peak_lr == pytest.approx(math.exp(1.0 - 0.4 * math.log(N) - 0.1 * math.log(D)))
    write_csv(specs, tmp_path / "g.csv")
    assert read_csv(tmp_path / "g.csv") == specs
