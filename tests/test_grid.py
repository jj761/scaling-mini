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
