"""Post-freeze addendum (docs/ADDENDUM.md): the run list. Declared before any addendum run.

    python scripts/addendum.py design      # writes docs/ADDENDUM_GRID.csv from the frozen docs/GRID.csv

(a) a second seed for every 1e14 cell, same frozen hyperparameters, seed 4026 (all earlier seeds: 2026-2029
    pilot, 3026-3031 grid); (b) an LR check at 1e14 (6,128): peak LR x0.5 and x2 with the original seed 3026.
Runs have kind "addendum", so the frozen protocol analysis (kind "grid" only) is unchanged by them.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.grid import read_csv, write_csv  # noqa: E402

ADD_SEED = 4026
LR_CELL = (1e14, 6, 128)
LR_FACTORS = (0.5, 2.0)
OUT = ROOT / "docs" / "ADDENDUM_GRID.csv"


def design() -> list:
    frozen = [s for s in read_csv(ROOT / "docs" / "GRID.csv") if s.kind == "grid" and s.C == 1e14]
    assert len(frozen) == 5, "expected five frozen 1e14 cells with one seed each"
    specs = [dataclasses.replace(s, kind="addendum", seed_init=ADD_SEED, seed_data=ADD_SEED) for s in frozen]
    base = next(s for s in frozen if (s.C, s.L, s.d) == LR_CELL)
    specs += [dataclasses.replace(base, kind="addendum", peak_lr=base.peak_lr * f) for f in LR_FACTORS]
    return specs


if __name__ == "__main__":
    if sys.argv[1:] == ["design"]:
        specs = design()
        write_csv(specs, OUT)
        for s in specs:
            print(s.run_id, s.C, (s.L, s.d), s.steps, f"{s.peak_lr:.4e}", s.seed_init)
