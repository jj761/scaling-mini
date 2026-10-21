"""Grid design. Cell enumeration only for now (used by the probe); RunSpec and GRID.csv arrive in C9."""
from __future__ import annotations

from .config import Config
from .flops import fpt


def cells(cfg: Config, V: int, budgets=None) -> list[dict]:
    """Feasible (C, L, d, D) cells: D = C / exact FLOPs-per-token, D_min <= D <= D_max."""
    budgets = cfg.grid.budgets_core if budgets is None else budgets
    out = []
    for C in budgets:
        for L, d in cfg.model.sizes:
            D = C / fpt(L, d, cfg.context, V, "exact", cfg.model.mlp_ratio)
            if cfg.grid.D_min <= D <= cfg.grid.D_max:
                out.append({"C": C, "L": L, "d": d, "D": D})
    return out
