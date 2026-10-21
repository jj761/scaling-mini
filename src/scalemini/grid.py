"""Grid design: feasible cells, RunSpec construction, GRID.csv."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .flops import fpt, n_params
from .schedule import n_steps, tokens_per_step, warmup_steps

KINDS = ("grid", "sweep", "seed", "bracket", "batchchk", "slice", "probe", "test")


@dataclass(frozen=True)
class RunSpec:
    kind: str
    tier: int
    C: float           # nominal budget (exact FLOPs); 0 for runs defined by D alone
    L: int
    d: int
    D_used: int        # characters trained on = steps * tps
    tps: int
    steps: int
    warmup: int
    peak_lr: float
    beta2: float
    seed_init: int
    seed_data: int

    @property
    def run_id(self) -> str:
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        h = hashlib.sha256(blob.encode()).hexdigest()[:10]
        return f"{self.kind}_L{self.L}d{self.d}_C{self.C:.0e}_{h}".replace("+", "")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self) | {"run_id": self.run_id}

    @classmethod
    def from_dict(cls, d: dict) -> "RunSpec":
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in fields})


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


def make_spec(cfg: Config, V: int, kind: str, L: int, d: int, D: float, peak_lr: float,
              C: float = 0.0, tier: int = 1, beta2: float | None = None, seed_init: int | None = None,
              seed_data: int | None = None, tps: int | None = None) -> RunSpec:
    """Build a RunSpec for D target characters; D_used is D floored to whole steps."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    b = cfg.batch
    tps = tps or tokens_per_step(D, b.tps_min, b.tps_max, b.tps_divisor)
    steps = n_steps(D, tps)
    if steps < 1:
        raise ValueError(f"D={D} gives no full step at tps={tps}")
    s = cfg.schedule
    N_total = n_params(L, d, cfg.context, V, cfg.model.mlp_ratio)["N_total"]
    w = warmup_steps(N_total, tps, steps, s.warmup_min_steps, s.warmup_min_frac, s.warmup_max_frac)
    base = cfg.seeds.base + (cfg.seeds.grid_offset if kind == "grid" else 0)
    return RunSpec(kind=kind, tier=tier, C=float(C), L=L, d=d, D_used=steps * tps, tps=tps,
                   steps=steps, warmup=w, peak_lr=float(peak_lr),
                   beta2=float(cfg.optimizer.betas[1] if beta2 is None else beta2),
                   seed_init=base if seed_init is None else seed_init,
                   seed_data=base if seed_data is None else seed_data)


def write_csv(specs: list[RunSpec], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [s.to_dict() for s in specs]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[RunSpec]:
    types = {f.name: f.type for f in dataclasses.fields(RunSpec)}
    conv = {"int": int, "float": float, "str": str}
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            spec = RunSpec(**{k: conv[types[k]](v) for k, v in row.items() if k in types})
            if spec.run_id != row["run_id"]:
                raise ValueError(f"run_id mismatch for {row['run_id']} (edited CSV?)")
            out.append(spec)
    return out
