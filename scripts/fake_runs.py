"""Write synthetic run records (and a pilot noise table) for testing the analysis pipeline (C16).

Losses come from a known surface on the real grid design, times exp(N(0, noise)). Never mix with
real results: the default output is a separate directory.

    python scripts/fake_runs.py OUT_DIR [--noise 0.002] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.config import load_config  # noqa: E402
from scalemini.fits import predict  # noqa: E402
from scalemini.flops import n_params, run_flops  # noqa: E402
from scalemini.grid import cells, make_spec  # noqa: E402

LAW = dict(E=1.0, A=15.0, B=25.0, alpha=0.34, beta=0.28)   # build plan 6.9 assumed law
V = 27


def write_fake(out: Path, noise: float, seed: int, law: dict = LAW, slices: bool = True) -> list[dict]:
    cfg = load_config()
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    specs = [make_spec(cfg, V, "grid", c["L"], c["d"], c["D"], 3e-3, C=c["C"])
             for c in cells(cfg, V, cfg.grid.budgets_core + cfg.grid.budgets_supplementary)]
    if slices:
        specs += [make_spec(cfg, V, "slice", L, d, 15e6, 3e-3) for L, d in cfg.model.sizes[:5]]
        specs += [make_spec(cfg, V, "slice", 4, 80, D, 3e-3) for D in (1.5e6, 3e6, 6e6, 12e6, 24e6)]
    recs = []
    for s in specs:
        p = n_params(s.L, s.d, cfg.context, V)
        L = float(predict(law, p["N_nonemb"], s.D_used) * np.exp(rng.normal(0, noise)))
        rec = s.to_dict() | p | {"status": "done", "vocab": V, "ctx": cfg.context, "val_loss_final": L,
                                 "flops": run_flops(s.L, s.d, cfg.context, V, s.D_used),
                                 "train_loss_curve": [], "val_loss_curve": [], "wall_seconds": 0.0}
        (out / "runs" / f"{s.run_id}.json").write_text(json.dumps(rec), encoding="utf-8")
        recs.append(rec)
    pilot = {"noise": {"pooled_rel_sd": noise, "upper95": noise * 1.5, "df": 6, "R5_pass": True,
                       "cells": [{"C": 3e12, "size": [3, 64], "losses": [1.0, 1.0, 1.0], "rel_sd": noise}]}}
    (out / "pilot_lr_table.json").write_text(json.dumps(pilot), encoding="utf-8")
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--noise", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(len(write_fake(a.out, a.noise, a.seed)), "fake runs written to", a.out)
