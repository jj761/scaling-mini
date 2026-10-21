"""Pilot v2 (CHANGELOG 2026-10-22): LR sweep at a fixed 1024 tokens/step, 2-D LR model, verification,
seed noise, beta2, bracketing. Resumable (the runner skips finished runs).

LR protocol (build plan 6.5, extended because v1 showed the LR optimum drifts with budget):
  1. sweep each size at its two smallest feasible core budgets (largest size: one), 3-point ladder x2,
     extended while the best LR is at a ladder edge;
  2. per cell, refine the optimum by a parabola in log LR through the best point and its neighbours;
  3. fit log LR* = c0 + c1 log N + c2 log D over all swept cells; this sets every grid run's LR;
  4. verify at an unswept cell (3e13, (3,64)) with x0.5, x1, x2 of the model LR.

    python scripts/pilot_v2.py
Writes docs/pilot/lr_table.json and docs/PILOT_REPORT.md.
"""
from __future__ import annotations

import dataclasses
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.config import load_config  # noqa: E402
from scalemini.data import load_meta  # noqa: E402
from scalemini.fits import isoflop_vertex  # noqa: E402
from scalemini.flops import fpt, n_params  # noqa: E402
from scalemini.grid import cells, make_spec  # noqa: E402
from scalemini.runner import record, run_queue  # noqa: E402

OUT = ROOT / "results"
MAX_EXTEND = 3
# starting ladders per size, centred on the batch study's optima (docs/BATCH_STUDY.md)
LADDERS = {(2, 32): (6e-3, 1.2e-2, 2.4e-2), (2, 48): (6e-3, 1.2e-2, 2.4e-2),
           (3, 64): (3e-3, 6e-3, 1.2e-2), (4, 80): (3e-3, 6e-3, 1.2e-2),
           (4, 112): (1.5e-3, 3e-3, 6e-3), (6, 128): (1.5e-3, 3e-3, 6e-3),
           (8, 160): (7.5e-4, 1.5e-3, 3e-3)}
VERIFY_CELL = (3e13, (3, 64))
BETA2_CELLS = [(3e12, (2, 48)), (3e12, (4, 80))]


def main():
    cal = json.loads((ROOT / "docs" / "calib" / f"{platform.node()}_calibration.json").read_text())["chosen"]
    k, t = cal["k"], cal["t"]
    cfg = load_config()
    V, ctx = load_meta()["vocab_size"], cfg.context
    sizes = [tuple(s) for s in cfg.model.sizes]
    D_of = {(c["C"], (c["L"], c["d"])): c["D"] for c in cells(cfg, V)}
    Nn = {sz: n_params(*sz, ctx, V)["N_nonemb"] for sz in sizes}
    r = cfg.lr_sweep.ladder_ratio
    log = []

    def mk(kind, C, sz, lr, **kw):
        return make_spec(cfg, V, kind, sz[0], sz[1], D_of[(C, sz)], lr, C=C, **kw)

    def rec_of(spec):
        """A finished record for spec, or for the identical batch-study run (same fields, kind batchchk)."""
        for s in (spec, dataclasses.replace(spec, kind="batchchk")):
            rr = record(OUT, s.run_id)
            if rr and rr["status"] in ("done", "diverged"):
                return rr
        return None

    def run(specs):
        todo = [s for s in specs if rec_of(s) is None]
        todo.sort(key=lambda s: -s.D_used * fpt(s.L, s.d, ctx, V))
        print(f"submitting {len(todo)} runs ({sum(s.D_used * fpt(s.L, s.d, ctx, V) for s in todo):.2e} FLOPs)",
              flush=True)
        if todo:
            run_queue(todo, workers=k, threads=t, out=OUT)

    def lrsel(spec):
        rr = rec_of(spec)
        return rr["val_loss_lrsel"] if rr and rr["status"] == "done" else math.inf

    # ---- 1. sweep ----
    sweep_cells = []
    for sz in sizes:
        bs = sorted(C for C in cfg.grid.budgets_core if (C, sz) in D_of)[:1 if sz == sizes[-1] else 2]
        sweep_cells += [(C, sz) for C in bs]
    ladders = {cell: list(LADDERS[cell[1]]) for cell in sweep_cells}
    for ext in range(MAX_EXTEND + 1):
        run([mk("sweep", C, sz, lr) for (C, sz) in sweep_cells for lr in ladders[(C, sz)]])
        edge = False
        for cell in sweep_cells:
            lrs = sorted(ladders[cell])
            sc = [lrsel(mk("sweep", *cell, lr)) for lr in lrs]
            i = int(np.argmin(sc))
            if i == 0:
                ladders[cell].append(lrs[0] / r); edge = True
            elif i == len(lrs) - 1:
                ladders[cell].append(lrs[-1] * r); edge = True
        if not edge:
            break
        log.append(f"ladder extended (round {ext + 1})")

    sweep = []
    for cell in sweep_cells:
        lrs = sorted(ladders[cell])
        sc = np.array([lrsel(mk("sweep", *cell, lr)) for lr in lrs])
        fin = [rec_of(mk("sweep", *cell, lr)) for lr in lrs]
        i = int(np.argmin(sc))
        interior = 0 < i < len(lrs) - 1
        lr_star, loss_star = lrs[i], float(sc[i])
        if interior and np.all(np.isfinite(sc[i - 1:i + 2])):
            x = np.log(lrs[i - 1:i + 2]); c2, c1, c0 = np.polyfit(x, sc[i - 1:i + 2], 2)
            if c2 > 0:
                xv = -c1 / (2 * c2)
                lr_star, loss_star = float(np.exp(xv)), float(c2 * xv ** 2 + c1 * xv + c0)
        sweep.append({"C": cell[0], "size": cell[1], "N": Nn[cell[1]], "D": D_of[cell], "lrs": lrs,
                      "lrsel": sc.tolist(), "fit_slice": [f["val_loss_final"] if f else None for f in fin],
                      "best_grid_lr": lrs[i], "interior": interior, "lr_star": lr_star, "loss_star": loss_star})

    # ---- 2. LR model ----
    use = [s for s in sweep if s["interior"]]
    X = np.column_stack([np.ones(len(use)), np.log([s["N"] for s in use]), np.log([s["D"] for s in use])])
    y = np.log([s["lr_star"] for s in use])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    rms = float(np.sqrt(np.mean((y - pred) ** 2)))
    lr_model = {"c0": float(coef[0]), "c1": float(coef[1]), "c2": float(coef[2]), "r2": r2,
                "rms_log": rms, "n_cells": len(use)}
    lr_fn = lambda N, D: float(np.exp(coef[0] + coef[1] * np.log(N) + coef[2] * np.log(D)))  # noqa: E731
    lr_cell = lambda C, sz: lr_fn(Nn[sz], D_of[(C, sz)])  # noqa: E731
    if len(use) < len(sweep):
        log.append(f"{len(sweep) - len(use)} swept cells had an edge optimum after {MAX_EXTEND} extensions; "
                   "excluded from the LR model")

    # ---- 3. verification, seeds, beta2 ----
    vC, vsz = VERIFY_CELL
    verify = {f: mk("sweep", vC, vsz, lr_cell(vC, vsz) * f) for f in (0.5, 1.0, 2.0)}
    seeds = [mk("seed", C, tuple(sz), lr_cell(C, tuple(sz)), seed_init=cfg.seeds.base + i,
                seed_data=cfg.seeds.base + i)
             for C, sz in cfg.seeds.noise_cells for i in range(1, cfg.seeds.extra_seeds + 2)]
    beta = [(mk("sweep", C, sz, lr_cell(C, sz)), mk("sweep", C, sz, lr_cell(C, sz), beta2=0.95))
            for C, sz in BETA2_CELLS]
    run(list(verify.values()) + seeds + [s for pair in beta for s in pair])

    noise_rows = []
    for C, sz in cfg.seeds.noise_cells:
        vals = [record(OUT, s.run_id)["val_loss_final"] for s in seeds if (s.C, (s.L, s.d)) == (C, tuple(sz))]
        noise_rows.append({"C": C, "size": list(sz), "losses": vals, "mean": float(np.mean(vals)),
                           "rel_sd": float(np.std(np.log(vals), ddof=1))})
    df = sum(len(n["losses"]) - 1 for n in noise_rows)
    pooled = math.sqrt(sum(n["rel_sd"] ** 2 * (len(n["losses"]) - 1) for n in noise_rows) / df)
    upper = pooled * math.sqrt(df / chi2.ppf(0.025, df))
    more_than_noise = lambda a_, b_: abs(a_ - b_) > 2 * pooled * min(a_, b_)  # noqa: E731

    v_loss = {f: lrsel(s) for f, s in verify.items()}
    v_ok = not any(v_loss[f] < v_loss[1.0] and more_than_noise(v_loss[f], v_loss[1.0]) for f in (0.5, 2.0))
    if not v_ok:
        log.append("verification: an off-model LR beat the model LR by more than noise at the unswept cell")
    b2 = [{"cell": [C, list(sz)], "0.99": lrsel(a_), "0.95": lrsel(b_)} for (C, sz), (a_, b_) in zip(BETA2_CELLS, beta)]
    keep_099 = not all(x["0.95"] < x["0.99"] and more_than_noise(x["0.95"], x["0.99"]) for x in b2)

    # ---- 4. bracketing from the swept cells (best interpolated loss per size) ----
    brk = {}
    for C in (3e12, 1e13):
        pts = [(s["N"], s["loss_star"]) for s in sweep if s["C"] == C]
        if len(pts) >= 3:
            N, L = zip(*sorted(pts))
            n_opt, ok = isoflop_vertex(N, L)
            brk[f"{C:.0e}"] = {"N": list(N), "L": list(L), "N_opt": n_opt, "interior": ok}
    extrap = {}
    if all(b["interior"] for b in brk.values()) and len(brk) == 2:
        a_ = math.log(brk["1e+13"]["N_opt"] / brk["3e+12"]["N_opt"]) / math.log(1e13 / 3e12)
        extrap["a_two_point"] = a_
        for C in (3e13, 1e14):
            n_hat = brk["1e+13"]["N_opt"] * (C / 1e13) ** a_
            Ns = sorted(Nn[sz] for sz in sizes if (C, sz) in D_of)
            extrap[f"{C:.0e}"] = {"N_opt_pred": n_hat, "tested": Ns, "one_size_inside": Ns[1] <= n_hat <= Ns[-2]}

    table = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": 2,
             "tokens_per_step": cfg.batch.tps_min, "lr_model": lr_model, "beta2": 0.99 if keep_099 else 0.95,
             "lr": {f"{sz[0]}x{sz[1]}": lr_fn(Nn[sz], 1e7) for sz in sizes},   # display only (at D = 1e7)
             "sweep": sweep, "verify": {str(f): v for f, v in v_loss.items()}, "verify_ok": v_ok,
             "noise": {"pooled_rel_sd": pooled, "upper95": upper, "df": df, "cells": noise_rows,
                       "R5_pass": upper <= 0.01},
             "beta2_check": b2, "bracketing": brk, "extrapolation": extrap, "log": log}
    (ROOT / "docs" / "pilot").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "pilot" / "lr_table.json").write_text(json.dumps(table, indent=2, default=float), encoding="utf-8")

    f4 = lambda z: f"{z:.4f}" if z is not None and math.isfinite(z) else "-"  # noqa: E731
    md = ["# Pilot report (v2: fixed 1024 tokens/step)", "",
          f"Generated {table['recorded_utc']} by scripts/pilot_v2.py. v1 (batch rule S11) is in "
          "docs/PILOT_REPORT_v1.md; why it was replaced is in CHANGELOG.md and docs/BATCH_STUDY.md.",
          "Pilot runs are not used in the main fits.", "", "## LR sweep (loss on the LR-selection slice)", "",
          "| budget | size | LRs | losses | best | interior | LR* (parabola) |", "|---|---|---|---|---|---|---|"]
    for s in sweep:
        md.append(f"| {s['C']:.0e} | {tuple(s['size'])} | {', '.join(f'{x:.2e}' for x in s['lrs'])} | "
                  f"{', '.join(f4(x) for x in s['lrsel'])} | {s['best_grid_lr']:.2e} | {s['interior']} | {s['lr_star']:.2e} |")
    md += ["", f"LR model: log LR* = {coef[0]:.3f} {coef[1]:+.3f} log N {coef[2]:+.3f} log D "
           f"(R^2 = {r2:.3f}, rms {rms:.3f} in log LR, {len(use)} cells).",
           f"Verification at {vC:.0e} {vsz}: model LR {lr_cell(vC, vsz):.2e}; losses x0.5 {f4(v_loss[0.5])}, "
           f"x1 {f4(v_loss[1.0])}, x2 {f4(v_loss[2.0])} -> {'model LR not beaten beyond noise' if v_ok else 'FAILED'}.",
           "", "## beta2 (at the model LR)", ""] + \
        [f"- {x['cell'][0]:.0e} {tuple(x['cell'][1])}: 0.99 -> {f4(x['0.99'])}, 0.95 -> {f4(x['0.95'])}" for x in b2] + \
        [f"- Keep beta2 = {table['beta2']}", "", "## Seed noise (rule R5; fresh seeds, model LR)", "",
         "| cell | val losses (fit slice) | rel. sd |", "|---|---|---|"] + \
        [f"| {n['C']:.0e} {tuple(n['size'])} | {', '.join(f4(z) for z in n['losses'])} | {n['rel_sd']:.3%} |"
         for n in noise_rows] + \
        ["", f"Pooled relative sd {pooled:.3%} on {df} df; chi-square 95% upper bound {upper:.3%}. "
         f"R5 (upper bound <= 1%): **{'PASS' if upper <= 0.01 else 'FAIL'}**.", "",
         "## Bracketing (rule R6), from the swept cells' interpolated best losses", ""] + \
        [f"- {C}: sizes N = {', '.join(f'{n:.3g}' for n in b['N'])}; losses {', '.join(f4(l) for l in b['L'])}; "
         f"vertex {b['N_opt']:.3g}, interior {b['interior']}" for C, b in brk.items()] + \
        [f"- extrapolated {C}: N_opt {v['N_opt_pred']:.3g}; at least one tested size on each side: {v['one_size_inside']}"
         for C, v in extrap.items() if isinstance(v, dict)] + \
        ([f"- two-point a (indicative only): {extrap['a_two_point']:.3f}"] if "a_two_point" in extrap else []) + \
        ["", "## Log", ""] + [f"- {x}" for x in (log or ["(no deviations)"])]
    (ROOT / "docs" / "PILOT_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
