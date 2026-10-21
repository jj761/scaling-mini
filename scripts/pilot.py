"""C12-C13 pilot: LR sweep, LR fit, beta2 check, LR verification, budget drift, bracketing, seed noise,
batch check. Resumable: each phase submits its runs to the runner, which skips finished ones.

    python scripts/pilot.py [--workers K --threads T]     (defaults from the calibration file)

Writes docs/pilot/lr_table.json and docs/PILOT_REPORT.md. Pilot runs are never used in the main fits;
the seed runs only estimate noise (IMPLEMENTATION_PLAN C12-C13).
"""
from __future__ import annotations

import argparse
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
PILOT = ROOT / "docs" / "pilot"
MAX_EXTEND = 3


def cost(s) -> float:
    """Sort key only (LPT order): approximate run FLOPs."""
    return s.D_used * fpt(s.L, s.d, 128, 27)


def run(specs, k, t):
    specs = sorted(specs, key=cost, reverse=True)             # LPT order
    print(f"submitting {len(specs)} runs ({sum(map(cost, specs)):.2e} FLOPs)", flush=True)
    return run_queue(specs, workers=k, threads=t, out=OUT)


def score(spec) -> float:
    rec = record(OUT, spec.run_id)
    if rec is None or rec["status"] != "done":
        return math.inf
    return rec["val_loss_lrsel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    cal = ROOT / "docs" / "calib" / f"{platform.node()}_calibration.json"
    chosen = json.loads(cal.read_text())["chosen"] if cal.exists() else {"k": 1, "t": 1}
    k, t = a.workers or chosen["k"], a.threads or chosen["t"]
    cfg = load_config()
    V, ctx = load_meta()["vocab_size"], cfg.context
    sizes = [tuple(s) for s in cfg.model.sizes]
    D_of = {(c["C"], (c["L"], c["d"])): c["D"] for c in cells(cfg, V)}
    r, g = cfg.lr_sweep.ladder_ratio, cfg.lr_sweep.guess_lr
    sweep_cells = [(3e12, sizes[i]) for i in range(4)] + [(1e13, sizes[4])]
    mk = lambda kind, C, sz, lr, **kw: make_spec(cfg, V, kind, sz[0], sz[1], D_of[(C, sz)], lr, C=C, **kw)  # noqa: E731
    log = []

    # ---- phase A: LR ladder (+ early noise probe), extended until the best LR is interior ----
    ladders = {sz: [g / r, g, g * r] for _, sz in sweep_cells}
    probe = [mk("probe", 3e12, sizes[2], g, seed_init=cfg.seeds.base + i, seed_data=cfg.seeds.base + i)
             for i in (1, 2, 3)]
    for ext in range(MAX_EXTEND + 1):
        specs = [mk("sweep", C, sz, lr) for C, sz in sweep_cells for lr in ladders[sz]]
        run(specs + (probe if ext == 0 else []), k, t)
        edge = False
        for C, sz in sweep_cells:
            lrs = sorted(ladders[sz])
            sc = [score(mk("sweep", C, sz, lr)) for lr in lrs]
            i = int(np.argmin(sc))
            if i == 0:
                ladders[sz].append(lrs[0] / r); edge = True
            elif i == len(lrs) - 1:
                ladders[sz].append(lrs[-1] * r); edge = True
        if not edge:
            break
        log.append(f"ladder extended (round {ext + 1})")
    best = {}
    for C, sz in sweep_cells:
        lrs = sorted(ladders[sz])
        sc = [score(mk("sweep", C, sz, lr)) for lr in lrs]
        i = int(np.argmin(sc))
        best[sz] = {"lr": lrs[i], "interior": 0 < i < len(lrs) - 1, "ladder": lrs, "scores": sc, "C": C}

    # ---- LR*(N) power-law fit over the swept sizes -> predicted LR for sizes 6, 7 ----
    Nn = {sz: n_params(*sz, ctx, V)["N_nonemb"] for sz in sizes}
    x = np.log([Nn[sz] for sz in best]); y = np.log([best[sz]["lr"] for sz in best])
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (icpt + slope * x)
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else float("nan")
    lr_pred = {sz: float(np.exp(icpt + slope * np.log(Nn[sz]))) for sz in sizes[5:]}

    def lr_of(sz):
        return best[sz]["lr"] if sz in best else lr_pred[sz]

    # ---- phase B: beta2, verification, drift, bracketing, seeds, batch check ----
    s2, s4, s3, s6 = sizes[1], sizes[3], sizes[2], sizes[5]
    beta2 = [mk("sweep", 3e12, sz, lr_of(sz), beta2=0.95) for sz in (s2, s4)]
    verify = [mk("sweep", 1e13, s6, lr_pred[s6] * f) for f in (1 / r, r)]
    drift = [mk("sweep", 1e13, s3, best[s3]["lr"] * f) for f in (1 / r, r)]
    bracket = [mk("bracket", 1e13, sz, lr_of(sz)) for sz in sizes if (1e13, sz) in D_of]
    seeds = [mk("seed", C, tuple(sz), lr_of(tuple(sz)), seed_init=cfg.seeds.base + i,
                seed_data=cfg.seeds.base + i)
             for C, sz in cfg.seeds.noise_cells for i in range(1, cfg.seeds.extra_seeds + 2)]
    b4 = next(b for b in bracket if (b.L, b.d) == s4)
    batch = [mk("batchchk", 1e13, s4, lr_of(s4), tps=b4.tps // 2),
             mk("batchchk", 1e13, s4, lr_of(s4), tps=b4.tps * 2)]
    run(beta2 + verify + drift + bracket + seeds + batch, k, t)

    # ---- analysis ----
    noise_rows = []
    for C, sz in cfg.seeds.noise_cells:
        sz = tuple(sz)
        vals = [record(OUT, s.run_id)["val_loss_final"] for s in seeds if (s.C, (s.L, s.d)) == (C, sz)]
        noise_rows.append({"C": C, "size": sz, "losses": vals, "mean": float(np.mean(vals)),
                           "rel_sd": float(np.std(np.log(vals), ddof=1))})
    df = sum(len(rw["losses"]) - 1 for rw in noise_rows)
    pooled = math.sqrt(sum(rw["rel_sd"] ** 2 * (len(rw["losses"]) - 1) for rw in noise_rows) / df)
    upper = pooled * math.sqrt(df / chi2.ppf(0.025, df))
    probe_losses = [record(OUT, s.run_id)["val_loss_final"] for s in probe]
    sig = lambda a_, b_: abs(a_ - b_) > 2 * pooled * min(a_, b_)  # noqa: E731  "more than noise"

    b2 = []
    for s, sz in zip(beta2, (s2, s4)):
        ref, alt = score(mk("sweep", 3e12, sz, lr_of(sz))), score(s)
        b2.append({"size": sz, "beta2_0.99": ref, "beta2_0.95": alt, "0.95_better": alt < ref and sig(alt, ref)})
    keep_099 = not all(x_["0.95_better"] for x_ in b2)

    mid6 = score(next(b for b in bracket if (b.L, b.d) == s6))
    v = {f"x{f:g}": score(sp) for f, sp in zip((1 / r, r), verify)}
    factor = 1.0
    for f, sp in zip((1 / r, r), verify):
        if score(sp) < mid6 and sig(score(sp), mid6):
            factor = f
    if factor != 1.0:
        log.append(f"size-6 verification: x{factor:g} beat predicted LR by more than noise; applied to 6 and 7")
    lr_final = {sz: lr_of(sz) * (factor if sz in lr_pred else 1.0) for sz in sizes}

    mid3 = score(next(b for b in bracket if (b.L, b.d) == s3))
    drift_res = {f"x{f:g}": score(sp) for f, sp in zip((1 / r, r), drift)}
    drift_moved = any(val < mid3 and sig(val, mid3) for val in drift_res.values())

    def vertex(C, recs):
        N = [n_params(rc["L"], rc["d"], ctx, V)["N_nonemb"] for rc in recs]
        Ls = [rc["val_loss_final"] for rc in recs]
        n_opt, ok = isoflop_vertex(N, Ls)
        return {"C": C, "N": N, "L": Ls, "N_opt": n_opt, "interior": ok}
    rec3 = [record(OUT, mk("sweep", 3e12, sz, best[sz]["lr"]).run_id) for _, sz in sweep_cells[:4]]
    rec13 = [record(OUT, b.run_id) for b in bracket]
    v3, v13 = vertex(3e12, rec3), vertex(1e13, rec13)
    extrap = {}
    if v3["interior"] and v13["interior"]:
        a_ = math.log(v13["N_opt"] / v3["N_opt"]) / math.log(1e13 / 3e12)
        for C in (3e13, 1e14):
            n_hat = v13["N_opt"] * (C / 1e13) ** a_
            Ns = sorted(n_params(*sz, ctx, V)["N_nonemb"] for sz in sizes if (C, sz) in D_of)
            extrap[f"{C:.0e}"] = {"N_opt_pred": n_hat, "tested": Ns,
                                  "one_size_inside": Ns[1] <= n_hat <= Ns[-2]}
        extrap["a_two_point"] = a_

    batch_res = {"tps_base": b4.tps, "base": score(b4),
                 **{f"tps_{s.tps}": score(s) for s in batch}}
    batch_effect = max(abs(batch_res[f"tps_{s.tps}"] - batch_res["base"]) for s in batch)

    table = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "lr": {f"{sz[0]}x{sz[1]}": lr_final[sz] for sz in sizes},
             "beta2": 0.99 if keep_099 else 0.95,
             "lr_fit": {"slope": float(slope), "intercept": float(icpt), "r2": float(r2)},
             "noise": {"pooled_rel_sd": pooled, "upper95": upper, "df": df, "cells": noise_rows,
                       "R5_pass": upper <= 0.01, "probe_losses": probe_losses},
             "bracketing": {"3e12": v3, "1e13": v13, "extrapolation": extrap},
             "drift_moved": drift_moved, "batch": batch_res, "log": log}
    PILOT.mkdir(parents=True, exist_ok=True)
    (PILOT / "lr_table.json").write_text(json.dumps(table, indent=2, default=float), encoding="utf-8")

    f3 = lambda z: f"{z:.4f}"  # noqa: E731
    md = ["# Pilot report", "", f"Generated {table['recorded_utc']} by scripts/pilot.py from results/runs.",
          "Pilot runs are not used in the main fits.", "", "## Learning rates", "",
          "| size | budget | ladder | val loss (LR-selection slice) | best | interior |", "|---|---|---|---|---|---|"]
    for sz, b in best.items():
        md.append(f"| {sz} | {b['C']:.0e} | {', '.join(f'{lr:.2e}' for lr in b['ladder'])} | "
                  f"{', '.join(f3(s) for s in b['scores'])} | {b['lr']:.2e} | {b['interior']} |")
    md += ["", f"LR*(N) fit: log LR = {icpt:.3f} + {slope:.3f} log N (R^2 = {r2:.3f}); predicted "
           + ", ".join(f"{sz}: {lr:.2e}" for sz, lr in lr_pred.items()),
           f"Size-6 verification at 1e13: predicted {f3(mid6)}, " + ", ".join(f"{k_} {f3(v_)}" for k_, v_ in v.items())
           + f" -> factor {factor:g}.",
           f"Final LR table: " + ", ".join(f"{sz}: {lr:.2e}" for sz, lr in lr_final.items()), "",
           "## beta2", ""] + [f"- {x_['size']}: 0.99 -> {f3(x_['beta2_0.99'])}, 0.95 -> {f3(x_['beta2_0.95'])}"
                               for x_ in b2] + [f"- Keep beta2 = {table['beta2']}", "",
           "## Seed noise (rule R5)", "",
           "| cell | val losses | rel. sd |", "|---|---|---|"]
    md += [f"| {rw['C']:.0e} {rw['size']} | {', '.join(f3(z) for z in rw['losses'])} | {rw['rel_sd']:.4%} |"
           for rw in noise_rows]
    md += ["", f"Pooled relative sd {pooled:.4%} on {df} df; chi-square 95% upper bound {upper:.4%}. "
           f"R5 (upper bound <= 1%): **{'PASS' if upper <= 0.01 else 'FAIL - stop and ask'}**.",
           f"Early probe (guess LR, 3e12/(3,64)): {', '.join(f3(z) for z in probe_losses)}.", "",
           "## Bracketing (rule R6)", "",
           f"- 3e12 (sweep best LRs, 4 sizes): N_opt {v3['N_opt']:.3g}, interior {v3['interior']}",
           f"- 1e13 (bracket runs, {len(rec13)} sizes): N_opt {v13['N_opt']:.3g}, interior {v13['interior']}"]
    for kk, vv in extrap.items():
        if isinstance(vv, dict):
            md.append(f"- extrapolated {kk}: N_opt {vv['N_opt_pred']:.3g}, at least one size inside: {vv['one_size_inside']}")
    if "a_two_point" in extrap:
        md.append(f"- two-point a (3e12 -> 1e13), indicative only: {extrap['a_two_point']:.3f}")
    md += ["", "## LR drift with budget (size 3, 3e12 optimum applied at 1e13)", "",
           f"middle {f3(mid3)}, " + ", ".join(f"{k_} {f3(v_)}" for k_, v_ in drift_res.items())
           + f" -> optimum moved: {drift_moved}", "", "## Batch-size check (1e13, (4,80))", "",
           ", ".join(f"{k_}: {f3(v_) if isinstance(v_, float) else v_}" for k_, v_ in batch_res.items())
           + f"; largest effect {batch_effect:.4f} nats vs 2 sd noise {2 * pooled * batch_res['base']:.4f}.",
           "", "## Log", ""] + [f"- {x_}" for x_ in log or ["(no deviations)"]]
    (ROOT / "docs" / "PILOT_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
