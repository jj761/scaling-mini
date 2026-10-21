"""C4 throughput probe: sustained forward+backward+AdamW step time per model size and thread layout.

Training correctness is not needed here: batches are random tokens. Writes docs/calib/{host}_probe.json
and prints a rough projection of core-grid hours. The full layout study (k processes x t threads) is C11.

    python scripts/probe.py                    # all sizes, 1 thread and all physical cores, 40 s each
    python scripts/probe.py --seconds 60 --sizes 0 3 6
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scalemini.config import load_config  # noqa: E402
from scalemini.flops import fpt  # noqa: E402
from scalemini.grid import cells  # noqa: E402
from scalemini.model import GPT, param_groups  # noqa: E402
from scalemini.schedule import tokens_per_step  # noqa: E402
from scalemini.hostinfo import cpu_model, physical_cores  # noqa: E402

WARMUP_STEPS = 10


def time_size(L, d, tps, threads, seconds, cfg, V):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    ctx = cfg.context
    m = GPT(V, ctx, L, d, cfg.model.head_dim, cfg.model.mlp_ratio, cfg.model.init_std)
    opt = torch.optim.AdamW(param_groups(m, cfg.optimizer.weight_decay), lr=1e-3,
                            betas=cfg.optimizer.betas)
    B = tps // ctx
    x = torch.randint(0, V, (B, ctx))
    y = torch.randint(0, V, (B, ctx))
    times, t_end = [], None
    step = 0
    while True:
        t0 = time.perf_counter()
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.optimizer.grad_clip)
        opt.step()
        dt = time.perf_counter() - t0
        step += 1
        if step == WARMUP_STEPS:
            t_end = time.perf_counter() + seconds
        elif step > WARMUP_STEPS:
            times.append(dt)
            if time.perf_counter() >= t_end and len(times) >= 5:
                break
    s_step = statistics.median(times)
    tok_s = tps / s_step
    return {
        "L": L, "d": d, "tps": tps, "threads": threads, "steps_timed": len(times),
        "s_per_step_median": s_step, "s_per_step_mean": statistics.fmean(times),
        "tokens_per_s": tok_s, "gflops_effective": tok_s * fpt(L, d, ctx, V) / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--sizes", type=int, nargs="*", help="indices into config model.sizes")
    ap.add_argument("--threads", type=int, nargs="*", help="default: 1 and all physical cores")
    ap.add_argument("--vocab", type=int, default=27)
    ap.add_argument("--worker", action="store_true",
                    help="time one size at one thread count; print one JSON line (used by calibrate.py)")
    a = ap.parse_args()

    cfg = load_config()
    V = a.vocab
    phys = physical_cores() or torch.get_num_threads()
    thread_list = a.threads or sorted({1, phys})
    sizes = [cfg.model.sizes[i] for i in a.sizes] if a.sizes is not None else list(cfg.model.sizes)
    grid = cells(cfg, V)

    def typical_tps(L, d):
        Ds = sorted(c["D"] for c in grid if (c["L"], c["d"]) == (L, d))
        return tokens_per_step(Ds[len(Ds) // 2], cfg.batch.tps_min, cfg.batch.tps_max, cfg.batch.tps_divisor)

    if a.worker:
        (L, d), t = sizes[0], thread_list[0]
        print(json.dumps(time_size(L, d, typical_tps(L, d), t, a.seconds, cfg, V)))
        return

    results = []
    for L, d in sizes:
        tps = typical_tps(L, d)
        for t in thread_list:
            r = time_size(L, d, tps, t, a.seconds, cfg, V)
            results.append(r)
            print(f"({L},{d}) tps={tps:5d} threads={t:2d}: {r['s_per_step_median']*1e3:8.1f} ms/step "
                  f"{r['tokens_per_s']:9.0f} tok/s {r['gflops_effective']:6.2f} GFLOP/s", flush=True)

    # Projection over core-grid cells of the measured sizes (training only, no eval/ckpt overhead).
    proj = {}
    for t in thread_list:
        rate = {(r["L"], r["d"]): r["tokens_per_s"] for r in results if r["threads"] == t}
        covered = [c for c in grid if (c["L"], c["d"]) in rate]
        hours = sum(c["D"] / rate[(c["L"], c["d"])] for c in covered) / 3600
        proj[f"threads_{t}"] = {"cells": len(covered), "of": len(grid),
                                "serial_hours_one_process": hours}
    if 1 in thread_list:
        h1 = proj["threads_1"]["serial_hours_one_process"]
        proj["ideal_parallel_1thread_procs"] = {
            "processes": phys, "hours": h1 / phys,
            "note": "[Guessing] assumes perfect scaling over physical cores; measured in C11"}

    out = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "cpu_model": cpu_model(), "physical_cores": phys,
        "torch": torch.__version__, "seconds_per_config": a.seconds,
        "results": results, "projection_core_grid": proj,
    }
    path = ROOT / "docs" / "calib" / f"{platform.node()}_probe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(proj, indent=2))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
