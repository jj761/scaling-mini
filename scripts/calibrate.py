"""C11 calibration: aggregate throughput of k concurrent processes x t threads, for sizes 1, 4, 7,
then the layout that minimises the projected makespan of the core grid (LPT schedule).

Each measurement launches k copies of `probe.py --worker` at once; aggregate tokens/s = sum over copies.
A final re-time of size 4 at the chosen layout checks for thermal throttling (> 15% drop -> use the
throttled rate). Writes docs/calib/{host}_calibration.json and docs/CALIBRATION.md.

    python scripts/calibrate.py [--seconds 60] [--layouts 1x10 2x5 5x2 10x1]
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.config import load_config  # noqa: E402
from scalemini.flops import fpt, n_params  # noqa: E402
from scalemini.grid import cells  # noqa: E402
from scalemini.hostinfo import cpu_model, physical_cores  # noqa: E402

PROBE = ROOT / "scripts" / "probe.py"
SIZES_IDX = (0, 3, 6)
EVAL_OVERHEAD = 1.10        # eval + checkpoint share; replaced by measured values once runs exist


def measure(k: int, t: int, size_idx: int, seconds: float) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t))
    procs = [subprocess.Popen([sys.executable, str(PROBE), "--worker", "--sizes", str(size_idx),
                               "--threads", str(t), "--seconds", str(seconds)],
                              env=env, stdout=subprocess.PIPE, text=True, cwd=ROOT) for _ in range(k)]
    outs = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    per = [o["tokens_per_s"] for o in outs]
    return {"k": k, "t": t, "size_idx": size_idx, "per_process_tok_s": per, "aggregate_tok_s": sum(per)}


def makespan(jobs: list[float], k: int) -> float:
    """LPT: longest job first onto the least-loaded of k workers."""
    loads = [0.0] * k
    heapq.heapify(loads)
    for j in sorted(jobs, reverse=True):
        heapq.heappush(loads, heapq.heappop(loads) + j)
    return max(loads)


def interp_rate(rates: dict, fpt_size: float, fpt_known: dict) -> float:
    """Per-process tokens/s for a size, interpolated in log(fpt) between measured sizes."""
    import numpy as np
    xs = sorted(fpt_known)
    lx = np.log([fpt_known[s] for s in xs])
    ly = np.log([rates[s] for s in xs])
    return float(np.exp(np.interp(np.log(fpt_size), lx, ly)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--layouts", nargs="*", default=None, help="kxt, e.g. 10x1")
    a = ap.parse_args()
    cfg = load_config()
    V, ctx = 27, cfg.context
    phys = physical_cores() or os.cpu_count()
    layouts = [tuple(map(int, s.split("x"))) for s in a.layouts] if a.layouts else \
        sorted({(1, phys), (2, max(1, phys // 2)), (max(1, phys // 2), 2), (phys, 1), (os.cpu_count(), 1)})

    meas = []
    first_size4 = None
    for k, t in layouts:
        for si in SIZES_IDX:
            m = measure(k, t, si, a.seconds)
            meas.append(m)
            L, d = cfg.model.sizes[si]
            print(f"{k:2d} proc x {t:2d} thr  ({L},{d}): aggregate {m['aggregate_tok_s']:9.0f} tok/s "
                  f"(per proc {min(m['per_process_tok_s']):.0f}-{max(m['per_process_tok_s']):.0f})", flush=True)
            if first_size4 is None and si == 3:
                first_size4 = m

    grid = cells(cfg, V)
    fpt_known = {si: fpt(*cfg.model.sizes[si], ctx, V) for si in SIZES_IDX}
    proj = []
    for k, t in layouts:
        # each concurrent process gets the per-process rate measured with k copies running
        rates = {m["size_idx"]: min(m["per_process_tok_s"]) for m in meas if (m["k"], m["t"]) == (k, t)}
        jobs = [c["D"] / interp_rate(rates, fpt(c["L"], c["d"], ctx, V), fpt_known) * EVAL_OVERHEAD
                for c in grid]
        proj.append({"k": k, "t": t, "core_grid_makespan_h": makespan(jobs, k) / 3600,
                     "core_grid_cpu_h": sum(jobs) / 3600, "longest_job_h": max(jobs) / 3600})
    best = min(proj, key=lambda r: r["core_grid_makespan_h"])

    recheck = measure(best["k"], best["t"], 3, a.seconds)
    ref = next(m for m in meas if (m["k"], m["t"], m["size_idx"]) == (best["k"], best["t"], 3))
    drop = 1 - recheck["aggregate_tok_s"] / ref["aggregate_tok_s"]

    out = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "host": platform.node(), "cpu_model": cpu_model(), "physical_cores": phys,
           "logical_cores": os.cpu_count(), "seconds_per_measurement": a.seconds,
           "measurements": meas, "projection": proj, "chosen": best,
           "throttle_recheck": {"first": ref["aggregate_tok_s"], "again": recheck["aggregate_tok_s"],
                                "drop_frac": drop, "use_throttled": drop > 0.15},
           "eval_overhead_assumed": EVAL_OVERHEAD}
    calib_dir = ROOT / "docs" / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    (calib_dir / f"{platform.node()}_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [f"# Calibration ({platform.node()}, {cpu_model()})", "",
          f"Recorded {out['recorded_utc']}, {a.seconds:.0f} s per measurement, random-token batches.", "",
          "| processes x threads | core grid makespan (h) | CPU-hours | longest job (h) |",
          "|---|---|---|---|"]
    md += [f"| {r['k']} x {r['t']} | {r['core_grid_makespan_h']:.2f} | {r['core_grid_cpu_h']:.2f} | "
           f"{r['longest_job_h']:.2f} |" for r in proj]
    md += ["", f"**Chosen layout: {best['k']} processes x {best['t']} threads** (shortest makespan).", "",
           f"Throttle re-check (size 4, chosen layout): {drop:+.1%} change "
           f"({'use throttled rate' if drop > 0.15 else 'within 15%, ignored'}).", "",
           f"Eval/checkpoint overhead assumed {EVAL_OVERHEAD:.2f}x until measured from real runs.",
           f"Compute allowance: {cfg.compute.allowance_hours_per_machine} h. "
           f"Cut rule (IMPLEMENTATION_PLAN F): full plan if pilot + core + slices <= 0.6 x allowance."]
    (ROOT / "docs" / "CALIBRATION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
