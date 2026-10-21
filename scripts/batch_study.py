"""Pilot v2, stage 1: batch-size x learning-rate study (CHANGELOG 2026-10-22).

The v1 pilot showed loss depends strongly on tokens-per-step at fixed D (S11 ties batch to D). This
study picks one fixed tokens-per-step for all runs: the largest batch whose best-LR loss is within
one seed-noise sd of the best batch's loss at every study cell (largest = fastest on CPU while still
in the batch-insensitive regime). If the smallest batch tested is still clearly best, it adds the
next smaller batch and repeats.

    python scripts/batch_study.py [--workers K --threads T]
Writes docs/pilot/batch_study.json and docs/BATCH_STUDY.md.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.config import load_config  # noqa: E402
from scalemini.data import load_meta  # noqa: E402
from scalemini.flops import fpt  # noqa: E402
from scalemini.grid import cells, make_spec  # noqa: E402
from scalemini.runner import record, run_queue  # noqa: E402

OUT = ROOT / "results"
# (budget, size, LR ladder): ladders centred on the v1 pilot's best LRs for nearby cells
STUDY = [(3e12, (2, 32), (6e-3, 1.2e-2, 2.4e-2)),
         (1e13, (4, 80), (3e-3, 6e-3, 1.2e-2)),
         (3e13, (4, 112), (3e-3, 6e-3, 1.2e-2))]
TPS = [1024, 2048, 4096]
NOISE_REL = 0.0086          # v1 pilot pooled relative seed sd (docs/PILOT_REPORT.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    cal = json.loads((ROOT / "docs" / "calib" / f"{platform.node()}_calibration.json").read_text())["chosen"]
    k, t = a.workers or cal["k"], a.threads or cal["t"]
    cfg = load_config()
    V = load_meta()["vocab_size"]
    D_of = {(c["C"], (c["L"], c["d"])): c["D"] for c in cells(cfg, V)}
    tps_list = list(TPS)

    def spec(C, sz, lr, tps):
        return make_spec(cfg, V, "batchchk", sz[0], sz[1], D_of[(C, sz)], lr, C=C, tps=tps)

    def loss(s):
        r = record(OUT, s.run_id)
        return r["val_loss_lrsel"] if r and r["status"] == "done" else math.inf

    while True:
        specs = [spec(C, sz, lr, tps) for C, sz, lrs in STUDY for lr in lrs for tps in tps_list]
        specs.sort(key=lambda s: -s.D_used * fpt(s.L, s.d, 128, V))
        run_queue(specs, workers=k, threads=t, out=OUT)
        table = {}
        for C, sz, lrs in STUDY:
            for tps in tps_list:
                ls = [loss(spec(C, sz, lr, tps)) for lr in lrs]
                i = int(np.argmin(ls))
                table[(C, sz, tps)] = {"losses": ls, "best_lr": lrs[i], "best": ls[i],
                                       "lr_interior": 0 < i < len(lrs) - 1}
        smallest = min(tps_list)
        need_smaller = any(
            table[(C, sz, smallest)]["best"] < min(table[(C, sz, x)]["best"] for x in tps_list if x != smallest)
            - NOISE_REL * table[(C, sz, smallest)]["best"]
            for C, sz, _ in STUDY)
        if need_smaller and smallest > 256:
            tps_list.insert(0, smallest // 2)
            continue
        break

    ok = []
    for tps in tps_list:
        within = all(table[(C, sz, tps)]["best"] <= min(table[(C, sz, x)]["best"] for x in tps_list)
                     * (1 + NOISE_REL) for C, sz, _ in STUDY)
        if within:
            ok.append(tps)
    # worst-case relative shortfall of each batch against the best batch, across cells
    regret = {tps: max(table[(C, sz, tps)]["best"] / min(table[(C, sz, x)]["best"] for x in tps_list) - 1
                       for C, sz, _ in STUDY) for tps in tps_list}
    # primary rule (CHANGELOG): largest batch within one sd everywhere; if none qualifies,
    # minimax regret (smallest worst-case shortfall; ties -> larger batch)
    chosen = max(ok) if ok else min(tps_list, key=lambda x: (round(regret[x], 6), -x))
    out = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "tps_tested": tps_list, "noise_rel": NOISE_REL, "chosen_tps": chosen, "within_one_sd": ok,
           "regret": {str(k_): v for k_, v in regret.items()},
           "cells": [{"C": C, "size": list(sz), "tps": tps, "lrs": list(lrs), **table[(C, sz, tps)]}
                     for C, sz, lrs in STUDY for tps in tps_list]}
    (ROOT / "docs" / "pilot").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "pilot" / "batch_study.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    md = ["# Batch-size study (pilot v2, stage 1)", "", f"Generated {out['recorded_utc']} by scripts/batch_study.py.",
          "Validation loss on the LR-selection slice (nats/char); best LR per batch in bold.", "",
          "| cell | tokens/step | " + " | ".join("LR" for _ in range(3)) + " | best |", "|---|---|---|---|---|---|"]
    for C, sz, lrs in STUDY:
        for tps in tps_list:
            r = table[(C, sz, tps)]
            cellsfmt = [f"{lr:.1e}: " + (f"**{l:.4f}**" if l == r["best"] else f"{l:.4f}") for lr, l in zip(lrs, r["losses"])]
            md.append(f"| {C:.0e} {sz} | {tps} | " + " | ".join(cellsfmt) + f" | {r['best']:.4f} |")
    md += ["", f"Primary rule: largest tokens/step whose best loss is within {NOISE_REL:.2%} (one seed sd) of the "
           f"best batch at every cell. Qualifying: {ok or 'none'}.",
           "Fallback (used when none qualifies): minimax regret, the batch with the smallest worst-case shortfall "
           "from the best batch across cells: " + ", ".join(f"{k_}: {v:.2%}" for k_, v in regret.items()) + ".",
           f"**Chosen: {chosen} tokens/step** ({chosen // cfg.context} sequences of {cfg.context}).", "",
           "Wall time per run hardly depends on tokens/step on this CPU, so a small batch costs no extra time."]
    (ROOT / "docs" / "BATCH_STUDY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
