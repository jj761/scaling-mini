"""POST-HOC sensitivity analysis (written after seeing the main results; exploratory, not part of the
frozen protocol). It asks whether the headline exponent a depends on a few cells:

  S0  headline: all cells (repeats the protocol fit, smaller bootstrap)
  S1  drop cells with fewer than MIN_STEPS optimizer steps (optimization-limited short runs)
  S2  IsoFLOP vertex from a local parabola through each budget's lowest cell and its two neighbours
  S3  drop the single-seed 1e14 budget
  S4  drop the supplementary 1e12 budget (surface only)

For each: surface-frontier a (non-embedding N, exact FLOPs) and IsoFLOP a, with 95% noise-bootstrap
intervals (sd per cell = max(cell sd of mean, RMS surface residual), as in the protocol).

    python scripts/sensitivity.py [--B 1000]
Writes results/tables/sensitivity.csv, docs/SENSITIVITY.md and adds sens_* keys to results/facts.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.analysis import HEADLINE, fpt_fn, ladder, par_bootstrap, r3_verdict, rms_log_resid  # noqa: E402
from scalemini.config import load_config  # noqa: E402
from scalemini.fits import fit_parametric, frontier_exponent, isoflop_exponent, isoflop_vertex, predict  # noqa: E402

MIN_STEPS = 2500
T = ROOT / "results" / "tables"


def local_isoflop(d: dict) -> float:
    """S2: parabola through each budget's lowest cell and its two neighbours in N; slope of log N_opt."""
    pts = []
    for c in np.unique(d["C"]):
        m = d["C"] == c
        N, L = d["N"][m], d["L"][m]
        o = np.argsort(N); N, L = N[o], L[o]
        i = int(np.argmin(L))
        if 0 < i < len(N) - 1:
            n_opt, ok = isoflop_vertex(N[i - 1:i + 2], L[i - 1:i + 2])
            if ok:
                pts.append((c, n_opt))
    if len(pts) < 3:
        return float("nan")
    C, N = map(np.array, zip(*pts))
    return float(np.polyfit(np.log(C), np.log(N), 1)[0])


def stats(d: dict, p0: dict, lad, C_list, n_lo, n_hi, iso_min: int) -> list[float]:
    q = fit_parametric(d["N"], d["D"], d["L"], n_starts=2, seed=0, x0=p0)
    a, _ = frontier_exponent(q, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)
    iso = isoflop_exponent(d, min_sizes=iso_min)["a"]
    return [a, iso, local_isoflop(d)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config()
    n_lo, n_hi = cfg.fits.n_search_range
    cells = pd.read_csv(T / "grid_cells.csv")
    runs = pd.read_csv(T / "grid_runs.csv")
    steps = runs.groupby(["C", "L", "d"]).steps.first()
    cells["steps"] = [steps[(c, l, dd)] for c, l, dd in zip(cells.C, cells.L, cells.d)]
    lad = ladder(cfg, int(cells.vocab.iloc[0]))
    variants = {
        "S0 all cells (headline data)": cells,
        f"S1 drop cells < {MIN_STEPS} steps": cells[cells.steps >= MIN_STEPS],
        "S3 drop 1e14 (single seed)": cells[cells.C != 1e14],
        "S4 drop 1e12 (supplementary)": cells[cells.C != 1e12],
    }
    rows = []
    for name, g in variants.items():
        d = dict(N=g.N_nonemb.to_numpy(float), D=g.D_used.to_numpy(float), L=g.val_loss_final.to_numpy(float),
                 C=g.C.to_numpy(float))
        C_list = np.array(sorted(set(cfg.grid.budgets_core) & set(g.C)), float)
        p = fit_parametric(d["N"], d["D"], d["L"], n_starts=cfg.fits.n_starts, seed=cfg.fits.bootstrap_seed)
        rms = rms_log_resid(p, d["N"], d["D"], d["L"])
        iso_min = 3 if name.startswith("S1") else 4
        point = stats(d, p, lad, C_list, n_lo, n_hi, iso_min)
        sig = np.maximum(g.sigma_cell.fillna(g.sigma_cell.max()).to_numpy(float), rms)
        bn = par_bootstrap(d, partial(stats, p0=p, lad=lad, C_list=C_list, n_lo=n_lo, n_hi=n_hi, iso_min=iso_min),
                           a.B, cfg.fits.bootstrap_seed + 7, "noise", sig, predict(p, d["N"], d["D"]),
                           workers=max(1, os.cpu_count() - 2))
        for i, q in enumerate(["a_surface", "a_isoflop", "a_isoflop_local"]):
            if name.startswith("S4") and q != "a_surface":
                continue
            lo, hi = bn["lo"][i], bn["hi"][i]
            rows.append({"variant": name, "quantity": q, "n_cells": len(g), "point": point[i], "lo": lo, "hi": hi,
                         "rms_log_resid": rms, "alpha": p["alpha"], "beta": p["beta"], "at_bound": ";".join(p["at_bound"]),
                         "R3": r3_verdict(lo, hi) if np.isfinite(lo) and np.isfinite(point[i]) else "not estimable"})
        print(name, [f"{x:.3f}" for x in point], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(T / "sensitivity.csv", index=False)

    facts_p = ROOT / "results" / "facts.json"
    facts = json.loads(facts_p.read_text(encoding="utf-8"))
    for _, r in df.iterrows():
        tag = r.variant.split()[0]
        for col in ("point", "lo", "hi"):
            if np.isfinite(r[col]):
                key = f"sens_{tag}_{r.quantity}" + ("" if col == "point" else f"_{col}")
                facts["facts"][key] = {"key": key, "value": float(r[col]), "fmt": ".3f",
                                       "source_file": "results/tables/sensitivity.csv",
                                       "locator": f"variant={r.variant}, quantity={r.quantity}, column={col}"}
        facts["facts"][f"sens_{tag}_{r.quantity}_R3"] = {"key": f"sens_{tag}_{r.quantity}_R3", "value": r.R3, "fmt": "s",
                                                         "source_file": "results/tables/sensitivity.csv",
                                                         "locator": f"variant={r.variant}, quantity={r.quantity}, column=R3"}
    facts_p.write_text(json.dumps(facts, indent=1, default=float), encoding="utf-8")

    md = ["# Sensitivity analysis (POST HOC, exploratory)", "",
          "Written after the main results were seen; **not part of the frozen protocol** (PROTOCOL.md). The headline "
          "numbers are the protocol's. This only asks whether they hinge on a few cells. Noise-bootstrap 95% intervals, "
          f"{a.B} resamples. Generated by `python scripts/sensitivity.py`.", "",
          "| variant | cells | quantity | a | 95% interval | surface rms | R3 wording |", "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.variant} | {r.n_cells} | {r.quantity} | {r.point:.3f} | [{r.lo:.3f}, {r.hi:.3f}] | "
                  f"{r.rms_log_resid:.4f} | {r.R3} |")
    md += ["", f"S1 removes cells whose runs had fewer than {MIN_STEPS} optimizer steps (large models on little data); "
           "two of them have surface residuals of +2.7% and +3.9% (fig5); the others are near zero or negative (the full "
           "audit is results/tables/step_audit.csv), so optimisation limits are at most a partial explanation. "
           "S1 IsoFLOP accepts budgets with 3 or more sizes (one budget keeps only 3). "
           "S2 (a_isoflop_local) fits each budget's parabola only through its lowest cell and two neighbours, so the steep "
           "large-N flank does not pull the vertex."]
    (ROOT / "docs" / "SENSITIVITY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
