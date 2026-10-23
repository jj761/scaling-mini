"""Post-freeze addendum analyses C1-C5 (declared in docs/ADDENDUM.md before the addendum runs).

Every analysis runs twice with the same fitting code: "original" (frozen grid runs only) and "addendum" (the
grid plus the second seed of each 1e14 cell). The LR-check runs never enter a fit. The protocol headline is
never recomputed or replaced here: the "original, all cells" row is copied from results/tables/exponents.csv.

    python scripts/addendum_analysis.py [--B 1000] [--synth 100]

Writes results/tables/{addendum_lr_check, addendum_noise, local_exponents, leave_one_out, step_audit,
misspec, range_table}.csv, figures figC1-figC5, and add_* / range_* / c*_ keys in results/facts.json.
Run after `tasks.py analyze` and `scripts/sensitivity.py` (both rewrite facts.json).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scalemini.analysis import (HEADLINE, HOFFMANN_A, KAPLAN_A, budget_noise, cell_means, fpt_fn,  # noqa: E402
                                grid_runs, ladder, load_runs, par_bootstrap, r3_verdict, rms_log_resid)
from scalemini.config import load_config  # noqa: E402
from scalemini.fits import fit_parametric, frontier_exponent, isoflop_exponent, predict  # noqa: E402
from sensitivity import local_isoflop  # noqa: E402

T = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
ADD_SEED = 4026
MIN_STEPS = 2500
KAPLAN_FIXED_BATCH = 0.88          # docs/PAPER_EXTRACTION.csv row K6 (Kaplan Figure 14 left)
QUANT = ("a_surface", "a_isoflop", "a_isoflop_local")


# ------------------------------------------------------------------ data sets

def datasets(runs: pd.DataFrame, reruns: dict) -> dict:
    """{'original': grid runs, 'addendum': grid runs + second seeds of 1e14 cells} (per-run frames)."""
    g = grid_runs(runs, reruns)
    lr = {(r.C, r.L, r.d): r.peak_lr for r in g.itertuples()}
    add = runs[(runs.kind == "addendum") & (runs.status == "done") & (runs.seed_init == ADD_SEED)]
    add = add[[lr.get((r.C, r.L, r.d)) == r.peak_lr for r in add.itertuples()]]
    return {"original": g, "addendum": pd.concat([g, add.assign(rerun_of=None)], ignore_index=True)}


def cells_with_noise(g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cm = cell_means(g)
    nb = budget_noise(cm)
    sd = dict(zip(nb.C, nb.pooled_rel_sd))
    cm["sigma_cell"] = [sd[c] / math.sqrt(n) for c, n in zip(cm.C, cm.n_seeds)]
    steps = g.groupby(["C", "L", "d"]).steps.first()
    cm["steps"] = [int(steps[(c, l, d)]) for c, l, d in zip(cm.C, cm.L, cm.d)]
    return cm, nb


def as_data(cm: pd.DataFrame) -> dict:
    return dict(N=cm.N_nonemb.to_numpy(float), D=cm.D_used.to_numpy(float), L=cm.val_loss_final.to_numpy(float),
                C=cm.C.to_numpy(float))


# ------------------------------------------------------------------ estimation

def stat_fn(d, p0, lad, C_list, n_lo, n_hi, iso_min) -> list[float]:
    """[surface-frontier a, IsoFLOP a, local-parabola IsoFLOP a] for one (perturbed or resampled) data set."""
    q = fit_parametric(d["N"], d["D"], d["L"], n_starts=2, seed=0, x0=p0)
    a_s = frontier_exponent(q, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]
    return [a_s, isoflop_exponent(d, min_sizes=iso_min)["a"], local_isoflop(d)]


def estimate(cm: pd.DataFrame, cfg, lad, B: int, seed: int, workers: int) -> dict:
    """Point estimates and headline-rule intervals (wider of noise and stratified-case bootstrap)."""
    d = as_data(cm)
    n_lo, n_hi = cfg.fits.n_search_range
    C_list = np.array(sorted(set(cfg.grid.budgets_core) & set(cm.C)), float)
    p = fit_parametric(d["N"], d["D"], d["L"], n_starts=cfg.fits.n_starts, seed=cfg.fits.bootstrap_seed)
    rms = rms_log_resid(p, d["N"], d["D"], d["L"])
    point = stat_fn(d, p, lad, C_list, n_lo, n_hi, 4)
    point[0] = frontier_exponent(p, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]
    sig = np.maximum(cm.sigma_cell.fillna(cm.sigma_cell.max()).to_numpy(float), rms)
    common = dict(p0=p, lad=lad, C_list=C_list, n_lo=n_lo, n_hi=n_hi)
    bn = par_bootstrap(d, partial(stat_fn, iso_min=4, **common), B, seed, "noise", sig,
                       predict(p, d["N"], d["D"]), workers)
    bc = par_bootstrap(d, partial(stat_fn, iso_min=3, **common), B, seed + 1, "case_strat", workers=workers)
    out = {"n_cells": len(cm), "rms": rms, "budgets": ",".join(f"{c:.0e}" for c in C_list), "at_bound": p["at_bound"]}
    for i, q in enumerate(QUANT):
        nlo, nhi = bn["lo"][i], bn["hi"][i]
        usable = np.isfinite(bc["draws"][:, i]).mean() >= 0.5
        clo, chi = (bc["lo"][i], bc["hi"][i]) if usable else (np.nan, np.nan)
        wide = usable and (chi - clo) > (nhi - nlo)
        lo, hi = (clo, chi) if wide else (nlo, nhi)
        out[q] = {"point": point[i], "lo": lo, "hi": hi, "interval": "case" if wide else "noise"}
    return out


def verdicts(lo: float, hi: float) -> dict:
    ok = np.isfinite(lo) and np.isfinite(hi)
    return {"R3": r3_verdict(lo, hi) if ok else "not estimable",
            "contains_0.73": bool(ok and lo <= KAPLAN_A <= hi), "contains_0.88": bool(ok and lo <= KAPLAN_FIXED_BATCH <= hi),
            "contains_0.5": bool(ok and lo <= HOFFMANN_A <= hi)}


# ------------------------------------------------------------------ C4 synthetic misspecification

def _synth_one(i, kappa, p0, design, sd_budget, lad, C_list, n_lo, n_hi, B):
    rng = np.random.default_rng(10_000 + i)
    cells = []
    for r in design.itertuples():
        pen = 1 + kappa * max(0.0, math.log(MIN_STEPS / r.steps))
        clean = predict(p0, r.N_nonemb, r.D_used) * pen
        logs = np.log(clean) + rng.normal(0, sd_budget[r.C], int(r.n_seeds))
        cells.append(math.exp(logs.mean()))
    d = dict(N=design.N_nonemb.to_numpy(float), D=design.D_used.to_numpy(float), L=np.array(cells),
             C=design.C.to_numpy(float))
    p = fit_parametric(d["N"], d["D"], d["L"], n_starts=25, seed=i)
    if p["at_bound"]:
        return np.nan, False
    a_hat = frontier_exponent(p, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]
    rms = rms_log_resid(p, d["N"], d["D"], d["L"])
    sig = np.maximum([sd_budget[c] / math.sqrt(n) for c, n in zip(design.C, design.n_seeds)], rms)

    def stat(dd):
        q = fit_parametric(dd["N"], dd["D"], dd["L"], n_starts=2, seed=0, x0=p)
        return [frontier_exponent(q, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]]
    from scalemini.fits import bootstrap
    bs = bootstrap(d, stat, B, i, "noise", sig, predict(p, d["N"], d["D"]))
    a_true = frontier_exponent(p0, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]
    return a_hat, bool(bs["lo"][0] <= a_true <= bs["hi"][0])


def misspec(cm: pd.DataFrame, nb: pd.DataFrame, cfg, lad, n_sets: int, B: int, workers: int) -> pd.DataFrame:
    d = as_data(cm)
    p0 = fit_parametric(d["N"], d["D"], d["L"], n_starts=cfg.fits.n_starts, seed=cfg.fits.bootstrap_seed)
    n_lo, n_hi = cfg.fits.n_search_range
    C_list = np.array(sorted(set(cfg.grid.budgets_core) & set(cm.C)), float)
    a_true = frontier_exponent(p0, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)[0]
    sd_budget = dict(zip(nb.C, nb.pooled_rel_sd))
    rows = []
    for kappa in (0.0, 0.03, 0.06, 0.09):
        f = partial(_synth_one, kappa=kappa, p0=p0, design=cm, sd_budget=sd_budget, lad=lad, C_list=C_list,
                    n_lo=n_lo, n_hi=n_hi, B=B)
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(f, range(n_sets)))
        a = np.array([x[0] for x in res], float)
        ok = np.isfinite(a)
        rows.append({"kappa": kappa, "n_sets": n_sets, "n_valid": int(ok.sum()), "a_true": a_true,
                     "a_mean": float(np.nanmean(a)), "bias": float(np.nanmean(a) - a_true),
                     "a_sd": float(np.nanstd(a)), "coverage": float(np.mean([x[1] for x, k in zip(res, ok) if k]))})
        print(f"kappa {kappa}: bias {rows[-1]['bias']:+.3f}, coverage {rows[-1]['coverage']:.2f}", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--synth", type=int, default=100)
    ap.add_argument("--synth-B", type=int, default=200)
    ap.add_argument("--skip-synth", action="store_true")
    a = ap.parse_args()
    workers = max(1, (os.cpu_count() or 2) - 2)
    cfg = load_config()
    reruns_p = ROOT / "results" / "reruns.json"
    runs = load_runs(ROOT / "results" / "runs")
    ds = datasets(runs, json.loads(reruns_p.read_text()) if reruns_p.exists() else {})
    lad = ladder(cfg, 27)
    seed = cfg.fits.bootstrap_seed + 101
    facts = {}

    # ---- LR check (B3) and 1e14 noise
    nb_add = cells_with_noise(ds["addendum"])[1]
    sd14 = float(nb_add.set_index("C").loc[1e14, "pooled_rel_sd"])
    df14 = int(nb_add.set_index("C").loc[1e14, "df"])
    orig = runs[(runs.kind == "grid") & (runs.C == 1e14) & (runs.L == 6) & (runs.d == 128)].iloc[0]
    chk = runs[(runs.kind == "addendum") & (runs.C == 1e14) & (runs.L == 6) & (runs.d == 128) &
               (runs.seed_init == orig.seed_init) & (runs.status == "done")]
    lr_rows = [{"run": "original (frozen)", "peak_lr": orig.peak_lr, "factor": 1.0, "val_loss": orig.val_loss_final,
                "rel_gain_vs_original": 0.0}]
    for r in chk.itertuples():
        lr_rows.append({"run": r.run_id, "peak_lr": r.peak_lr, "factor": round(r.peak_lr / orig.peak_lr, 3),
                        "val_loss": r.val_loss_final,
                        "rel_gain_vs_original": (orig.val_loss_final - r.val_loss_final) / orig.val_loss_final})
    lrdf = pd.DataFrame(lr_rows)
    beats = (lrdf.rel_gain_vs_original > sd14).any()
    lr_verdict = ("LR at 1e14 is not at its optimum; 1e14 results carry an LR caveat" if beats
                  else "no evidence the LR is off at 1e14 (one cell tested)")
    lrdf["sd_1e14"] = sd14
    lrdf["verdict"] = lr_verdict
    lrdf.to_csv(T / "addendum_lr_check.csv", index=False)
    facts.update({"add_sd_1e14": sd14, "add_df_1e14": df14, "add_lr_verdict": lr_verdict,
                  "add_lr_n_check_runs": int(len(chk))})
    for r in lrdf.itertuples():
        if r.factor != 1.0:
            facts[f"add_lr_x{r.factor:g}_gain"] = float(r.rel_gain_vs_original)
            facts[f"add_lr_x{r.factor:g}_loss"] = float(r.val_loss)
    facts["add_lr_original_loss"] = float(orig.val_loss_final)

    # ---- per data set: noise, C1, C2, C3, estimates
    noise_rows, local_rows, loo_rows, audit_rows, range_rows = [], [], [], [], []
    ex = pd.read_csv(T / "exponents.csv").set_index("quantity")
    for name, g in ds.items():
        cm, nb = cells_with_noise(g)
        for r in nb.itertuples():
            noise_rows.append({"data": name, "C": r.C, "n_cells": r.n_cells, "seeds_per_cell": r.seeds_per_cell,
                               "df": r.df, "pooled_rel_sd": r.pooled_rel_sd, "upper95": r.upper95,
                               "borrowed_from": r.borrowed_from})
        # C1 local exponents from the accepted IsoFLOP vertices
        iso = isoflop_exponent(as_data(cm), min_sizes=4)["budgets"]
        acc = [b for b in iso if b["interior"]]
        for b0, b1 in zip(acc, acc[1:]):
            la = math.log(b1["N_opt"] / b0["N_opt"]) / math.log(b1["C"] / b0["C"])
            local_rows.append({"data": name, "C_from": b0["C"], "C_to": b1["C"], "N_opt_from": b0["N_opt"],
                               "N_opt_to": b1["N_opt"], "local_a": la})
            facts[f"c1_{name}_{b0['C']:.0e}_{b1['C']:.0e}"] = la
        # C3 audit
        d = as_data(cm)
        p = fit_parametric(d["N"], d["D"], d["L"], n_starts=cfg.fits.n_starts, seed=cfg.fits.bootstrap_seed)
        res = np.log(d["L"]) - np.log(predict(p, d["N"], d["D"]))
        for r, e in zip(cm.itertuples(), res):
            audit_rows.append({"data": name, "C": r.C, "L": r.L, "d": r.d, "N_nonemb": r.N_nonemb, "D_used": r.D_used,
                               "steps": r.steps, "short": r.steps < MIN_STEPS, "n_seeds": r.n_seeds,
                               "residual_pct": 100 * e, "sigma_cell_pct": 100 * r.sigma_cell})
        facts[f"c4_{name}_rms"] = rms_log_resid(p, d["N"], d["D"], d["L"])
        facts[f"c4_{name}_sigma_cell_max"] = float(cm.sigma_cell.max())

        variants = [("all cells", cm)]
        variants += [(f"without {c:.0e}", cm[cm.C != c]) for c in (3e12, 1e13, 3e13, 1e14, 1e12)]
        variants += [(f"steps >= {MIN_STEPS}", cm[cm.steps >= MIN_STEPS])]
        for vname, sub in variants:
            print(f"[{name}] {vname}", flush=True)
            if name == "original" and vname == "all cells":       # protocol headline, copied unchanged
                est = {"n_cells": len(sub), "rms": float("nan"), "budgets": "protocol"}
                for q, src in (("a_surface", f"a_{HEADLINE}"), ("a_isoflop", "a_isoflop")):
                    r = ex.loc[src]
                    est[q] = {"point": r.point, "lo": r.headline_lo, "hi": r.headline_hi,
                              "interval": r.headline_interval + " (protocol, B=2000)"}
                extra = estimate(sub, cfg, lad, a.B, seed, workers)
                est["a_isoflop_local"] = extra["a_isoflop_local"]
                est["rms"] = extra["rms"]
            else:
                est = estimate(sub, cfg, lad, a.B, seed, workers)
            for q in QUANT:
                if vname == "without 1e+12" and q != "a_surface":
                    continue      # 1e12 never enters IsoFLOP (2 sizes); the surface is the only change
                e = est[q]
                row = {"data": name, "variant": vname, "method": q, "n_cells": est["n_cells"], "point": e["point"],
                       "lo": e["lo"], "hi": e["hi"], "interval": e["interval"], "surface_rms": est["rms"],
                       **verdicts(e["lo"], e["hi"])}
                (loo_rows if vname.startswith("without") else range_rows).append(row)
                if vname.startswith("without"):
                    range_rows.append(row)
    pd.DataFrame(noise_rows).to_csv(T / "addendum_noise.csv", index=False)
    pd.DataFrame(local_rows).to_csv(T / "local_exponents.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(T / "leave_one_out.csv", index=False)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(T / "step_audit.csv", index=False)
    rt = pd.DataFrame(range_rows)
    rt.to_csv(T / "range_table.csv", index=False)

    fin = rt[np.isfinite(rt.point)]
    facts.update({"range_a_min": float(fin.point.min()), "range_a_max": float(fin.point.max()),
                  "range_lo_min": float(fin.lo.min()), "range_hi_max": float(fin.hi.max()),
                  "range_n_rows": int(len(fin))})
    for r in rt.itertuples():
        key = f"rt_{r.data}_{r.variant}_{r.method}".replace(" ", "_").replace(">=", "ge").replace("+", "")
        for col in ("point", "lo", "hi"):
            if np.isfinite(getattr(r, col)):
                facts[f"{key}{'' if col == 'point' else '_' + col}"] = float(getattr(r, col))
        facts[f"{key}_R3"] = r.R3
    # "not produced by a few cells" is allowed only per method whose every C2/C3 row excludes 0.5
    for q in QUANT:
        sub = rt[(rt.method == q) & (rt.variant != "all cells")]
        facts[f"robust_excludes_0.5_{q}"] = bool(len(sub) and (~sub["contains_0.5"]).all() and np.isfinite(sub.lo).all())

    # ---- C4 misspecification
    if not a.skip_synth:
        cm0, nb0 = cells_with_noise(ds["original"])
        ms = misspec(cm0, nb0, cfg, lad, a.synth, a.synth_B, workers)
        ms.to_csv(T / "misspec.csv", index=False)
        for r in ms.itertuples():
            facts[f"c4_kappa{r.kappa:g}_bias"] = r.bias
            facts[f"c4_kappa{r.kappa:g}_coverage"] = r.coverage
            facts[f"c4_kappa{r.kappa:g}_a_true"] = r.a_true

    write_facts(facts)
    make_figures(pd.DataFrame(local_rows), pd.DataFrame(loo_rows), audit, rt)
    print(json.dumps({k: v for k, v in facts.items() if not k.startswith("rt_")}, indent=1, default=float))


def write_facts(new: dict) -> None:
    p = ROOT / "results" / "facts.json"
    F = json.loads(p.read_text(encoding="utf-8"))
    srcmap = [("add_lr", "addendum_lr_check.csv"), ("add_sd", "addendum_noise.csv"), ("add_df", "addendum_noise.csv"),
              ("c1_", "local_exponents.csv"), ("c4_kappa", "misspec.csv"), ("c4_", "step_audit.csv"),
              ("range_", "range_table.csv"), ("rt_", "range_table.csv"), ("robust_", "range_table.csv")]
    for k, v in new.items():
        src = next((s for pre, s in srcmap if k.startswith(pre)), "range_table.csv")
        fmt = "s" if isinstance(v, (str, bool)) else (".0f" if isinstance(v, int) else ".3f")
        F["facts"][k] = {"key": k, "value": v, "fmt": fmt, "source_file": f"results/tables/{src}",
                         "locator": "scripts/addendum_analysis.py (post-freeze addendum)"}
    p.write_text(json.dumps(F, indent=1, default=float), encoding="utf-8")


def make_figures(local: pd.DataFrame, loo: pd.DataFrame, audit: pd.DataFrame, rt: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scalemini.plots import OKABE
    caps = {}

    def save(fig, name, cap):
        fig.tight_layout()
        fig.savefig(FIGS / f"{name}.png", dpi=160, bbox_inches="tight")
        fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        caps[name] = cap

    col = {"original": OKABE[0], "addendum": OKABE[3]}
    # C1
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for j, (name, t) in enumerate(local.groupby("data", sort=False)):
        x = np.arange(len(t)) + (j - 0.5) * 0.25
        ax.bar(x, t.local_a, width=0.25, color=col[name], label=name)
    labels = [f"{a:.0e} → {b:.0e}" for a, b in local[local.data == "original"][["C_from", "C_to"]].values]
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    for y, lab, ls in ((KAPLAN_A, "0.73", "--"), (KAPLAN_FIXED_BATCH, "0.88", "-."), (HOFFMANN_A, "0.5", ":")):
        ax.axhline(y, color="gray", ls=ls, lw=0.8)
        ax.text(len(labels) - 0.5, y, lab, fontsize=7, va="bottom", ha="right")
    ax.set_ylabel("local a between budgets"); ax.legend(fontsize=8)
    ax.set_title("Local IsoFLOP exponent between consecutive budgets", fontsize=9)
    save(fig, "figC1_local_exponents", "Local exponent ln(N_opt ratio)/ln(C ratio) between consecutive budgets with "
         "accepted IsoFLOP vertices, original grid and grid + addendum (second 1e14 seed). Reference lines: "
         "Kaplan 0.73 (batch-adjusted) and 0.88 (fixed batch), Hoffmann 0.5. No intervals: each bar is a ratio of "
         "two vertices.")
    # C2
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, q, title in ((axs[0], "a_surface", "surface frontier"), (axs[1], "a_isoflop", "IsoFLOP")):
        t = loo[loo.method == q]
        names = list(dict.fromkeys(t.variant))
        for j, (dname, tt) in enumerate(t.groupby("data", sort=False)):
            for i, v in enumerate(names):
                r = tt[tt.variant == v]
                if not len(r) or not np.isfinite(r.point.iloc[0]):
                    continue
                r = r.iloc[0]
                lo = r.lo if np.isfinite(r.lo) else r.point
                hi = r.hi if np.isfinite(r.hi) else r.point
                ax.errorbar(i + (j - 0.5) * 0.25, r.point, yerr=[[r.point - lo], [hi - r.point]], fmt="o",
                            color=col[dname], capsize=3, label=dname if i == 0 else None)
        ax.set_xticks(range(len(names)), [n.replace("without ", "−") for n in names], fontsize=8)
        for y, ls in ((KAPLAN_A, "--"), (KAPLAN_FIXED_BATCH, "-."), (HOFFMANN_A, ":")):
            ax.axhline(y, color="gray", ls=ls, lw=0.8)
        ax.set_title(f"{title}: one budget left out", fontsize=9)
    axs[0].set_ylabel("a in N_opt ~ C^a"); axs[0].legend(fontsize=8)
    save(fig, "figC2_leave_one_out", "Exponent a with one budget removed (95% intervals: wider of noise and "
         "stratified-case bootstrap, 1000 resamples), original and grid + addendum. Dashed 0.73, dash-dot 0.88, "
         "dotted 0.5.")
    # C3
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, t in audit.groupby("data", sort=False):
        ax.scatter(t.steps, t.residual_pct, s=18, color=col[name], label=name, alpha=0.8)
    ax.axvline(MIN_STEPS, color="gray", ls=":", lw=0.8); ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log"); ax.set_xlabel("optimizer steps (log scale)")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("surface residual, log(obs/fit) x 100 (%)"); ax.legend(fontsize=8)
    save(fig, "figC3_step_audit", "Surface-fit residual of every cell against its number of optimizer steps. "
         "Dotted line: 2500 steps. Short runs (left) are not uniformly under-predicted; the misfit is organised by budget "
         "and includes long runs of the smallest models.")
    # C5 range
    fig, ax = plt.subplots(figsize=(8.6, max(4, 0.26 * len(rt))))
    rr = rt[np.isfinite(rt.point)].reset_index(drop=True)
    mcol = {"a_surface": OKABE[0], "a_isoflop": OKABE[1], "a_isoflop_local": OKABE[2]}
    for i, r in rr.iterrows():
        lo = r.lo if np.isfinite(r.lo) else r.point
        hi = r.hi if np.isfinite(r.hi) else r.point
        ax.errorbar(r.point, i, xerr=[[max(0, r.point - lo)], [max(0, hi - r.point)]], fmt="o" if r.data == "original" else "s",
                    color=mcol[r.method], capsize=2, ms=4)
    ax.set_yticks(range(len(rr)), [f"{r.data[:4]}. | {r.variant} | {r.method.replace('a_', '')}" for r in rr.itertuples()],
                  fontsize=6.5)
    ax.invert_yaxis()
    for y, ls in ((KAPLAN_A, "--"), (KAPLAN_FIXED_BATCH, "-."), (HOFFMANN_A, ":")):
        ax.axvline(y, color="gray", ls=ls, lw=0.8)
    ax.set_xlabel("a in N_opt ~ C^a")
    save(fig, "figC5_range", "Every estimate of a in the range table with its 95% interval (circles: original "
         "grid; squares: grid + addendum). Dashed 0.73 (Kaplan, batch-adjusted), dash-dot 0.88 (Kaplan, fixed "
         "batch), dotted 0.5 (Hoffmann).")
    capfile = FIGS / "captions_addendum.md"
    capfile.write_text("\n".join(f"- **{k}**: {v}" for k, v in caps.items()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
