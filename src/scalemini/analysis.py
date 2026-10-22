"""Runs -> tables + facts. No torch. Every reported number is written to results/facts.json with the
table and row it comes from (IMPLEMENTATION_PLAN G).

Conventions (RQ4): N axis in {N_nonemb, N_total} x compute in {exact, 6N}. The headline is
nonemb_exact. IsoFLOP groups are iso-exact-FLOP by design, so IsoFLOP uses the exact convention only.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Config, load_config
from .fits import (bootstrap, fit_parametric, frontier, frontier_exponent, isoflop_exponent,
                   loglog_interp, powerlaw, predict)
from .flops import fpt as fpt_of
from .flops import n_params
from .hostinfo import git_commit

RESULTS = ROOT / "results"
CONVENTIONS = {"nonemb_exact": ("N_nonemb", "exact"), "nonemb_6N": ("N_nonemb", "6N"),
               "total_exact": ("N_total", "exact"), "total_6N": ("N_total", "6N")}
HEADLINE = "nonemb_exact"
KAPLAN_A, HOFFMANN_A = 0.73, 0.5          # reference points for R3 (verify against PDFs: PAPER_EXTRACTION)
STAT_NAMES = [f"{q}_{c}" for c in CONVENTIONS for q in ("a", "b")] + \
             ["alpha", "beta", "E", "a_isoflop", "b_isoflop"]


# ---------------------------------------------------------------- loading

def load_runs(runs_dir: Path = RESULTS / "runs") -> pd.DataFrame:
    rows = []
    for p in sorted(Path(runs_dir).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        flat = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        flat.update({f"flops_{k}": v for k, v in r["flops"].items()})
        rows.append(flat)
    return pd.DataFrame(rows)


def grid_runs(df: pd.DataFrame, reruns: dict) -> pd.DataFrame:
    """Finished grid runs; a diverged grid run is replaced by its logged half-LR rerun if that finished."""
    g = df[df.kind == "grid"].copy()
    by_id = df.set_index("run_id")
    out = []
    for _, r in g.iterrows():
        if r.status == "done":
            out.append(r.to_dict() | {"rerun_of": None})
        elif r.run_id in reruns and reruns[r.run_id] in by_id.index:
            rr = by_id.loc[reruns[r.run_id]]
            if rr.status == "done":
                out.append(rr.to_dict() | {"run_id": reruns[r.run_id], "rerun_of": r.run_id})
    return pd.DataFrame(out)


def cell_means(g: pd.DataFrame) -> pd.DataFrame:
    """One row per cell (C, L, d, D_used): geometric-mean final loss over its seed replicates and the seed
    sd of log loss."""
    rows = []
    for (C, L, d, _), t in g.groupby(["C", "L", "d", "D_used"]):   # D_used separates slice points (C = 0)
        logs = np.log(t.val_loss_final.to_numpy(float))
        first = t.iloc[0]
        rows.append({"C": C, "L": L, "d": d, "N_nonemb": first.N_nonemb, "N_total": first.N_total,
                     "D_used": first.D_used, "vocab": first.vocab, "val_loss_final": float(np.exp(logs.mean())),
                     "n_seeds": len(t), "rel_sd": float(logs.std(ddof=1)) if len(t) > 1 else float("nan"),
                     "losses": ";".join(f"{x:.5f}" for x in t.val_loss_final)})
    return pd.DataFrame(rows).sort_values(["C", "N_nonemb"]).reset_index(drop=True)


def budget_noise(cm: pd.DataFrame) -> pd.DataFrame:
    """Pooled seed-to-seed relative sd per budget (from replicates) with its chi-square 95% upper bound.
    A budget without replicates borrows the value of the nearest budget (in log C) that has them."""
    from scipy.stats import chi2
    rows = []
    for C, t in cm.groupby("C"):
        dfs = (t.n_seeds - 1).clip(lower=0)
        df = int(dfs.sum())
        sd = float(np.sqrt(np.nansum(dfs * t.rel_sd.fillna(0) ** 2) / df)) if df > 0 else float("nan")
        up = sd * math.sqrt(df / chi2.ppf(0.025, df)) if df > 0 else float("nan")
        rows.append({"C": C, "n_cells": len(t), "seeds_per_cell": int(t.n_seeds.max()), "df": df,
                     "pooled_rel_sd": sd, "upper95": up, "borrowed_from": np.nan})
    nb = pd.DataFrame(rows).sort_values("C").reset_index(drop=True)
    have = nb[nb.df > 0]
    for i, r in nb.iterrows():
        if r.df == 0 and len(have):
            j = (np.log(have.C) - math.log(r.C)).abs().idxmin()
            nb.loc[i, "pooled_rel_sd"] = have.loc[j, "pooled_rel_sd"]
            nb.loc[i, "upper95"] = have.loc[j, "upper95"]
            nb.loc[i, "borrowed_from"] = have.loc[j, "C"]
    return nb


# ---------------------------------------------------------------- conventions

@dataclass
class Ladder:
    N_nonemb: np.ndarray
    N_total: np.ndarray
    fpt_exact: np.ndarray


def ladder(cfg: Config, V: int) -> Ladder:
    ctx, r = cfg.context, cfg.model.mlp_ratio
    ps = [n_params(L, d, ctx, V, r) for L, d in cfg.model.sizes]
    return Ladder(np.array([p["N_nonemb"] for p in ps], float), np.array([p["N_total"] for p in ps], float),
                  np.array([fpt_of(L, d, ctx, V, "exact", r) for L, d in cfg.model.sizes], float))


def fpt_fn(lad: Ladder, conv: str):
    ncol, comp = CONVENTIONS[conv]
    if comp == "6N":
        return lambda N: 6.0 * np.asarray(N, float)
    return loglog_interp(getattr(lad, ncol), lad.fpt_exact)


def data_for(g: pd.DataFrame, conv: str) -> dict:
    ncol, _ = CONVENTIONS[conv]
    return dict(N=g[ncol].to_numpy(float), D=g.D_used.to_numpy(float), L=g.val_loss_final.to_numpy(float),
                C=g.C.to_numpy(float))


# ---------------------------------------------------------------- statistics

def all_stats(d: dict, lad: Ladder, C_list, fits0: dict, n_lo, n_hi, n_starts: int,
              iso_min_sizes: int) -> list[float]:
    """Every bootstrapped quantity for one (perturbed or resampled) dataset. d carries L, D, C and the
    two N columns; each convention's surface fit is warm-started from its full-data fit."""
    out = []
    for conv, (ncol, _) in CONVENTIONS.items():
        q = fit_parametric(d[ncol], d["D"], d["L"], n_starts=n_starts, seed=0, x0=fits0[conv])
        a, b = frontier_exponent(q, C_list, fpt_fn(lad, conv), n_lo, n_hi)
        out += [a, b]
        if conv == HEADLINE:
            head = q
    iso = isoflop_exponent(dict(N=d["N_nonemb"], D=d["D"], L=d["L"], C=d["C"]), min_sizes=iso_min_sizes)
    return out + [head["alpha"], head["beta"], head["E"], iso["a"], iso["b"]]


def _boot_chunk(seed, data, stat_fn, B, mode, sigma, center):
    return bootstrap(data, stat_fn, B, seed, mode, sigma, center)["draws"]


def par_bootstrap(data, stat_fn, B, seed, mode, sigma=None, center=None, workers=None) -> dict:
    """bootstrap() split into seeded chunks across processes; deterministic for fixed (seed, workers)."""
    workers = workers or 1
    sizes = [B // workers + (1 if i < B % workers else 0) for i in range(workers)]
    seeds = [seed * 1000 + i for i in range(workers)]
    if workers == 1:
        draws = [_boot_chunk(seeds[0], data, stat_fn, B, mode, sigma, center)]
    else:
        with ProcessPoolExecutor(workers) as ex:
            draws = list(ex.map(_boot_chunk, seeds, [data] * workers, [stat_fn] * workers, sizes,
                                [mode] * workers, [sigma] * workers, [center] * workers))
    arr = np.vstack(draws)
    ok = np.all(np.isfinite(arr), axis=1)
    return dict(draws=arr, degenerate_frac=float(1 - ok.mean()),
                lo=np.nanpercentile(arr, 2.5, axis=0), hi=np.nanpercentile(arr, 97.5, axis=0))


# ---------------------------------------------------------------- rules

def slice_noise(sub: pd.DataFrame, fallback: float) -> float:
    """Typical relative sd of a slice point's mean: mean seed sd over the slice divided by sqrt(seeds)."""
    sd = float(sub.rel_sd.mean()) if sub.rel_sd.notna().any() else fallback
    return sd / math.sqrt(float(sub.n_seeds.mean()))


def r3_verdict(lo: float, hi: float) -> str:
    """IMPLEMENTATION_PLAN H, amended R3."""
    k_in, h_in = lo <= KAPLAN_A <= hi, lo <= HOFFMANN_A <= hi
    if k_in and h_in:
        return "cannot distinguish"
    if k_in:
        return "consistent with Kaplan"
    if h_in:
        return "consistent with Hoffmann"
    if HOFFMANN_A < lo and hi < KAPLAN_A:
        return "between the two"
    return "outside both (below Hoffmann)" if hi < HOFFMANN_A else "outside both (above Kaplan)"


def r4_verdict(dlo: float, dhi: float) -> str:
    return "convention effect detected" if (dlo > 0 or dhi < 0) else "no detectable effect at this scale"


def rms_log_resid(p, N, D, L) -> float:
    return float(np.sqrt(np.mean((np.log(predict(p, N, D)) - np.log(L)) ** 2)))


# ---------------------------------------------------------------- main

def analyze(cfg: Config | None = None, results: Path = RESULTS, B: int | None = None,
            workers: int | None = None, pilot_table: Path = ROOT / "docs" / "pilot" / "lr_table.json") -> dict:
    cfg = cfg or load_config()
    results = Path(results)
    tables_dir = results / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    B = B or cfg.fits.bootstrap_resamples
    seed = cfg.fits.bootstrap_seed
    n_lo, n_hi = cfg.fits.n_search_range
    reruns_p = results / "reruns.json"
    reruns = json.loads(reruns_p.read_text()) if reruns_p.exists() else {}

    runs = load_runs(results / "runs")
    runs.to_csv(tables_dir / "runs.csv", index=False)
    g = grid_runs(runs, reruns)
    if g.empty:
        raise ValueError("no finished grid runs")
    V = int(g.vocab.iloc[0])
    lad = ladder(cfg, V)
    core = sorted(set(cfg.grid.budgets_core) & set(g.C))
    C_list = np.array(core, float)
    runs_grid = g
    g = cell_means(runs_grid)                     # every fit uses cell means over seed replicates
    nb = budget_noise(g)
    sd_of = dict(zip(nb.C, nb.pooled_rel_sd))
    g["sigma_cell"] = [sd_of[c] / math.sqrt(n) for c, n in zip(g.C, g.n_seeds)]

    # R5: per-run seed noise pooled over all replicated cells (the build plan's definition)
    from scipy.stats import chi2
    df_all = int((g.n_seeds - 1).sum())
    sigma_seed = (float(np.sqrt(np.nansum((g.n_seeds - 1) * g.rel_sd.fillna(0) ** 2) / df_all))
                  if df_all else float("nan"))
    sigma_up = sigma_seed * math.sqrt(df_all / chi2.ppf(0.025, df_all)) if df_all else float("nan")
    sigma_mean_max = float(g.sigma_cell.max())
    pilot = json.loads(Path(pilot_table).read_text()) if Path(pilot_table).exists() else None

    # full-data fits per convention
    fits0, surf_rows, expo_rows = {}, [], []
    for conv in CONVENTIONS:
        d = data_for(g, conv)
        p = fit_parametric(d["N"], d["D"], d["L"], n_starts=cfg.fits.n_starts, seed=seed)
        fits0[conv] = p
        rms = rms_log_resid(p, d["N"], d["D"], d["L"])
        surf_rows.append({"convention": conv, **{k: p[k] for k in ("E", "A", "B", "alpha", "beta")},
                          "huber_loss": p["loss"], "rms_log_resid": rms, "at_bound": ";".join(p["at_bound"]),
                          "n_cells": len(d["L"]), "n_runs": int(g.n_seeds.sum())})
    headline = fits0[HEADLINE]
    dH = data_for(g, HEADLINE)
    rms_head = rms_log_resid(headline, dH["N"], dH["D"], dH["L"])
    # per-cell noise of the cell mean for the bootstrap; never below the surface misfit
    sigma_boot = np.maximum(g.sigma_cell.fillna(sigma_seed if math.isfinite(sigma_seed) else 0.0)
                            .to_numpy(float), rms_head)

    # RQ5: same surface without the offset E
    p0 = fit_parametric(dH["N"], dH["D"], dH["L"], n_starts=cfg.fits.n_starts, seed=seed, no_offset=True)
    rq5 = {"rms_with_E": rms_head, "rms_without_E": rms_log_resid(p0, dH["N"], dH["D"], dH["L"]),
           "alpha_without_E": p0["alpha"], "beta_without_E": p0["beta"],
           "huber_with_E": headline["loss"], "huber_without_E": p0["loss"]}

    # point estimates
    point = []
    for conv in CONVENTIONS:
        if fits0[conv]["at_bound"]:
            point += [float("nan"), float("nan")]
            continue
        point += list(frontier_exponent(fits0[conv], C_list, fpt_fn(lad, conv), n_lo, n_hi))
    iso = isoflop_exponent(dict(N=dH["N"], D=dH["D"], L=dH["L"], C=dH["C"]), min_sizes=4)
    point += [headline["alpha"], headline["beta"], headline["E"], iso["a"], iso["b"]]

    # bootstraps: noise (primary, paired across conventions) and stratified case (secondary)
    both = dict(N_nonemb=g.N_nonemb.to_numpy(float), N_total=g.N_total.to_numpy(float),
                D=dH["D"], L=dH["L"], C=dH["C"])
    stat_noise = partial(all_stats, lad=lad, C_list=C_list, fits0=fits0, n_lo=n_lo, n_hi=n_hi,
                         n_starts=2, iso_min_sizes=4)
    stat_case = partial(all_stats, lad=lad, C_list=C_list, fits0=fits0, n_lo=n_lo, n_hi=n_hi,
                        n_starts=2, iso_min_sizes=3)
    center = predict(headline, dH["N"], dH["D"])
    bn = par_bootstrap(both, stat_noise, B, seed, "noise", sigma_boot, center, workers)
    bc = par_bootstrap(both, stat_case, B, seed + 1, "case_strat", workers=workers)

    for i, name in enumerate(STAT_NAMES):
        n_lo_i, n_hi_i = bn["lo"][i], bn["hi"][i]
        c_ok = np.isfinite(bc["draws"][:, i]).mean() >= 0.5
        c_lo_i, c_hi_i = (bc["lo"][i], bc["hi"][i]) if c_ok else (np.nan, np.nan)
        wide = c_ok and (c_hi_i - c_lo_i) > (n_hi_i - n_lo_i)
        lo, hi = (c_lo_i, c_hi_i) if wide else (n_lo_i, n_hi_i)
        expo_rows.append({"quantity": name, "point": point[i], "noise_lo": n_lo_i, "noise_hi": n_hi_i,
                          "case_lo": c_lo_i, "case_hi": c_hi_i,
                          "case_usable_frac": float(np.isfinite(bc["draws"][:, i]).mean()),
                          "headline_lo": lo, "headline_hi": hi,
                          "headline_interval": "case" if wide else "noise"})
    expo = pd.DataFrame(expo_rows)

    # R4: paired differences of a between conventions, inside the noise bootstrap
    idx = {name: i for i, name in enumerate(STAT_NAMES)}
    conv_rows = []
    for conv in CONVENTIONS:
        if conv == HEADLINE:
            continue
        delta = bn["draws"][:, idx[f"a_{conv}"]] - bn["draws"][:, idx[f"a_{HEADLINE}"]]
        lo, hi = np.nanpercentile(delta, [2.5, 97.5])
        conv_rows.append({"convention": conv, "delta_a_point": point[idx[f"a_{conv}"]] - point[idx[f"a_{HEADLINE}"]],
                          "delta_lo": lo, "delta_hi": hi, "R4": r4_verdict(lo, hi)})

    # R3 verdicts (headline a from surface; IsoFLOP a as cross-check)
    r3 = {}
    for q in (f"a_{HEADLINE}", "a_isoflop"):
        row = expo[expo.quantity == q].iloc[0]
        r3[q] = r3_verdict(row.headline_lo, row.headline_hi) if np.isfinite(row.headline_lo) else "not estimable"

    # IsoFLOP vertices (R6)
    iso_rows = [{"C": b["C"], "N_opt": b["N_opt"], "D_opt": b["D_opt"], "interior": b["interior"],
                 "n_sizes": b["n_sizes"]} for b in iso["budgets"]]
    # frontier points for figure 4
    fr = frontier(headline, C_list, fpt_fn(lad, HEADLINE), n_lo, n_hi)
    front_rows = [{"C": c, "N_opt": n, "D_opt": dd} for c, (n, dd) in zip(C_list, fr)]

    # Tier 2 slices: pure power laws (RQ1, RQ2) and R1
    sl_runs = runs[(runs.kind == "slice") & (runs.status == "done")]
    sl = cell_means(sl_runs.assign(C=0.0)) if len(sl_runs) else sl_runs
    pl_rows = []
    if len(sl):   # the L-vs-N slice is the D value shared by the most distinct sizes
        d_shared = sl.groupby("D_used").apply(lambda t: t[["L", "d"]].drop_duplicates().shape[0]).idxmax()
        slice_n = sl[sl.D_used == d_shared]
    else:
        slice_n = sl
    for name, sub, xcol in (("L_vs_N", slice_n, "N_nonemb"),
                            ("L_vs_D", sl[(sl.L == 4) & (sl.d == 80)] if len(sl) else sl, "D_used")):
        if len(sub) >= 4:
            x, L = sub[xcol].to_numpy(float), sub.val_loss_final.to_numpy(float)
            p_no, p_off = powerlaw(x, L), powerlaw(x, L, offset=True)
            gain = p_no["rms_log_resid"] - p_off["rms_log_resid"]
            pl_rows.append({"slice": name, "n_runs": len(sub), "x_min": x.min(), "x_max": x.max(),
                            "decades": math.log10(x.max() / x.min()),
                            "alpha_no_offset": p_no["alpha"], "c_no_offset": p_no["c"],
                            "rms_no_offset": p_no["rms_log_resid"],
                            "alpha_offset": p_off["alpha"], "c_offset": p_off["c"], "E_offset": p_off["E"],
                            "rms_offset": p_off["rms_log_resid"],
                            "noise_of_mean": slice_noise(sub, sigma_seed),
                            "R1": "power law holds" if gain < slice_noise(sub, sigma_seed)
                            else "not a clean power law (curvature)"})

    # seed noise table (pilot)
    noise_rows = [{"C": r.C, "size": f"{r.L}x{r.d}", "losses": r.losses, "rel_sd": r.rel_sd, "n_seeds": r.n_seeds}
                  for r in g.itertuples() if r.n_seeds > 1]

    tables = {
        "grid_runs": runs_grid, "grid_cells": g, "budget_noise": nb, "surface_params": pd.DataFrame(surf_rows), "exponents": expo,
        "convention_deltas": pd.DataFrame(conv_rows), "isoflop_vertices": pd.DataFrame(iso_rows),
        "frontier": pd.DataFrame(front_rows), "powerlaws": pd.DataFrame(pl_rows),
        "seed_noise": pd.DataFrame(noise_rows), "rq5_offset": pd.DataFrame([rq5]),
    }
    for name, t in tables.items():
        t.to_csv(tables_dir / f"{name}.csv", index=False)
    np.save(tables_dir / "bootstrap_noise_draws.npy", bn["draws"])
    np.save(tables_dir / "bootstrap_case_draws.npy", bc["draws"])

    summary = {"n_grid_runs": int(len(runs_grid)), "n_grid_cells": int(len(g)),
               "n_reruns_used": int(runs_grid.rerun_of.notna().sum()),
               "budgets_core": core, "sigma_seed": sigma_seed, "sigma_seed_upper95": sigma_up, "sigma_df": df_all,
               "sigma_cell_mean_max": sigma_mean_max, "rms_log_resid_headline": rms_head,
               "R5_pass": bool(math.isfinite(sigma_up) and sigma_up <= 0.01),
               "R5_pass_on_cell_means": bool(sigma_mean_max <= 0.01),
               "pilot_sigma": pilot["noise"]["pooled_rel_sd"] if pilot else None,
               "R3": r3, "isoflop_accepted_budgets": iso["n_accepted"],
               "noise_degenerate_frac": bn["degenerate_frac"], "case_degenerate_frac": bc["degenerate_frac"],
               "B": B, "at_bound": {c: fits0[c]["at_bound"] for c in CONVENTIONS}}
    (tables_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_facts(results, tables, summary)
    return {"tables": tables, "summary": summary}


# ---------------------------------------------------------------- facts

def _fact(key, value, fmt, source, locator):
    return {"key": key, "value": value, "fmt": fmt, "source_file": source, "locator": locator}


def write_facts(results: Path, tables: dict, summary: dict) -> None:
    facts = []
    ex = tables["exponents"]
    for _, r in ex.iterrows():
        for col, suffix in (("point", ""), ("headline_lo", "_lo"), ("headline_hi", "_hi")):
            if np.isfinite(r[col]):
                facts.append(_fact(f"{r.quantity}{suffix}", float(r[col]), ".3f", "results/tables/exponents.csv",
                                   f"quantity={r.quantity}, column={col}"))
    for _, r in tables["surface_params"].iterrows():
        for k in ("E", "A", "B", "alpha", "beta", "rms_log_resid"):
            facts.append(_fact(f"surface_{r.convention}_{k}", float(r[k]), ".3g",
                               "results/tables/surface_params.csv", f"convention={r.convention}, column={k}"))
    for _, r in tables["convention_deltas"].iterrows():
        for k in ("delta_a_point", "delta_lo", "delta_hi"):
            facts.append(_fact(f"{k}_{r.convention}", float(r[k]), ".3f",
                               "results/tables/convention_deltas.csv", f"convention={r.convention}, column={k}"))
        facts.append(_fact(f"R4_{r.convention}", r.R4, "s", "results/tables/convention_deltas.csv",
                           f"convention={r.convention}, column=R4"))
    for _, r in tables["powerlaws"].iterrows():
        for k in ("alpha_no_offset", "alpha_offset", "decades"):
            facts.append(_fact(f"{r['slice']}_{k}", float(r[k]), ".3f", "results/tables/powerlaws.csv",
                               f"slice={r['slice']}, column={k}"))
        facts.append(_fact(f"{r['slice']}_R1", r.R1, "s", "results/tables/powerlaws.csv", f"slice={r['slice']}"))
    for _, r in tables["budget_noise"].iterrows():
        facts.append(_fact(f"noise_sd_{r.C:.0e}", float(r.pooled_rel_sd), ".4f", "results/tables/budget_noise.csv",
                           f"C={r.C:.0e}, column=pooled_rel_sd"))
    for _, r in tables["isoflop_vertices"].iterrows():
        facts.append(_fact(f"isoflop_interior_{r.C:.0e}", bool(r.interior), "s",
                           "results/tables/isoflop_vertices.csv", f"C={r.C:.0e}"))
    for k in ("n_grid_runs", "n_grid_cells", "n_reruns_used", "sigma_seed", "sigma_seed_upper95", "sigma_df",
              "sigma_cell_mean_max", "rms_log_resid_headline", "R5_pass", "R5_pass_on_cell_means",
              "isoflop_accepted_budgets", "case_degenerate_frac"):
        v = summary[k]
        facts.append(_fact(k, v, ".4f" if isinstance(v, float) else "s", "results/tables/summary.json", k))
    for q, v in summary["R3"].items():
        facts.append(_fact(f"R3_{q}", v, "s", "results/tables/summary.json", f"R3.{q}"))
    rq5 = tables["rq5_offset"].iloc[0]
    for k in rq5.index:
        facts.append(_fact(f"rq5_{k}", float(rq5[k]), ".4f", "results/tables/rq5_offset.csv", k))
    commit = git_commit()
    out = {"git_commit": commit, "facts": {f["key"]: f for f in facts}}
    (results / "facts.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    lines = ["# Facts sheet", "", f"Generated by `python tasks.py analyze` at commit {commit}. "
             "Every number in the report must be one of these keys.", "",
             "| key | value | source | locator |", "|---|---|---|---|"]
    for f in facts:
        v = f["value"]
        sv = format(v, f["fmt"]) if isinstance(v, float) and f["fmt"] != "s" else str(v)
        lines.append(f"| `{f['key']}` | {sv} | {f['source_file']} | {f['locator']} |")
    (results / "facts_sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
