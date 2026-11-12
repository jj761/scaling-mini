"""Add design, pilot and calibration numbers to results/facts.json (keys design_*, pilot*_, batch_*, calib_*),
each with its source file, so the report and slides can quote them and still pass check-numbers.

    python scripts/design_facts.py        (run after tasks.py analyze, which rewrites facts.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scalemini.config import load_config  # noqa: E402
from scalemini.data import load_meta  # noqa: E402
from scalemini.flops import fpt, n_params  # noqa: E402


def main() -> None:
    cfg = load_config()
    F = {}

    def put(key, value, source, fmt=None):
        if fmt is None:
            fmt = "s" if isinstance(value, (str, bool)) else (".0f" if isinstance(value, int) else ".4f")
        F[key] = {"key": key, "value": value, "fmt": fmt, "source_file": source, "locator": "scripts/design_facts.py"}

    meta = load_meta()
    put("design_corpus_chars", meta["raw_bytes"], "data/tokens/splits.json")
    put("design_vocab", meta["vocab_size"], "data/tokens/splits.json")
    for s in ("train", "val", "test"):
        put(f"design_{s}_chars", meta["splits"][s]["n"], "data/tokens/splits.json")
    put("design_ctx", cfg.context, "config.yaml")
    put("design_n_starts", cfg.fits.n_starts, "config.yaml")
    put("design_boot_B", cfg.fits.bootstrap_resamples, "config.yaml")
    put("add_boot_B", 1000, "docs/ADDENDUM.md (declared resamples for the addendum analyses)")
    put("design_D_max_M", int(cfg.grid.D_max / 1e6), "config.yaml")
    put("design_tps", cfg.batch.tps_min, "config.yaml")
    put("design_n_sizes", len(cfg.model.sizes), "config.yaml")
    ps = [n_params(L, d, cfg.context, 27)["N_nonemb"] for L, d in cfg.model.sizes]
    put("design_N_min", min(ps), "src/scalemini/flops.py")
    put("design_N_max", max(ps), "src/scalemini/flops.py")
    e = fpt(2, 32, cfg.context, 27)
    put("design_fpt_2x32", int(e), "src/scalemini/flops.py")
    put("design_attn_share_2x32", 3 * 2 * 2 * cfg.context * 32 / e, "src/scalemini/flops.py")
    put("design_attn_over_6N_2x32", 3 * 2 * 2 * cfg.context * 32 / (6 * ps[0]), "src/scalemini/flops.py")
    put("design_head_share_2x32", 3 * 2 * 27 * 32 / e, "src/scalemini/flops.py")
    for L, dd in cfg.model.sizes:          # composition of the exact FLOP count per size (slides chart)
        ex_ = fpt(L, dd, cfg.context, 27)
        nn = n_params(L, dd, cfg.context, 27)["N_nonemb"]
        put(f"design_comp_{L}x{dd}_weights", 6 * nn / ex_, "src/scalemini/flops.py")
        put(f"design_comp_{L}x{dd}_attention", 3 * 2 * L * cfg.context * dd / ex_, "src/scalemini/flops.py")
        put(f"design_comp_{L}x{dd}_head", 3 * 2 * 27 * dd / ex_, "src/scalemini/flops.py")
    grid = pd.read_csv(ROOT / "docs" / "GRID.csv")
    put("design_grid_runs", int((grid.kind == "grid").sum()), "docs/GRID.csv")
    put("design_slice_runs", int((grid.kind == "slice").sum()), "docs/GRID.csv")
    put("design_total_frozen_runs", int(len(grid)), "docs/GRID.csv")
    put("design_cells", int(grid[grid.kind == "grid"].groupby(["C", "L", "d"]).ngroups), "docs/GRID.csv")
    put("design_steps_min", int(grid[grid.kind == "grid"].steps.min()), "docs/GRID.csv")
    put("design_steps_max", int(grid[grid.kind == "grid"].steps.max()), "docs/GRID.csv")
    runs = pd.read_csv(ROOT / "results" / "tables" / "runs.csv")
    put("design_runs_total", int(len(runs)), "results/tables/runs.csv")
    put("design_addendum_runs", int(len(pd.read_csv(ROOT / "docs" / "ADDENDUM_GRID.csv"))), "docs/ADDENDUM_GRID.csv")
    sheet = pd.read_csv(ROOT / "docs" / "PAPER_EXTRACTION.csv")
    put("papers_n_rows", int(len(sheet)), "docs/PAPER_EXTRACTION.csv")
    for st in ("VERIFIED", "CORRECTED", "NOT_FOUND"):
        put(f"papers_n_{st.lower()}", int((sheet.status == st).sum()), "docs/PAPER_EXTRACTION.csv")
    put("papers_n_pdfs", int(sheet.paper_id.nunique()), "docs/PAPER_EXTRACTION.csv")

    p1 = json.loads((ROOT / "docs/pilot/lr_table_v1.json").read_text())
    b = p1["batch"]
    eff = max(abs(b["tps_4096"] - b["base"]), abs(b["tps_16384"] - b["base"]))
    span = abs(b["tps_16384"] - b["tps_4096"])
    two_sd = 2 * p1["noise"]["pooled_rel_sd"] * b["base"]
    put("pilot1_batch_effect", eff, "docs/pilot/lr_table_v1.json", ".2f")       # largest deviation from the base batch
    put("pilot1_batch_ratio_to_2sd", eff / two_sd, "docs/pilot/lr_table_v1.json", ".1f")
    put("pilot1_batch_span", span, "docs/pilot/lr_table_v1.json", ".2f")
    put("pilot1_loss_tps4096", b["tps_4096"], "docs/pilot/lr_table_v1.json", ".3f")
    put("pilot1_loss_tps8192", b["base"], "docs/pilot/lr_table_v1.json", ".3f")
    put("pilot1_loss_tps16384", b["tps_16384"], "docs/pilot/lr_table_v1.json", ".3f")
    put("pilot1_lrfit_r2", p1["lr_fit"]["r2"], "docs/pilot/lr_table_v1.json", ".2f")
    put("pilot1_noise", p1["noise"]["pooled_rel_sd"], "docs/pilot/lr_table_v1.json")
    put("pilot1_noise_upper", p1["noise"]["upper95"], "docs/pilot/lr_table_v1.json")
    v1 = pd.read_csv(ROOT / "results" / "tables" / "runs.csv")
    # pilot v1 = runs under the build plan's batch rule: non-1024 sweep/probe/seed/bracket runs, plus its own
    # batch checks at >= 8192 tokens per step (the later batch study used 512-4096 only)
    v1 = v1[((v1.tps != cfg.batch.tps_min) & v1.kind.isin(["sweep", "probe", "seed", "bracket"]))
            | ((v1.kind == "batchchk") & (v1.tps >= 8192))]
    put("pilot1_steps_min", int(v1.steps.min()), "results/tables/runs.csv")
    put("pilot1_steps_max", int(v1.steps.max()), "results/tables/runs.csv")

    bs = json.loads((ROOT / "docs/pilot/batch_study.json").read_text())
    put("batch_chosen", bs["chosen_tps"], "docs/pilot/batch_study.json")
    for k, v in bs["regret"].items():
        put(f"batch_regret_{k}", v, "docs/pilot/batch_study.json")

    p2 = json.loads((ROOT / "docs/pilot/lr_table.json").read_text())
    m = p2["lr_model"]
    for k in ("c0", "c1", "c2"):
        put(f"pilot2_lr_{k}", m[k], "docs/pilot/lr_table.json", ".3f")
    put("pilot2_lr_r2", m["r2"], "docs/pilot/lr_table.json", ".2f")
    put("pilot2_lr_cells", m["n_cells"], "docs/pilot/lr_table.json")
    put("pilot2_noise", p2["noise"]["pooled_rel_sd"], "docs/pilot/lr_table.json")
    put("pilot2_noise_upper", p2["noise"]["upper95"], "docs/pilot/lr_table.json")
    for c in p2["noise"]["cells"]:
        put(f"pilot2_noise_{c['C']:.0e}".replace("+", ""), c["rel_sd"], "docs/pilot/lr_table.json")

    # summaries of the addendum tables (audit, F3): where the surface misfits, and leave-one-out spreads
    T = ROOT / "results" / "tables"
    if (T / "step_audit.csv").exists():
        a = pd.read_csv(T / "step_audit.csv")
        a = a[a.data == "original"]
        short, long_ = a[a.short], a[~a.short]
        put("audit_n_short", int(len(short)), "results/tables/step_audit.csv")
        put("audit_n_short_under2", int((short.residual_pct > 2).sum()), "results/tables/step_audit.csv")
        put("audit_rms_short", float((short.residual_pct ** 2).mean() ** 0.5) / 100, "results/tables/step_audit.csv")
        put("audit_rms_long", float((long_.residual_pct ** 2).mean() ** 0.5) / 100, "results/tables/step_audit.csv")
        for C, g in a.groupby("C"):
            put(f"audit_resid_mean_{C:.0e}".replace("+", ""), float(g.residual_pct.mean()) / 100, "results/tables/step_audit.csv")
        top = a.sort_values("residual_pct", ascending=False).head(3)
        for i, r in enumerate(top.itertuples(), 1):
            put(f"audit_top{i}_resid", float(r.residual_pct) / 100, "results/tables/step_audit.csv")
            put(f"audit_top{i}_steps", int(r.steps), "results/tables/step_audit.csv")
        put("audit_short_resid_min", float(short.residual_pct.min()) / 100, "results/tables/step_audit.csv")
        put("audit_short_resid_max", float(short.residual_pct.max()) / 100, "results/tables/step_audit.csv")
    if (T / "leave_one_out.csv").exists():
        lo = pd.read_csv(T / "leave_one_out.csv")
        for (dname, m), g in lo.groupby(["data", "method"]):
            g = g[g.point.notna()]
            put(f"loo_{dname}_{m}_min", float(g.point.min()), "results/tables/leave_one_out.csv", ".3f")
            put(f"loo_{dname}_{m}_max", float(g.point.max()), "results/tables/leave_one_out.csv", ".3f")

    # values the final report's tables quote (scripts/make_final_report.py), each from its own table or file
    for L, dd in cfg.model.sizes:
        n = n_params(L, dd, cfg.context, 27)
        for k in ("N_nonemb", "N_emb", "N_total"):
            put(f"size_{L}x{dd}_{k}", int(n[k]), "src/scalemini/flops.py")
        put(f"size_{L}x{dd}_fpt", int(fpt(L, dd, cfg.context, 27)), "src/scalemini/flops.py")
        put(f"size_{L}x{dd}_heads", dd // cfg.model.head_dim, "config.yaml")
    iso = pd.read_csv(T / "isoflop_vertices.csv")
    for r in iso.itertuples():
        c = f"{r.C:.0e}".replace("+", "")
        put(f"iso_{c}_n_sizes", int(r.n_sizes), "results/tables/isoflop_vertices.csv")
        if r.interior:
            put(f"iso_{c}_N_opt", float(r.N_opt), "results/tables/isoflop_vertices.csv", ".0f")
            put(f"iso_{c}_D_opt_M", float(r.D_opt) / 1e6, "results/tables/isoflop_vertices.csv", ".1f")
    bn = pd.read_csv(T / "budget_noise.csv")
    for r in bn.itertuples():
        c = f"{r.C:.0e}".replace("+", "")
        put(f"bn_{c}_cells", int(r.n_cells), "results/tables/budget_noise.csv")
        put(f"bn_{c}_seeds", int(r.seeds_per_cell), "results/tables/budget_noise.csv")
        put(f"bn_{c}_df", int(r.df), "results/tables/budget_noise.csv")
        put(f"bn_{c}_upper95", float(r.upper95), "results/tables/budget_noise.csv")
    gc = pd.read_csv(T / "grid_cells.csv")
    steps = pd.read_csv(T / "grid_runs.csv").groupby(["C", "L", "d"]).steps.first()
    for r in gc.itertuples():
        key = f"cell_{r.C:.0e}_{r.L}x{r.d}".replace("+", "")
        put(key + "_loss", float(r.val_loss_final), "results/tables/grid_cells.csv")
        put(key + "_D_M", float(r.D_used) / 1e6, "results/tables/grid_cells.csv", ".2f")
        put(key + "_steps", int(steps[(r.C, r.L, r.d)]), "results/tables/grid_runs.csv")
        put(key + "_seeds", int(r.n_seeds), "results/tables/grid_cells.csv")
        if pd.notna(r.rel_sd):
            put(key + "_sd", float(r.rel_sd), "results/tables/grid_cells.csv")
    for k, v in (("cfg_beta1", cfg.optimizer.betas[0]), ("cfg_beta2", cfg.optimizer.betas[1]),
                 ("cfg_weight_decay", cfg.optimizer.weight_decay), ("cfg_grad_clip", cfg.optimizer.grad_clip),
                 ("cfg_final_lr_fraction", cfg.schedule.final_lr_fraction),
                 ("cfg_warmup_min_steps", cfg.schedule.warmup_min_steps),
                 ("cfg_warmup_min_frac", cfg.schedule.warmup_min_frac),
                 ("cfg_warmup_max_frac", cfg.schedule.warmup_max_frac), ("cfg_init_std", cfg.model.init_std),
                 ("cfg_head_dim", cfg.model.head_dim), ("cfg_mlp_ratio", cfg.model.mlp_ratio),
                 ("cfg_huber_delta", cfg.fits.huber_delta), ("cfg_n_interim", cfg.eval.n_interim),
                 ("cfg_interim_chars", cfg.eval.interim_chars), ("cfg_D_min_M", int(cfg.grid.D_min / 1e6))):
        put(k, v, "config.yaml", "s" if isinstance(v, str) else None)
    put("add_runs_done", int(len(list((ROOT / "results" / "runs").glob("addendum_*.json")))), "results/runs/addendum_*.json")
    rt = pd.read_csv(T / "range_table.csv")
    rt = rt[rt.point.notna() & rt.lo.notna()]
    put("range_n_excl_05", int((rt.lo > 0.5).sum()), "results/tables/range_table.csv")
    put("range_n_with_interval", int(len(rt)), "results/tables/range_table.csv")
    tl = pd.read_csv(T / "test_loss.csv")
    put("val_bpc_min", float(tl.val_loss_final.min() / math.log(2)), "results/tables/test_loss.csv", ".3f")
    put("test_bpc_min", float(tl.test_loss.min() / math.log(2)), "results/tables/test_loss.csv", ".3f")

    cal = json.loads(next((ROOT / "docs/calib").glob("*_calibration.json")).read_text())
    put("env_physical_cores", int(cal["physical_cores"]), "docs/calib/*_calibration.json")
    put("calib_k", cal["chosen"]["k"], "docs/calib/*_calibration.json")
    put("calib_t", cal["chosen"]["t"], "docs/calib/*_calibration.json")

    path = ROOT / "results" / "facts.json"
    facts = json.loads(path.read_text(encoding="utf-8"))
    facts["facts"].update(F)
    path.write_text(json.dumps(facts, indent=1, default=float), encoding="utf-8")
    print(f"added {len(F)} design facts")


if __name__ == "__main__":
    main()
