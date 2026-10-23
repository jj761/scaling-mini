"""Add design, pilot and calibration numbers to results/facts.json (keys design_*, pilot*_, batch_*, calib_*),
each with its source file, so the report and slides can quote them and still pass check-numbers.

    python scripts/design_facts.py        (run after tasks.py analyze, which rewrites facts.json)
"""
from __future__ import annotations

import json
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

    cal = json.loads(next((ROOT / "docs/calib").glob("*_calibration.json")).read_text())
    put("calib_k", cal["chosen"]["k"], "docs/calib/*_calibration.json")
    put("calib_t", cal["chosen"]["t"], "docs/calib/*_calibration.json")

    path = ROOT / "results" / "facts.json"
    facts = json.loads(path.read_text(encoding="utf-8"))
    facts["facts"].update(F)
    path.write_text(json.dumps(facts, indent=1, default=float), encoding="utf-8")
    print(f"added {len(F)} design facts")


if __name__ == "__main__":
    main()
