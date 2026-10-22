"""Figures 1-10 (build plan 9.3), drawn only from results/tables and results/runs.

Colour-blind-safe palette (Okabe-Ito), log axes stated, units on every axis, intervals described in
captions (written to results/figures/captions.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from .analysis import CONVENTIONS, HEADLINE, HOFFMANN_A, KAPLAN_A, RESULTS  # noqa: E402
from .fits import predict  # noqa: E402

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LOSS = "validation loss (nats/char)"


def paper_points(path: Path | None = None) -> dict:
    """{row id: (point, lo, hi)} from docs/PAPER_EXTRACTION.csv: the first number of value_as_printed and, when
    printed, the bracket that follows it (lo/hi are NaN otherwise)."""
    import csv
    import re
    path = path or RESULTS.parent / "docs" / "PAPER_EXTRACTION.csv"
    out = {}
    for row in csv.DictReader(Path(path).open(encoding="utf-8")):
        if row["status"] not in ("VERIFIED", "CORRECTED"):
            continue
        m = re.search(r"(\d+\.\d+)(?:\s*\((\d+\.\d+),\s*(\d+\.\d+)\))?", row["value_as_printed"])
        if m:
            pt = float(m.group(1))
            lo, hi = (float(m.group(2)), float(m.group(3))) if m.group(2) else (np.nan, np.nan)
            out[row["id"]] = (pt, lo, hi)
    return out


def _tidy(ax, logx: bool = True, logy: bool = False):
    """Plain tick labels: no minor labels on log x; decimal labels on log y."""
    if logx:
        ax.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        f = FuncFormatter(lambda v, _: f"{v:.2f}")
        ax.yaxis.set_major_formatter(f)
        ax.yaxis.set_minor_formatter(f)


def _save(fig, out: Path, name: str, captions: dict, caption: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    captions[name] = caption


def make_all(results: Path = RESULTS) -> list[str]:
    results = Path(results)
    T = results / "tables"
    out = results / "figures"
    caps: dict[str, str] = {}
    g = pd.read_csv(T / "grid_cells.csv")         # cell means over seed replicates
    g_runs = pd.read_csv(T / "grid_runs.csv")
    surf = pd.read_csv(T / "surface_params.csv").set_index("convention")
    p = surf.loc[HEADLINE][["E", "A", "B", "alpha", "beta"]].to_dict()
    ex = pd.read_csv(T / "exponents.csv").set_index("quantity")
    iso = pd.read_csv(T / "isoflop_vertices.csv")
    fr = pd.read_csv(T / "frontier.csv")
    budgets = sorted(g.C.unique())
    color = {c: OKABE[i % len(OKABE)] for i, c in enumerate(budgets)}

    # Fig 3: IsoFLOP curves
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, c in enumerate(budgets):
        s = g[g.C == c].sort_values("N_nonemb")
        ax.plot(s.N_nonemb, s.val_loss_final, MARKERS[i % 7], color=color[c], label=f"C = {c:.0e} FLOPs")
        if len(s) >= 3:
            x = np.log(s.N_nonemb)
            c2, c1, c0 = np.polyfit(x, s.val_loss_final, 2)
            xx = np.linspace(x.min(), x.max(), 100)
            ax.plot(np.exp(xx), c2 * xx ** 2 + c1 * xx + c0, "-", color=color[c], lw=1)
        v = iso[iso.C == c]
        if len(v) and np.isfinite(v.N_opt.iloc[0]):
            ok = bool(v.interior.iloc[0])
            n = v.N_opt.iloc[0]
            if s.N_nonemb.min() / 10 < n < s.N_nonemb.max() * 10:
                ax.axvline(n, color=color[c], ls="-" if ok else ":", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("non-embedding parameters N (log scale)"); ax.set_ylabel(LOSS)
    _tidy(ax); ax.legend(fontsize=8); ax.set_title("IsoFLOP curves")
    _save(fig, out, "fig3_isoflop", caps, "Final validation loss against N at each compute budget (geometric "
          "mean over seed replicates: 6 seeds at 1e12 and 3e12, 4 at 1e13, 2 at 3e13, 1 at 1e14); lines are "
          "parabolas in log N; vertical lines mark parabola minima (solid: strictly inside the tested sizes, "
          "accepted under R6; dotted: not accepted).")

    # Fig 4: N_opt and D_opt vs C with reference slopes
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    a = ex.loc[f"a_{HEADLINE}"]; b = ex.loc[f"b_{HEADLINE}"]
    for axi, col, q, lab in ((axs[0], "N_opt", a, "N_opt (non-emb. params)"), (axs[1], "D_opt", b, "D_opt (chars)")):
        axi.plot(fr.C, fr[col], "o-", color=OKABE[0], label=f"surface frontier, slope {q.point:.3f} "
                 f"[{q.headline_lo:.3f}, {q.headline_hi:.3f}]")
        acc = iso[iso.interior.astype(bool)]
        if len(acc):
            axi.plot(acc.C, acc[col], "s", color=OKABE[1], label="IsoFLOP minima (accepted)")
        c0, y0 = fr.C.iloc[0], fr[col].iloc[0]
        refs = ((KAPLAN_A, 1 - KAPLAN_A) if col == "N_opt" else (1 - KAPLAN_A, KAPLAN_A))
        for slope, name, ls in ((refs[0], "Kaplan", "--"), (0.5, "Hoffmann", ":")):
            cc = np.array([fr.C.min(), fr.C.max()])
            axi.plot(cc, y0 * (cc / c0) ** slope, ls, color="gray", label=f"{name} slope {slope:.2f}")
        axi.set_xscale("log"); axi.set_yscale("log"); axi.set_xlabel("compute C (FLOPs, log scale)")
        axi.set_ylabel(lab + " (log scale)"); axi.legend(fontsize=7)
    _save(fig, out, "fig4_allocation", caps, "Compute-optimal N and D against C from the fitted surface "
          "(exact FLOPs, non-embedding N), with 95% bootstrap intervals for the slopes in the legend, accepted "
          "IsoFLOP minima, and reference slopes anchored at our smallest budget: Kaplan 0.73 / 0.27 (Kaplan et al. "
          "2020, Table 6, against batch-adjusted compute) and Hoffmann 0.5 (Hoffmann et al. 2022, Table 2).")

    # Fig 1 & 2: slices (or surface-implied curves if no slices)
    pl_path = T / "powerlaws.csv"
    pl = pd.read_csv(pl_path).set_index("slice") if pl_path.exists() and pl_path.stat().st_size > 5 else None
    runs = pd.read_csv(T / "runs.csv")
    sl = runs[(runs.kind == "slice") & (runs.status == "done")]
    for name, xcol, xl, fname in (("L_vs_N", "N_nonemb", "non-embedding parameters N (log scale)", "fig1_loss_vs_N"),
                                  ("L_vs_D", "D_used", "training characters D (log scale)", "fig2_loss_vs_D")):
        fig, ax = plt.subplots(figsize=(5.4, 4))
        if pl is not None and name in pl.index:
            slm = sl.groupby(["L", "d", "D_used"], as_index=False).agg(
                val_loss_final=("val_loss_final", lambda x: float(np.exp(np.log(x).mean()))),
                N_nonemb=("N_nonemb", "first"))
            if name == "L_vs_N":
                dsh = slm.groupby("D_used").size().idxmax()
                s = slm[slm.D_used == dsh]
            else:
                s = slm[(slm.L == 4) & (slm.d == 80)]
            s = s.sort_values(xcol)
            r = pl.loc[name]
            ax.plot(s[xcol], s.val_loss_final, "o", color=OKABE[0], label="runs")
            xx = np.geomspace(s[xcol].min(), s[xcol].max(), 50)
            ax.plot(xx, r.c_no_offset * xx ** -r.alpha_no_offset, "--", color=OKABE[1],
                    label=f"pure power law, exponent {r.alpha_no_offset:.3f}")
            ax.plot(xx, r.E_offset + r.c_offset * xx ** -r.alpha_offset, "-", color=OKABE[2], lw=1,
                    label=f"with offset E={r.E_offset:.2f}, exponent {r.alpha_offset:.3f}")
            ax.set_title(f"{name.replace('_', ' ')}: {r.R1}", fontsize=9)
        else:
            ax.text(0.5, 0.5, "Tier 2 slice not run", ha="center", transform=ax.transAxes)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel(LOSS + " (log scale)")
        _tidy(ax, logy=True); ax.legend(fontsize=8)
        _save(fig, out, fname, caps, f"Final validation loss against {xcol} on the Tier 2 slice with a pure power-law "
              "fit (no offset), for comparison with Kaplan's form; title states rule R1.")

    # Fig 5: surface residuals
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    res = np.log(g.val_loss_final) - np.log(predict(p, g.N_nonemb, g.D_used))
    for axi, col, lab in ((axs[0], "N_nonemb", "N (log scale)"), (axs[1], "D_used", "D (chars, log scale)")):
        for i, c in enumerate(budgets):
            m = g.C == c
            axi.plot(g[col][m], 100 * res[m], MARKERS[i % 7], color=color[c], label=f"{c:.0e}")
        axi.axhline(0, color="k", lw=0.6); axi.set_xscale("log"); axi.set_xlabel(lab); _tidy(axi)
        axi.set_ylabel("residual, log(obs/fit) x 100 (%)")
    axs[0].legend(fontsize=7, title="budget")
    _save(fig, out, "fig5_residuals", caps, "Relative residuals of the parametric surface (headline convention). "
          "Systematic patterns show where the form fails.")

    # Fig 6: a under four conventions
    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = list(CONVENTIONS)
    for i, c in enumerate(names):
        r = ex.loc[f"a_{c}"]
        ax.errorbar(i, r.point, yerr=[[r.point - r.headline_lo], [r.headline_hi - r.point]], fmt="o",
                    color=OKABE[i], capsize=4)
    for y, lab, ls in ((KAPLAN_A, "Kaplan 0.73", "--"), (HOFFMANN_A, "Hoffmann 0.5", ":")):
        ax.axhline(y, color="gray", ls=ls, lw=0.8); ax.text(len(names) - 0.5, y, lab, fontsize=7, va="bottom")
    ax.set_xticks(range(len(names)), [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("a in N_opt ~ C^a"); ax.set_title("Counting conventions (RQ4)")
    _save(fig, out, "fig6_conventions", caps, "Frontier exponent a under each parameter/compute counting convention "
          "with 95% bootstrap intervals (see exponents.csv for which interval type is used).")

    # Fig 7: seed noise from the grid replicates
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [3, 1.3]})
    rep = g[g.n_seeds > 1].reset_index(drop=True)
    for i, r in rep.iterrows():
        vals = np.array([float(v) for v in str(r.losses).split(";")])
        axs[0].plot([i] * len(vals), 100 * (vals / np.exp(np.log(vals).mean()) - 1), "o", ms=3,
                    color=color[r.C], alpha=0.8)
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xticks(range(len(rep)), [f"{r.C:.0e} ({r.L},{r.d})" for _, r in rep.iterrows()], rotation=90, fontsize=6)
    axs[0].set_ylabel("seed loss / cell mean - 1 (%)"); axs[0].set_title("Seed-to-seed spread per cell")
    nb = pd.read_csv(T / "budget_noise.csv")
    own = nb[nb.df > 0]
    axs[1].errorbar(own.C, 100 * own.pooled_rel_sd, yerr=[np.zeros(len(own)), 100 * (own.upper95 - own.pooled_rel_sd)],
                    fmt="o", color=OKABE[0], capsize=3)
    axs[1].set_xscale("log"); axs[1].set_xlabel("budget C (FLOPs, log scale)"); axs[1].set_ylabel("pooled seed sd (%)")
    axs[1].axhline(1.0, color="gray", ls=":", lw=0.8); axs[1].set_title("per budget (R5 line at 1%)", fontsize=9)
    _save(fig, out, "fig7_seed_noise", caps, "Left: each seed's final loss relative to its cell's geometric mean, "
          "for every replicated grid cell (different init and data-order seeds). Right: pooled seed sd per budget "
          "with its chi-square 95% upper bound; shorter runs (smaller budgets) are noisier, which is why they have "
          "more replicates.")

    # Fig 8: training and validation curves at one budget
    fig, ax = plt.subplots(figsize=(6.4, 4))
    c8 = 1e13 if 1e13 in budgets else budgets[0]
    one_seed = g_runs.sort_values("seed_init").drop_duplicates(["C", "L", "d"])
    for i, (_, r) in enumerate(one_seed[one_seed.C == c8].sort_values("N_nonemb").iterrows()):
        rec = json.loads((results / "runs" / f"{r.run_id}.json").read_text())
        tc = np.array(rec["train_loss_curve"]); vc = np.array(rec["val_loss_curve"])
        if len(tc):
            ax.plot(tc[:, 0] * rec["tps"], tc[:, 1], "-", color=OKABE[i % 8], lw=0.8, alpha=0.6)
        if len(vc):
            ax.plot(vc[:, 0] * rec["tps"], vc[:, 1], "o", color=OKABE[i % 8], ms=3,
                    label=f"({rec['L']},{rec['d']}) N={rec['N_nonemb']:.3g}")
    ax.set_xscale("log"); _tidy(ax); ax.set_xlabel("characters seen (log scale)"); ax.set_ylabel("loss (nats/char)")
    ax.set_ylim(top=3.4); ax.legend(fontsize=7); ax.set_title(f"Training (lines) and validation (dots), C = {c8:.0e}")
    _save(fig, out, "fig8_curves", caps, "Training loss (lines) and intermediate validation loss on the 256k-char "
          "sub-slice (dots) for every size at one budget (first seed of each cell).")

    # Fig 10: comparison chart (paper values read from the verified extraction sheet)
    pts = paper_points()
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    r = ex.loc[f"a_{HEADLINE}"]; ri = ex.loc["a_isoflop"]
    rows = [("ours: surface frontier", r.point, r.headline_lo, r.headline_hi, OKABE[0]),
            ("ours: IsoFLOP", ri.point, ri.headline_lo, ri.headline_hi, OKABE[1])]
    rows += [(lab, *pts[k], "gray") for lab, k in (
        ("Kaplan, fixed-batch compute (Fig. 14)", "K6"), ("Kaplan, batch-adjusted C_min (Table 6)", "K5"),
        ("Porian, reproducing Kaplan, OWT2 (Table 1)", "P2"), ("Porian, after corrections, OWT2 (Table 1)", "P6"),
        ("Hoffmann approach 2, IsoFLOP (Table 2)", "H2"), ("Hoffmann approach 3, parametric (Table 2)", "H3"))]
    for i, (lab, pt, lo, hi, col) in enumerate(rows):
        if not np.isfinite(pt):
            continue
        lo = lo if np.isfinite(lo) else pt
        hi = hi if np.isfinite(hi) else pt
        ax.errorbar(pt, i, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o" if i < 2 else "D", color=col,
                    capsize=3)
        if lo > pt or hi < pt:   # printed interval does not contain the printed point (Hoffmann approach 3)
            ax.hlines(i, lo, hi, color=col, lw=2.5)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.axvline(0.5, color="gray", ls=":", lw=0.7)
    ax.set_xlabel("a in N_opt ~ C^a")
    ax.set_title("Paper values verified in the PDFs; scale, data and tokenizer differ", fontsize=8)
    _save(fig, out, "fig10_comparison", caps, "Our frontier and IsoFLOP exponents (95% bootstrap intervals) beside "
          "published values read from the PDFs (docs/PAPER_EXTRACTION.csv): Porian and Hoffmann intervals are as "
          "printed (Porian: the bracket printed beside each estimate in Table 1; Hoffmann: 10th-90th percentiles). Kaplan's fixed-batch 0.88 "
          "uses the same compute definition as ours; 0.73 uses batch-adjusted compute. Not directly comparable: tiny "
          "scale, character-level data, one corpus.")

    (out / "captions.md").write_text("\n".join(f"- **{k}**: {v}" for k, v in sorted(caps.items())) + "\n",
                                     encoding="utf-8")
    return sorted(caps)
