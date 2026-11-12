"""Diagrams for the final report and presentation (our own drawings, from the project's files):
figR1 methodology flow, figR2 model architecture, figR3 experiment grid, figR4 pilot batch-size effect.

    python scripts/make_report_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scalemini.config import load_config  # noqa: E402

FIG = ROOT / "results" / "figures"
INK, TEAL, AMBER, GREY, TINT, LINE = "#1B2A34", "#127C7C", "#D9902B", "#5B6770", "#EEF3F4", "#9FB3B8"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300})


def box(ax, x, y, w, h, title, sub="", fc=TINT, ec=LINE, tc=INK, bold=True, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc=fc, ec=ec, lw=1.1))
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 2, color=GREY if fc == TINT else tc,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, color=GREY):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=color, shrinkA=0, shrinkB=0))


def methodology(F):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    w, h, gap = 2.95, 0.78, 0.42
    phases = [("1  Design", 0.1), ("2  Experiment", 0.1 + w + gap), ("3  Analysis and verification", 0.1 + 2 * (w + gap))]
    for name, x in phases:
        ax.text(x, 4.38, name, fontsize=10.5, fontweight="bold", color=TEAL, va="center")
        ax.plot([x, x + w], [4.2, 4.2], color=TEAL, lw=1.4)
    col = [
        [("text8 corpus", "100M chars, 27 symbols; 90/5/5M split"), ("GPT model + exact FLOP count", "8 sizes; 3(2N + 2·L·ctx·d + 2·V·d)"),
         ("Pilot studies", "throughput, LR model, batch, seed noise"), ("Freeze the protocol", "design + rules R1–R6 (protocol-v1)")],
        [("Compute grid", f"{F['design_cells']} cells: 5 budgets x 8 sizes"), ("Train every cell", f"{F['design_grid_runs']} runs with seeds + {F['design_slice_runs']} slices"),
         ("Run records", "one JSON per run: loss, curves, commit"), ("Declared addendum", f"{F['design_addendum_runs']} runs, written down before running")],
        [("Fit scaling laws", "loss surface frontier + IsoFLOP minima"), ("Uncertainty", "noise and case bootstraps, 95% intervals"),
         ("Decision rules", "pre-registered wording (R3, R5, R6)"), ("Verify", "paper values, audit, fresh-clone rebuild")],
    ]
    ys = [3.25, 2.27, 1.29, 0.31]
    for c, (_, x) in enumerate(phases):
        for r, (t, s) in enumerate(col[c]):
            hi = (c == 0 and r == 3)
            box(ax, x, ys[r], w, h, t, s, fc=TEAL if hi else TINT, ec=TEAL if hi else LINE, tc="white" if hi else INK)
            if r < 3:
                arrow(ax, (x + w / 2, ys[r]), (x + w / 2, ys[r + 1] + h))
    for (_, x), (_, nx) in zip(phases, phases[1:]):
        mid = x + w + gap / 2
        ax.plot([x + w, mid, mid], [ys[3] + h / 2, ys[3] + h / 2, ys[0] + h / 2], color=TEAL, lw=1.3)
        arrow(ax, (mid, ys[0] + h / 2), (nx, ys[0] + h / 2), TEAL)
    fig.savefig(FIG / "figR1_methodology.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture(cfg):
    fig, ax = plt.subplots(figsize=(6.2, 6.6))
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 6.9)
    ax.axis("off")
    cx, w = 3.1, 3.4
    x0 = cx - w / 2
    items = [(0.1, "Input: 128 characters", "each an index 0-26 (a-z and space)", TINT),
             (0.95, "Token embedding + position embedding", "27 x d table + 128 x d table", TINT),
             (4.95, "Final LayerNorm", "", TINT),
             (5.75, "Output head (tied to the token embedding)", "27 scores -> softmax -> next character", TINT)]
    for y, t, s, fc in items:
        box(ax, x0, y, w, 0.62, t, s, fc=fc, fs=9.5)
    ax.add_patch(FancyBboxPatch((x0 - 0.35, 1.8), w + 0.7, 2.85, boxstyle="round,pad=0.01,rounding_size=0.08",
                                fc="white", ec=TEAL, lw=1.4, ls="--"))
    ax.text(x0 + w + 0.45, 4.45, "x L blocks", color=TEAL, fontsize=10, fontweight="bold", ha="left")
    blk = [(1.95, "LayerNorm -> causal self-attention", f"d/{cfg.model.head_dim} heads of size {cfg.model.head_dim}; cannot see the future"),
           (2.75, "add (residual)", ""),
           (3.25, "LayerNorm -> MLP", f"d -> {cfg.model.mlp_ratio}d -> d, GELU"),
           (4.05, "add (residual)", "")]
    for y, t, s in blk:
        hh = 0.62 if s else 0.36
        box(ax, x0 + 0.2, y, w - 0.4, hh, t, s, fc=TINT if s else "white", ec=LINE, fs=9.5 if s else 9, bold=bool(s))
    chain = [0.72, 0.95, 1.57, 1.95, 2.57, 2.75, 3.11, 3.25, 3.87, 4.05, 4.41, 4.95, 5.57, 5.75]
    for a, b in zip(chain[0::2], chain[1::2]):
        arrow(ax, (cx, a), (cx, b))
    ax.text(0.05, 6.75, "Pre-LayerNorm GPT, no biases, no dropout", fontsize=9, color=GREY)
    fig.savefig(FIG / "figR2_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid(cfg, F):
    gc = pd.read_csv(ROOT / "results" / "tables" / "grid_cells.csv")
    iso = pd.read_csv(ROOT / "results" / "tables" / "isoflop_vertices.csv")
    sizes = [tuple(s) for s in cfg.model.sizes]
    budgets = sorted(gc.C.unique())
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    for j, C in enumerate(budgets):
        for i, (L, d) in enumerate(sizes):
            m = gc[(gc.C == C) & (gc.L == L) & (gc.d == d)]
            if len(m):
                r = m.iloc[0]
                ax.add_patch(plt.Rectangle((i + 0.05, j + 0.08), 0.9, 0.84, fc=TINT, ec=LINE, lw=1))
                ax.text(i + 0.5, j + 0.66, f"{r.D_used / 1e6:.1f}M chars", ha="center", va="center", fontsize=8, color=INK)
                ax.text(i + 0.5, j + 0.40, f"{int(r.n_seeds)} seed" + ("s" if r.n_seeds > 1 else ""), ha="center",
                        va="center", fontsize=8, color=GREY)
            else:
                ax.add_patch(plt.Rectangle((i + 0.05, j + 0.08), 0.9, 0.84, fc="white", ec="#E1E6E8", lw=0.8, hatch="////"))
        row = iso[iso.C == C]
        if len(row) and bool(row.iloc[0].interior):
            import numpy as np
            Ns = [F[f"size_{L}x{d}_N_nonemb"] for L, d in sizes]
            x = np.interp(np.log(row.iloc[0].N_opt), np.log(Ns), np.arange(len(sizes))) + 0.5
            ax.plot([x], [j + 0.12], marker="^", ms=6, color=AMBER, zorder=5)
    ax.set_xlim(0, len(sizes))
    ax.set_ylim(0, len(budgets))
    ax.set_xticks([i + 0.5 for i in range(len(sizes))])
    ax.set_xticklabels([f"({L},{d})\n{F[f'size_{L}x{d}_N_nonemb']:,}" for L, d in sizes], fontsize=8.5)
    ax.set_yticks([j + 0.5 for j in range(len(budgets))])
    ax.set_yticklabels([f"{C:.0e}".replace("e+", "e") + " FLOPs" for C in budgets], fontsize=9)
    ax.set_xlabel("model size (L, d) and non-embedding parameters N")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.plot([], [], marker="^", ls="", color=AMBER, ms=7, label="IsoFLOP optimum (interpolated position)")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, fc="white", ec="#E1E6E8", hatch="////", label="infeasible: D < 1M or D > 90M"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=8.5)
    fig.savefig(FIG / "figR3_grid.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pilot(F):
    vals = [F["pilot1_loss_tps4096"], F["pilot1_loss_tps8192"], F["pilot1_loss_tps16384"]]
    two_sd = 2 * F["pilot1_noise"] * F["pilot1_loss_tps8192"]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.errorbar(range(3), vals, yerr=two_sd, fmt="o", ms=8, color=TEAL, ecolor=GREY, capsize=5, lw=1.2)
    ax.plot(range(3), vals, color=TEAL, lw=1, alpha=0.5)
    for i, v in enumerate(vals):
        ax.text(i + 0.09, v, f"{v:.3f}", ha="left", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["4,096", "8,192", "16,384"])
    ax.set_xlabel("characters per optimiser step (same model, same data)")
    ax.set_ylabel("validation loss (nats/char)")
    ax.set_xlim(-0.4, 2.6)
    ax.set_ylim(min(vals) - 0.08, max(vals) + 0.08)
    ax.text(0.02, 0.97, "error bars: ±2 sd of seed noise", transform=ax.transAxes, fontsize=8.5, color=GREY, va="top")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "figR4_pilot_batch.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def range_compact():
    """Every estimate of a grouped by method, with large labels (for slides)."""
    rt = pd.read_csv(ROOT / "results" / "tables" / "range_table.csv")
    rt = rt[rt.point.notna()]
    groups = [("a_surface", "loss surface"), ("a_isoflop", "IsoFLOP"), ("a_isoflop_local", "local IsoFLOP")]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for gi, (m, name) in enumerate(groups):
        g = rt[rt.method == m].reset_index(drop=True)
        for j, r in g.iterrows():
            y = gi + (j - (len(g) - 1) / 2) * (0.62 / max(len(g) - 1, 1))
            col = TEAL if r["data"] == "original" else AMBER
            if pd.notna(r["lo"]):
                ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=0.9, alpha=0.55)
            ax.plot([r["point"]], [y], "o", ms=4, color=col)
    for x, lab, ls in ((0.5, "0.5\nChinchilla", ":"), (0.73, "0.73\nKaplan", "--"), (0.88, "0.88 Kaplan,\nfixed batch", "-.")):
        ax.axvline(x, color=GREY, lw=1, ls=ls)
        ax.text(x, -0.72, lab, fontsize=8.5, color=GREY, va="bottom", ha="center", linespacing=1.1)
    ax.set_ylim(2.55, -0.55)
    ax.set_xlim(0.2, 1.22)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{name}\n({int((rt.method == m).sum())} estimates)" for m, name in groups], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("allocation exponent a (point and 95% interval)", fontsize=10.5)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.plot([], [], "o", color=TEAL, label="original grid")
    ax.plot([], [], "o", color=AMBER, label="grid + addendum")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9.5, frameon=False)
    fig.savefig(FIG / "figR5_range_compact.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    F = {k: v["value"] for k, v in json.loads((ROOT / "results/facts.json").read_text(encoding="utf-8"))["facts"].items()}
    cfg = load_config()
    methodology(F)
    architecture(cfg)
    grid(cfg, F)
    pilot(F)
    range_compact()
    print("wrote figR1-figR5")


if __name__ == "__main__":
    main()
