"""One training run: single pass, per-run schedule, checkpoint/resume, heartbeat, JSON record.

Run as a worker process (the runner sets OMP/MKL thread env vars before torch is imported):
    python -m scalemini.train <spec.json> --threads 1 [--out results]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, Config, config_hash, load_config
from .data import eval_starts, get_batch, load_meta, load_split, run_windows
from .flops import n_params, run_flops
from .grid import RunSpec
from .hostinfo import cpu_model
from .model import GPT, count_params, param_groups
from .schedule import lr_at

RESULTS = ROOT / "results"
EMA_BETA = 0.95
PILOT_KINDS = ("sweep", "bracket", "seed", "batchchk", "probe")   # also scored on the LR-selection slice


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


@torch.inference_mode()
def evaluate(model: GPT, arr: np.ndarray, starts: np.ndarray, ctx: int, batch: int = 64) -> float:
    """Mean cross-entropy (nats/char) over every target of the given windows."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(starts), batch):
        x, y = get_batch(arr, starts[i:i + batch], ctx)
        _, loss = model(x, y)
        total += loss.item() * y.numel()
        n += y.numel()
    model.train(was_training)
    return total / n


def build_model(spec: RunSpec, cfg: Config, V: int) -> GPT:
    torch.manual_seed(spec.seed_init)
    m = cfg.model
    return GPT(V, cfg.context, spec.L, spec.d, m.head_dim, m.mlp_ratio, m.init_std)


def train_run(spec: RunSpec, out_dir: Path = RESULTS, threads: int = 1, cfg: Config | None = None,
              fit_slice: tuple | None = None, interim_chars: int | None = None,
              stop_after_step: int | None = None) -> dict | None:
    """Train spec to completion (resuming if a checkpoint exists) and return its record.

    stop_after_step: save a checkpoint after that many steps and return None (resume testing).
    fit_slice / interim_chars override the config's evaluation slices (tests only).
    """
    cfg = cfg or load_config()
    out_dir = Path(out_dir)
    rid = spec.run_id
    rec_path = out_dir / "runs" / f"{rid}.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("status") in ("done", "diverged"):
            return rec
    torch.set_num_threads(threads)
    ctx = cfg.context
    V = load_meta()["vocab_size"]
    train, val = load_split("train"), load_split("val")
    fit_lo, fit_hi = fit_slice or cfg.eval.fit_slice
    fit_starts = eval_starts(fit_lo, fit_hi, ctx)
    interim_starts = eval_starts(fit_lo, fit_lo + (interim_chars or cfg.eval.interim_chars), ctx)

    B = spec.tps // ctx
    if B * ctx != spec.tps:
        raise ValueError(f"tps {spec.tps} not a multiple of ctx {ctx}")
    windows = run_windows(len(train), ctx, spec.seed_data, spec.steps * B).reshape(spec.steps, B)

    model = build_model(spec, cfg, V)
    opt = torch.optim.AdamW(param_groups(model, cfg.optimizer.weight_decay), lr=spec.peak_lr,
                            betas=(cfg.optimizer.betas[0], spec.beta2))
    ckpt_dir = out_dir / "ckpt" / rid
    last = ckpt_dir / "last.pt"
    st = {"step": 0, "train_curve": [], "val_curve": [], "ema": None, "ema_min": math.inf,
          "wall": 0.0, "lr_last": None}
    if last.exists():
        blob = torch.load(last, weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        st = blob["state"]

    n = cfg.eval.n_interim
    eval_at = {max(0, round(spec.steps * i / n) - 1) for i in range(1, n + 1)}
    log_every = max(1, spec.steps // 100)
    ckpt_every = max(1, spec.steps // 10)
    hb_path = out_dir / "heartbeat" / f"{rid}.json"
    status = "done"
    clock = [time.perf_counter()]
    model.train()

    def save_ckpt():
        st["wall"] += time.perf_counter() - clock[0]
        clock[0] = time.perf_counter()
        atomic_torch_save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "state": st})

    for step in range(st["step"], spec.steps):
        lr = lr_at(step, spec.steps, spec.warmup, spec.peak_lr, cfg.schedule.final_lr_fraction)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, windows[step], ctx)
        _, loss = model(x, y)
        lv = loss.item()
        if not math.isfinite(lv):
            status = "diverged"
            st["train_curve"].append([step, lv])
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip)
        opt.step()
        st["lr_last"] = lr
        st["ema"] = lv if st["ema"] is None else EMA_BETA * st["ema"] + (1 - EMA_BETA) * lv
        st["ema_min"] = min(st["ema_min"], st["ema"])
        if step % log_every == 0 or step == spec.steps - 1:
            st["train_curve"].append([step, lv])
        if step >= spec.steps // 10 and st["ema"] > 2 * st["ema_min"]:
            status = "diverged"
            break
        if step in eval_at:
            st["val_curve"].append([step, evaluate(model, val, interim_starts, ctx)])
        st["step"] = step + 1
        if st["step"] % max(1, spec.steps // 100) == 0:
            atomic_json(hb_path, {"run_id": rid, "step": st["step"], "steps": spec.steps,
                                  "time": time.time(), "pid": os.getpid()})
        if stop_after_step is not None and st["step"] == stop_after_step:
            save_ckpt()
            return None
        if st["step"] % ckpt_every == 0 and st["step"] < spec.steps:
            save_ckpt()

    st["wall"] += time.perf_counter() - clock[0]
    p = count_params(model)
    rec = spec.to_dict() | p | {
        "status": status, "ctx": ctx, "vocab": V, "n_head": spec.d // cfg.model.head_dim,
        "n_opt_steps": st["step"], "n_unique_windows": int(len(np.unique(windows[:st["step"]]))),
        "lr_last": st["lr_last"], "warmup_tokens": spec.warmup * spec.tps,
        "flops": run_flops(spec.L, spec.d, ctx, V, spec.D_used, cfg.model.mlp_ratio),
        "train_loss_curve": st["train_curve"], "val_loss_curve": st["val_curve"],
        "val_loss_final": None, "val_loss_lrsel": None, "fit_slice": [fit_lo, fit_hi],
        "wall_seconds": st["wall"], "threads": threads, "host": platform.node(),
        "cpu_model": cpu_model(), "torch_version": torch.__version__,
        "config_hash": config_hash(cfg), "git_commit": git_commit(),
        "analytic_params_match": p == n_params(spec.L, spec.d, ctx, V, cfg.model.mlp_ratio),
    }
    if status == "done":
        t_eval = time.perf_counter()
        rec["val_loss_final"] = evaluate(model, val, fit_starts, ctx)
        rec["val_bpc_final"] = rec["val_loss_final"] / math.log(2)
        if spec.kind in PILOT_KINDS:
            lo, hi = cfg.eval.lr_select_slice
            rec["val_loss_lrsel"] = evaluate(model, val, eval_starts(lo, hi, ctx), ctx)
        rec["final_eval_seconds"] = time.perf_counter() - t_eval
        atomic_torch_save(ckpt_dir / "final.pt", {"model": model.state_dict(), "spec": spec.to_dict()})
    atomic_json(rec_path, rec)
    if last.exists():
        last.unlink()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path, help="JSON file with RunSpec fields")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()
    spec = RunSpec.from_dict(json.loads(a.spec.read_text(encoding="utf-8")))
    env_threads = os.environ.get("OMP_NUM_THREADS")
    if env_threads is not None and int(env_threads) != a.threads:
        raise SystemExit(f"OMP_NUM_THREADS={env_threads} but --threads {a.threads}")
    rec = train_run(spec, a.out, a.threads)
    if torch.get_num_threads() != a.threads:
        raise SystemExit(f"torch threads {torch.get_num_threads()} != {a.threads}")
    print(json.dumps({"run_id": spec.run_id, "status": rec["status"],
                      "val_loss_final": rec["val_loss_final"], "wall_seconds": rec["wall_seconds"]}))


if __name__ == "__main__":
    main()
