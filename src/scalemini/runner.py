"""Local process pool for runs: one worker subprocess per run, exclusive lock files, skip finished
runs, resume interrupted ones, one logged rerun at half LR for a diverged run.

Each worker is `python -m scalemini.train`, started with OMP/MKL thread variables already set, so
torch picks up the thread count at import.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import ROOT
from .grid import RunSpec

POLL_S = 1.0
STALE_FACTOR = 3.0


def _paths(out: Path, rid: str) -> dict:
    return {k: out / sub / f"{rid}{ext}" for k, sub, ext in
            [("rec", "runs", ".json"), ("lock", "locks", ".lock"), ("spec", "specs", ".json"),
             ("log", "logs", ".log"), ("hb", "heartbeat", ".json")]}


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def record(out: Path, rid: str) -> dict | None:
    p = _paths(Path(out), rid)["rec"]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def acquire(out: Path, rid: str) -> bool:
    """Create the run's lock file exclusively. A lock whose pid is dead is removed and retaken."""
    lock = _paths(out, rid)["lock"]
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = json.loads(lock.read_text(encoding="utf-8")).get("pid", -1)
            except (OSError, ValueError):
                pid = -1
            if pid > 0 and _pid_alive(pid):
                return False
            lock.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as fh:
            json.dump({"pid": os.getpid(), "time": time.time()}, fh)
        return True
    return False


def release(out: Path, rid: str) -> None:
    _paths(out, rid)["lock"].unlink(missing_ok=True)


def _launch(spec: RunSpec, out: Path, threads: int) -> subprocess.Popen:
    p = _paths(out, spec.run_id)
    for k in ("spec", "log"):
        p[k].parent.mkdir(parents=True, exist_ok=True)
    p["spec"].write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONPATH=str(ROOT / "src"))
    log = open(p["log"], "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "scalemini.train", str(p["spec"]),
                             "--threads", str(threads), "--out", str(out)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    proc._log = log  # closed when the process is reaped
    # the lock records the worker's pid, so a crashed worker's lock is detectably stale
    p["lock"].write_text(json.dumps({"pid": proc.pid, "time": time.time()}), encoding="utf-8")
    return proc


def rerun_spec(spec: RunSpec) -> RunSpec:
    """The single allowed rerun of a diverged run: same everything, half the peak LR."""
    return dataclasses.replace(spec, peak_lr=spec.peak_lr / 2)


def run_queue(specs: list[RunSpec], workers: int = 1, threads: int = 1, out: Path = ROOT / "results",
              rerun_diverged: bool = True, verbose: bool = True) -> dict:
    """Run every spec that has no finished record, at most `workers` at a time, in list order."""
    out = Path(out)
    queue = list(specs)
    running: dict[str, tuple[RunSpec, subprocess.Popen]] = {}
    reruns = _load_reruns(out)
    summary = {"done": 0, "diverged": 0, "failed": 0, "skipped": 0, "reruns": 0}
    while queue or running:
        while queue and len(running) < workers:
            spec = queue.pop(0)
            rid = spec.run_id
            rec = record(out, rid)
            if rec is not None:
                summary["skipped"] += 1
                queue[:0] = _maybe_rerun(spec, rec, reruns, out, rerun_diverged, summary)
                continue
            if not acquire(out, rid):
                summary["skipped"] += 1
                continue
            running[rid] = (spec, _launch(spec, out, threads))
            if verbose:
                print(f"[start] {rid}", flush=True)
        time.sleep(POLL_S)
        for rid, (spec, proc) in list(running.items()):
            if proc.poll() is None:
                continue
            proc._log.close()
            release(out, rid)
            del running[rid]
            rec = record(out, rid)
            if rec is None:
                summary["failed"] += 1
                if verbose:
                    print(f"[FAIL]  {rid} exit={proc.returncode}; see logs/{rid}.log", flush=True)
                continue
            summary[rec["status"]] += 1
            if verbose:
                print(f"[{rec['status']}] {rid} val={rec['val_loss_final']} "
                      f"wall={rec['wall_seconds']:.0f}s", flush=True)
            queue[:0] = _maybe_rerun(spec, rec, reruns, out, rerun_diverged, summary)
    return summary


def _load_reruns(out: Path) -> dict:
    p = out / "reruns.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _maybe_rerun(spec, rec, reruns, out, enabled, summary) -> list[RunSpec]:
    if not enabled or rec["status"] != "diverged" or spec.run_id in reruns.values():
        return []
    if spec.run_id in reruns:
        return [] if record(out, reruns[spec.run_id]) else [rerun_spec(spec)]
    new = rerun_spec(spec)
    reruns[spec.run_id] = new.run_id
    (out / "reruns.json").write_text(json.dumps(reruns, indent=1), encoding="utf-8")
    summary["reruns"] += 1
    return [new]


def status(specs: list[RunSpec], out: Path = ROOT / "results") -> list[dict]:
    """Per spec: done / diverged / running / stale / interrupted / missing."""
    out = Path(out)
    rows = []
    for s in specs:
        p = _paths(out, s.run_id)
        rec = record(out, s.run_id)
        if rec is not None:
            st = rec["status"]
        elif p["lock"].exists():
            hb = json.loads(p["hb"].read_text(encoding="utf-8")) if p["hb"].exists() else None
            pid = json.loads(p["lock"].read_text(encoding="utf-8")).get("pid", -1)
            if not _pid_alive(pid):
                st = "stale"
            elif hb and hb["step"] > 0:
                rate = (time.time() - p["lock"].stat().st_mtime) / hb["step"]
                interval = rate * max(1, s.steps // 100)
                st = "stale" if time.time() - hb["time"] > STALE_FACTOR * interval + 60 else "running"
            else:
                st = "running"
        elif (out / "ckpt" / s.run_id / "last.pt").exists():
            st = "interrupted"
        else:
            st = "missing"
        rows.append({"run_id": s.run_id, "kind": s.kind, "C": s.C, "L": s.L, "d": s.d,
                     "status": st, "val_loss_final": rec and rec.get("val_loss_final")})
    return rows
