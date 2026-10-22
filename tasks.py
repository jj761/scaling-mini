"""Project CLI. Usage: python tasks.py <command> [args]

Commands:
  setup | test [pytest args] | data [--verify] | probe | calibrate | pilot
  design            write docs/GRID.csv from config + docs/pilot/lr_table.json
  run [--tier N] [--grid CSV]  run GRID.csv (or another run list); Tier 1 first, LPT; resumable
  status            per-kind run status
  analyze [--B N]   fits, bootstrap, tables, figures, facts sheet
  samples           text samples from the largest model at each budget
  final-test        evaluate the test split once (needs docs/TEST_UNLOCKED)
  check-numbers F   every number in report F must trace to results/facts.json
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from scalemini.hostinfo import cpu_model, physical_cores  # noqa: E402

PACKAGES = ["torch", "numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest"]

SCRIPTS = {"probe": "probe.py", "calibrate": "calibrate.py", "pilot": "pilot.py",
           "final-test": "final_test.py", "check-numbers": "check_numbers.py"}
PENDING: dict[str, str] = {}
GRID_CSV = ROOT / "docs" / "GRID.csv"


def cmd_setup() -> int:
    """Record this machine's environment in docs/ENV_{host}.txt."""
    lines = [
        f"recorded_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"host: {platform.node()}",
        f"os: {platform.platform()}",
        f"python: {sys.version.split()[0]}",
        f"cpu_model: {cpu_model()}",
        f"logical_cores: {os.cpu_count()}",
        f"physical_cores: {physical_cores()}",
    ]
    for name in PACKAGES:
        try:
            mod = __import__(name)
            lines.append(f"{name}: {getattr(mod, '__version__', '?')}")
        except ImportError:
            lines.append(f"{name}: MISSING")
    try:
        import torch
        lines.append(f"torch_num_threads_default: {torch.get_num_threads()}")
        lines.append(f"torch_parallel_info: {torch.__config__.parallel_info().splitlines()[0:3]}")
    except ImportError:
        pass
    out = ROOT / "docs" / f"ENV_{platform.node()}.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out.relative_to(ROOT)}")
    return 0 if not any(l.endswith("MISSING") for l in lines) else 1


TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"   # VERIFY: source page mattmahoney.net/dc/textdata.html


def cmd_data(args: list[str]) -> int:
    """Download text8 (unless already in data/raw), write MANIFEST.csv, build token bins.
    With --verify, only recheck checksums against splits.json and MANIFEST.csv."""
    import csv
    import urllib.request
    import zipfile

    sys.path.insert(0, str(ROOT / "src"))
    from scalemini.config import load_config
    from scalemini.data import TOKENS, load_meta, prepare, sha256_file

    raw_dir = ROOT / "data" / "raw"
    zip_path, txt_path = raw_dir / "text8.zip", raw_dir / "text8"
    manifest = ROOT / "data" / "MANIFEST.csv"

    if "--verify" in args:
        meta = load_meta()
        bad = [n for n, s in meta["splits"].items() if sha256_file(TOKENS / f"{n}.bin") != s["sha256"]]
        rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
        raw_row = next(r for r in rows if r["file"] == "data/raw/text8")
        if sha256_file(txt_path) != raw_row["sha256"]:
            bad.append("raw text8")
        print("OK" if not bad else f"MISMATCH: {bad}")
        return 0 if not bad else 1

    raw_dir.mkdir(parents=True, exist_ok=True)
    accessed = None
    if not txt_path.exists():
        if not zip_path.exists():
            print(f"downloading {TEXT8_URL} ...", flush=True)
            urllib.request.urlretrieve(TEXT8_URL, zip_path)
            accessed = datetime.now(timezone.utc).date().isoformat()
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            if names != ["text8"]:
                raise SystemExit(f"unexpected archive members {names}; expected ['text8']")
            zf.extract("text8", raw_dir)
    cfg = load_config()
    c = cfg.corpus
    meta = prepare(txt_path, TOKENS, c.n_train, c.n_val, c.n_test)
    if not manifest.exists():
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "url", "access_date", "sha256", "bytes", "licence"])
            if zip_path.exists():
                w.writerow(["data/raw/text8.zip", TEXT8_URL, accessed or "UNKNOWN",
                            sha256_file(zip_path), zip_path.stat().st_size,
                            "VERIFY (derived from English Wikipedia)"])
            w.writerow(["data/raw/text8", "extracted from text8.zip", accessed or "UNKNOWN",
                        meta["raw_sha256"], meta["raw_bytes"], "VERIFY (derived from English Wikipedia)"])
    print(json.dumps({k: meta[k] for k in ("raw_bytes", "vocab_size")}),
          {n: s["n"] for n, s in meta["splits"].items()})
    if meta["vocab_size"] != c.vocab_size:
        print(f"WARNING: vocab size {meta['vocab_size']} != config {c.vocab_size}; stop and ask")
        return 1
    return 0


def cmd_status(args: list[str]) -> int:
    """Status of every run that has a spec file (results/specs), grouped by kind."""
    from collections import Counter
    from scalemini.grid import RunSpec
    from scalemini.runner import status
    specs = [RunSpec.from_dict(json.loads(p.read_text(encoding="utf-8")))
             for p in sorted((ROOT / "results" / "specs").glob("*.json"))]
    rows = status(specs)
    for kind in sorted({r["kind"] for r in rows}):
        c = Counter(r["status"] for r in rows if r["kind"] == kind)
        print(f"{kind:9s} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    bad = [r for r in rows if r["status"] in ("stale", "interrupted", "diverged")]
    for r in bad:
        print(f"  {r['status']:11s} {r['run_id']}")
    return 0


def _layout() -> tuple[int, int]:
    cal = ROOT / "docs" / "calib" / f"{platform.node()}_calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text(encoding="utf-8"))["chosen"]
        return c["k"], c["t"]
    return 1, 1


def cmd_design(args: list[str]) -> int:
    from scalemini.config import load_config
    from scalemini.data import load_meta
    from scalemini.grid import design_grid, write_csv
    table = json.loads((ROOT / "docs" / "pilot" / "lr_table.json").read_text(encoding="utf-8"))
    specs = design_grid(load_config(), load_meta()["vocab_size"], table)
    write_csv(specs, GRID_CSV)
    print(f"wrote {GRID_CSV.relative_to(ROOT)}: {len(specs)} runs "
          f"(tier 1: {sum(s.tier == 1 for s in specs)}, tier 2: {sum(s.tier == 2 for s in specs)})")
    return 0


def cmd_run(args: list[str]) -> int:
    from scalemini.flops import fpt
    from scalemini.grid import read_csv
    from scalemini.runner import run_queue
    grid_csv = Path(args[args.index("--grid") + 1]) if "--grid" in args else GRID_CSV
    specs = read_csv(grid_csv)
    if "--tier" in args:
        specs = [s for s in specs if s.tier == int(args[args.index("--tier") + 1])]
    specs.sort(key=lambda s: (s.tier, -s.D_used * fpt(s.L, s.d, 128, 27)))
    k, t = _layout()
    print(f"running {len(specs)} specs with {k} processes x {t} threads", flush=True)
    print(run_queue(specs, workers=k, threads=t))
    return 0


def cmd_analyze(args: list[str]) -> int:
    from scalemini.analysis import analyze
    from scalemini.plots import make_all
    B = int(args[args.index("--B") + 1]) if "--B" in args else None
    k, _ = _layout()
    res = analyze(B=B, workers=max(1, os.cpu_count() - 2))
    print(json.dumps(res["summary"], indent=1, default=float))
    print("figures:", make_all())
    return 0


def cmd_samples(args: list[str]) -> int:
    import pandas as pd
    from scalemini.data import load_meta, load_vocab
    from scalemini.sample import generate, load_model
    g = pd.read_csv(ROOT / "results" / "tables" / "grid_runs.csv")
    V, vocab = load_meta()["vocab_size"], load_vocab()
    prompt = "the history of "
    lines = ["# Text samples", "", f"Prompt: `{prompt}`; 300 characters; temperatures 1.0 and 0.8; seeds 0 and 1. "
             "For each budget: the largest model (build plan 6.6) and the lowest-loss model (the compute-optimal "
             "one among those tested), first training seed of each. Generated by `python tasks.py samples`.", ""]
    out_dir = ROOT / "results" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    g = g.sort_values("seed_init").drop_duplicates(["C", "L", "d"])
    for C in sorted(g.C.unique()):
        gc = g[g.C == C]
        picks = [("largest", gc.sort_values("N_nonemb").iloc[-1]), ("lowest loss", gc.sort_values("val_loss_final").iloc[0])]
        if picks[0][1].run_id == picks[1][1].run_id:
            picks = [("largest and lowest loss", picks[0][1])]
        for label, r in picks:
            m = load_model(ROOT / "results" / "ckpt" / r.run_id / "final.pt", V)
            lines.append(f"## C = {C:.0e}, {label}: ({r.L},{r.d}), N = {int(r.N_nonemb):,}, "
                         f"D = {r.D_used / 1e6:.1f}M chars, val loss {r.val_loss_final:.4f}")
            for temp in (1.0, 0.8):
                for seed in (0, 1):
                    txt = generate(m, vocab, prompt, 300, temp, seed)
                    lines += ["", f"temperature {temp}, seed {seed}:", "", "> " + txt]
            lines.append("")
    (out_dir / "samples.md").write_text(chr(10).join(lines), encoding="utf-8")
    print(f"wrote results/samples/samples.md")
    return 0


def cmd_test(args: list[str]) -> int:
    return subprocess.call([sys.executable, "-m", "pytest", *args], cwd=ROOT)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "setup":
        return cmd_setup()
    if cmd == "test":
        return cmd_test(rest)
    if cmd == "data":
        return cmd_data(rest)
    if cmd in SCRIPTS:
        return subprocess.call([sys.executable, str(ROOT / "scripts" / SCRIPTS[cmd]), *rest], cwd=ROOT)
    if cmd == "status":
        return cmd_status(rest)
    if cmd == "design":
        return cmd_design(rest)
    if cmd == "run":
        return cmd_run(rest)
    if cmd == "analyze":
        return cmd_analyze(rest)
    if cmd == "samples":
        return cmd_samples(rest)
    if cmd in PENDING:
        print(f"'{cmd}' is not built yet (build step {PENDING[cmd]}).")
        return 2
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
