"""Project CLI. Usage: python tasks.py <command> [args]

Implemented: setup, test, data [--verify], probe [--seconds S --sizes i ...]. The rest are stubs until their build step (docs/IMPLEMENTATION_PLAN.md, section C).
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
PACKAGES = ["torch", "numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest"]

PENDING = {
    "design": "C9", "calibrate": "C11", "pilot": "C12-C13",
    "run": "C15", "status": "C10", "analyze": "C16", "samples": "C18",
    "final-test": "C18", "check-numbers": "C19",
}


def cpu_model() -> str:
    if sys.platform == "win32":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "UNKNOWN"


def physical_cores() -> int | None:
    try:
        import psutil  # optional
        return psutil.cpu_count(logical=False)
    except ImportError:
        pass
    if sys.platform == "win32":
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                             capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() else None
    return None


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
    if cmd == "probe":
        return subprocess.call([sys.executable, str(ROOT / "scripts" / "probe.py"), *rest], cwd=ROOT)
    if cmd in PENDING:
        print(f"'{cmd}' is not built yet (build step {PENDING[cmd]}).")
        return 2
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
