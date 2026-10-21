"""Project CLI. Usage: python tasks.py <command> [args]

Implemented: setup, test. The rest are stubs until their build step (docs/IMPLEMENTATION_PLAN.md, section C).
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = ["torch", "numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest"]

PENDING = {
    "data": "C5", "probe": "C4", "design": "C9", "calibrate": "C11", "pilot": "C12-C13",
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
    if cmd in PENDING:
        print(f"'{cmd}' is not built yet (build step {PENDING[cmd]}).")
        return 2
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
