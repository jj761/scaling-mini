"""C18: evaluate every finished grid model on the test split, once.

Requires docs/TEST_UNLOCKED (created and committed after the analysis is final). Refuses to run if
results/tables/test_loss.csv already exists. Test losses are reported separately and never used in fits.

    python scripts/final_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from scalemini.config import load_config  # noqa: E402
from scalemini.data import eval_starts, load_meta, load_test  # noqa: E402
from scalemini.sample import load_model  # noqa: E402
from scalemini.train import evaluate  # noqa: E402

UNLOCK = ROOT / "docs" / "TEST_UNLOCKED"
OUT = ROOT / "results" / "tables" / "test_loss.csv"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(ROOT)} exists: the test split has already been evaluated once.")
    test = load_test(UNLOCK)
    cfg = load_config()
    V = load_meta()["vocab_size"]
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    starts = eval_starts(0, len(test), cfg.context)
    rows = []
    for p in sorted((ROOT / "results" / "runs").glob("grid_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        final = ROOT / "results" / "ckpt" / rec["run_id"] / "final.pt"
        if rec["status"] != "done" or not final.exists():
            continue
        loss = evaluate(load_model(final, V), test, starts, cfg.context)
        rows.append({"run_id": rec["run_id"], "C": rec["C"], "L": rec["L"], "d": rec["d"],
                     "N_nonemb": rec["N_nonemb"], "val_loss_final": rec["val_loss_final"], "test_loss": loss,
                     "test_chars": len(starts) * cfg.context})
        print(f"{rec['run_id']}: val {rec['val_loss_final']:.4f} test {loss:.4f}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} models)")


if __name__ == "__main__":
    main()
