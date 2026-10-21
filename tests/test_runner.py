"""C10: runner skips finished runs, respects live locks, resumes a killed worker to the same result,
and schedules exactly one half-LR rerun for a diverged run."""
import json
import os
import time

import pytest

from scalemini.config import load_config
from scalemini.data import TOKENS
from scalemini.grid import make_spec
from scalemini.runner import _launch, _maybe_rerun, acquire, record, rerun_spec, run_queue, status

pytestmark = pytest.mark.skipif(not (TOKENS / "splits.json").exists(),
                                reason="run `python tasks.py data` first")
CFG = load_config()


def _spec(steps, seed=5):
    return make_spec(CFG, 27, "test", 2, 32, D=2048 * steps, peak_lr=3e-3, tps=2048,
                     seed_init=seed, seed_data=seed)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    out = tmp_path_factory.mktemp("q")
    spec = _spec(400)
    summary = run_queue([spec], workers=1, threads=1, out=out, verbose=False)
    return out, spec, summary


def test_runs_and_skips_finished(finished):
    out, spec, summary = finished
    assert summary["done"] == 1
    assert record(out, spec.run_id)["status"] == "done"
    again = run_queue([spec], out=out, verbose=False)
    assert again == {"done": 0, "diverged": 0, "failed": 0, "skipped": 1, "reruns": 0}
    assert status([spec], out)[0]["status"] == "done"


def test_live_lock_blocks_second_runner(tmp_path):
    spec = _spec(20, seed=9)
    assert acquire(tmp_path, spec.run_id)               # held by this (live) test process
    summary = run_queue([spec], out=tmp_path, verbose=False)
    assert summary["skipped"] == 1 and record(tmp_path, spec.run_id) is None


def test_killed_worker_resumes_to_same_result(finished, tmp_path):
    out_ref, spec, _ = finished
    assert acquire(tmp_path, spec.run_id)
    proc = _launch(spec, tmp_path, threads=1)
    ckpt = tmp_path / "ckpt" / spec.run_id / "last.pt"
    t_end = time.time() + 120
    while not ckpt.exists() and time.time() < t_end:
        time.sleep(0.2)
    assert ckpt.exists(), "no checkpoint written before timeout"
    time.sleep(0.5)
    proc.kill()
    proc.wait()
    proc._log.close()
    assert record(tmp_path, spec.run_id) is None
    assert status([spec], tmp_path)[0]["status"] in ("stale", "interrupted")
    summary = run_queue([spec], out=tmp_path, verbose=False)      # takes over the dead lock
    assert summary["done"] == 1
    a, b = record(out_ref, spec.run_id), record(tmp_path, spec.run_id)
    assert abs(a["val_loss_final"] - b["val_loss_final"]) < 1e-5
    assert a["train_loss_curve"][-1] == pytest.approx(b["train_loss_curve"][-1], abs=1e-5)


def test_one_rerun_at_half_lr(tmp_path):
    spec = _spec(20)
    reruns, summary = {}, {"reruns": 0}
    first = _maybe_rerun(spec, {"status": "diverged"}, reruns, tmp_path, True, summary)
    assert first == [rerun_spec(spec)] and first[0].peak_lr == spec.peak_lr / 2
    assert json.loads((tmp_path / "reruns.json").read_text())[spec.run_id] == first[0].run_id
    # the rerun itself diverging triggers nothing further
    assert _maybe_rerun(first[0], {"status": "diverged"}, reruns, tmp_path, True, summary) == []
    assert _maybe_rerun(spec, {"status": "done"}, {}, tmp_path, True, summary) == []
    assert summary["reruns"] == 1
    assert os.path.exists(tmp_path / "reruns.json")
