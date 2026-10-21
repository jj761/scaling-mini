"""C7: T9 resume, T10 determinism, schedule/step bookkeeping, smoke run beats unigram entropy."""
import math

import numpy as np
import pytest
import torch

from scalemini.config import load_config
from scalemini.data import TOKENS, load_split
from scalemini.grid import make_spec
from scalemini.train import train_run

pytestmark = pytest.mark.skipif(not (TOKENS / "splits.json").exists(),
                                reason="run `python tasks.py data` first")
CFG = load_config()
FIT = (0, 65_536 + 1)          # small eval slices keep the tests fast
INTERIM = 16_384


def _spec(steps=60, seed=11, lr=3e-3):
    return make_spec(CFG, 27, "test", 2, 32, D=2048 * steps, peak_lr=lr, tps=2048,
                     seed_init=seed, seed_data=seed)


def _run(spec, out, **kw):
    return train_run(spec, out, threads=1, cfg=CFG, fit_slice=FIT, interim_chars=INTERIM, **kw)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    out = tmp_path_factory.mktemp("full")
    return out, _run(_spec(), out)


def test_bookkeeping(full):
    _, rec = full
    spec = _spec()
    assert rec["status"] == "done"
    assert rec["n_opt_steps"] == spec.steps == 60
    assert rec["lr_last"] == pytest.approx(CFG.schedule.final_lr_fraction * spec.peak_lr, abs=1e-12)
    assert rec["n_unique_windows"] == rec["D_used"] // CFG.context      # single pass
    assert rec["analytic_params_match"]
    assert len(rec["val_loss_curve"]) == CFG.eval.n_interim
    assert rec["flops"]["exact"] == pytest.approx(202752 * rec["D_used"])


def test_T9_resume_reproduces(full, tmp_path):
    out_full, rec_full = full
    spec = _spec()
    assert _run(spec, tmp_path, stop_after_step=30) is None
    assert (tmp_path / "ckpt" / spec.run_id / "last.pt").exists()
    rec = _run(spec, tmp_path)
    assert abs(rec["val_loss_final"] - rec_full["val_loss_final"]) < 1e-5
    a = torch.load(out_full / "ckpt" / spec.run_id / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "ckpt" / spec.run_id / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_T10_determinism(full, tmp_path):
    _, rec_full = full
    again = _run(_spec(), tmp_path / "a")
    assert np.allclose(np.array(again["train_loss_curve"]), np.array(rec_full["train_loss_curve"]),
                       atol=1e-5, rtol=0)
    other = _run(_spec(seed=12), tmp_path / "b")
    assert abs(other["val_loss_final"] - rec_full["val_loss_final"]) > 1e-4


def test_completed_run_is_not_rerun(full):
    out, rec = full
    assert _run(_spec(), out)["wall_seconds"] == rec["wall_seconds"]


def test_smoke_beats_unigram_entropy(tmp_path):
    counts = np.bincount(np.asarray(load_split("train")[:10_000_000]), minlength=27).astype(float)
    p = counts[counts > 0] / counts.sum()
    unigram = float(-(p * np.log(p)).sum())
    rec = _run(_spec(steps=200, seed=3), tmp_path)
    assert rec["val_loss_final"] < unigram, (rec["val_loss_final"], unigram)
    assert math.log(27) > unigram
