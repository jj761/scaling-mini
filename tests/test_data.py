"""C5: T1 (splits, vocabulary, OOV) and T2 (single-pass windows, determinism, shift, bounds).

Synthetic-corpus tests always run. Real-data tests run once `python tasks.py data` has built data/tokens.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from scalemini.config import load_config
from scalemini.data import (TOKENS, eval_starts, get_batch, load_meta, load_split, load_test,
                            n_windows, prepare, run_windows, window_order)

CTX = 128
HAVE_DATA = (TOKENS / "splits.json").exists()
real = pytest.mark.skipif(not HAVE_DATA, reason="run `python tasks.py data` first")


# ---------- synthetic ----------

def _corpus(tmp_path, text):
    p = tmp_path / "raw.txt"
    p.write_bytes(text)
    return p


def test_prepare_contiguous_and_train_only_vocab(tmp_path):
    text = b"abcab cabca" + b"bacab" + b"cbaab"          # 11 / 5 / 5
    meta = prepare(_corpus(tmp_path, text), tmp_path / "tok", 11, 5, 5)
    s = meta["splits"]
    assert (s["train"]["start"], s["train"]["end"]) == (0, 11)
    assert (s["val"]["start"], s["val"]["end"]) == (11, 16)
    assert (s["test"]["start"], s["test"]["end"]) == (16, 21)
    assert meta["vocab_size"] == 4                       # ' ', a, b, c
    ids = np.fromfile(tmp_path / "tok" / "train.bin", dtype=np.uint8)
    assert ids.tolist() == [1, 2, 3, 1, 2, 0, 3, 1, 2, 3, 1]


def test_prepare_rejects_oov_in_val(tmp_path):
    text = b"aaaaaaaaaa" + b"aaaz" + b"aaaa"
    with pytest.raises(ValueError, match="val"):
        prepare(_corpus(tmp_path, text), tmp_path / "tok", 10, 4, 4)


def test_prepare_rejects_short_corpus(tmp_path):
    with pytest.raises(ValueError, match="need"):
        prepare(_corpus(tmp_path, b"abc"), tmp_path / "tok", 2, 1, 1)


def test_window_bounds_and_count():
    n = 90_000_000
    assert n_windows(n, CTX) == 703_124
    order = window_order(n, CTX, seed=1)
    assert order.dtype == np.int64
    assert order.max() + CTX + 1 <= n
    assert np.all(order % CTX == 0)
    assert len(np.unique(order)) == len(order)


def test_run_windows_single_pass_and_seeded():
    a = run_windows(1_000_000, CTX, seed=7, count=5000)
    b = run_windows(1_000_000, CTX, seed=7, count=5000)
    c = run_windows(1_000_000, CTX, seed=8, count=5000)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert len(np.unique(a)) == 5000
    with pytest.raises(ValueError, match="repeat"):
        run_windows(1_000_000, CTX, seed=7, count=n_windows(1_000_000, CTX) + 1)


def test_get_batch_shift_and_int64_near_end():
    arr = (np.arange(90_000_000, dtype=np.int64) % 251).astype(np.uint8)   # values wrap in uint8
    starts = np.array([0, 89_999_744], dtype=np.int64)                    # last valid start
    x, y = get_batch(arr, starts, CTX)
    assert x.shape == y.shape == (2, CTX)
    assert str(x.dtype) == "torch.int64"
    assert np.array_equal(x[:, 1:].numpy(), y[:, :-1].numpy())
    assert y[1, -1].item() == arr[89_999_744 + CTX]


def test_eval_starts_stay_inside_slice():
    s = eval_starts(0, 2_000_000, CTX)
    assert s[0] == 0 and s[-1] + CTX + 1 <= 2_000_000
    assert len(s) == 15_624
    s2 = eval_starts(2_000_000, 3_000_000, CTX)
    assert s2[0] == 2_000_000 and s2[-1] + CTX + 1 <= 3_000_000


def test_split_access_guards(tmp_path):
    with pytest.raises(ValueError):
        load_split("test")
    with pytest.raises(PermissionError):
        load_test(tmp_path / "no_unlock_file")


def test_no_module_reads_test_bin():
    """Only final_test.py (C18) may name test.bin; data.py defines the guarded accessor."""
    root = Path(__file__).resolve().parents[1]
    allowed = {"data.py", "final_test.py"}
    for p in list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")):
        if p.name not in allowed:
            assert not re.search(r"test\.bin|load_test", p.read_text(encoding="utf-8")), p


# ---------- real data (T1, T2) ----------

@real
def test_T1_real_splits():
    cfg = load_config().corpus
    meta = load_meta()
    s = meta["splits"]
    assert s["train"]["start"] == 0
    assert s["train"]["end"] == s["val"]["start"] == cfg.n_train
    assert s["val"]["end"] == s["test"]["start"] == cfg.n_train + cfg.n_val
    assert s["test"]["end"] == cfg.n_train + cfg.n_val + cfg.n_test
    assert meta["vocab_size"] == cfg.vocab_size
    for name in ("train", "val"):
        arr = load_split(name)
        assert len(arr) == s[name]["n"]
        assert int(arr.max()) < meta["vocab_size"]          # no OOV sentinel (255)


@real
def test_T2_real_single_pass():
    arr = load_split("train")
    D_used = 49_545_216                                       # 3024 steps x 16384 tokens
    starts = run_windows(len(arr), CTX, seed=2026, count=D_used // CTX)
    assert len(np.unique(starts)) == D_used // CTX
    assert starts.max() + CTX + 1 <= len(arr)
    x, y = get_batch(arr, starts[:64], CTX)
    assert np.array_equal(x[:, 1:].numpy(), y[:, :-1].numpy())
