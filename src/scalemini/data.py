"""Corpus preparation, split access, single-pass window sampling, batches.

Splits are contiguous slices of the raw text (build plan S2). The vocabulary comes from the train slice
only. Windows are non-overlapping blocks of ctx characters plus one target character; a run takes the
first n windows of a seeded permutation, so no window repeats (single pass, S12).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import ROOT

TOKENS = ROOT / "data" / "tokens"
SPLITS = ("train", "val", "test")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(raw: Path, out: Path, n_train: int, n_val: int, n_test: int) -> dict:
    """Encode raw text to uint8 ids; write {train,val,test}.bin, vocab.json, splits.json."""
    text = Path(raw).read_bytes()
    need = n_train + n_val + n_test
    if len(text) < need:
        raise ValueError(f"corpus has {len(text)} bytes, need {need}")
    buf = np.frombuffer(text, dtype=np.uint8)
    bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val),
              "test": (n_train + n_val, need)}
    chars = np.unique(buf[:n_train])                    # vocabulary from train only
    if len(chars) > 255:
        raise ValueError("vocabulary does not fit in uint8")
    lut = np.full(256, 255, dtype=np.uint8)
    lut[chars] = np.arange(len(chars), dtype=np.uint8)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, (lo, hi) in bounds.items():
        ids = lut[buf[lo:hi]]
        n_oov = int((ids == 255).sum())
        if n_oov:
            raise ValueError(f"{name}: {n_oov} characters not in the train vocabulary")
        path = out / f"{name}.bin"
        ids.tofile(path)
        splits[name] = {"start": lo, "end": hi, "n": hi - lo, "sha256": sha256_file(path)}
    vocab = [bytes([c]).decode("latin-1") for c in chars]
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    meta = {"raw_sha256": sha256_file(Path(raw)), "raw_bytes": len(text),
            "vocab_size": len(chars), "splits": splits}
    (out / "splits.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_meta(tokens: Path = TOKENS) -> dict:
    return json.loads((Path(tokens) / "splits.json").read_text(encoding="utf-8"))


def load_vocab(tokens: Path = TOKENS) -> list[str]:
    return json.loads((Path(tokens) / "vocab.json").read_text(encoding="utf-8"))


def load_split(name: str, tokens: Path = TOKENS) -> np.memmap:
    """Train or validation ids. The test split is only reachable through load_test."""
    if name not in ("train", "val"):
        raise ValueError(f"load_split serves 'train' and 'val' only, not {name!r}")
    return np.memmap(Path(tokens) / f"{name}.bin", dtype=np.uint8, mode="r")


def load_test(unlock_file: Path, tokens: Path = TOKENS) -> np.memmap:
    if not Path(unlock_file).exists():
        raise PermissionError(f"test split is locked; {unlock_file} does not exist")
    return np.memmap(Path(tokens) / "test.bin", dtype=np.uint8, mode="r")


def n_windows(n_chars: int, ctx: int) -> int:
    """Number of non-overlapping windows with start = ctx*k and start + ctx + 1 <= n_chars."""
    return (n_chars - 1) // ctx


def window_order(n_chars: int, ctx: int, seed: int) -> np.ndarray:
    """Seeded permutation of all window starts (int64)."""
    starts = np.arange(n_windows(n_chars, ctx), dtype=np.int64) * ctx
    return np.random.default_rng(seed).permutation(starts)


def run_windows(n_chars: int, ctx: int, seed: int, count: int) -> np.ndarray:
    """The first `count` starts of the permutation: the whole single-pass dataset of one run."""
    total = n_windows(n_chars, ctx)
    if count > total:
        raise ValueError(f"run needs {count} windows but only {total} exist (data would repeat)")
    return window_order(n_chars, ctx, seed)[:count]


def eval_starts(lo: int, hi: int, ctx: int) -> np.ndarray:
    """Fixed contiguous evaluation windows lying entirely (inputs and targets) inside [lo, hi)."""
    return lo + np.arange(n_windows(hi - lo, ctx), dtype=np.int64) * ctx


def get_batch(arr: np.ndarray, starts: np.ndarray, ctx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x = arr[s : s+ctx], y = arr[s+1 : s+ctx+1] for every start s; returns Long[B, ctx] each."""
    idx = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(ctx + 1, dtype=np.int64)
    chunk = torch.from_numpy(np.asarray(arr[idx], dtype=np.int64))
    return chunk[:, :-1], chunk[:, 1:]
