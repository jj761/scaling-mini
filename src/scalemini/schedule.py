"""Batch size and learning-rate schedule. Pure Python.

tokens_per_step is needed by the throughput probe (C4); warmup and lr_at arrive in C6.
"""
from __future__ import annotations

import math


def tokens_per_step(D: float, lo: int = 2048, hi: int = 16384, div: int = 600) -> int:
    """S11: clamp(2**round(log2(D/div)), lo, hi)."""
    return int(min(hi, max(lo, 2 ** round(math.log2(D / div)))))
