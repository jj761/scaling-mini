"""Batch size and learning-rate schedule. Pure Python."""
from __future__ import annotations

import math


def tokens_per_step(D: float, lo: int = 2048, hi: int = 16384, div: int = 600) -> int:
    """S11: clamp(2**round(log2(D/div)), lo, hi)."""
    return int(min(hi, max(lo, 2 ** round(math.log2(D / div)))))


def n_steps(D: float, tps: int) -> int:
    """Whole optimizer steps that fit in D tokens; the run trains on D_used = steps * tps."""
    return int(D // tps)


def warmup_steps(N_total: int, tps: int, steps: int, min_steps: int = 10,
                 min_frac: float = 0.01, max_frac: float = 0.2) -> int:
    """S10 as amended (CHANGELOG): N_total warmup tokens, floored at max(min_steps, min_frac*steps)
    and capped at max_frac*steps."""
    w = math.ceil(N_total / tps)
    lo = max(min_steps, math.ceil(min_frac * steps))
    hi = math.floor(max_frac * steps)
    return max(1, min(max(w, lo), hi))


def lr_at(step: int, steps: int, warmup: int, peak: float, final_frac: float = 0.1) -> float:
    """Linear warmup to peak over `warmup` steps, then cosine from peak to final_frac*peak.

    step is 0-indexed in [0, steps-1]; lr_at(warmup-1) == peak and lr_at(steps-1) == final_frac*peak.
    """
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - 1 - warmup)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))
