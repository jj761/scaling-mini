"""C6 / T8: schedule values at the hand-checkable points; warmup rule; step counts."""
import math

import pytest

from scalemini.flops import n_params
from scalemini.schedule import lr_at, n_steps, tokens_per_step, warmup_steps

PEAK = 3e-3


def test_T8_lr_hand_values():
    steps, w = 1001, 50
    assert lr_at(0, steps, w, PEAK) == pytest.approx(PEAK / w, abs=1e-15)
    assert lr_at(w - 1, steps, w, PEAK) == pytest.approx(PEAK, abs=1e-15)
    assert lr_at(w, steps, w, PEAK) == pytest.approx(PEAK, abs=1e-15)
    mid = w + (steps - 1 - w) // 2                     # 525: t = 0.5 exactly -> (1 + 0.1)/2 of peak
    assert lr_at(mid, steps, w, PEAK) == pytest.approx(0.55 * PEAK, rel=1e-12)
    assert lr_at(steps - 1, steps, w, PEAK) == pytest.approx(0.1 * PEAK, abs=1e-12)


def test_lr_monotone_after_warmup():
    steps, w = 400, 20
    lrs = [lr_at(s, steps, w, PEAK) for s in range(w, steps)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))
    assert min(lrs) >= 0.1 * PEAK - 1e-15


def test_warmup_floor_for_smallest_model():
    # (2,32) at C=1e13: D = 49.3M -> tps 16384, ~3000 steps; raw S10 gives ceil(29696/16384) = 2 steps
    N_total = n_params(2, 32, 128, 27)["N_total"]
    tps = tokens_per_step(49.3e6)
    steps = n_steps(49.3e6, tps)
    assert math.ceil(N_total / tps) == 2
    assert warmup_steps(N_total, tps, steps) == max(10, math.ceil(0.01 * steps))


def test_warmup_follows_N_when_between_bounds():
    # (8,160) at 3e13: D = 1.9M -> tps 4096, 463 steps; N_total/tps = 607 -> capped at 20% = 92
    N_total = n_params(8, 160, 128, 27)["N_total"]
    tps = tokens_per_step(1.9e6)
    steps = n_steps(1.9e6, tps)
    assert (tps, steps) == (4096, 463)
    assert warmup_steps(N_total, tps, steps) == 92
    # a mid case where the N_total rule applies untouched
    assert warmup_steps(300_000, 2048, 2000) == math.ceil(300_000 / 2048)


def test_n_steps_floors():
    assert n_steps(1_000_000, 2048) == 488
    assert n_steps(2048 * 10 + 5, 2048) == 10
