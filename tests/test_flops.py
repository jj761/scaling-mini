"""C2 / T7: parameter and FLOP counts against hand-computed values."""
import pytest

from scalemini.flops import fpt, n_params, run_flops

V, CTX = 27, 128


def test_n_params_smallest():
    # Hand derivation, (L, d) = (2, 32):
    #   per block: 4d^2 + 8d^2 + 2d = 4096 + 8192 + 64 = 12352; x2 = 24704; + final LN 32 = 24736
    #   embeddings: (27 + 128) * 32 = 4960; total 29696
    assert n_params(2, 32, CTX, V) == {"N_nonemb": 24736, "N_emb": 4960, "N_total": 29696}


def test_n_params_largest():
    # (8, 160): 12*8*160^2 = 2,457,600; LN 2*8*160 + 160 = 2720 -> 2,460,320; emb 155*160 = 24,800
    assert n_params(8, 160, CTX, V) == {"N_nonemb": 2460320, "N_emb": 24800, "N_total": 2485120}


def test_fpt_exact_hand_values():
    # (2,32): 3 * (2*24736 + 2*2*128*32 + 2*27*32) = 3 * (49472 + 16384 + 1728) = 202,752
    assert fpt(2, 32, CTX, V, "exact") == 202752
    # (8,160): 3 * (2*2460320 + 2*8*128*160 + 2*27*160) = 3 * (4920640 + 327680 + 8640) = 15,770,880
    assert fpt(8, 160, CTX, V, "exact") == 15770880


def test_fpt_6n_conventions():
    p = n_params(4, 80, CTX, V)
    assert fpt(4, 80, CTX, V, "6N_nonemb") == 6 * p["N_nonemb"]
    assert fpt(4, 80, CTX, V, "6N_total") == 6 * p["N_total"]


def test_exact_over_6n_matches_plan_table():
    # Build plan 6.2 lists exact/6N of 1.37 (smallest) to 1.07 (largest), using 12Ld^2 for N.
    # With LayerNorm weights included the ratios shift by < 0.01.
    r_small = fpt(2, 32, CTX, V) / fpt(2, 32, CTX, V, "6N_nonemb")
    r_large = fpt(8, 160, CTX, V) / fpt(8, 160, CTX, V, "6N_nonemb")
    assert r_small == pytest.approx(1.37, abs=0.01)
    assert r_large == pytest.approx(1.07, abs=0.01)


def test_run_flops_scales_with_D():
    out = run_flops(2, 32, CTX, V, D=1e6)
    assert out["exact"] == 202752 * 1e6
    assert set(out) == {"exact", "6N_nonemb", "6N_total"}


def test_unknown_convention_raises():
    with pytest.raises(ValueError):
        fpt(2, 32, CTX, V, "7N")
